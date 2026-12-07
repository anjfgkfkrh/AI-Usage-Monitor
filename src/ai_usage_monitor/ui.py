from __future__ import annotations

import select
import sys
import time
from datetime import datetime, timezone
from typing import Callable

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from ai_usage_monitor.chart import (
    TIME_WINDOWS,
    next_time_window,
    render_usage_chart_section,
    toggle_chart_metric,
)
from ai_usage_monitor.models import ProviderLocalStats, TokenWindowStats, UsageGroup, UsageReport

BAR_WIDTH = 20
WATCH_INTERVAL_SECONDS = 60
LOCAL_GRAPH_REFRESH_SECONDS = 2.0


def usage_color(percent: float) -> str:
    if percent >= 85.0:
        return "red"
    if percent >= 60.0:
        return "yellow"
    return "green"


def render_gauge(percent: float, width: int = BAR_WIDTH) -> Text:
    clamped = max(0.0, min(100.0, percent))
    filled = int(round((clamped / 100.0) * width))
    empty = width - filled
    color = usage_color(clamped)

    bar = Text()
    bar.append("[", style="dim")
    bar.append("█" * filled, style=f"bold {color}" if clamped >= 85.0 else color)
    bar.append("░" * empty, style="dim")
    bar.append("]", style="dim")
    return bar


def format_reset_time(reset_at: datetime | None, now: datetime) -> Text:
    if reset_at is None:
        return Text("- (미사용)", style="dim")

    local_now = now.astimezone()
    local_reset = reset_at.astimezone()
    remaining_sec = int((local_reset - local_now).total_seconds())

    if remaining_sec <= 0:
        return Text("곧 초기화", style="cyan")

    days, rem = divmod(remaining_sec, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60

    if days > 0:
        rel = f"{days}d {hours}h"
    elif hours > 0:
        rel = f"{hours}h {minutes:02d}m"
    else:
        rel = f"{max(1, minutes)}m"

    if local_reset.date() == local_now.date():
        clock = local_reset.strftime("%H:%M")
    else:
        clock = local_reset.strftime("%m/%d %H:%M")

    text = Text()
    text.append("Resets in ", style="dim")
    text.append(rel, style="white")
    text.append(f" ({clock})", style="dim")
    return text


def format_tokens(count: int) -> str:
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.2f}B"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def format_usd(amount: float) -> str:
    if amount >= 100.0:
        return f"${amount:,.1f}"
    return f"${amount:,.2f}"


def _render_group_extras(group: UsageGroup) -> list[Text]:
    extras = group.extras
    if not extras:
        return []

    lines: list[Text] = []

    if group.provider == "claude":
        eu = extras.get("extra_usage")
        if isinstance(eu, dict):
            line = Text("  추가 크레딧: ", style="dim")
            if eu.get("enabled"):
                used = float(eu.get("used_amount") or 0.0)
                limit = eu.get("limit_amount")
                if limit is not None:
                    line.append(f"활성 ({format_usd(used)} / {format_usd(float(limit))})", style="yellow")
                else:
                    line.append(f"활성 ({format_usd(used)} 사용)", style="yellow")
                if eu.get("spend_limit_reached"):
                    line.append(" [한도 도달]", style="bold red")
            else:
                line.append("비활성", style="dim")
            lines.append(line)

        add_limits = extras.get("additional_limits")
        if isinstance(add_limits, dict) and add_limits:
            parts = [
                f"{info.get('label', k)} {round(float(info.get('used_percent') or 0))}%"
                for k, info in add_limits.items()
                if isinstance(info, dict)
            ]
            if parts:
                line = Text("  추가 한도: ", style="dim")
                line.append(" · ".join(parts), style="white")
                lines.append(line)

    elif group.provider == "codex":
        meta_parts: list[tuple[str, str]] = []
        credits = extras.get("credits")
        if isinstance(credits, dict):
            if credits.get("unlimited"):
                c_val = "무제한"
            else:
                bal = str(credits.get("balance") or "0")
                c_val = f"${bal}" if not bal.startswith("$") else bal
            rc = int(credits.get("reset_credits_available") or 0)
            meta_parts.append(("추가 크레딧: ", f"{c_val} (리셋 크레딧 {rc})"))

        spend = extras.get("spend_control")
        if isinstance(spend, dict):
            lim = spend.get("individual_limit")
            if lim is None:
                s_val = "미설정"
            else:
                s_val = f"{lim} ({'도달' if spend.get('reached') else '정상'})"
            meta_parts.append(("지출 한도: ", s_val))

        if meta_parts:
            line = Text("  ")
            for i, (k, v) in enumerate(meta_parts):
                if i > 0:
                    line.append("  |  ", style="dim")
                line.append(k, style="dim")
                line.append(v, style="white")
            lines.append(line)

    elif group.provider == "antigravity":
        credits = extras.get("credits")
        if isinstance(credits, dict) and credits.get("remaining_credits") is not None:
            rem = credits["remaining_credits"]
            line = Text("  추가 크레딧: ", style="dim")
            line.append(f"{rem:,}" if isinstance(rem, int) else f"{rem:,.1f}", style="white")
            lines.append(line)

    return lines


def _render_local_stats_section(
    local_stats: dict[str, ProviderLocalStats],
    *,
    compact: bool = False,
    show_details: bool = True,
) -> list[Table | Text | Rule]:
    if not local_stats:
        return []

    sections: list[Table | Text | Rule] = []
    if not compact:
        sections.append(Text(""))
    sections.append(
        Rule(title="[bold white]Local CLI Usage (Tokens & Est. Cost)[/bold white]", style="bright_black")
    )

    table = Table.grid(padding=(0, 2))
    table.add_column(width=13, no_wrap=True)
    table.add_column(width=9, justify="right", no_wrap=True)
    table.add_column(width=9, justify="right", no_wrap=True)
    table.add_column(width=9, justify="right", no_wrap=True)
    table.add_column(width=10, justify="right", no_wrap=True)
    table.add_column(width=13, justify="right", no_wrap=True)

    table.add_row(
        Text("  Provider", style="dim"),
        Text("Today", style="dim"),
        Text("7 Days", style="dim"),
        Text("All Time", style="dim"),
        Text("Cache Cost", style="dim"),
        Text("7d Cost(est)", style="dim"),
    )

    total_today = TokenWindowStats()
    total_7d = TokenWindowStats()
    total_all = TokenWindowStats()

    for stats in local_stats.values():
        total_today.add(stats.today)
        total_7d.add(stats.last_7d)
        total_all.add(stats.all_time)

        cache_cost_pct = (
            stats.last_7d.cache_cost_share
            if stats.last_7d.estimated_cost_usd > 0
            else stats.all_time.cache_cost_share
        )
        table.add_row(
            Text(f"  {stats.label}", style="cyan"),
            Text(format_tokens(stats.today.total_tokens), style="white" if stats.today.total_tokens > 0 else "dim"),
            Text(format_tokens(stats.last_7d.total_tokens), style="white"),
            Text(format_tokens(stats.all_time.total_tokens), style="dim"),
            Text(f"{cache_cost_pct:.0f}%", style="white" if cache_cost_pct > 0 else "dim"),
            Text(format_usd(stats.last_7d.estimated_cost_usd), style="yellow"),
        )

    if len(local_stats) > 1:
        total_cache_cost = (
            total_7d.cache_cost_share
            if total_7d.estimated_cost_usd > 0
            else total_all.cache_cost_share
        )
        table.add_row(
            Text("  Total", style="bold white"),
            Text(format_tokens(total_today.total_tokens), style="bold white"),
            Text(format_tokens(total_7d.total_tokens), style="bold white"),
            Text(format_tokens(total_all.total_tokens), style="bold dim"),
            Text(f"{total_cache_cost:.0f}%", style="bold white" if total_cache_cost > 0 else "dim"),
            Text(format_usd(total_7d.estimated_cost_usd), style="bold yellow"),
        )

    sections.append(table)

    if show_details:
        # Compact 7d activity + top models per provider
        detail_lines: list[Text] = []
        for stats in local_stats.values():
            if stats.last_7d.turns == 0 and stats.all_time.turns == 0:
                continue
            line = Text(f"  {stats.label}: ", style="dim")
            line.append(
                f"7d {stats.last_7d.sessions}세션/{stats.last_7d.turns}턴",
                style="white",
            )
            if stats.last_7d.web_searches > 0:
                line.append(f" · 웹검색 {stats.last_7d.web_searches}회", style="dim")
            if stats.top_models_7d:
                top_str = ", ".join(
                    f"{m.model} ({format_tokens(m.total_tokens)})"
                    for m in stats.top_models_7d[:2]
                )
                line.append(f" · 주요 모델: {top_str}", style="dim")
            detail_lines.append(line)

        if detail_lines:
            if not compact:
                sections.append(Text(""))
            sections.extend(detail_lines)

    return sections


def _compute_vertical_layout(
    report: UsageReport,
    has_footer: bool,
    console_height: int | None,
) -> tuple[bool, bool, int]:
    """Return (compact, show_local_details, chart_height) to fit within console_height."""
    if console_height is None or console_height <= 0:
        return False, True, 8

    # Estimate rows occupied by subscription groups
    group_rows = 0
    if not report.groups:
        group_rows = 1
    else:
        for group in report.groups:
            group_rows += 1  # title
            if group.error:
                group_rows += 1
            else:
                group_rows += len(group.buckets)
                group_rows += len(_render_group_extras(group))
    group_gaps = max(0, len(report.groups) - 1)

    has_local = bool(report.local_stats)
    local_table_rows = (
        1 + 1 + len(report.local_stats) + (1 if len(report.local_stats) > 1 else 0)
        if has_local
        else 0
    )
    # Detail lines often wrap to ~2 rows on 80-col terminals
    active_details = sum(
        1 for s in report.local_stats.values() if s.last_7d.turns > 0 or s.all_time.turns > 0
    )
    local_detail_rows = active_details * 2 if active_details else 0

    chart_chrome_rows = 5 if has_local else 0  # Rule + step bar + legend + X-axis + X-labels
    footer_rows = 1 if has_footer else 0

    # Tier 0: Full spacious layout with 8-row chart
    spacious_fixed = (
        2  # panel border
        + 2  # panel vertical padding (1, 2)
        + group_rows
        + group_gaps
        + (1 + local_table_rows if has_local else 0)
        + ((1 + local_detail_rows) if local_detail_rows else 0)
        + (1 + chart_chrome_rows if has_local else 0)
        + (1 + footer_rows if has_footer else 0)
    )
    if spacious_fixed + 8 <= console_height:
        return False, True, 8

    # Tier 1: Compact spacing (no panel vertical padding or extra blank gaps), keep details
    compact_with_details = (
        2
        + group_rows
        + local_table_rows
        + local_detail_rows
        + chart_chrome_rows
        + footer_rows
    )
    if compact_with_details + 6 <= console_height:
        chart_h = min(8, max(6, console_height - compact_with_details))
        return True, True, chart_h

    # Tier 2: Compact + omit per-provider detail lines so chart & footer stay visible
    compact_no_details = (
        2
        + group_rows
        + local_table_rows
        + chart_chrome_rows
        + footer_rows
    )
    chart_h = min(8, max(3, console_height - compact_no_details))
    return True, False, chart_h


def build_report_renderable(
    report: UsageReport,
    footer: Text | None = None,
    *,
    chart_window: str = "1h",
    chart_metric: str = "cost",
    chart_now: datetime | None = None,
    console_width: int | None = None,
    console_height: int | None = None,
) -> Panel:
    compact, show_details, chart_height = _compute_vertical_layout(
        report,
        has_footer=footer is not None,
        console_height=console_height,
    )
    local_updated = report.fetched_at.astimezone().strftime("%H:%M:%S")
    subtitle_text = f"Updated: {local_updated} (cached)" if report.cached else f"Updated: {local_updated}"
    sections: list[Table | Text | Rule] = []

    if not report.groups:
        sections.append(
            Text("설치·인증된 AI CLI(claude, codex, agy)를 찾을 수 없습니다.", style="yellow")
        )

    for idx, group in enumerate(report.groups):
        if idx > 0 and not compact:
            sections.append(Text(""))

        title = Text(group.name, style="bold cyan")
        if group.note:
            note_style = "yellow" if group.stale else "dim"
            title.append(f"  ({group.note})", style=note_style)
        sections.append(title)

        if group.error:
            err_text = Text(f"  ! {group.error}", style="bold red")
            sections.append(err_text)
            continue

        table = Table.grid(padding=(0, 2))
        table.add_column(width=11, no_wrap=True)
        table.add_column(width=BAR_WIDTH + 2, no_wrap=True)
        table.add_column(width=5, justify="right", no_wrap=True)
        table.add_column(no_wrap=True)

        for bucket in group.buckets:
            pct = max(0.0, min(100.0, bucket.used_percent))
            color = usage_color(pct)
            pct_style = f"bold {color}" if pct >= 85.0 else color
            table.add_row(
                Text(f"  {bucket.label}", style="white"),
                render_gauge(pct),
                Text(f"{round(pct):3d}%", style=pct_style),
                format_reset_time(bucket.reset_at, report.fetched_at),
            )
        sections.append(table)
        sections.extend(_render_group_extras(group))

    sections.extend(
        _render_local_stats_section(
            report.local_stats,
            compact=compact,
            show_details=show_details,
        )
    )
    chart_sections = render_usage_chart_section(
        report.local_stats,
        window=chart_window,
        metric=chart_metric,
        now=chart_now or datetime.now(timezone.utc),
        console_width=console_width,
        height=chart_height,
    )
    if compact and chart_sections and isinstance(chart_sections[0], Text) and chart_sections[0].plain == "":
        chart_sections = chart_sections[1:]
    sections.extend(chart_sections)

    if footer is not None:
        if not compact:
            sections.append(Text(""))
        sections.append(footer)

    return Panel(
        Group(*sections),
        title="[bold white]AI Usage Monitor[/bold white]",
        subtitle=f"[dim]{subtitle_text}[/dim]",
        subtitle_align="right",
        border_style="bright_black",
        padding=(0, 2) if compact else (1, 2),
    )


def print_report(
    report: UsageReport,
    console: Console | None = None,
    *,
    chart_window: str = "1h",
    chart_metric: str = "cost",
) -> None:
    target = console or Console()
    target.print(
        build_report_renderable(
            report,
            chart_window=chart_window,
            chart_metric=chart_metric,
            console_width=target.width,
        )
    )


def _make_watch_footer(seconds_left: int, refreshing: bool = False) -> Text:
    text = Text()
    if refreshing:
        text.append("Refreshing...", style="bold yellow")
    else:
        text.append("Auto-refresh: 1m", style="dim")
        text.append("  |  ", style="dim")
        text.append(f"Next: {seconds_left}s", style="cyan")
    text.append("  |  ", style="dim")
    text.append("[t]", style="bold white")
    text.append(" 단위  ", style="dim")
    text.append("[m]", style="bold white")
    text.append(" 비용/토큰  ", style="dim")
    text.append("[r]", style="bold white")
    text.append(" Refresh  ", style="dim")
    text.append("[q]", style="bold white")
    text.append(" Quit", style="dim")
    return text


def _read_watch_key(timeout: float = 0.5) -> str | None:
    """Read a single key from stdin, ignoring ANSI escape sequences (arrows, mouse scroll)."""
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        return None
    ch = sys.stdin.read(1)
    if ch == "\x1b":
        # Drain full escape sequence (e.g. \x1b[A, \x1b[B, \x1b[<64;...M) so '[' never triggers shortcuts
        while True:
            more, _, _ = select.select([sys.stdin], [], [], 0.005)
            if not more:
                break
            nxt = sys.stdin.read(1)
            if nxt not in ("[", "O") and 0x40 <= ord(nxt) <= 0x7E:
                break
        return None
    return ch


def run_watch_mode(
    fetch_fn: Callable[[bool], UsageReport],
    interval: int = WATCH_INTERVAL_SECONDS,
    console: Console | None = None,
    *,
    refresh_local_fn: Callable[[], dict[str, ProviderLocalStats]] | None = None,
    chart_window: str = "1h",
    chart_metric: str = "cost",
    local_refresh_interval: float = LOCAL_GRAPH_REFRESH_SECONDS,
) -> None:
    target = console or Console()
    is_tty = sys.stdin.isatty()
    old_settings = None
    termios_mod = None
    active_window = chart_window
    active_metric = chart_metric

    if is_tty:
        try:
            import termios
            import tty

            termios_mod = termios
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception:
            is_tty = False

    try:
        report = fetch_fn(False)
        now_mono = time.monotonic()
        next_refresh = now_mono + interval
        next_local_refresh = now_mono + local_refresh_interval

        with Live(
            build_report_renderable(
                report,
                _make_watch_footer(interval),
                chart_window=active_window,
                chart_metric=active_metric,
                console_width=target.width,
                console_height=target.height,
            ),
            console=target,
            screen=True,
            auto_refresh=False,
        ) as live:
            live.refresh()
            while True:
                now_mono = time.monotonic()
                remaining = max(0, int(round(next_refresh - now_mono)))

                key = None
                if is_tty:
                    key = _read_watch_key(0.5)
                else:
                    time.sleep(0.5)

                if key in ("q", "Q", "\x03"):
                    break

                if key in ("t", "T", "]"):
                    active_window = next_time_window(active_window, 1)
                elif key == "[":
                    active_window = next_time_window(active_window, -1)
                elif key and key in "1234567":
                    idx = int(key) - 1
                    if 0 <= idx < len(TIME_WINDOWS):
                        active_window = TIME_WINDOWS[idx]
                elif key in ("m", "M"):
                    active_metric = toggle_chart_metric(active_metric)

                manual_refresh = key in ("r", "R")
                now_mono = time.monotonic()
                timer_refresh = now_mono >= next_refresh
                if manual_refresh or timer_refresh:
                    live.update(
                        build_report_renderable(
                            report,
                            _make_watch_footer(0, refreshing=True),
                            chart_window=active_window,
                            chart_metric=active_metric,
                            console_width=target.width,
                            console_height=target.height,
                        ),
                        refresh=True,
                    )
                    report = fetch_fn(manual_refresh)
                    now_mono = time.monotonic()
                    next_refresh = now_mono + interval
                    next_local_refresh = now_mono + local_refresh_interval
                    remaining = interval
                elif refresh_local_fn is not None and now_mono >= next_local_refresh:
                    try:
                        report.local_stats = refresh_local_fn()
                    except Exception:
                        pass
                    next_local_refresh = now_mono + local_refresh_interval

                live.update(
                    build_report_renderable(
                        report,
                        _make_watch_footer(remaining),
                        chart_window=active_window,
                        chart_metric=active_metric,
                        console_width=target.width,
                        console_height=target.height,
                    ),
                    refresh=True,
                )
    except KeyboardInterrupt:
        pass
    finally:
        if old_settings is not None and termios_mod is not None:
            try:
                termios_mod.tcsetattr(sys.stdin.fileno(), termios_mod.TCSADRAIN, old_settings)
            except Exception:
                pass
