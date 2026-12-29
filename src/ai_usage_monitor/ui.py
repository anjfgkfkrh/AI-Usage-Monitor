from __future__ import annotations

import os
import queue
import select
import sys
import threading
import time
import unicodedata
from datetime import datetime, timezone
from typing import Any, Callable

from rich.console import Console, ConsoleOptions, Group, RenderResult
from rich.live import Live
from rich.panel import Panel
from rich.rule import Rule
from rich.segment import Segment
from rich.table import Table
from rich.text import Text

from ai_usage_monitor.chart import (
    TIME_WINDOWS,
    next_time_window,
    render_usage_chart_section,
    toggle_chart_limit,
    toggle_chart_metric,
)
from ai_usage_monitor.models import ProviderLocalStats, TokenWindowStats, UsageGroup, UsageReport

BAR_WIDTH = 20
WATCH_INTERVAL_SECONDS = 60
LOCAL_GRAPH_REFRESH_SECONDS = 2.0
_PROVIDER_ORDER: tuple[str, ...] = ("claude", "codex", "antigravity")


def _merge_provider_groups(
    existing: list[UsageGroup],
    provider: str,
    new_groups: list[UsageGroup],
) -> list[UsageGroup]:
    """Replace groups for a single provider while keeping deterministic provider order."""
    by_provider: dict[str, list[UsageGroup]] = {}
    for group in existing:
        by_provider.setdefault(group.provider, []).append(group)
    by_provider[provider] = list(new_groups)

    ordered: list[UsageGroup] = []
    seen: set[str] = set()
    for key in _PROVIDER_ORDER:
        if key in by_provider:
            ordered.extend(by_provider[key])
            seen.add(key)
    for key, groups in by_provider.items():
        if key not in seen:
            ordered.extend(groups)
    return ordered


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
    chart_limit: str = "5h",
    chart_now: datetime | None = None,
    console_width: int | None = None,
    console_height: int | None = None,
    loading: bool = False,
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
        if loading:
            sections.append(Text("사용량 데이터를 불러오는 중...", style="dim cyan"))
        else:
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

    chart_sections = render_usage_chart_section(
        report.local_stats,
        window=chart_window,
        metric=chart_metric,
        now=chart_now or datetime.now(timezone.utc),
        console_width=console_width,
        height=chart_height,
        limit=chart_limit,
        groups=report.groups,
        history=report.usage_history,
    )
    if compact and chart_sections and isinstance(chart_sections[0], Text) and chart_sections[0].plain == "":
        chart_sections = chart_sections[1:]
    sections.extend(chart_sections)

    sections.extend(
        _render_local_stats_section(
            report.local_stats,
            compact=compact,
            show_details=show_details,
        )
    )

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
    chart_limit: str = "5h",
) -> None:
    target = console or Console()
    target.print(
        build_report_renderable(
            report,
            chart_window=chart_window,
            chart_metric=chart_metric,
            chart_limit=chart_limit,
            console_width=target.width,
        )
    )


def _make_watch_footer(
    seconds_left: int,
    refreshing: bool = False,
    refresh_progress: tuple[int, int] | None = None,
    chart_metric: str = "cost",
) -> Text:
    text = Text()
    if refreshing:
        if refresh_progress is not None and refresh_progress[1] > 1:
            done, total = refresh_progress
            text.append(f"Refreshing ({done}/{total})...", style="bold yellow")
        else:
            text.append("Refreshing...", style="bold yellow")
    else:
        text.append("Auto-refresh: 1m", style="dim")
        text.append("  |  ", style="dim")
        text.append(f"Next: {seconds_left}s", style="cyan")
    text.append("  |  ", style="dim")
    text.append("[t]", style="bold white")
    text.append(" 단위  ", style="dim")
    text.append("[m]", style="bold white")
    text.append(" 비용/토큰/%  ", style="dim")
    if chart_metric == "percent":
        text.append("[w]", style="bold white")
        text.append(" 5h/주간  ", style="dim")
    text.append("[r]", style="bold white")
    text.append(" Refresh  ", style="dim")
    text.append("[q]", style="bold white")
    text.append(" Quit", style="dim")
    return text


class _ScrollableViewport:
    """Renders a vertical slice of pre-rendered Rich lines with a pinned bottom footer."""

    def __init__(self, lines: list[list[Segment]], footer: Text) -> None:
        self._lines = lines
        self._footer = footer

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        for line in self._lines:
            yield from line
            yield Segment.line()
        yield self._footer


def build_watch_frame(
    report: UsageReport,
    *,
    seconds_left: int,
    refreshing: bool,
    chart_window: str,
    chart_metric: str,
    chart_limit: str = "5h",
    console: Console,
    scroll_offset: int,
    refresh_progress: tuple[int, int] | None = None,
) -> tuple[Panel | _ScrollableViewport, int, int]:
    """Build a watch-mode frame, enabling vertical scrolling if content exceeds terminal height.

    Returns (renderable, clamped_scroll_offset, max_scroll).
    """
    footer = _make_watch_footer(
        seconds_left,
        refreshing=refreshing,
        refresh_progress=refresh_progress,
        chart_metric=chart_metric,
    )
    full_panel_with_footer = build_report_renderable(
        report,
        footer,
        chart_window=chart_window,
        chart_metric=chart_metric,
        chart_limit=chart_limit,
        console_width=console.width,
        console_height=None,
        loading=refreshing,
    )
    render_opts = console.options.update(width=console.width)
    full_lines = console.render_lines(full_panel_with_footer, render_opts, pad=True)

    if len(full_lines) <= console.height:
        return full_panel_with_footer, 0, 0

    # Content is taller than terminal: render full body without footer, slice viewport, pin footer
    body_panel = build_report_renderable(
        report,
        None,
        chart_window=chart_window,
        chart_metric=chart_metric,
        chart_limit=chart_limit,
        console_width=console.width,
        console_height=None,
        loading=refreshing,
    )
    body_lines = console.render_lines(body_panel, render_opts, pad=True)
    viewport_height = max(1, console.height - 1)
    max_scroll = max(0, len(body_lines) - viewport_height)
    clamped = max(0, min(scroll_offset, max_scroll))
    visible = body_lines[clamped : clamped + viewport_height]
    return _ScrollableViewport(visible, footer), clamped, max_scroll


_LAYOUT_KEY_MAP: dict[str, str] = {
    # Korean 2-beolsik (Compatibility Jamo, Choseong, Jungseong, Jongseong)
    "ㅂ": "q",
    "ㅃ": "q",
    "\u1107": "q",
    "\u1108": "q",
    "\u11b8": "q",
    "ㄱ": "r",
    "ㄲ": "r",
    "\u1100": "r",
    "\u1101": "r",
    "\u11a8": "r",
    "\u11a9": "r",
    "ㅅ": "t",
    "ㅆ": "t",
    "\u1109": "t",
    "\u110a": "t",
    "\u11ba": "t",
    "\u11bb": "t",
    "ㅈ": "w",
    "ㅉ": "w",
    "\u110c": "w",
    "\u110d": "w",
    "\u11bd": "w",
    "ㅡ": "m",
    "\u1173": "m",
    "ㅓ": "j",
    "\u1165": "j",
    "ㅏ": "k",
    "\u1161": "k",
    "ㅎ": "g",
    "\u1112": "g",
    "\u11c2": "g",
    # Russian (JCUKEN)
    "й": "q",
    "Й": "q",
    "к": "r",
    "К": "r",
    "е": "t",
    "Е": "t",
    "ц": "w",
    "Ц": "w",
    "ς": "w",
    "ص": "w",
    "ь": "m",
    "Ь": "m",
    "о": "j",
    "О": "j",
    "л": "k",
    "Л": "k",
    "п": "g",
    "П": "G",
    # Greek (QWERTY)
    "ρ": "r",
    "Ρ": "r",
    "τ": "t",
    "Τ": "t",
    "μ": "m",
    "Μ": "m",
    "ξ": "j",
    "Ξ": "j",
    "κ": "k",
    "Κ": "k",
    "γ": "g",
    "Γ": "G",
    # Arabic (101)
    "ض": "q",
    "ق": "r",
    "ف": "t",
    "ة": "m",
    "ت": "j",
    "ن": "k",
    "ل": "g",
    # Hebrew
    "ר": "r",
    "א": "t",
    "צ": "m",
    "ח": "j",
    "ל": "k",
    "ע": "g",
}


def _normalize_watch_key(ch: str) -> str:
    """Normalize layout/IME characters (Korean, Russian, fullwidth, etc.) to ASCII shortcuts."""
    if not ch:
        return ch
    if len(ch) == 1 and ord(ch) < 128:
        return ch
    # Convert fullwidth ASCII (e.g. ｑ, １..７) to standard ASCII
    nfkc = unicodedata.normalize("NFKC", ch)
    if len(nfkc) == 1 and ord(nfkc) < 128:
        return nfkc
    mapped = _LAYOUT_KEY_MAP.get(ch)
    if mapped is not None:
        return mapped
    # Composed Hangul syllable (e.g. 가, 버, 급): map the most recently typed jamo
    if len(ch) == 1 and 0xAC00 <= ord(ch) <= 0xD7A3:
        decomposed = unicodedata.normalize("NFD", ch)
        if decomposed:
            last_mapped = _LAYOUT_KEY_MAP.get(decomposed[-1])
            if last_mapped is not None:
                return last_mapped
    return ch


def _parse_kitty_key_sequence(seq: str) -> str | None:
    """Parse Kitty keyboard protocol CSI u sequences (with alternate/base layout key)."""
    if not (seq.startswith("[") and seq.endswith("u")):
        return None
    body = seq[1:-1]
    if not body:
        return None
    parts = body.split(";")
    key_fields = parts[0].split(":")
    try:
        code = int(key_fields[0]) if key_fields[0] else None
    except ValueError:
        return None
    shifted_code: int | None = None
    base_code: int | None = None
    if len(key_fields) >= 2 and key_fields[1]:
        try:
            shifted_code = int(key_fields[1])
        except ValueError:
            shifted_code = None
    if len(key_fields) >= 3 and key_fields[2]:
        try:
            base_code = int(key_fields[2])
        except ValueError:
            base_code = None

    mod_bits = 0
    if len(parts) >= 2 and parts[1]:
        mod_fields = parts[1].split(":")
        # Ignore key release events (event_type == 3)
        if len(mod_fields) >= 2 and mod_fields[1] == "3":
            return None
        if mod_fields[0]:
            try:
                mod_bits = max(0, int(mod_fields[0]) - 1)
            except ValueError:
                mod_bits = 0

    has_shift = bool(mod_bits & 1)
    has_ctrl = bool(mod_bits & 4)
    has_alt_or_super = bool(mod_bits & (2 | 8 | 16 | 32))

    # Prefer base_layout_key (physical QWERTY key) when available
    effective_code = (
        base_code
        if (base_code is not None and 32 <= base_code <= 126)
        else code
    )
    if effective_code is None:
        return None
    try:
        ch = chr(effective_code)
    except ValueError:
        return None

    if has_ctrl:
        if ch.lower() == "c" or code == 99:
            return "\x03"
        return None
    if has_alt_or_super:
        return None

    if has_shift:
        if base_code is not None and 32 <= base_code <= 126:
            ch = ch.upper()
        elif shifted_code is not None:
            try:
                ch = chr(shifted_code)
            except ValueError:
                ch = ch.upper()
        else:
            ch = ch.upper()

    return _normalize_watch_key(ch)


def _parse_escape_sequence(seq: str) -> str | None:
    """Translate ANSI escape sequences (arrows, page keys, mouse wheel, Kitty CSI u)."""
    if seq in ("[A", "OA"):
        return "SCROLL_UP"
    if seq in ("[B", "OB"):
        return "SCROLL_DOWN"
    if seq == "[5~":
        return "PAGE_UP"
    if seq == "[6~":
        return "PAGE_DOWN"
    if seq in ("[H", "OH", "[1~"):
        return "SCROLL_TOP"
    if seq in ("[F", "OF", "[4~"):
        return "SCROLL_BOTTOM"
    # SGR mouse wheel: \x1b[<64;col;rowM (up) / \x1b[<65;col;rowM (down)
    if seq.startswith("[<") and seq.endswith(("M", "m")):
        code_str = seq[2:-1].split(";", 1)[0]
        if code_str == "64":
            return "WHEEL_UP"
        if code_str == "65":
            return "WHEEL_DOWN"
    # Kitty keyboard protocol: \x1b[code[:shifted[:base]][;mod]u
    if seq.startswith("[") and seq.endswith("u"):
        return _parse_kitty_key_sequence(seq)
    return None


def _utf8_expected_len(first_byte: int) -> int:
    if first_byte < 0x80:
        return 1
    if 0xC0 <= first_byte < 0xE0:
        return 2
    if 0xE0 <= first_byte < 0xF0:
        return 3
    if 0xF0 <= first_byte < 0xF8:
        return 4
    return 0


def _read_watch_key(
    timeout: float = 0.5,
    fd: int | None = None,
    wake_fd: int | None = None,
) -> str | None:
    """Read a single key or scroll event using unbuffered os.read so select() sees escape/UTF-8 bytes."""
    target_fd = sys.stdin.fileno() if fd is None else fd
    watch_fds = [target_fd] if wake_fd is None else [target_fd, wake_fd]
    ready, _, _ = select.select(watch_fds, [], [], timeout)
    if not ready:
        return None
    if wake_fd is not None and wake_fd in ready:
        try:
            os.read(wake_fd, 64)
        except OSError:
            pass
        if target_fd not in ready:
            return None
    raw = os.read(target_fd, 1)
    if not raw:
        return None
    first_byte = raw[0]
    if first_byte == 0x1B:
        seq_bytes = bytearray()
        while True:
            more, _, _ = select.select([target_fd], [], [], 0.02)
            if not more:
                break
            b = os.read(target_fd, 1)
            if not b:
                break
            seq_bytes.extend(b)
            # Legacy X10 mouse event (\x1b[M + 3 bytes: button, x, y)
            if seq_bytes == b"[M":
                extra = bytearray()
                for _ in range(3):
                    m2, _, _ = select.select([target_fd], [], [], 0.02)
                    if not m2:
                        break
                    eb = os.read(target_fd, 1)
                    if not eb:
                        break
                    extra.extend(eb)
                if extra:
                    btn = extra[0]
                    if btn == 96:
                        return "WHEEL_UP"
                    if btn == 97:
                        return "WHEEL_DOWN"
                return None
            if len(seq_bytes) >= 2 and 0x40 <= b[0] <= 0x7E:
                break
            if len(seq_bytes) > 32:
                break
        return _parse_escape_sequence(seq_bytes.decode("ascii", errors="ignore"))

    expected_len = _utf8_expected_len(first_byte)
    if expected_len == 0:
        return None
    if expected_len > 1:
        buf = bytearray(raw)
        for _ in range(expected_len - 1):
            more, _, _ = select.select([target_fd], [], [], 0.02)
            if not more:
                break
            cont = os.read(target_fd, 1)
            if not cont:
                break
            buf.extend(cont)
        ch = buf.decode("utf-8", errors="ignore")
    else:
        ch = raw.decode("ascii", errors="ignore")
    if not ch:
        return None
    return _normalize_watch_key(ch)


def run_watch_mode(
    fetch_fn: Callable[[bool], UsageReport],
    interval: int = WATCH_INTERVAL_SECONDS,
    console: Console | None = None,
    *,
    refresh_local_fn: Callable[[], dict[str, ProviderLocalStats]] | None = None,
    initial_report_fn: Callable[[], tuple[UsageReport, bool]] | None = None,
    stream_fetch_fn: Callable[
        [
            bool,
            Callable[[list[str]], None],
            Callable[[str, list[UsageGroup], datetime], None],
        ],
        UsageReport,
    ]
    | None = None,
    chart_window: str = "1h",
    chart_metric: str = "cost",
    chart_limit: str = "5h",
    local_refresh_interval: float = LOCAL_GRAPH_REFRESH_SECONDS,
) -> None:
    target = console or Console()
    is_tty = sys.stdin.isatty()
    old_settings = None
    termios_mod = None
    mouse_enabled = False
    active_window = chart_window
    active_metric = chart_metric
    active_limit = chart_limit
    scroll_offset = 0

    wake_r, wake_w = os.pipe()
    wake_closed = False
    event_queue: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
    refresh_in_progress = False
    refresh_progress: tuple[int, int] | None = None

    def _signal_wake() -> None:
        if wake_closed:
            return
        try:
            os.write(wake_w, b"\x01")
        except OSError:
            pass

    def _start_refresh(force: bool) -> None:
        nonlocal refresh_in_progress, refresh_progress
        if refresh_in_progress:
            return
        refresh_in_progress = True
        refresh_progress = None

        def _worker() -> None:
            try:
                if stream_fetch_fn is not None:
                    def _on_start(to_fetch: list[str]) -> None:
                        event_queue.put(("start", len(to_fetch)))
                        _signal_wake()

                    def _on_done(provider: str, groups: list[UsageGroup], done_dt: datetime) -> None:
                        event_queue.put(("provider", (provider, groups, done_dt)))
                        _signal_wake()

                    final_report = stream_fetch_fn(force, _on_start, _on_done)
                else:
                    final_report = fetch_fn(force)
                event_queue.put(("done", final_report))
            except Exception as exc:
                event_queue.put(("error", exc))
            finally:
                _signal_wake()

        thread = threading.Thread(target=_worker, name="ai-usage-refresh", daemon=True)
        thread.start()

    if is_tty:
        try:
            import termios
            import tty

            termios_mod = termios
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            # Enable SGR mouse wheel reporting + Kitty keyboard protocol (disambiguate + alternate keys)
            sys.stdout.write("\x1b[?1000h\x1b[?1006h\x1b[>5u")
            sys.stdout.flush()
            mouse_enabled = True
        except Exception:
            is_tty = False

    try:
        if initial_report_fn is not None:
            report, needs_initial_refresh = initial_report_fn()
            if needs_initial_refresh:
                _start_refresh(force=False)
        else:
            report = fetch_fn(False)

        now_mono = time.monotonic()
        next_refresh = now_mono + interval
        next_local_refresh = now_mono + local_refresh_interval

        frame, scroll_offset, max_scroll = build_watch_frame(
            report,
            seconds_left=interval,
            refreshing=refresh_in_progress,
            refresh_progress=refresh_progress,
            chart_window=active_window,
            chart_metric=active_metric,
            chart_limit=active_limit,
            console=target,
            scroll_offset=scroll_offset,
        )

        with Live(
            frame,
            console=target,
            screen=True,
            auto_refresh=False,
        ) as live:
            live.refresh()
            while True:
                # Drain any completed provider/refresh events from background worker
                while True:
                    try:
                        kind, payload = event_queue.get_nowait()
                    except queue.Empty:
                        break
                    if kind == "start":
                        refresh_progress = (0, int(payload))
                    elif kind == "provider":
                        provider, groups, done_dt = payload
                        report.groups = _merge_provider_groups(report.groups, provider, groups)
                        report.fetched_at = done_dt
                        report.cached = False
                        if refresh_progress is not None:
                            refresh_progress = (
                                min(refresh_progress[1], refresh_progress[0] + 1),
                                refresh_progress[1],
                            )
                    elif kind == "done":
                        report = payload
                        refresh_in_progress = False
                        refresh_progress = None
                        now_mono = time.monotonic()
                        next_refresh = now_mono + interval
                        next_local_refresh = now_mono + local_refresh_interval
                    elif kind == "error":
                        refresh_in_progress = False
                        refresh_progress = None
                        next_refresh = time.monotonic() + interval

                now_mono = time.monotonic()
                remaining = max(0, int(round(next_refresh - now_mono)))

                frame, scroll_offset, max_scroll = build_watch_frame(
                    report,
                    seconds_left=remaining,
                    refreshing=refresh_in_progress,
                    refresh_progress=refresh_progress,
                    chart_window=active_window,
                    chart_metric=active_metric,
                    chart_limit=active_limit,
                    console=target,
                    scroll_offset=scroll_offset,
                )
                live.update(frame, refresh=True)

                key = None
                if is_tty:
                    key = _read_watch_key(0.5, wake_fd=wake_r)
                else:
                    ready, _, _ = select.select([wake_r], [], [], 0.5)
                    if ready:
                        try:
                            os.read(wake_r, 64)
                        except OSError:
                            pass

                if key in ("q", "Q", "\x03"):
                    break

                page_step = max(3, (target.height - 1) // 2)
                if key in ("SCROLL_UP", "k", "K"):
                    scroll_offset = max(0, scroll_offset - 1)
                elif key in ("SCROLL_DOWN", "j", "J"):
                    scroll_offset = min(max_scroll, scroll_offset + 1)
                elif key == "WHEEL_UP":
                    scroll_offset = max(0, scroll_offset - 3)
                elif key == "WHEEL_DOWN":
                    scroll_offset = min(max_scroll, scroll_offset + 3)
                elif key == "PAGE_UP":
                    scroll_offset = max(0, scroll_offset - page_step)
                elif key == "PAGE_DOWN":
                    scroll_offset = min(max_scroll, scroll_offset + page_step)
                elif key in ("SCROLL_TOP", "g"):
                    scroll_offset = 0
                elif key in ("SCROLL_BOTTOM", "G"):
                    scroll_offset = max_scroll
                elif key in ("t", "T"):
                    active_window = next_time_window(active_window, 1)
                elif key and key in "1234567":
                    idx = int(key) - 1
                    if 0 <= idx < len(TIME_WINDOWS):
                        active_window = TIME_WINDOWS[idx]
                elif key in ("m", "M"):
                    active_metric = toggle_chart_metric(active_metric)
                elif key in ("w", "W") and active_metric == "percent":
                    active_limit = toggle_chart_limit(active_limit)

                manual_refresh = key in ("r", "R")
                now_mono = time.monotonic()
                timer_refresh = (not refresh_in_progress) and (now_mono >= next_refresh)
                if manual_refresh or timer_refresh:
                    _start_refresh(force=manual_refresh)
                elif refresh_local_fn is not None and now_mono >= next_local_refresh:
                    try:
                        report.local_stats = refresh_local_fn()
                    except Exception:
                        pass
                    next_local_refresh = now_mono + local_refresh_interval
    except KeyboardInterrupt:
        pass
    finally:
        wake_closed = True
        for pipe_fd in (wake_r, wake_w):
            try:
                os.close(pipe_fd)
            except OSError:
                pass
        if mouse_enabled:
            try:
                sys.stdout.write("\x1b[<u\x1b[?1006l\x1b[?1000l")
                sys.stdout.flush()
            except Exception:
                pass
        if old_settings is not None and termios_mod is not None:
            try:
                termios_mod.tcsetattr(sys.stdin.fileno(), termios_mod.TCSADRAIN, old_settings)
            except Exception:
                pass
