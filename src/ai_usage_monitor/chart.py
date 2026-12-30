from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Mapping, Sequence

from rich.rule import Rule
from rich.text import Text

from ai_usage_monitor.history import Sample
from ai_usage_monitor.models import ProviderLocalStats, UsageGroup

TIME_WINDOWS: tuple[str, ...] = ("1m", "5m", "10m", "30m", "1h", "12h", "1d")
# "percent": limit used up within each time unit; "percent-total": cumulative used percent at that time
PERCENT_METRICS: tuple[str, ...] = ("percent", "percent-total")
CHART_METRICS: tuple[str, ...] = ("cost", "tokens", *PERCENT_METRICS)
CHART_LIMITS: tuple[str, ...] = ("5h", "weekly")
LIMIT_LABELS: dict[str, str] = {"5h": "5시간", "weekly": "주간"}
# Samples this close together count as continuous recording (fetches run every 60s)
CARRY_SECONDS = 180
# A reset time that moves later by more than this may be a new limit window (smaller moves are jitter)
RESET_JITTER_SECONDS = 60
# Extra colors for a provider's second and later quota groups (Antigravity)
EXTRA_GROUP_COLORS: tuple[str, ...] = ("bright_blue", "yellow", "bright_red")

# Fixed character width per bucket so wider terminals show more time buckets
CHARS_PER_BUCKET = 2
DEFAULT_PLOT_WIDTH = 62
MIN_PLOT_WIDTH = 20
PANEL_AND_YAXIS_OVERHEAD = 18  # Panel border(2) + padding(4) + Y-axis label & bar(11) + safety(1)

# step_key -> (bucket_seconds, step_label, x_time_fmt)
WINDOW_SPECS: dict[str, tuple[int, str, str]] = {
    "1m": (60, "1분", "%H:%M"),
    "5m": (300, "5분", "%H:%M"),
    "10m": (600, "10분", "%H:%M"),
    "30m": (1800, "30분", "%H:%M"),
    "1h": (3600, "1시간", "%m/%d %H:%M"),
    "12h": (43200, "12시간", "%m/%d"),
    "1d": (86400, "1일", "%m/%d"),
}

# Provider visual encoding: (rich_color, legend_glyph) — solid continuous lines, distinguished by color
PROVIDER_CHART_STYLES: dict[str, tuple[str, str]] = {
    "claude": ("bright_magenta", "━━"),
    "codex": ("bright_green", "━━"),
    "antigravity": ("bright_cyan", "━━"),
}
DEFAULT_SERIES_STYLE: tuple[str, str] = ("yellow", "━━")

# Unicode Braille 2x4 dot bitmasks: [sub_y (0..3)][sub_x (0..1)]
_BRAILLE_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def next_time_window(current: str, step: int = 1) -> str:
    try:
        idx = TIME_WINDOWS.index(current)
    except ValueError:
        return "1h"
    return TIME_WINDOWS[(idx + step) % len(TIME_WINDOWS)]


def toggle_chart_metric(current: str) -> str:
    if current not in CHART_METRICS:
        return "cost"
    return CHART_METRICS[(CHART_METRICS.index(current) + 1) % len(CHART_METRICS)]


def toggle_chart_limit(current: str) -> str:
    return "weekly" if current == "5h" else "5h"


def nice_max_value(raw_max: float, metric: str) -> float:
    """Compute a clean auto-scaled upper bound for the Y axis."""
    if raw_max <= 0.0:
        if metric in PERCENT_METRICS:
            return 1.0
        return 0.10 if metric == "cost" else 10_000.0
    exp = 10.0 ** math.floor(math.log10(raw_max))
    norm = raw_max / exp
    for step in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if norm <= step:
            return step * exp
    return 10.0 * exp


def format_y_value(value: float, metric: str) -> str:
    if metric in PERCENT_METRICS:
        return f"{round(value, 2):g}%"

    if metric == "cost":
        if value <= 0.0:
            return "$0"
        if value < 0.01:
            return f"${value:.3f}"
        if value < 10.0:
            return f"${value:.2f}"
        if value < 100.0:
            return f"${value:.1f}"
        return f"${value:,.0f}"

    # tokens
    if value <= 0.0:
        return "0"
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        v = value / 1_000
        return f"{v:.0f}K" if v >= 100 else f"{v:.1f}K"
    return f"{int(round(value))}"


def compute_plot_geometry(
    console_width: int | None = None,
    *,
    width: int | None = None,
) -> tuple[int, int]:
    """Return (plot_width_chars, num_buckets) with fixed CHARS_PER_BUCKET."""
    if width is not None:
        raw_width = max(MIN_PLOT_WIDTH, width)
    elif console_width is not None:
        raw_width = max(MIN_PLOT_WIDTH, console_width - PANEL_AND_YAXIS_OVERHEAD)
    else:
        raw_width = DEFAULT_PLOT_WIDTH

    # Reserve +1 char so the rightmost bucket sits at col = num_intervals * CHARS_PER_BUCKET
    num_intervals = max(8, (raw_width - 1) // CHARS_PER_BUCKET)
    plot_width = num_intervals * CHARS_PER_BUCKET + 1
    num_buckets = num_intervals + 1
    return plot_width, num_buckets


def format_span_label(total_seconds: int) -> str:
    if total_seconds >= 86_400:
        days, rem = divmod(total_seconds, 86_400)
        hours = rem // 3600
        return f"{days}일 {hours}시간" if hours > 0 else f"{days}일"
    if total_seconds >= 3600:
        hours, rem = divmod(total_seconds, 3600)
        mins = rem // 60
        return f"{hours}시간 {mins}분" if mins > 0 else f"{hours}시간"
    return f"{max(1, total_seconds // 60)}분"


def _align_buckets(bucket_sec: int, n_buckets: int, now: datetime | None) -> tuple[datetime, int]:
    """Return (local now, epoch of the first bucket), aligned to local-clock multiples (e.g. 00:00 for 1d)."""
    ref_now = (now or datetime.now(timezone.utc)).astimezone()
    tz_offset = int(ref_now.utcoffset().total_seconds()) if ref_now.utcoffset() else 0
    local_now_sec = int(ref_now.timestamp()) + tz_offset
    current_bucket_start = ((local_now_sec // bucket_sec) * bucket_sec) - tz_offset
    return ref_now, current_bucket_start - (n_buckets - 1) * bucket_sec


_Point = tuple[int, float, "int | None"]  # (epoch_sec, used_percent, reset_epoch)


def _quota_points(
    history: Sequence[Sample], groups: Sequence[UsageGroup], limit: str
) -> tuple[dict[str, list[_Point]], dict[str, tuple[str, str]]]:
    """Time-ordered samples of one limit per quota group, and {group_id: (provider, group name)}."""
    providers = {g.provider for g in groups}
    meta: dict[str, tuple[str, str]] = {
        g.group_id: (g.provider, g.name) for g in groups if any(b.window == limit for b in g.buckets)
    }
    points: dict[str, list[_Point]] = {gid: [] for gid in meta}
    for sample in history:  # sorted by time
        if sample.provider not in providers or limit not in sample.buckets:
            continue
        meta.setdefault(sample.group_id, (sample.provider, sample.name))
        points.setdefault(sample.group_id, []).append((sample.ts, *sample.buckets[limit]))
    return points, meta


def build_percent_series(
    history: Sequence[Sample],
    groups: Sequence[UsageGroup],
    *,
    window: str = "1h",
    limit: str = "5h",
    now: datetime | None = None,
    num_buckets: int = 32,
) -> tuple[dict[str, list[float | None]], datetime, dict[str, tuple[str, str]]]:
    """Cumulative used-percent per quota group and bucket (last sample wins; None = no data).

    Also returns the start time and {group_id: (provider, group name)}.
    """
    bucket_sec = WINDOW_SPECS.get(window, WINDOW_SPECS["1h"])[0]
    n_buckets = max(2, num_buckets)
    ref_now, first_start = _align_buckets(bucket_sec, n_buckets, now)
    points, meta = _quota_points(history, groups, limit)

    series: dict[str, list[float | None]] = {}
    for gid, pts in points.items():
        values: list[float | None] = []
        pos = 0
        last: _Point | None = None
        for i in range(n_buckets):
            start = first_start + i * bucket_sec
            while pos < len(pts) and pts[pos][0] < start + bucket_sec:
                last = pts[pos]
                pos += 1
            value: float | None = None
            if last is not None:
                ts, pct, reset = last
                carried = ts >= start - CARRY_SECONDS and (reset is None or reset > start)
                if ts >= start or carried:
                    value = pct
            values.append(value)
        series[gid] = values

    return series, datetime.fromtimestamp(first_start, tz=ref_now.tzinfo), meta


def build_delta_series(
    history: Sequence[Sample],
    groups: Sequence[UsageGroup],
    *,
    window: str = "1h",
    limit: str = "5h",
    now: datetime | None = None,
    num_buckets: int = 32,
) -> tuple[dict[str, list[float | None]], datetime, dict[str, tuple[str, str]]]:
    """Percent of the limit used up within each bucket, per quota group (None = unknown).

    Computed from consecutive raw samples. A pair counts only if recording was continuous or the two
    samples are in the same or neighbouring buckets; otherwise when the increase happened is unknown.
    """
    bucket_sec = WINDOW_SPECS.get(window, WINDOW_SPECS["1h"])[0]
    n_buckets = max(2, num_buckets)
    ref_now, first_start = _align_buckets(bucket_sec, n_buckets, now)
    points, meta = _quota_points(history, groups, limit)

    def index(ts: int) -> int:
        return (ts - first_start) // bucket_sec

    series: dict[str, list[float | None]] = {}
    for gid, pts in points.items():
        values: list[float | None] = [None] * n_buckets

        def add(i: int, amount: float) -> None:
            if 0 <= i < n_buckets:
                values[i] = round((values[i] or 0.0) + amount, 2)

        prev: _Point | None = None
        high = 0.0  # highest percent seen in the current limit window, so dips are not counted twice
        window_reset: int | None = None
        for ts, pct, reset in pts:
            if prev is None:
                prev, high, window_reset = (ts, pct, reset), pct, reset
                continue
            prev_ts, prev_pct, _ = prev
            moved = window_reset is not None and (reset is None or reset > window_reset + RESET_JITTER_SECONDS)
            new_window = moved and (ts >= window_reset or pct < prev_pct)
            used = pct if new_window else max(0.0, pct - high)

            if ts - prev_ts <= CARRY_SECONDS or index(ts) - index(prev_ts) <= 1:
                for i in range(max(0, index(prev_ts) + 1), min(n_buckets, index(ts))):
                    add(i, 0.0)
                add(index(ts), used)

            if new_window:
                high, window_reset = pct, reset
            else:
                high = max(high, pct)
                if reset is not None:  # while a limit is unused, some providers report a reset time that keeps moving
                    window_reset = reset if window_reset is None else max(window_reset, reset)
            prev = (ts, pct, reset)

        if prev is not None:  # the buckets right after the latest sample have used nothing yet
            for i in range(max(0, index(prev[0]) + 1), n_buckets):
                if prev[0] >= first_start + i * bucket_sec - CARRY_SECONDS:
                    add(i, 0.0)
        series[gid] = values

    return series, datetime.fromtimestamp(first_start, tz=ref_now.tzinfo), meta


def _percent_labels_and_colors(meta: Mapping[str, tuple[str, str]]) -> dict[str, tuple[str, str]]:
    """{group_id: (short legend label, color)}."""
    short = {"claude": "Claude", "codex": "GPT", "antigravity": "Antigravity"}
    by_provider: dict[str, list[str]] = {}
    for gid in meta:  # report order, so legend and colors match the gauges above
        by_provider.setdefault(meta[gid][0], []).append(gid)

    result: dict[str, tuple[str, str]] = {}
    for provider, gids in by_provider.items():
        base_color, _ = PROVIDER_CHART_STYLES.get(provider, DEFAULT_SERIES_STYLE)
        for idx, gid in enumerate(gids):
            label = short.get(provider, provider)
            name = meta[gid][1]
            if "—" in name:
                suffix = name.split("—", 1)[1].strip().removesuffix(" models").removesuffix(" Models")
                label = f"{'AG' if provider == 'antigravity' else label} {suffix}"
            color = base_color if idx == 0 else EXTRA_GROUP_COLORS[(idx - 1) % len(EXTRA_GROUP_COLORS)]
            result[gid] = (label, color)
    return result


def build_time_series(
    local_stats: Mapping[str, ProviderLocalStats],
    window: str = "1h",
    metric: str = "cost",
    now: datetime | None = None,
    num_buckets: int = 32,
) -> tuple[dict[str, list[float]], datetime, datetime]:
    """Bucket each provider's events onto fixed local-clock-aligned buckets of `window` step size."""
    if window not in WINDOW_SPECS:
        window = "1h"
    bucket_sec, _, _ = WINDOW_SPECS[window]
    n_buckets = max(2, num_buckets)
    ref_now, first_bucket_start = _align_buckets(bucket_sec, n_buckets, now)
    window_end = first_bucket_start + n_buckets * bucket_sec

    series: dict[str, list[float]] = {}
    for provider, stats in local_stats.items():
        buckets = [0.0] * n_buckets
        for ev_ts, ev_tokens, ev_cost in stats.recent_events:
            if ev_ts < first_bucket_start or ev_ts >= window_end:
                continue
            idx = (ev_ts - first_bucket_start) // bucket_sec
            if 0 <= idx < n_buckets:
                buckets[idx] += float(ev_cost if metric == "cost" else ev_tokens)
        series[provider] = buckets

    start_dt = datetime.fromtimestamp(first_bucket_start, tz=ref_now.tzinfo)
    return series, start_dt, ref_now


def _bresenham_points(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return points


def render_usage_chart_section(
    local_stats: Mapping[str, ProviderLocalStats],
    *,
    window: str = "1h",
    metric: str = "cost",
    now: datetime | None = None,
    width: int | None = None,
    console_width: int | None = None,
    height: int = 8,
    limit: str = "5h",
    groups: Sequence[UsageGroup] = (),
    history: Sequence[Sample] = (),
) -> list[Text | Rule]:
    """Render a multi-provider Braille line chart section for Rich."""
    if not (groups if metric in PERCENT_METRICS else local_stats):
        return []
    if limit not in CHART_LIMITS:
        limit = "5h"

    if window not in WINDOW_SPECS:
        window = "1h"
    if metric not in CHART_METRICS:
        metric = "cost"

    plot_width, num_buckets = compute_plot_geometry(console_width=console_width, width=width)
    bucket_sec, _, time_fmt = WINDOW_SPECS[window]
    span_label = format_span_label(bucket_sec * num_buckets)
    # Each series: key -> values; labels: key -> (legend label, color)
    series: dict[str, list[float | None]]
    labels: dict[str, tuple[str, str]]
    if metric in PERCENT_METRICS:
        build = build_delta_series if metric == "percent" else build_percent_series
        series, start_dt, meta = build(
            history, groups, window=window, limit=limit, now=now, num_buckets=num_buckets
        )
        labels = _percent_labels_and_colors(meta)
        end_dt = (now or datetime.now(timezone.utc)).astimezone()
    else:
        series, start_dt, end_dt = build_time_series(
            local_stats,
            window=window,
            metric=metric,
            now=now,
            num_buckets=num_buckets,
        )
        labels = {
            provider: (stats.label, PROVIDER_CHART_STYLES.get(provider, DEFAULT_SERIES_STYLE)[0])
            for provider, stats in local_stats.items()
        }

    raw_max = 0.0
    peaks: dict[str, float] = {}
    for key, values in series.items():
        p_max = max((v for v in values if v is not None), default=0.0)
        peaks[key] = p_max
        raw_max = max(raw_max, p_max)
    has_any = any(v is not None for values in series.values() for v in values)

    y_max = nice_max_value(raw_max, metric)

    # Braille pixel dimensions
    pw = max(16, plot_width * 2)
    ph = max(8, height * 4)

    # Per-cell bitmask, and each series' own above-baseline dots for picking the cell color
    cell_bits: list[list[int]] = [[0] * plot_width for _ in range(height)]
    cell_color: list[list[str | None]] = [[None] * plot_width for _ in range(height)]
    cell_series_bits: list[list[dict[str, int]]] = [
        [{} for _ in range(plot_width)] for _ in range(height)
    ]

    # Draw zero-only providers first so active curves always take color priority
    draw_order = sorted(
        series.keys(),
        key=lambda p: (peaks.get(p, 0.0) > 0.0, p),
    )

    for provider in draw_order:
        values = series[provider]
        if not values:
            continue
        color = labels[provider][1]
        # A recorded 0% is data; for cost/tokens an all-zero series is drawn as inactive
        has_data = metric in PERCENT_METRICS or peaks.get(provider, 0.0) > 0.0
        n_pts = len(values)

        coords: list[tuple[int, int] | None] = []
        for i, val in enumerate(values):
            if val is None:
                coords.append(None)
                continue
            px = min(pw - 1, i * CHARS_PER_BUCKET * 2) if n_pts > 1 else 0
            ratio = max(0.0, min(1.0, val / y_max)) if y_max > 0 else 0.0
            py = (ph - 1) - int(round(ratio * (ph - 1)))
            coords.append((px, py))

        # Join neighbouring points; a point with a gap on both sides stays a dot
        pixels: list[tuple[int, int]] = []
        for i, point in enumerate(coords):
            if point is None:
                continue
            nxt = coords[i + 1] if i + 1 < len(coords) else None
            if nxt is not None:
                pixels.extend(_bresenham_points(*point, *nxt))
            elif i == 0 or coords[i - 1] is None:
                pixels.append(point)

        for px, py in pixels:
            cx = px // 2
            cy = py // 4
            if not (0 <= cx < plot_width and 0 <= cy < height):
                continue
            bit = _BRAILLE_BITS[py % 4][px % 2]
            cell_bits[cy][cx] |= bit
            if has_data and py < ph - 1:
                cell_series_bits[cy][cx][provider] = cell_series_bits[cy][cx].get(provider, 0) | bit
            elif cell_color[cy][cx] is None:
                cell_color[cy][cx] = color if has_data else "bright_black"

    # A cell has one color: the series with the most dots in it wins, ties go to the earlier legend entry
    legend_order = list(labels)
    for cy in range(height):
        for cx in range(plot_width):
            dots = cell_series_bits[cy][cx]
            if dots:
                top = max(dots, key=lambda k: (dots[k].bit_count(), -legend_order.index(k)))
                cell_color[cy][cx] = labels[top][1]

    # Build Rich renderables
    metric_title = {
        "cost": "순간 비용 ($)",
        "tokens": "순간 사용량 (Tokens)",
        "percent": f"단위당 사용 % · {LIMIT_LABELS[limit]} 한도",
        "percent-total": f"누적 사용률 % · {LIMIT_LABELS[limit]} 한도",
    }[metric]
    sections: list[Text | Rule] = [
        Text(""),
        Rule(
            title=f"[bold white]Realtime Usage Graph ({metric_title})[/bold white]",
            style="bright_black",
        ),
    ]

    # Step selector bar + dynamic total span info
    range_line = Text("  단위: ", style="dim")
    for idx, w_key in enumerate(TIME_WINDOWS):
        if idx > 0:
            range_line.append(" ", style="dim")
        w_label = WINDOW_SPECS[w_key][1]
        if w_key == window:
            range_line.append(f"[{w_label}]", style="bold cyan")
        else:
            range_line.append(w_label, style="dim")
    range_line.append(f"  |  전체: {span_label} ({num_buckets}칸)", style="dim")
    sections.append(range_line)

    # Provider legend line (compact so all 3 providers stay on one line)
    legend_line = Text("  ")
    for idx, (key, (label, color)) in enumerate(labels.items()):
        if idx > 0:
            legend_line.append("  ", style="dim")
        if metric == "percent-total":
            # Current value, not the peak
            latest = series[key][-1]
            value_str = "-" if latest is None else format_y_value(latest, metric)
        else:
            no_data = metric == "percent" and all(v is None for v in series[key])
            value_str = "-" if no_data else format_y_value(peaks.get(key, 0.0), metric)
        legend_line.append("━━", style=color)
        legend_line.append(f" {label}", style="white")
        legend_line.append(f"({value_str})", style="dim")
    if (not has_any) if metric in PERCENT_METRICS else raw_max <= 0.0:
        legend_line.append("  (기록 없음)", style="dim")
    sections.append(legend_line)

    # Plot rows with Y-axis labels
    y_label_width = 7
    mid_row = height // 2
    y_ticks: dict[int, str] = {
        0: format_y_value(y_max, metric),
        mid_row: format_y_value(y_max / 2.0, metric),
        height - 1: format_y_value(0.0, metric),
    }

    for row in range(height):
        line = Text()
        tick = y_ticks.get(row, "")
        line.append(f"  {tick:>{y_label_width}} ", style="dim")
        line.append("│", style="bright_black")
        for col in range(plot_width):
            bits = cell_bits[row][col]
            ch = chr(0x2800 + bits) if bits else " "
            style = cell_color[row][col] or "dim"
            line.append(ch, style=style)
        sections.append(line)

    # X-axis baseline: minor tick (┬) at every bucket, larger major tick (╂) at labeled ticks
    sample_label = start_dt.strftime(time_fmt)
    min_tick_cols = max(10, len(sample_label) + 4)
    tick_step_buckets = max(1, math.ceil(min_tick_cols / CHARS_PER_BUCKET))

    axis_chars = ["─"] * plot_width
    major_cols: set[int] = set()
    label_buf = [" "] * plot_width
    start_ts = start_dt.timestamp()
    last_bucket_idx = num_buckets - 1

    # Place a minor tick (┬) at every single bucket column
    for b_idx in range(num_buckets):
        col = min(plot_width - 1, b_idx * CHARS_PER_BUCKET)
        axis_chars[col] = "┬"

    # Always reserve rightmost bucket as a major tick for "now"
    now_label = "now"
    now_col = min(plot_width - 1, last_bucket_idx * CHARS_PER_BUCKET)
    now_start = max(0, plot_width - len(now_label))
    axis_chars[now_col] = "╂"
    major_cols.add(now_col)
    for j, ch in enumerate(now_label):
        if now_start + j < plot_width:
            label_buf[now_start + j] = ch

    # Place regular major ticks (╂) + time labels across the X-axis
    last_label_end = -2
    for b_idx in range(0, last_bucket_idx, tick_step_buckets):
        col = min(plot_width - 1, b_idx * CHARS_PER_BUCKET)
        tick_dt = datetime.fromtimestamp(start_ts + b_idx * bucket_sec, tz=end_dt.tzinfo)
        lbl = tick_dt.strftime(time_fmt)
        lbl_len = len(lbl)
        if b_idx == 0:
            lbl_start = 0
        else:
            lbl_start = max(0, min(plot_width - lbl_len, col - lbl_len // 2))
        lbl_end = lbl_start + lbl_len
        # Skip if it would collide with previous label or the right-hand "now" label
        if lbl_start <= last_label_end + 1 or lbl_end >= now_start - 1:
            continue
        axis_chars[col] = "╂"
        major_cols.add(col)
        for j, ch in enumerate(lbl):
            label_buf[lbl_start + j] = ch
        last_label_end = lbl_end

    axis_prefix = " " * (y_label_width + 3)
    axis_line = Text(axis_prefix, style="dim")
    axis_line.append("└", style="bright_black")
    for col, ch in enumerate(axis_chars):
        axis_line.append(ch, style="bold white" if col in major_cols else "bright_black")
    sections.append(axis_line)

    x_labels = Text(" " * (y_label_width + 4) + "".join(label_buf), style="dim")
    sections.append(x_labels)

    return sections
