from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Mapping

from rich.rule import Rule
from rich.text import Text

from ai_usage_monitor.models import ProviderLocalStats

TIME_WINDOWS: tuple[str, ...] = ("1m", "5m", "10m", "30m", "1h", "12h", "1d")
CHART_METRICS: tuple[str, ...] = ("cost", "tokens")

# window_key -> (total_seconds, bucket_count, display_label, bucket_label)
WINDOW_SPECS: dict[str, tuple[int, int, str, str]] = {
    "1m": (60, 30, "1분", "2초"),
    "5m": (300, 30, "5분", "10초"),
    "10m": (600, 30, "10분", "20초"),
    "30m": (1800, 30, "30분", "1분"),
    "1h": (3600, 30, "1시간", "2분"),
    "12h": (43200, 36, "12시간", "20분"),
    "1d": (86400, 48, "1일", "30분"),
}

# Provider visual encoding: (rich_color, legend_glyph, dash_pattern)
# dash_pattern is a repeating tuple of 1 (draw pixel) / 0 (skip pixel)
PROVIDER_CHART_STYLES: dict[str, tuple[str, str, tuple[int, ...]]] = {
    "claude": ("bright_magenta", "━━", (1,)),
    "codex": ("bright_green", "╌╌", (1, 1, 1, 0, 0)),
    "antigravity": ("bright_cyan", "··", (1, 0, 1, 0)),
}
DEFAULT_SERIES_STYLE: tuple[str, str, tuple[int, ...]] = ("yellow", "──", (1,))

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
    return "tokens" if current == "cost" else "cost"


def nice_max_value(raw_max: float, metric: str) -> float:
    """Compute a clean auto-scaled upper bound for the Y axis."""
    if raw_max <= 0.0:
        return 0.10 if metric == "cost" else 10_000.0
    exp = 10.0 ** math.floor(math.log10(raw_max))
    norm = raw_max / exp
    for step in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if norm <= step:
            return step * exp
    return 10.0 * exp


def format_y_value(value: float, metric: str) -> str:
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


def build_time_series(
    local_stats: Mapping[str, ProviderLocalStats],
    window: str = "1h",
    metric: str = "cost",
    now: datetime | None = None,
) -> tuple[dict[str, list[float]], datetime, datetime]:
    """Bucket each provider's recent events across the requested time window."""
    if window not in WINDOW_SPECS:
        window = "1h"
    total_sec, num_buckets, _, _ = WINDOW_SPECS[window]
    ref_now = (now or datetime.now(timezone.utc)).astimezone()
    end_ts = ref_now.timestamp()
    start_ts = end_ts - total_sec
    bucket_sec = total_sec / num_buckets

    series: dict[str, list[float]] = {}
    for provider, stats in local_stats.items():
        buckets = [0.0] * num_buckets
        for ev_ts, ev_tokens, ev_cost in stats.recent_events:
            if ev_ts < start_ts or ev_ts > end_ts:
                continue
            idx = int((ev_ts - start_ts) / bucket_sec)
            if idx >= num_buckets:
                idx = num_buckets - 1
            elif idx < 0:
                continue
            buckets[idx] += float(ev_cost if metric == "cost" else ev_tokens)
        series[provider] = buckets

    start_dt = ref_now - timedelta(seconds=total_sec)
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
    width: int = 62,
    height: int = 8,
) -> list[Text | Rule]:
    """Render a multi-provider Braille line chart section for Rich."""
    if not local_stats:
        return []

    if window not in WINDOW_SPECS:
        window = "1h"
    if metric not in CHART_METRICS:
        metric = "cost"

    _, _, _, bucket_label = WINDOW_SPECS[window]
    series, start_dt, end_dt = build_time_series(local_stats, window=window, metric=metric, now=now)

    raw_max = 0.0
    peaks: dict[str, float] = {}
    for provider, values in series.items():
        p_max = max(values) if values else 0.0
        peaks[provider] = p_max
        if p_max > raw_max:
            raw_max = p_max

    y_max = nice_max_value(raw_max, metric)

    # Braille pixel dimensions
    pw = max(16, width * 2)
    ph = max(8, height * 4)

    # Per-cell bitmask and active provider tracking
    cell_bits: list[list[int]] = [[0] * width for _ in range(height)]
    cell_color: list[list[str | None]] = [[None] * width for _ in range(height)]
    cell_active_providers: list[list[set[str]]] = [
        [set() for _ in range(width)] for _ in range(height)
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
        color, _, pattern = PROVIDER_CHART_STYLES.get(provider, DEFAULT_SERIES_STYLE)
        has_data = peaks.get(provider, 0.0) > 0.0
        n_pts = len(values)

        coords: list[tuple[int, int]] = []
        for i, val in enumerate(values):
            px = int(round((i / max(1, n_pts - 1)) * (pw - 1)))
            ratio = max(0.0, min(1.0, val / y_max)) if y_max > 0 else 0.0
            py = (ph - 1) - int(round(ratio * (ph - 1)))
            coords.append((px, py))

        step_idx = 0
        pat_len = len(pattern)
        for i in range(len(coords) - 1):
            x0, y0 = coords[i]
            x1, y1 = coords[i + 1]
            seg_pts = _bresenham_points(x0, y0, x1, y1)
            # Avoid double-counting the shared vertex
            if i > 0 and seg_pts:
                seg_pts = seg_pts[1:]
            for px, py in seg_pts:
                draw_px = pattern[step_idx % pat_len] == 1
                step_idx += 1
                if not draw_px:
                    continue
                cx = px // 2
                cy = py // 4
                if not (0 <= cx < width and 0 <= cy < height):
                    continue
                bit = _BRAILLE_BITS[py % 4][px % 2]
                cell_bits[cy][cx] |= bit
                if has_data and py < ph - 1:
                    cell_active_providers[cy][cx].add(provider)
                    if len(cell_active_providers[cy][cx]) > 1:
                        cell_color[cy][cx] = "bold white"
                    else:
                        cell_color[cy][cx] = color
                elif cell_color[cy][cx] is None:
                    cell_color[cy][cx] = color if has_data else "bright_black"

    # Build Rich renderables
    metric_title = "순간 비용 ($)" if metric == "cost" else "순간 사용량 (Tokens)"
    sections: list[Text | Rule] = [
        Text(""),
        Rule(
            title=f"[bold white]Realtime Usage Graph ({metric_title})[/bold white]",
            style="bright_black",
        ),
    ]

    # Range selector bar + bucket info
    range_line = Text("  범위: ", style="dim")
    for idx, w_key in enumerate(TIME_WINDOWS):
        if idx > 0:
            range_line.append(" ", style="dim")
        w_label = WINDOW_SPECS[w_key][2]
        if w_key == window:
            range_line.append(f"[{w_label}]", style="bold cyan")
        else:
            range_line.append(w_label, style="dim")
    range_line.append(f"  |  간격: {bucket_label}", style="dim")
    sections.append(range_line)

    # Provider legend line (compact so all 3 providers stay on one line)
    legend_line = Text("  ")
    for idx, (provider, stats) in enumerate(local_stats.items()):
        if idx > 0:
            legend_line.append("  ", style="dim")
        color, glyph, _ = PROVIDER_CHART_STYLES.get(provider, DEFAULT_SERIES_STYLE)
        peak_str = format_y_value(peaks.get(provider, 0.0), metric)
        legend_line.append(glyph, style=color)
        legend_line.append(f" {stats.label}", style="white")
        legend_line.append(f"({peak_str})", style="dim")
    if raw_max <= 0.0:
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
        for col in range(width):
            bits = cell_bits[row][col]
            ch = chr(0x2800 + bits) if bits else " "
            style = cell_color[row][col] or "dim"
            line.append(ch, style=style)
        sections.append(line)

    # X-axis baseline
    axis_prefix = " " * (y_label_width + 3)
    axis_line = Text(axis_prefix, style="dim")
    axis_line.append("└" + "─" * width, style="bright_black")
    sections.append(axis_line)

    # X-axis time labels (start, mid, now)
    time_fmt = "%H:%M:%S" if window == "1m" else "%H:%M"
    mid_dt = start_dt + (end_dt - start_dt) / 2
    lbl_start = start_dt.strftime(time_fmt)
    lbl_mid = mid_dt.strftime(time_fmt)
    lbl_end = "now"

    # Place start at left, mid centered, end at right inside `width` columns
    label_buf = [" "] * width
    for i, ch in enumerate(lbl_start):
        if i < width:
            label_buf[i] = ch
    mid_pos = max(len(lbl_start) + 1, (width - len(lbl_mid)) // 2)
    for i, ch in enumerate(lbl_mid):
        if 0 <= mid_pos + i < width:
            label_buf[mid_pos + i] = ch
    end_pos = max(0, width - len(lbl_end))
    for i, ch in enumerate(lbl_end):
        if 0 <= end_pos + i < width:
            label_buf[end_pos + i] = ch

    x_labels = Text(" " * (y_label_width + 4) + "".join(label_buf), style="dim")
    sections.append(x_labels)

    return sections
