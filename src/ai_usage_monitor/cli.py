from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from ai_usage_monitor import __version__
from ai_usage_monitor.chart import CHART_LIMITS, CHART_METRICS, TIME_WINDOWS
from ai_usage_monitor.fetcher import (
    DEFAULT_CACHE_TTL_SECONDS,
    detect_available_providers,
    fetch_usage_report,
    load_cached_usage_report,
    normalize_providers,
)
from ai_usage_monitor.local_stats import collect_local_usage_stats
from ai_usage_monitor.ui import WATCH_INTERVAL_SECONDS, print_report, run_watch_mode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-usage",
        description="Monitor current 5-hour and weekly usage across Claude, Codex (GPT), and Antigravity (Gemini).",
    )
    parser.add_argument(
        "-w",
        "--watch",
        action="store_true",
        help="Run in live auto-refreshing dashboard mode (fixed 1-minute interval).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON (reuses cached result if fetched within the last 60s).",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Bypass the 60-second cache and force a fresh live fetch.",
    )
    parser.add_argument(
        "-p",
        "--provider",
        action="append",
        dest="providers",
        metavar="NAME",
        help="Filter by provider (claude, codex/gpt, antigravity/gemini). Can be repeated.",
    )
    parser.add_argument(
        "--step",
        "--range",
        dest="chart_window",
        choices=TIME_WINDOWS,
        default="1h",
        help="Graph X-axis time unit per bucket (default: 1h).",
    )
    parser.add_argument(
        "--metric",
        dest="chart_metric",
        choices=CHART_METRICS,
        default="cost",
        help="Graph Y-axis metric: cost, tokens, percent (limit %% used per time unit) or percent-total (cumulative used %%) (default: cost).",
    )
    parser.add_argument(
        "--limit",
        dest="chart_limit",
        choices=CHART_LIMITS,
        default="5h",
        help="Which limit the percent graphs show (default: 5h).",
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"ai-usage {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.watch and args.json:
        parser.error("--watch and --json cannot be used together.")

    providers: list[str] | None = None
    if args.providers:
        try:
            providers = normalize_providers(args.providers)
        except ValueError as exc:
            parser.error(str(exc))

    if args.watch:
        initial_force = [args.force]

        def _stream_fetch(force: bool, on_start, on_done):
            effective_force = force or initial_force[0]
            initial_force[0] = False
            return fetch_usage_report(
                providers,
                cache_ttl=0.0 if effective_force else DEFAULT_CACHE_TTL_SECONDS,
                on_provider_start=on_start,
                on_provider_done=on_done,
            )

        run_watch_mode(
            fetch_fn=lambda force: fetch_usage_report(
                providers,
                cache_ttl=0.0 if force else DEFAULT_CACHE_TTL_SECONDS,
            ),
            initial_report_fn=lambda: load_cached_usage_report(
                providers,
                cache_ttl=0.0 if args.force else DEFAULT_CACHE_TTL_SECONDS,
            ),
            stream_fetch_fn=_stream_fetch,
            refresh_local_fn=lambda: collect_local_usage_stats(
                providers if providers else detect_available_providers()
            ),
            interval=WATCH_INTERVAL_SECONDS,
            chart_window=args.chart_window,
            chart_metric=args.chart_metric,
            chart_limit=args.chart_limit,
        )
        return 0

    ttl = 0.0 if args.force else DEFAULT_CACHE_TTL_SECONDS
    report = fetch_usage_report(providers, cache_ttl=ttl)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print_report(
        report,
        chart_window=args.chart_window,
        chart_metric=args.chart_metric,
        chart_limit=args.chart_limit,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
