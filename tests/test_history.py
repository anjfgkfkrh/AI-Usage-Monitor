import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from ai_usage_monitor import history
from ai_usage_monitor.chart import (
    build_percent_series,
    render_usage_chart_section,
    toggle_chart_limit,
    toggle_chart_metric,
)
from ai_usage_monitor.cli import build_parser
from ai_usage_monitor.fetcher import fetch_usage_report, load_cached_usage_report
from ai_usage_monitor.models import UsageBucket, UsageGroup
from ai_usage_monitor.ui import _normalize_watch_key

NOW = datetime(2026, 12, 7, 14, 0, 30, tzinfo=timezone.utc)
NOW_TS = int(NOW.timestamp())


def group(pct=10.0, gid="claude", name="Claude (Pro)", provider="claude", reset=None, **kw):
    return UsageGroup(
        provider=provider,
        group_id=gid,
        name=name,
        buckets=[UsageBucket("5h", "5h Limit", pct, reset), UsageBucket("weekly", "Weekly", pct / 2)],
        **kw,
    )


def sample(ago, pct, reset=None, gid="claude", window="5h"):
    return history.Sample(NOW_TS - ago, "claude", gid, "Claude (Pro)", {window: (pct, reset)})


class HistoryStoreTest(unittest.TestCase):
    def test_round_trip_skips_error_stale_and_corrupt_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h.jsonl"
            history.append_samples(
                path,
                [group(12.0), group(gid="e", error="boom"), group(gid="s", stale=True)],
                NOW_TS,
            )
            with path.open("a", encoding="utf-8") as fh:
                fh.write("not json\n[1]\n")
            loaded = history.load_history(path)
            self.assertEqual([s.group_id for s in loaded], ["claude"])
            self.assertEqual(loaded[0].buckets["5h"], (12.0, None))

    def test_compaction_thins_old_samples_and_drops_expired(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h.jsonl"
            day = 86400
            base = (NOW_TS - 10 * day) // 3600 * 3600
            for ts in (NOW_TS - 100 * day, base + 60, base + 120, NOW_TS - 120, NOW_TS - 60):
                history.append_samples(path, [group()], ts)
            with patch.object(history, "COMPACT_BYTES", 1):
                history.append_samples(path, [group()], NOW_TS)
            self.assertEqual(
                [s.ts for s in history.load_history(path)],
                [base + 120, NOW_TS - 120, NOW_TS - 60, NOW_TS],
            )


class FetchRecordingTest(unittest.TestCase):
    def test_records_only_new_fetches_next_to_report_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache.json"
            with patch.dict("ai_usage_monitor.fetcher._FETCHERS", {"claude": lambda: [group(33.0)]}):
                kwargs = dict(cache_path=cache, local_stats_cache_path=Path(tmp) / "l.json", home_dir=Path(tmp))
                first = fetch_usage_report(["claude"], **kwargs)
                second = fetch_usage_report(["claude"], **kwargs)
            self.assertTrue(second.cached)
            path = Path(tmp) / "usage_history.jsonl"
            self.assertEqual(len(history.load_history(path)), 1)
            self.assertEqual(len(first.usage_history), 1)
            self.assertEqual(len(second.usage_history), 1)
            cached, _ = load_cached_usage_report(["claude"], **kwargs)
            self.assertEqual(len(cached.usage_history), 1)
            self.assertNotIn("usage_history", json.dumps(first.to_dict()))


class PercentSeriesTest(unittest.TestCase):
    def series(self, samples, window="1m", limit="5h"):
        out, _, _ = build_percent_series(samples, [group()], window=window, limit=limit, now=NOW, num_buckets=10)
        return out["claude"]

    def test_last_sample_wins_and_missing_time_is_a_gap(self):
        values = self.series([sample(3600, 20.0), sample(3599, 30.0)], window="1h")
        self.assertEqual(values[-2:], [30.0, None])
        self.assertIsNone(values[0])

    def test_short_hole_carries_forward_but_not_past_reset(self):
        self.assertEqual(self.series([sample(90, 40.0)])[-1], 40.0)
        self.assertIsNone(self.series([sample(600, 40.0)])[-1])
        self.assertIsNone(self.series([sample(90, 40.0, reset=NOW_TS - 45)])[-1])

    def test_limit_selects_bucket(self):
        self.assertIsNone(self.series([sample(0, 40.0)], limit="weekly")[-1])
        self.assertEqual(self.series([sample(0, 7.0, window="weekly")], limit="weekly")[-1], 7.0)


class PercentChartTest(unittest.TestCase):
    def render(self, samples, groups, **kw):
        return render_usage_chart_section(
            {}, metric="percent", groups=groups, history=samples, now=NOW, window="1m",
            console_width=100, **kw,
        )

    def test_renders_fixed_axis_current_value_and_one_series_per_group(self):
        groups = [
            group(gid="ag-g", name="Antigravity — Gemini", provider="antigravity"),
            group(gid="ag-3", name="Antigravity — 3P", provider="antigravity"),
        ]
        samples = [
            history.Sample(NOW_TS, "antigravity", "ag-g", "Antigravity — Gemini", {"5h": (42.0, None)}),
        ]
        text = "\n".join(getattr(s, "plain", str(getattr(s, "title", ""))) for s in self.render(samples, groups))
        self.assertIn("5시간", text)
        self.assertIn("100%", text)
        self.assertIn("AG Gemini(42%)", text)
        self.assertIn("AG 3P(-)", text)
        self.assertLess(text.index("AG Gemini"), text.index("AG 3P"))

    def test_empty_history_says_no_record(self):
        text = "\n".join(getattr(s, "plain", "") for s in self.render([], [group()]))
        self.assertIn("기록 없음", text)


class ControlsTest(unittest.TestCase):
    def test_toggles_cli_and_keys(self):
        self.assertEqual(toggle_chart_metric("tokens"), "percent")
        self.assertEqual(toggle_chart_metric("percent"), "cost")
        self.assertEqual(toggle_chart_limit("5h"), "weekly")
        self.assertEqual(toggle_chart_limit("weekly"), "5h")
        args = build_parser().parse_args(["--metric", "percent", "--limit", "weekly"])
        self.assertEqual((args.chart_metric, args.chart_limit), ("percent", "weekly"))
        self.assertEqual(_normalize_watch_key("ㅈ"), "w")


if __name__ == "__main__":
    unittest.main()
