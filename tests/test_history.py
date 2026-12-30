import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from ai_usage_monitor import history
from ai_usage_monitor.chart import (
    build_delta_series,
    build_percent_series,
    format_y_value,
    nice_max_value,
    render_usage_chart_section,
    toggle_chart_limit,
    toggle_chart_metric,
)
from ai_usage_monitor.cli import build_parser
from ai_usage_monitor.fetcher import fetch_usage_report, load_cached_usage_report
from ai_usage_monitor.models import UsageBucket, UsageGroup
from ai_usage_monitor.ui import _make_watch_footer, _normalize_watch_key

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
            {}, metric=kw.pop("metric", "percent-total"), groups=groups, history=samples, now=NOW, window="1m",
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
        self.assertIn("50%", text)  # axis top follows the visible maximum (42 -> 50)
        self.assertIn("AG Gemini(42%)", text)
        self.assertIn("AG 3P(-)", text)
        self.assertLess(text.index("AG Gemini"), text.index("AG 3P"))

    def test_empty_history_says_no_record(self):
        text = "\n".join(getattr(s, "plain", "") for s in self.render([], [group()]))
        self.assertIn("기록 없음", text)

    def test_delta_legend_shows_peak_and_small_values_keep_decimals(self):
        samples = [sample(120, 10.0), sample(60, 11.5), sample(0, 12.0)]
        text = "\n".join(
            getattr(s, "plain", str(getattr(s, "title", ""))) for s in self.render(samples, [group()], metric="percent")
        )
        self.assertIn("단위당", text)
        self.assertIn("Claude(1.5%)", text)
        self.assertIn("0.75%", text)  # middle tick of a 1.5% axis

    def plot_colors(self, samples, groups):
        """{(row, column): color} of the drawn dots above the baseline."""
        rows = [s for s in self.render(samples, groups) if getattr(s, "plain", "").find("│") >= 0]
        cells = {}
        for row, line in enumerate(rows[:-1]):  # the last row is the baseline
            for span in line.spans:
                for col in range(span.start, span.end):
                    if "\u2800" < line.plain[col] <= "\u28ff":
                        cells[row, col] = str(span.style)
        return cells

    def test_overlapping_lines_keep_one_original_color(self):
        groups = [group(), group(gid="codex", name="GPT", provider="codex")]
        samples = [
            history.Sample(NOW_TS - age, g.provider, g.group_id, g.name, {"5h": (40.0, None)})
            for age in (60, 0)
            for g in groups
        ]
        colors = self.plot_colors(samples, groups)
        self.assertTrue(colors)
        self.assertEqual(set(colors.values()), {"bright_magenta"})  # equal dots: the earlier legend entry

    def test_shared_cell_takes_the_color_of_the_line_with_more_dots(self):
        groups = [group(), group(gid="codex", name="GPT", provider="codex")]
        flat = [history.Sample(NOW_TS - a, "claude", "claude", "Claude", {"5h": (50.0, None)}) for a in (60, 0)]
        rising = [
            history.Sample(NOW_TS - a, "codex", "codex", "GPT", {"5h": (v, None)}) for a, v in ((60, 0.0), (0, 100.0))
        ]
        alone = self.plot_colors(rising, groups)
        both = self.plot_colors(flat + rising, groups)
        # The flat line runs along one row and the steep line crosses it with more dots in that cell
        shared = [(row, col) for row, col in alone if both.get((row, col - 1)) == "bright_magenta"]
        self.assertTrue(shared)
        self.assertEqual({both[c] for c in shared}, {"bright_green"})

    def test_axis_scales_to_data(self):
        for metric in ("percent", "percent-total"):
            self.assertEqual(nice_max_value(37.0, metric), 40.0)
            self.assertEqual(nice_max_value(0.0, metric), 1.0)
        self.assertEqual(nice_max_value(230.0, "percent"), 250.0)
        self.assertEqual(format_y_value(0.75, "percent"), "0.75%")
        self.assertEqual(format_y_value(40.0, "percent-total"), "40%")


class DeltaSeriesTest(unittest.TestCase):
    R = NOW_TS + 3600

    def series(self, samples, window="1m", buckets=10):
        out, _, _ = build_delta_series(samples, [group()], window=window, limit="5h", now=NOW, num_buckets=buckets)
        return out["claude"]

    def total(self, samples, **kw):
        return sum(v for v in self.series(samples, **kw) if v is not None)

    def test_increase_per_unit_first_sample_is_baseline(self):
        values = self.series([sample(120, 10.0), sample(60, 15.0), sample(0, 18.0)])
        self.assertEqual(values[-3:], [None, 5.0, 3.0])

    def test_reset_counts_the_new_window_whether_lower_or_higher(self):
        for after in (2.0, 30.0):
            samples = [sample(60, 5.0, reset=NOW_TS - 30), sample(0, after, reset=self.R + 18000)]
            self.assertEqual(self.series(samples)[-1], after)
        early = [sample(60, 50.0, reset=self.R), sample(0, 4.0, reset=self.R + 18000)]
        self.assertEqual(self.series(early)[-1], 4.0)
        idle = [sample(120, 50.0, reset=self.R), sample(60, 0.0), sample(0, 6.0, reset=self.R + 18000)]
        self.assertEqual(self.series(idle)[-2:], [0.0, 6.0])

    def test_reset_jitter_and_small_dips_are_not_recounted(self):
        jitter = [sample(60, 40.0, reset=self.R), sample(0, 41.0, reset=self.R + 90)]
        self.assertEqual(self.series(jitter)[-1], 1.0)
        dip = [sample(120, 40.0, reset=self.R), sample(60, 39.0, reset=self.R + 1), sample(0, 40.0, reset=self.R)]
        self.assertEqual(self.total(dip), 0.0)

    def test_reset_time_moving_while_unused_is_not_a_later_reset(self):
        # Unused: reset = now + 5h on every fetch. The window starts 10 minutes in; the first reset time seen
        # then passes in the middle of that window and must not add the whole used percent again.
        samples = [sample(60 * m, 0.0, reset=NOW_TS - 60 * m + 18000) for m in range(301, 291, -1)]
        start = NOW_TS - 291 * 60
        samples += [sample(60 * m, (291 - m) * 0.2, reset=start + 18000) for m in range(291, -1, -1)]
        values = [v for v in self.series(samples, buckets=310) if v is not None]
        self.assertEqual(max(values), 0.2)
        self.assertAlmostEqual(sum(values), samples[-1].buckets["5h"][0], places=1)

    def test_long_gap_is_left_out(self):
        values = self.series([sample(600, 10.0), sample(0, 50.0)])
        self.assertIsNone(values[-1])
        self.assertEqual(self.total([sample(600, 10.0), sample(60, 50.0), sample(0, 51.0)]), 1.0)

    def test_skipped_and_trailing_buckets_are_zero_not_gaps(self):
        self.assertEqual(self.series([sample(150, 10.0), sample(0, 12.0)])[-3:], [None, 0.0, 2.0])
        self.assertEqual(self.series([sample(150, 10.0), sample(90, 12.0)])[-2:], [2.0, 0.0])

    def test_hourly_thinned_samples_and_sum_over_100(self):
        hourly = [sample(7200, 10.0), sample(3600, 20.0), sample(0, 35.0)]
        self.assertEqual(self.series(hourly, window="1h")[-2:], [10.0, 15.0])
        reset = NOW_TS - 7200
        samples = [sample(10800, 0.0, reset=reset), sample(10740, 90.0, reset=reset),
                   sample(10680, 90.0, reset=reset)]
        samples += [sample(7100, 80.0, reset=self.R), sample(7040, 90.0, reset=self.R)]
        self.assertGreater(max(v for v in self.series(samples, window="1d") if v is not None), 100.0)


class FooterTest(unittest.TestCase):
    def test_footer_fits_80_columns(self):
        for metric in ("cost", "percent", "percent-total"):
            for refreshing in (False, True):
                footer = _make_watch_footer(60, refreshing=refreshing, chart_metric=metric, refresh_progress=(1, 3))
                self.assertLessEqual(footer.cell_len, 74, footer.plain)


class ControlsTest(unittest.TestCase):
    def test_toggles_cli_and_keys(self):
        self.assertEqual(toggle_chart_metric("tokens"), "percent")
        self.assertEqual(toggle_chart_metric("percent"), "percent-total")
        self.assertEqual(toggle_chart_metric("percent-total"), "cost")
        self.assertEqual(toggle_chart_limit("5h"), "weekly")
        self.assertEqual(toggle_chart_limit("weekly"), "5h")
        args = build_parser().parse_args(["--metric", "percent", "--limit", "weekly"])
        self.assertEqual((args.chart_metric, args.chart_limit), ("percent", "weekly"))
        self.assertEqual(_normalize_watch_key("ㅈ"), "w")


if __name__ == "__main__":
    unittest.main()
