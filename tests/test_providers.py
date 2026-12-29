from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from ai_usage_monitor.chart import (
    TIME_WINDOWS,
    build_time_series,
    compute_plot_geometry,
    next_time_window,
    nice_max_value,
    render_usage_chart_section,
    toggle_chart_metric,
)
from ai_usage_monitor.cli import build_parser
from ai_usage_monitor.fetcher import (
    detect_available_providers,
    fetch_usage_report,
    normalize_providers,
)
from ai_usage_monitor.local_stats import collect_local_usage_stats
from ai_usage_monitor.mcp_server import format_compact_report, get_ai_usage, mcp
from ai_usage_monitor.models import UsageBucket, UsageGroup, UsageReport
from ai_usage_monitor.providers.antigravity import (
    parse_antigravity_credits_payload,
    parse_antigravity_payload,
)
from ai_usage_monitor.providers.claude import fetch_claude_usage, parse_claude_payload
from ai_usage_monitor.providers.codex import parse_codex_payload
from ai_usage_monitor.ui import (
    _compute_vertical_layout,
    _parse_escape_sequence,
    _read_watch_key,
    build_report_renderable,
    build_watch_frame,
    format_reset_time,
    format_tokens,
    render_gauge,
    usage_color,
)


class ProviderParsingTests(unittest.TestCase):
    def test_parse_claude_payload(self) -> None:
        payload = {
            "five_hour": {
                "utilization": 42.0,
                "utilization_precise": 42.3,
                "resets_at": "2026-12-07T08:20:00+00:00",
            },
            "seven_day": {
                "utilization": 79.0,
                "utilization_precise": 78.8,
                "resets_at": "2026-12-08T22:00:00+00:00",
            },
        }
        group = parse_claude_payload(payload, plan="pro")
        self.assertEqual(group.name, "Claude (Pro)")
        self.assertEqual(len(group.buckets), 2)
        self.assertEqual(group.buckets[0].window, "5h")
        self.assertAlmostEqual(group.buckets[0].used_percent, 42.3)
        self.assertEqual(group.buckets[1].window, "weekly")
        self.assertAlmostEqual(group.buckets[1].used_percent, 78.8)

    def test_parse_codex_payload(self) -> None:
        payload = {
            "plan_type": "plus",
            "rate_limit": {
                "primary_window": {
                    "used_percent": 15,
                    "reset_at": 1796633237,
                },
                "secondary_window": {
                    "used_percent": 65,
                    "reset_at": 1796894744,
                },
            },
        }
        group = parse_codex_payload(payload)
        self.assertEqual(group.name, "GPT (Plus / Codex)")
        self.assertEqual(len(group.buckets), 2)
        self.assertEqual(group.buckets[0].used_percent, 15.0)
        self.assertIsNotNone(group.buckets[0].reset_at)
        self.assertEqual(group.buckets[1].used_percent, 65.0)

    def test_parse_antigravity_payload_sorts_buckets_and_handles_epoch_zero(self) -> None:
        payload = {
            "command": {
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "window": "weekly",
                                    "remaining_fraction": 0.97,
                                    "reset_time": "2026-12-14T03:32:11Z",
                                },
                                {
                                    "window": "5h",
                                    "remaining_fraction": 0.955,
                                    "reset_time": "2026-12-07T08:32:11Z",
                                },
                            ],
                        },
                        {
                            "name": "Claude and GPT models",
                            "buckets": [
                                {
                                    "window": "weekly",
                                    "remaining_fraction": 0.074,
                                    "reset_time": "2026-12-11T00:42:15Z",
                                },
                                {
                                    "window": "5h",
                                    "remaining_fraction": 1.0,
                                    "reset_time": "1970-01-01T00:00:00Z",
                                },
                            ],
                        },
                    ]
                }
            }
        }
        groups = parse_antigravity_payload(payload)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0].group_id, "antigravity-gemini")
        self.assertEqual([b.window for b in groups[0].buckets], ["5h", "weekly"])
        self.assertAlmostEqual(groups[0].buckets[0].used_percent, 4.5, places=1)
        self.assertAlmostEqual(groups[0].buckets[1].used_percent, 3.0, places=1)

        self.assertEqual(groups[1].group_id, "antigravity-3p")
        self.assertIsNone(groups[1].buckets[0].reset_at)
        self.assertAlmostEqual(groups[1].buckets[1].used_percent, 92.6, places=1)

    def test_normalize_providers_aliases(self) -> None:
        self.assertEqual(normalize_providers(None), ["claude", "codex", "antigravity"])
        self.assertEqual(normalize_providers(["gpt", "gemini", "codex"]), ["codex", "antigravity"])
        with self.assertRaises(ValueError):
            normalize_providers(["unknown"])

    def test_ui_helpers_and_report_json(self) -> None:
        self.assertEqual(usage_color(10.0), "green")
        self.assertEqual(usage_color(60.0), "yellow")
        self.assertEqual(usage_color(85.0), "red")

        bar = render_gauge(50.0, width=10)
        self.assertEqual(bar.plain, "[█████░░░░░]")

        now = datetime(2026, 12, 7, 3, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(format_reset_time(None, now).plain, "- (미사용)")
        future = now + timedelta(hours=2, minutes=15)
        self.assertIn("2h 15m", format_reset_time(future, now).plain)

        report = UsageReport(
            fetched_at=now,
            groups=[
                UsageGroup(
                    provider="claude",
                    group_id="claude",
                    name="Claude (Pro)",
                    plan="Pro",
                    buckets=[UsageBucket("5h", "5h Limit", 25.0, future)],
                )
            ],
        )
        data = report.to_dict()
        self.assertEqual(data["groups"][0]["buckets"][0]["used_percent"], 25.0)
        self.assertEqual(data["groups"][0]["buckets"][0]["remaining_percent"], 75.0)
        self.assertEqual(data["groups"][0]["buckets"][0]["resets_in_seconds"], 8100)

    def test_report_cache_returns_cached_within_60s(self) -> None:
        now = datetime(2026, 12, 7, 3, 0, 0, tzinfo=timezone.utc)
        sample_group = UsageGroup(
            provider="claude",
            group_id="claude",
            name="Claude (Pro)",
            plan="Pro",
            buckets=[UsageBucket("5h", "5h Limit", 33.0, now + timedelta(hours=2))],
        )
        call_count = 0

        def fake_claude() -> list[UsageGroup]:
            nonlocal call_count
            call_count += 1
            return [sample_group]

        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "usage_cache.json"
            with patch.dict("ai_usage_monitor.fetcher._FETCHERS", {"claude": fake_claude}):
                first = fetch_usage_report(["claude"], cache_ttl=60.0, cache_path=cache_file)
                second = fetch_usage_report(["claude"], cache_ttl=60.0, cache_path=cache_file)
                forced = fetch_usage_report(["claude"], cache_ttl=0.0, cache_path=cache_file)

            self.assertFalse(first.cached)
            self.assertTrue(second.cached)
            self.assertFalse(forced.cached)
            self.assertEqual(call_count, 2)
            self.assertEqual(second.groups[0].buckets[0].used_percent, 33.0)

    def test_mcp_server_tool_registered(self) -> None:
        self.assertEqual(mcp.name, "ai-usage-monitor")
        self.assertTrue(callable(get_ai_usage))

    def test_compact_report_shows_only_usage_and_reset(self) -> None:
        now = datetime(2026, 12, 23, 13, 4).astimezone()
        report = UsageReport(
            fetched_at=now,
            groups=[
                UsageGroup(
                    provider="claude",
                    group_id="claude",
                    name="Claude (Pro)",
                    buckets=[
                        UsageBucket("5h", "5h Limit", 88.84, now.replace(hour=14, minute=30)),
                        UsageBucket("weekly", "Weekly", 9.0, now.replace(day=30, hour=7, minute=0)),
                        UsageBucket("weekly_fable", "Weekly Fable", 40.0),
                    ],
                    extras={"extra_usage": {"enabled": False, "used_amount": 0.0}},
                ),
                UsageGroup(
                    provider="codex",
                    group_id="codex",
                    name="GPT",
                    buckets=[UsageBucket("5h", "5h Limit", 0.0)],
                    extras={
                        "credits": {"has_credits": False, "unlimited": False, "balance": "0"},
                        "spend_control": {"reached": False, "individual_limit": None},
                    },
                ),
                UsageGroup(
                    provider="antigravity",
                    group_id="antigravity-3p",
                    name="Antigravity",
                    buckets=[UsageBucket("5h", "5h Limit", 0.0)],
                    extras={"credits": {"remaining_credits": 0, "upgrade_uri": "https://example.com"}},
                ),
            ],
        )
        self.assertEqual(
            format_compact_report(report),
            "사용률(초기화 시각, 로컬) · 12/23 13:04 기준\n"
            "claude: 5h 88.8% (14:30), weekly 9% (12/30 07:00), weekly_fable 40%\n"
            "codex: 5h 0%\n"
            "antigravity-3p: 5h 0%",
        )

    def test_compact_report_appends_exceptional_states(self) -> None:
        now = datetime(2026, 12, 23, 13, 4).astimezone()
        opus_reset = now.replace(hour=20, minute=0)
        report = UsageReport(
            fetched_at=now,
            groups=[
                UsageGroup(
                    provider="claude",
                    group_id="claude",
                    name="Claude",
                    buckets=[UsageBucket("5h", "5h Limit", 100.0)],
                    stale=True,
                    note="캐시 (5분 전)",
                    extras={
                        "extra_usage": {
                            "enabled": True,
                            "used_amount": 12.5,
                            "limit_amount": 50,
                            "currency": "USD",
                            "spend_limit_reached": True,
                        },
                        "additional_limits": {
                            "seven_day_opus": {
                                "label": "Weekly Opus",
                                "used_percent": 61.0,
                                "resets_at": opus_reset.isoformat(),
                            }
                        },
                    },
                ),
                UsageGroup(
                    provider="codex",
                    group_id="codex",
                    name="GPT",
                    buckets=[UsageBucket("5h", "5h Limit", 10.0)],
                    extras={
                        "credits": {
                            "has_credits": True,
                            "balance": "7",
                            "overage_limit_reached": True,
                            "reset_credits_available": 2,
                        },
                        "spend_control": {"reached": True},
                    },
                ),
                UsageGroup(
                    provider="antigravity",
                    group_id="antigravity-3p",
                    name="Antigravity",
                    buckets=[UsageBucket("5h", "5h Limit", 0.0)],
                    extras={"credits": {"remaining_credits": 300}},
                ),
                UsageGroup(provider="antigravity", group_id="antigravity", name="A", error="연결 오류"),
            ],
        )
        self.assertEqual(
            format_compact_report(report).splitlines()[1:],
            [
                "claude: 5h 100%, weekly_opus 61% (20:00)"
                " | 추가 사용 12.5/50 USD | 추가 사용 한도 도달 | 캐시 (5분 전)",
                "codex: 5h 10% | 크레딧 7 | 리셋 크레딧 2 | 크레딧 한도 도달 | 지출 한도 도달",
                "antigravity-3p: 5h 0% | 크레딧 300",
                "antigravity: 오류: 연결 오류",
            ],
        )

    def test_compact_report_without_providers(self) -> None:
        report = UsageReport(fetched_at=datetime.now(timezone.utc), groups=[])
        self.assertEqual(format_compact_report(report), "조회 가능한 AI 서비스 없음")

    def test_mcp_tool_returns_text_without_collecting_local_stats(self) -> None:
        report = UsageReport(
            fetched_at=datetime.now(timezone.utc),
            groups=[UsageGroup("codex", "codex", "GPT", buckets=[UsageBucket("5h", "5h Limit", 10.0)])],
        )
        with patch("ai_usage_monitor.mcp_server.fetch_usage_report", return_value=report) as fetch:
            result = get_ai_usage("gpt")
        fetch.assert_called_once_with(["gpt"], include_local_stats=False)
        self.assertEqual(result, format_compact_report(report))

    def test_claude_429_falls_back_to_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cred = Path(tmp) / ".credentials.json"
            cache = Path(tmp) / "claude_usage.json"
            cred.write_text(
                json.dumps({"claudeAiOauth": {"accessToken": "tok", "subscriptionType": "pro"}}),
                encoding="utf-8",
            )
            cache.write_text(
                json.dumps(
                    {
                        "fetched_at": 1000.0,
                        "retry_after_until": 0.0,
                        "plan": "pro",
                        "payload": {
                            "five_hour": {"utilization_precise": 12.0, "resets_at": "2026-12-07T08:20:00+00:00"},
                            "seven_day": {"utilization_precise": 79.0, "resets_at": "2026-12-08T22:00:00+00:00"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            err = urllib.error.HTTPError(
                url="https://api.anthropic.com/api/oauth/usage",
                code=429,
                msg="Too Many Requests",
                hdrs={"Retry-After": "90"},
                fp=None,
            )
            with patch("urllib.request.urlopen", side_effect=err):
                groups = fetch_claude_usage(credentials_path=cred, cache_path=cache)
            self.assertEqual(len(groups), 1)
            self.assertIsNone(groups[0].error)
            self.assertTrue(groups[0].stale)
            self.assertIn("429", groups[0].note or "")
            self.assertAlmostEqual(groups[0].buckets[1].used_percent, 79.0)

    def test_provider_extras_parsing(self) -> None:
        claude_group = parse_claude_payload(
            {
                "five_hour": {"utilization_precise": 10.0, "resets_at": "2026-12-07T08:20:00+00:00"},
                "seven_day": {"utilization_precise": 78.8, "resets_at": "2026-12-08T22:00:00+00:00"},
                "seven_day_breakdown": {
                    "rows": [
                        {"key": "claude_code", "display_name": "Claude Code", "percent": 100, "percent_of_limit": 79},
                        {"key": "chat", "display_name": "Chats", "percent": 0, "percent_of_limit": 0},
                    ]
                },
                "extra_usage": {"is_enabled": False, "monthly_limit": None, "spend_limit_reached": False},
                "spend": {"enabled": False, "used": {"amount_minor": 0, "currency": "USD", "exponent": 2}},
            },
            plan="pro",
        )
        self.assertNotIn("seven_day_breakdown", claude_group.extras)
        self.assertFalse(claude_group.extras["extra_usage"]["enabled"])

        codex_group = parse_codex_payload(
            {
                "plan_type": "plus",
                "rate_limit": {"primary_window": {"used_percent": 0, "reset_at": 1796634496}},
                "credits": {"has_credits": False, "unlimited": False, "balance": "0", "overage_limit_reached": False},
                "rate_limit_reset_credits": {"available_count": 2},
                "spend_control": {"reached": False, "individual_limit": None},
                "model_usage": {"gpt-6-astra": {"available": True, "available_at": None}},
            }
        )
        self.assertEqual(codex_group.extras["credits"]["reset_credits_available"], 2)
        self.assertNotIn("model_usage", codex_group.extras)

        agy_credits = parse_antigravity_credits_payload(
            {
                "command": {
                    "name": "credits",
                    "data": {
                        "remaining_credits": 250,
                        "upgrade_uri": "https://antigravity.google/g1-upgrade",
                    },
                }
            }
        )
        self.assertEqual(agy_credits["remaining_credits"], 250)

        agy_groups = parse_antigravity_payload(
            {
                "command": {
                    "data": {
                        "groups": [
                            {
                                "name": "Gemini Models",
                                "description": "Models within this group: Gemini 4 Neon, Gemini 4 Carbon",
                                "buckets": [{"window": "5h", "remaining_fraction": 0.9, "reset_time": "2026-12-07T08:32:11Z"}],
                            }
                        ]
                    }
                }
            },
            credits=agy_credits,
        )
        self.assertEqual(agy_groups[0].extras["credits"]["remaining_credits"], 250)
        self.assertNotIn("models", agy_groups[0].extras)

    def test_local_usage_stats_aggregation_and_ui_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cache = home / "local_stats_cache.json"

            # 1. Claude session with duplicate msg_id (streaming chunk)
            claude_dir = home / ".claude" / "projects" / "proj1"
            claude_dir.mkdir(parents=True)
            (claude_dir / "sess1.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "assistant",
                                "timestamp": "2026-12-07T01:00:00Z",
                                "message": {
                                    "id": "msg_1",
                                    "model": "claude-sonnet-5-5",
                                    "usage": {
                                        "input_tokens": 100,
                                        "cache_read_input_tokens": 900,
                                        "cache_creation_input_tokens": 0,
                                        "output_tokens": 50,
                                    },
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "type": "assistant",
                                "timestamp": "2026-12-07T01:00:01Z",
                                "message": {
                                    "id": "msg_1",
                                    "model": "claude-sonnet-5-5",
                                    "usage": {
                                        "input_tokens": 100,
                                        "cache_read_input_tokens": 900,
                                        "cache_creation_input_tokens": 0,
                                        "output_tokens": 200,
                                        "server_tool_use": {"web_search_requests": 1},
                                    },
                                },
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )

            # 2. Codex session with duplicate token_count and cumulative delta
            codex_dir = home / ".codex" / "sessions" / "2026" / "12" / "07"
            codex_dir.mkdir(parents=True)
            (codex_dir / "rollout.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"timestamp": "2026-12-07T02:00:00Z", "payload": {"model": "gpt-6.2-sol"}}),
                        json.dumps(
                            {
                                "timestamp": "2026-12-07T02:00:01Z",
                                "payload": {
                                    "type": "token_count",
                                    "info": {
                                        "total_token_usage": {
                                            "input_tokens": 1000,
                                            "cached_input_tokens": 800,
                                            "cache_write_input_tokens": 0,
                                            "output_tokens": 100,
                                            "reasoning_output_tokens": 20,
                                        }
                                    },
                                },
                            }
                        ),
                        # Duplicate emission should be ignored
                        json.dumps(
                            {
                                "timestamp": "2026-12-07T02:00:02Z",
                                "payload": {
                                    "type": "token_count",
                                    "info": {
                                        "total_token_usage": {
                                            "input_tokens": 1000,
                                            "cached_input_tokens": 800,
                                            "cache_write_input_tokens": 0,
                                            "output_tokens": 100,
                                            "reasoning_output_tokens": 20,
                                        }
                                    },
                                },
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )

            # 3. Antigravity transcript
            agy_dir = home / ".gemini" / "antigravity-cli" / "brain" / "conv1" / ".system_generated" / "logs"
            agy_dir.mkdir(parents=True)
            (agy_dir / "transcript.jsonl").write_text(
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-07T03:00:00Z",
                        "model": "gemini-4-neon-medium",
                        "input_tokens": 500,
                        "cache_read_tokens": 1500,
                        "output_tokens": 300,
                    }
                ),
                encoding="utf-8",
            )

            stats = collect_local_usage_stats(
                ["claude", "codex", "antigravity"],
                home_dir=home,
                cache_path=cache,
                today=date(2026, 12, 7),
            )
            self.assertEqual(stats["claude"].today.turns, 1)
            self.assertEqual(stats["claude"].today.total_tokens, 1200)
            self.assertEqual(stats["claude"].today.web_searches, 1)
            self.assertEqual(stats["claude"].today.cache_hit_rate, 90.0)
            self.assertGreater(stats["claude"].today.cache_cost_share, 0.0)
            self.assertLess(stats["claude"].today.cache_cost_share, 100.0)

            self.assertEqual(stats["codex"].today.turns, 1)
            self.assertEqual(stats["codex"].today.input_tokens, 200)
            self.assertEqual(stats["codex"].today.cache_read_tokens, 800)
            self.assertEqual(stats["codex"].today.total_tokens, 1100)

            self.assertEqual(stats["antigravity"].today.turns, 1)
            self.assertEqual(stats["antigravity"].today.total_tokens, 2300)
            self.assertEqual(format_tokens(2300), "2.3K")

            # Verify UsageReport.to_dict() and Rich renderable work smoothly
            report = UsageReport(
                fetched_at=datetime(2026, 12, 7, 4, 0, 0, tzinfo=timezone.utc),
                groups=[],
                local_stats=stats,
            )
            payload = report.to_dict()
            self.assertEqual(payload["local_usage"]["total"]["today"]["total_tokens"], 4600)
            panel = build_report_renderable(report)
            self.assertIsNotNone(panel)

    def test_detect_available_providers_hides_missing_clis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with patch("ai_usage_monitor.fetcher.shutil.which", return_value=None):
                self.assertEqual(detect_available_providers(home_dir=home), [])

                # Create only Claude credentials
                cred = home / ".claude" / ".credentials.json"
                cred.parent.mkdir(parents=True)
                cred.write_text("{}", encoding="utf-8")
                self.assertEqual(detect_available_providers(home_dir=home), ["claude"])

                # fetch_usage_report(None) should only fetch available providers
                called: list[str] = []

                def fake_claude() -> list[UsageGroup]:
                    called.append("claude")
                    return [UsageGroup(provider="claude", group_id="claude", name="Claude (Pro)")]

                def fake_codex() -> list[UsageGroup]:
                    called.append("codex")
                    return [UsageGroup(provider="codex", group_id="codex", name="GPT (Codex)")]

                with patch.dict(
                    "ai_usage_monitor.fetcher._FETCHERS",
                    {"claude": fake_claude, "codex": fake_codex},
                ):
                    report = fetch_usage_report(
                        None,
                        cache_ttl=0.0,
                        cache_path=home / "cache.json",
                        local_stats_cache_path=home / "local_cache.json",
                        home_dir=home,
                    )
                self.assertEqual(called, ["claude"])
                self.assertEqual([g.provider for g in report.groups], ["claude"])
                self.assertEqual(list(report.local_stats.keys()), ["claude"])

    def test_realtime_usage_chart_bucketing_scaling_and_render(self) -> None:
        from ai_usage_monitor.models import ProviderLocalStats

        now = datetime(2026, 12, 7, 14, 0, 0, tzinfo=timezone.utc)
        now_ts = int(now.timestamp())
        stats = {
            "claude": ProviderLocalStats(
                provider="claude",
                label="Claude Code",
                recent_events=[
                    (now_ts - 1800, 100_000, 0.45),
                    (now_ts - 600, 250_000, 1.25),
                    (now_ts - 10, 50_000, 0.20),
                ],
            ),
            "codex": ProviderLocalStats(
                provider="codex",
                label="Codex CLI",
                recent_events=[
                    (now_ts - 600, 120_000, 0.35),
                    (now_ts - 30, 80_000, 0.15),
                ],
            ),
            "antigravity": ProviderLocalStats(
                provider="antigravity",
                label="Antigravity",
                recent_events=[],
            ),
        }

        # Verify all 7 requested X-axis windows work
        self.assertEqual(TIME_WINDOWS, ("1m", "5m", "10m", "30m", "1h", "12h", "1d"))
        self.assertEqual(next_time_window("1m"), "5m")
        self.assertEqual(next_time_window("1d"), "1m")
        self.assertEqual(next_time_window("1m", -1), "1d")
        self.assertEqual(toggle_chart_metric("cost"), "tokens")
        self.assertEqual(toggle_chart_metric("tokens"), "percent")
        self.assertEqual(toggle_chart_metric("percent"), "percent-total")
        self.assertEqual(toggle_chart_metric("percent-total"), "cost")

        # Verify relative Y-axis auto-scaling changes with peak values
        self.assertAlmostEqual(nice_max_value(0.12, "cost"), 0.15)
        self.assertAlmostEqual(nice_max_value(1.25, "cost"), 1.5)
        self.assertAlmostEqual(nice_max_value(180_000, "tokens"), 200_000.0)

        # Wider terminal adds more buckets while keeping fixed width per bucket
        w_narrow, b_narrow = compute_plot_geometry(console_width=80)
        w_wide, b_wide = compute_plot_geometry(console_width=140)
        self.assertGreater(w_wide, w_narrow)
        self.assertGreater(b_wide, b_narrow)

        for win in TIME_WINDOWS:
            series_cost, _, _ = build_time_series(stats, window=win, metric="cost", now=now, num_buckets=30)
            self.assertEqual(set(series_cost.keys()), {"claude", "codex", "antigravity"})
            rendered = render_usage_chart_section(stats, window=win, metric="cost", now=now, console_width=120)
            self.assertGreater(len(rendered), 10)
            axis_plain = rendered[-2].plain
            self.assertIn("┬", axis_plain)
            self.assertIn("╂", axis_plain)

        # In 1m step (30m span = 30 x 1m buckets), events within last 30m are included
        # now_ts - 1800 is 30m ago (outside 29m + current bucket), while -600 and -10 are inside
        series_1m, _, _ = build_time_series(stats, window="1m", metric="tokens", now=now, num_buckets=30)
        self.assertEqual(len(series_1m["claude"]), 30)
        self.assertEqual(sum(series_1m["claude"]), 300_000.0)
        self.assertEqual(sum(series_1m["codex"]), 200_000.0)
        self.assertEqual(sum(series_1m["antigravity"]), 0.0)

        # In 1h step (30h span), all 3 Claude events are counted and stay stable across seconds within the same bucket
        series_1h_a, _, _ = build_time_series(stats, window="1h", metric="cost", now=now, num_buckets=30)
        series_1h_b, _, _ = build_time_series(
            stats, window="1h", metric="cost", now=now + timedelta(seconds=45), num_buckets=30
        )
        self.assertAlmostEqual(sum(series_1h_a["claude"]), 1.90, places=4)
        self.assertEqual(series_1h_a["claude"], series_1h_b["claude"])
        self.assertEqual(series_1h_a["codex"], series_1h_b["codex"])

        # CLI flags parse cleanly (--step and --range alias)
        args = build_parser().parse_args(["--step", "12h", "--metric", "tokens"])
        self.assertEqual(args.chart_window, "12h")
        self.assertEqual(args.chart_metric, "tokens")

    def test_vertical_layout_adapts_and_escape_scroll_ignored(self) -> None:
        import io
        from ai_usage_monitor.models import ProviderLocalStats, TokenWindowStats

        now = datetime(2026, 12, 7, 14, 0, 0, tzinfo=timezone.utc)
        report = UsageReport(
            fetched_at=now,
            groups=[
                UsageGroup(
                    provider="claude",
                    group_id="claude",
                    name="Claude (Pro)",
                    buckets=[UsageBucket("5h", "5h Limit", 10.0), UsageBucket("weekly", "Weekly", 70.0)],
                    extras={"extra_usage": {"enabled": False}},
                ),
                UsageGroup(
                    provider="codex",
                    group_id="codex",
                    name="GPT (Plus / Codex)",
                    buckets=[UsageBucket("5h", "5h Limit", 5.0), UsageBucket("weekly", "Weekly", 20.0)],
                ),
                UsageGroup(
                    provider="antigravity",
                    group_id="antigravity-gemini",
                    name="Antigravity — Gemini",
                    buckets=[UsageBucket("5h", "5h Limit", 20.0), UsageBucket("weekly", "Weekly", 10.0)],
                ),
                UsageGroup(
                    provider="antigravity",
                    group_id="antigravity-3p",
                    name="Antigravity — 3P",
                    buckets=[UsageBucket("5h", "5h Limit", 0.0), UsageBucket("weekly", "Weekly", 90.0)],
                ),
            ],
            local_stats={
                p: ProviderLocalStats(
                    provider=p,
                    label=p.capitalize(),
                    last_7d=TokenWindowStats(sessions=2, turns=10, input_tokens=1000),
                )
                for p in ("claude", "codex", "antigravity")
            },
        )

        # Tall terminal -> spacious layout, full 8-row chart
        compact_tall, details_tall, h_tall = _compute_vertical_layout(report, True, console_height=60)
        self.assertFalse(compact_tall)
        self.assertTrue(details_tall)
        self.assertEqual(h_tall, 8)

        # Short terminal -> compact layout, omits detail lines and shrinks chart so footer stays visible
        compact_short, details_short, h_short = _compute_vertical_layout(report, True, console_height=33)
        self.assertTrue(compact_short)
        self.assertFalse(details_short)
        self.assertLess(h_short, 8)
        self.assertGreaterEqual(h_short, 3)

        # Escape sequences translate to scroll actions (and never leak '[' into shortcuts)
        self.assertEqual(_parse_escape_sequence("[A"), "SCROLL_UP")
        self.assertEqual(_parse_escape_sequence("[B"), "SCROLL_DOWN")
        self.assertEqual(_parse_escape_sequence("[5~"), "PAGE_UP")
        self.assertEqual(_parse_escape_sequence("[6~"), "PAGE_DOWN")
        self.assertEqual(_parse_escape_sequence("[<64;10;5M"), "WHEEL_UP")
        self.assertEqual(_parse_escape_sequence("[<65;10;5M"), "WHEEL_DOWN")
        self.assertIsNone(_parse_escape_sequence("[<0;10;5M"))

        # Test real unbuffered OS pipe reading for arrows, SGR mouse wheel, and normal keys
        import os

        r_fd, w_fd = os.pipe()
        try:
            os.write(w_fd, b"\x1b[A\x1b[B\x1b[<64;10;5M\x1b[<65;10;5Mt")
            self.assertEqual(_read_watch_key(0.05, fd=r_fd), "SCROLL_UP")
            self.assertEqual(_read_watch_key(0.05, fd=r_fd), "SCROLL_DOWN")
            self.assertEqual(_read_watch_key(0.05, fd=r_fd), "WHEEL_UP")
            self.assertEqual(_read_watch_key(0.05, fd=r_fd), "WHEEL_DOWN")
            self.assertEqual(_read_watch_key(0.05, fd=r_fd), "t")
            self.assertIsNone(_read_watch_key(0.01, fd=r_fd))
        finally:
            os.close(r_fd)
            os.close(w_fd)

        # Scrollable watch viewport activates when terminal height is smaller than report
        from rich.console import Console

        short_console = Console(width=90, height=20, force_terminal=False, record=True)
        _, offset0, max_scroll = build_watch_frame(
            report,
            seconds_left=45,
            refreshing=False,
            chart_window="1h",
            chart_metric="cost",
            console=short_console,
            scroll_offset=0,
        )
        self.assertEqual(offset0, 0)
        self.assertGreater(max_scroll, 0)

        _, clamped_offset, _ = build_watch_frame(
            report,
            seconds_left=45,
            refreshing=False,
            chart_window="1h",
            chart_metric="cost",
            console=short_console,
            scroll_offset=999,
        )
        self.assertEqual(clamped_offset, max_scroll)

        tall_console = Console(width=90, height=70, force_terminal=False, record=True)
        _, offset_tall, max_scroll_tall = build_watch_frame(
            report,
            seconds_left=45,
            refreshing=False,
            chart_window="1h",
            chart_metric="cost",
            console=tall_console,
            scroll_offset=5,
        )
        self.assertEqual(offset_tall, 0)
        self.assertEqual(max_scroll_tall, 0)

    def test_streaming_fetch_and_async_watch_helpers(self) -> None:
        import os
        import time
        from unittest.mock import patch

        from ai_usage_monitor.fetcher import fetch_usage_report, load_cached_usage_report
        from ai_usage_monitor.models import UsageBucket, UsageGroup
        from ai_usage_monitor.ui import (
            _make_watch_footer,
            _merge_provider_groups,
            _read_watch_key,
        )

        # 1. Provider group merge always preserves claude -> codex -> antigravity order
        g_agy = UsageGroup(provider="antigravity", group_id="agy", name="Antigravity", buckets=[])
        g_claude = UsageGroup(provider="claude", group_id="claude", name="Claude", buckets=[])
        g_codex = UsageGroup(provider="codex", group_id="codex", name="Codex", buckets=[])
        merged = _merge_provider_groups([], "antigravity", [g_agy])
        merged = _merge_provider_groups(merged, "codex", [g_codex])
        merged = _merge_provider_groups(merged, "claude", [g_claude])
        self.assertEqual([g.provider for g in merged], ["claude", "codex", "antigravity"])

        # 2. Progress footer shows (done/total) when multiple providers are refreshing
        self.assertIn("Refreshing (1/3)...", _make_watch_footer(0, refreshing=True, refresh_progress=(1, 3)).plain)
        self.assertIn("Refreshing...", _make_watch_footer(0, refreshing=True, refresh_progress=(0, 1)).plain)

        # 3. Wakeup pipe unblocks _read_watch_key immediately without waiting for full timeout
        in_r, in_w = os.pipe()
        wake_r, wake_w = os.pipe()
        try:
            os.write(wake_w, b"\x01")
            t0 = time.monotonic()
            key = _read_watch_key(timeout=1.0, fd=in_r, wake_fd=wake_r)
            elapsed = time.monotonic() - t0
            self.assertIsNone(key)
            self.assertLess(elapsed, 0.2)
        finally:
            for fd in (in_r, in_w, wake_r, wake_w):
                os.close(fd)

        # 4. Streaming fetch invokes on_provider_done as each provider completes (fast before slow)
        def fast_claude() -> list[UsageGroup]:
            return [
                UsageGroup(
                    provider="claude",
                    group_id="claude",
                    name="Claude",
                    buckets=[UsageBucket(window="5h", label="5h Limit", used_percent=10.0)],
                )
            ]

        def slow_agy() -> list[UsageGroup]:
            time.sleep(0.08)
            return [
                UsageGroup(
                    provider="antigravity",
                    group_id="agy",
                    name="Antigravity",
                    buckets=[UsageBucket(window="5h", label="5h Limit", used_percent=20.0)],
                )
            ]

        done_order: list[str] = []
        started: list[list[str]] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "usage_cache.json"
            with patch.dict(
                "ai_usage_monitor.fetcher._FETCHERS",
                {"claude": fast_claude, "antigravity": slow_agy},
            ):
                report = fetch_usage_report(
                    ["claude", "antigravity"],
                    cache_ttl=0.0,
                    cache_path=cache_path,
                    include_local_stats=False,
                    on_provider_start=lambda keys: started.append(keys),
                    on_provider_done=lambda key, _groups, _dt: done_order.append(key),
                )

            self.assertEqual(started, [["claude", "antigravity"]])
            self.assertEqual(done_order, ["claude", "antigravity"])
            self.assertEqual([g.provider for g in report.groups], ["claude", "antigravity"])

            # load_cached_usage_report returns cached groups immediately without network
            cached_report, needs_refresh = load_cached_usage_report(
                ["claude", "antigravity"],
                cache_ttl=60.0,
                cache_path=cache_path,
                include_local_stats=False,
            )
            self.assertFalse(needs_refresh)
            self.assertTrue(cached_report.cached)
            self.assertEqual(len(cached_report.groups), 2)

            # With cache_ttl=0.0, still returns cached groups for instant render, but marks needs_refresh=True
            stale_report, needs_refresh_force = load_cached_usage_report(
                ["claude", "antigravity"],
                cache_ttl=0.0,
                cache_path=cache_path,
                include_local_stats=False,
            )
            self.assertTrue(needs_refresh_force)
            self.assertEqual(len(stale_report.groups), 2)

    def test_all_eight_provider_activation_combinations_functional_and_ui(self) -> None:
        import io
        from itertools import product
        from unittest.mock import patch

        from rich.console import Console

        from ai_usage_monitor.chart import CHART_METRICS, TIME_WINDOWS
        from ai_usage_monitor.fetcher import (
            detect_available_providers,
            fetch_usage_report,
            load_cached_usage_report,
        )
        from ai_usage_monitor.models import UsageBucket, UsageGroup
        from ai_usage_monitor.ui import build_report_renderable, build_watch_frame

        all_providers = ("claude", "codex", "antigravity")
        group_markers = {
            "claude": "Claude (Pro)",
            "codex": "Codex (ChatGPT Plus)",
            "antigravity": "Antigravity — Gemini",
        }
        local_labels = {
            "claude": "Claude Code",
            "codex": "Codex CLI",
            "antigravity": "Antigravity",
        }
        now_dt = datetime(2026, 12, 7, 6, 0, 0, tzinfo=timezone.utc)

        combinations = [
            [p for p, enabled in zip(all_providers, bits) if enabled]
            for bits in product((False, True), repeat=3)
        ]
        self.assertEqual(len(combinations), 8)

        for active in combinations:
            with self.subTest(active_providers=active):
                with tempfile.TemporaryDirectory() as tmpdir:
                    home = Path(tmpdir)
                    cache_path = home / "usage_cache.json"
                    local_cache_path = home / "local_stats_cache.json"

                    # Populate credentials/binaries & local logs only for active providers
                    if "claude" in active:
                        (home / ".claude").mkdir(parents=True)
                        (home / ".claude" / ".credentials.json").write_text("{}", encoding="utf-8")
                        c_proj = home / ".claude" / "projects" / "demo"
                        c_proj.mkdir(parents=True)
                        (c_proj / "s1.jsonl").write_text(
                            json.dumps(
                                {
                                    "type": "assistant",
                                    "timestamp": "2026-12-07T05:30:00Z",
                                    "message": {
                                        "id": "m1",
                                        "model": "claude-sonnet-5-5",
                                        "usage": {
                                            "input_tokens": 200,
                                            "cache_read_input_tokens": 800,
                                            "output_tokens": 100,
                                        },
                                    },
                                }
                            )
                            + "\n",
                            encoding="utf-8",
                        )

                    if "codex" in active:
                        (home / ".codex").mkdir(parents=True)
                        (home / ".codex" / "auth.json").write_text("{}", encoding="utf-8")
                        x_dir = home / ".codex" / "sessions" / "2026" / "12" / "07"
                        x_dir.mkdir(parents=True)
                        (x_dir / "rollout.jsonl").write_text(
                            "\n".join(
                                [
                                    json.dumps(
                                        {
                                            "timestamp": "2026-12-07T05:35:00Z",
                                            "payload": {"model": "gpt-6.2-sol"},
                                        }
                                    ),
                                    json.dumps(
                                        {
                                            "timestamp": "2026-12-07T05:36:00Z",
                                            "payload": {
                                                "type": "token_count",
                                                "info": {
                                                    "total_token_usage": {
                                                        "input_tokens": 1000,
                                                        "cached_input_tokens": 500,
                                                        "output_tokens": 200,
                                                    }
                                                },
                                            },
                                        }
                                    ),
                                ]
                            )
                            + "\n",
                            encoding="utf-8",
                        )

                    if "antigravity" in active:
                        (home / ".local" / "bin").mkdir(parents=True)
                        (home / ".local" / "bin" / "agy").write_text("#!/bin/sh\n", encoding="utf-8")
                        a_dir = (
                            home
                            / ".gemini"
                            / "antigravity-cli"
                            / "brain"
                            / "conv1"
                            / ".system_generated"
                            / "logs"
                        )
                        a_dir.mkdir(parents=True)
                        (a_dir / "transcript.jsonl").write_text(
                            json.dumps(
                                {
                                    "type": "PLANNER_RESPONSE",
                                    "created_at": "2026-12-07T05:40:00Z",
                                    "model": "gemini-4-neon-medium",
                                    "input_tokens": 400,
                                    "cache_read_tokens": 1200,
                                    "output_tokens": 250,
                                }
                            )
                            + "\n",
                            encoding="utf-8",
                        )

                    called: list[str] = []

                    def make_fetcher(provider_key: str):
                        def _fn() -> list[UsageGroup]:
                            called.append(provider_key)
                            extras = {}
                            if provider_key == "claude":
                                extras = {"extra_usage": {"enabled": True, "used_usd": 1.25, "limit_usd": 20.0}}
                            elif provider_key == "codex":
                                extras = {"credits": {"has_credits": True, "unlimited": False, "balance": "5.00"}}
                            else:
                                extras = {"credits": {"remaining_credits": 250}}
                            return [
                                UsageGroup(
                                    provider=provider_key,
                                    group_id=provider_key,
                                    name=group_markers[provider_key],
                                    buckets=[
                                        UsageBucket(
                                            window="5h",
                                            label="5h Limit",
                                            used_percent=25.0,
                                            reset_at=datetime(2026, 12, 7, 9, 0, 0, tzinfo=timezone.utc),
                                        ),
                                        UsageBucket(
                                            window="weekly",
                                            label="Weekly",
                                            used_percent=40.0,
                                            reset_at=datetime(2026, 12, 12, 0, 0, 0, tzinfo=timezone.utc),
                                        ),
                                    ],
                                    extras=extras,
                                )
                            ]

                        return _fn

                    mock_fetchers = {p: make_fetcher(p) for p in all_providers}
                    stream_started: list[list[str]] = []
                    stream_done: list[str] = []

                    with (
                        patch("ai_usage_monitor.fetcher.shutil.which", return_value=None),
                        patch.dict("ai_usage_monitor.fetcher._FETCHERS", mock_fetchers),
                    ):
                        # 1. Auto-detection
                        detected = detect_available_providers(home_dir=home)
                        self.assertEqual(detected, active)

                        # 2. Fetch + streaming callbacks + local stats
                        report = fetch_usage_report(
                            providers=None,
                            cache_ttl=0.0,
                            cache_path=cache_path,
                            include_local_stats=True,
                            local_stats_cache_path=local_cache_path,
                            home_dir=home,
                            on_provider_start=lambda keys: stream_started.append(keys),
                            on_provider_done=lambda key, _g, _dt: stream_done.append(key),
                        )

                        self.assertEqual(set(called), set(active))
                        self.assertEqual(set(stream_done), set(active))
                        self.assertEqual([g.provider for g in report.groups], active)
                        self.assertEqual(list(report.local_stats.keys()), active)
                        if active:
                            self.assertEqual(stream_started, [active])
                        else:
                            self.assertEqual(stream_started, [])

                        # 3. Cached loader
                        cached_report, needs_refresh = load_cached_usage_report(
                            providers=None,
                            cache_ttl=60.0,
                            cache_path=cache_path,
                            include_local_stats=True,
                            local_stats_cache_path=local_cache_path,
                            home_dir=home,
                        )
                        self.assertFalse(needs_refresh)
                        self.assertEqual([g.provider for g in cached_report.groups], active)

                    # 4. JSON serialization
                    serialized = json.dumps(report.to_dict(), ensure_ascii=False)
                    parsed_json = json.loads(serialized)
                    self.assertEqual(len(parsed_json["groups"]), len(active))

                    # 5. UI rendering across widths (80 and 110) and watch viewport (short & tall)
                    for width in (80, 110):
                        console = Console(width=width, height=40, force_terminal=False, record=True, file=io.StringIO())
                        panel = build_report_renderable(
                            report,
                            chart_window="1h",
                            chart_metric="cost",
                            chart_now=now_dt,
                            console_width=width,
                        )
                        console.print(panel)
                        rendered = console.export_text()

                        if not active:
                            self.assertIn("설치·인증된 AI CLI", rendered)
                            self.assertNotIn("Realtime Usage Graph", rendered)
                            self.assertNotIn("Local CLI Usage", rendered)
                            # Loading state should show loading message instead of missing-CLI warning
                            c_load = Console(width=width, height=40, force_terminal=False, record=True, file=io.StringIO())
                            c_load.print(
                                build_report_renderable(report, console_width=width, loading=True)
                            )
                            self.assertIn("사용량 데이터를 불러오는 중...", c_load.export_text())
                        else:
                            self.assertNotIn("설치·인증된 AI CLI", rendered)
                            # Graph must appear ABOVE Local CLI Usage
                            self.assertIn("Realtime Usage Graph", rendered)
                            self.assertIn("Local CLI Usage", rendered)
                            self.assertLess(
                                rendered.index("Realtime Usage Graph"),
                                rendered.index("Local CLI Usage"),
                            )
                            self.assertIn("추가 크레딧:", rendered)

                            # Active providers visible; inactive providers completely hidden
                            for p in all_providers:
                                if p in active:
                                    self.assertIn(group_markers[p], rendered)
                                    self.assertIn(local_labels[p], rendered)
                                else:
                                    self.assertNotIn(group_markers[p], rendered)
                                    self.assertNotIn(local_labels[p], rendered)

                            # Total row only when 2+ providers are active
                            if len(active) > 1:
                                self.assertIn("  Total", rendered)
                            else:
                                self.assertNotIn("  Total", rendered)

                            # No unexpected wrapping on chart axis/plot lines
                            for line in rendered.splitlines():
                                self.assertLessEqual(
                                    len(line),
                                    width,
                                    f"Line overflow at width={width} for {active}: {line!r}",
                                )
                            # X-axis line should be single-line (exactly 1 '└' and no wrapped '─' orphan line)
                            self.assertEqual(rendered.count("└"), 1)

                    # 6. Watch frame scrolling (short terminal 80x16 + normal 110x45)
                    for w, h in ((80, 16), (110, 45)):
                        wc = Console(width=w, height=h, force_terminal=False, record=True, file=io.StringIO())
                        frame0, off0, max_s = build_watch_frame(
                            report,
                            seconds_left=42,
                            refreshing=False,
                            chart_window="1h",
                            chart_metric="cost",
                            console=wc,
                            scroll_offset=0,
                        )
                        self.assertEqual(off0, 0)
                        wc.print(frame0)
                        watch_text = wc.export_text()
                        self.assertIn("Next: 42s", watch_text)

                        # Scroll to bottom & refreshing progress state
                        frame_end, off_end, _ = build_watch_frame(
                            report,
                            seconds_left=0,
                            refreshing=True,
                            refresh_progress=(1, max(1, len(active))),
                            chart_window="10m",
                            chart_metric="tokens",
                            console=wc,
                            scroll_offset=999,
                        )
                        self.assertEqual(off_end, max_s)
                        wc2 = Console(width=w, height=h, force_terminal=False, record=True, file=io.StringIO())
                        wc2.print(frame_end)
                        self.assertIn("Refreshing", wc2.export_text())

                    # 7. All 7 time windows x 2 metrics render cleanly for active combinations
                    if active:
                        for win in TIME_WINDOWS:
                            for met in CHART_METRICS:
                                c_win = Console(width=90, height=40, force_terminal=False, record=True, file=io.StringIO())
                                c_win.print(
                                    build_report_renderable(
                                        report,
                                        chart_window=win,
                                        chart_metric=met,
                                        chart_now=now_dt,
                                        console_width=90,
                                    )
                                )
                                txt = c_win.export_text()
                                self.assertIn("Realtime Usage Graph", txt)

    def test_watch_key_normalization_korean_ime_and_kitty_protocol(self) -> None:
        import os

        from ai_usage_monitor.ui import (
            _normalize_watch_key,
            _parse_escape_sequence,
            _read_watch_key,
        )

        # 1. Korean 2-beolsik Jamo & composed syllables via real UTF-8 pipe reads
        utf8_cases = [
            ("ㅂ", "q"),
            ("ㅃ", "q"),
            ("ㄱ", "r"),
            ("ㄲ", "r"),
            ("ㅅ", "t"),
            ("ㅆ", "t"),
            ("ㅡ", "m"),
            ("ㅓ", "j"),
            ("ㅏ", "k"),
            ("ㅎ", "g"),
            # Composed Hangul syllables (maps most recently typed jamo)
            ("급", "q"),
            ("가", "k"),
            ("허", "j"),
            ("스", "m"),
            # Fullwidth ASCII
            ("ｑ", "q"),
            ("１", "1"),
            ("７", "7"),
            # Other non-Latin keyboard layouts
            ("й", "q"),
            ("к", "r"),
            ("е", "t"),
            ("ь", "m"),
            ("о", "j"),
            ("л", "k"),
            ("п", "g"),
            ("П", "G"),
            ("τ", "t"),
            ("ض", "q"),
            ("ר", "r"),
        ]
        in_r, in_w = os.pipe()
        try:
            for raw_ch, expected in utf8_cases:
                os.write(in_w, raw_ch.encode("utf-8"))
                got = _read_watch_key(timeout=0.5, fd=in_r)
                self.assertEqual(got, expected, msg=f"UTF-8 key {raw_ch!r} expected {expected!r}, got {got!r}")

            # 2. Kitty keyboard protocol CSI u sequences (with base layout key & modifiers)
            kitty_cases = [
                (b"\x1b[113u", "q"),
                (b"\x1b[12610::113u", "q"),         # Korean ㅂ with base layout key q
                (b"\x1b[1087:1055:103;2u", "G"),    # Shift+G in Russian -> base g + Shift
                (b"\x1b[103:71;2u", "G"),           # Shift+G in English
                (b"\x1b[99;5u", "\x03"),            # Ctrl+C in English
                (b"\x1b[1089::99;5u", "\x03"),      # Ctrl+C in non-English layout
                (b"\x1b[113;1:3u", None),           # Key release event ignored
                (b"\x1b[A", "SCROLL_UP"),           # Arrow up unchanged
                (b"\x1b[<64;10;10M", "WHEEL_UP"),   # SGR mouse wheel unchanged
            ]
            for seq_bytes, expected in kitty_cases:
                os.write(in_w, seq_bytes)
                got = _read_watch_key(timeout=0.5, fd=in_r)
                self.assertEqual(got, expected, msg=f"Escape seq {seq_bytes!r} expected {expected!r}, got {got!r}")
        finally:
            os.close(in_r)
            os.close(in_w)

        # Direct helper sanity checks
        self.assertEqual(_normalize_watch_key("ㅂ"), "q")
        self.assertEqual(_parse_escape_sequence("[12610::113u"), "q")

    def test_claude_macos_keychain_detection_and_fetch(self) -> None:
        import subprocess

        from ai_usage_monitor.providers.claude import (
            _decode_keychain_payload,
            has_claude_credentials,
        )

        creds_json = json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "sk-ant-oat01-macos-token",
                    "subscriptionType": "pro",
                }
            }
        )
        # Verify both plain JSON and hex-encoded Keychain payloads decode cleanly
        self.assertEqual(
            _decode_keychain_payload(creds_json)["claudeAiOauth"]["accessToken"],
            "sk-ant-oat01-macos-token",
        )
        self.assertEqual(
            _decode_keychain_payload(creds_json.encode("utf-8").hex())["claudeAiOauth"]["accessToken"],
            "sk-ant-oat01-macos-token",
        )

        api_payload = {
            "five_hour": {"utilization_precise": 12.5, "resets_at": "2026-12-07T09:00:00Z"},
            "seven_day": {"utilization_precise": 34.0, "resets_at": "2026-12-12T00:00:00Z"},
        }

        class _FakeResp:
            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> bool:
                return False

            def read(self) -> bytes:
                return json.dumps(api_payload).encode("utf-8")

        def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if "-w" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=creds_json, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            cache_path = fake_home / "claude_cache.json"

            with (
                patch("ai_usage_monitor.providers.claude.sys.platform", "darwin"),
                patch("ai_usage_monitor.providers.claude.Path.home", return_value=fake_home),
                patch("ai_usage_monitor.providers.claude.subprocess.run", side_effect=_fake_run),
                patch("ai_usage_monitor.providers.claude.urllib.request.urlopen", return_value=_FakeResp()),
            ):
                # No ~/.claude/.credentials.json file, yet macOS Keychain makes Claude available
                self.assertTrue(has_claude_credentials())
                groups = fetch_claude_usage(cache_path=cache_path)
                self.assertEqual(len(groups), 1)
                self.assertIsNone(groups[0].error)
                self.assertEqual(groups[0].name, "Claude (Pro)")
                self.assertAlmostEqual(groups[0].buckets[0].used_percent, 12.5)
                self.assertAlmostEqual(groups[0].buckets[1].used_percent, 34.0)

    def test_claude_fable_weekly_scoped_bucket_and_pricing(self) -> None:
        from ai_usage_monitor.local_stats import estimate_cost_breakdown_usd

        payload = {
            "five_hour": {
                "utilization": 20.0,
                "utilization_precise": 20.5,
                "resets_at": "2026-12-08T14:00:00+00:00",
            },
            "seven_day": {
                "utilization": 45.0,
                "utilization_precise": 45.2,
                "resets_at": "2026-12-12T22:00:00+00:00",
            },
            "seven_day_opus": {
                "utilization_precise": 30.0,
                "resets_at": "2026-12-12T22:00:00+00:00",
            },
            "limits": [
                {
                    "kind": "session",
                    "group": "session",
                    "percent": 20,
                    "percent_precise": 20.5,
                    "resets_at": "2026-12-08T14:00:00+00:00",
                    "scope": None,
                    "is_active": True,
                },
                {
                    "kind": "weekly_all",
                    "group": "weekly",
                    "percent": 45,
                    "percent_precise": 45.2,
                    "resets_at": "2026-12-12T22:00:00+00:00",
                    "scope": None,
                    "is_active": True,
                },
                {
                    "kind": "weekly_scoped",
                    "group": "weekly",
                    "percent": 77,
                    "percent_precise": 77.4,
                    "resets_at": "2026-12-12T22:00:00+00:00",
                    "scope": {
                        "model": {"id": None, "display_name": "Fable"},
                        "surface": None,
                    },
                    "is_active": True,
                },
                {
                    "kind": "weekly_scoped",
                    "group": "weekly",
                    "percent": 30,
                    "percent_precise": 30.0,
                    "resets_at": "2026-12-12T22:00:00+00:00",
                    "scope": {
                        "model": {"id": None, "display_name": "Opus"},
                        "surface": None,
                    },
                    "is_active": True,
                },
            ],
        }
        group = parse_claude_payload(payload, plan="max")
        self.assertEqual([b.window for b in group.buckets], ["5h", "weekly", "weekly_fable", "weekly_opus"])
        self.assertEqual([b.label for b in group.buckets], ["5h Limit", "Weekly", "Fable 7d", "Opus 7d"])
        self.assertAlmostEqual(group.buckets[2].used_percent, 77.4)
        self.assertIsNotNone(group.buckets[2].reset_at)
        # seven_day_opus should not be duplicated into additional_limits when already in weekly_scoped
        self.assertNotIn("additional_limits", group.extras)

        # Verify 2026 API pricing across Claude 5.x, OpenAI GPT-6/Codex, and Gemini 4 models
        pricing_cases = [
            # (model, expected_cache_usd_for_1M_read+1M_write, expected_total_usd_for_1M_each)
            ("claude-fable-5-2", 10.2, 58.2),
            ("claude-opus-5-5", 5.2, 29.2),
            ("claude-sonnet-5-5", 2.6, 14.6),
            ("claude-haiku-5-5", 0.135, 0.735),
            ("<synthetic>", 0.0, 0.0),
            ("gpt-6.2-astra", 8.4, 56.4),
            ("gpt-6.2-sol", 2.1, 14.1),
            ("gpt-6-luna", 0.11, 0.71),
            ("gpt-5.2-codex", 2.75, 25.25),
            ("gemini-4-carbon", 4.2, 28.2),
            ("gemini-4-neon-medium", 3.15, 21.15),
            ("gemini-4-hydrogen-medium", 1.575, 10.575),
        ]
        for model_name, exp_cache, exp_total in pricing_cases:
            total_usd, cache_usd = estimate_cost_breakdown_usd(
                model_name,
                input_tokens=1_000_000,
                cache_read_tokens=1_000_000,
                cache_write_tokens=1_000_000,
                output_tokens=1_000_000,
            )
            self.assertAlmostEqual(cache_usd, exp_cache, places=4, msg=f"cache_usd mismatch for {model_name}")
            self.assertAlmostEqual(total_usd, exp_total, places=4, msg=f"total_usd mismatch for {model_name}")


if __name__ == "__main__":
    unittest.main()
