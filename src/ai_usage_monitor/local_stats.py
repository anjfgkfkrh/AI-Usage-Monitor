from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from ai_usage_monitor.models import (
    ModelTokenSummary,
    ProviderLocalStats,
    TokenWindowStats,
)
from ai_usage_monitor.providers.claude import claude_config_dir

CACHE_VERSION = 4
RECENT_EVENT_HORIZON_SECONDS = 120 * 86_400  # 120 days (supports wide terminals in 1d step mode)

PROVIDER_LABELS: dict[str, str] = {
    "claude": "Claude Code",
    "codex": "Codex CLI",
    "antigravity": "Antigravity",
}


def default_local_stats_cache_path() -> Path:
    return Path.home() / ".cache" / "ai-usage-monitor" / "local_stats_cache.json"


def _parse_epoch_and_local_date(ts: str | None, fallback_mtime: float) -> tuple[int, str]:
    if ts:
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp()), dt.astimezone().date().isoformat()
        except ValueError:
            pass
    dt = datetime.fromtimestamp(fallback_mtime, tz=timezone.utc)
    return int(dt.timestamp()), dt.astimezone().date().isoformat()


def _model_rates_per_million(model: str) -> tuple[float, float, float, float]:
    """Return estimated (input, cache_read, cache_write, output) USD per 1M tokens."""
    m = (model or "").lower().strip()
    if not m or m == "<synthetic>":
        return (0.0, 0.0, 0.0, 0.0)

    # Anthropic Claude (5.x generation & legacy 4.x)
    if "fable" in m:
        if "5-1" in m or "5.1" in m or "5-0" in m or "5.0" in m:
            return (10.0, 0.25, 12.5, 50.0)
        return (8.0, 0.2, 10.0, 40.0)
    if "opus" in m:
        if "opus-5" in m or "opus_5" in m or "opus 5" in m:
            return (4.0, 0.2, 5.0, 20.0)
        return (5.0, 0.5, 6.25, 25.0)
    if "sonnet" in m:
        if "sonnet-5" in m or "sonnet_5" in m or "sonnet 5" in m:
            return (2.0, 0.1, 2.5, 10.0)
        return (3.0, 0.3, 3.75, 15.0)
    if "haiku" in m:
        if "haiku-5" in m or "haiku_5" in m or "haiku 5" in m:
            return (0.1, 0.01, 0.125, 0.5)
        return (1.0, 0.1, 1.25, 5.0)

    # Google Gemini 4 (Carbon / Argon / Neon / Hydrogen) & Gemini 3 / 2.5
    # Checked before "mini" because "gemini" contains the substring "mini".
    if "carbon" in m or "argon" in m:
        return (4.0, 0.2, 4.0, 20.0)
    if "neon" in m:
        return (3.0, 0.15, 3.0, 15.0)
    if "hydrogen" in m:
        return (1.5, 0.075, 1.5, 7.5)
    if "gemini" in m or "flash" in m or "orchestrator" in m:
        if "flash-lite" in m or "lite" in m:
            return (0.25, 0.025, 0.25, 1.5)
        if "gemini-3" in m or "gemini_3" in m:
            if "flash" in m:
                return (1.5, 0.15, 1.5, 7.5)
            return (2.0, 0.2, 2.0, 12.0)
        if "flash" in m:
            return (0.3, 0.03, 0.3, 2.5)
        return (1.25, 0.125, 1.25, 10.0)

    # OpenAI GPT-6 family (Astra / Sol / Terra / Luna)
    if "astra" in m:
        return (8.0, 0.4, 8.0, 40.0)
    if "sol" in m and ("gpt" in m or "codex" in m or m.startswith("sol")):
        return (2.0, 0.1, 2.0, 10.0)
    if "terra" in m:
        return (1.0, 0.05, 1.0, 5.0)
    if "luna" in m:
        return (0.1, 0.01, 0.1, 0.5)

    # OpenAI GPT-5 / Codex / o-series
    if "nano" in m:
        return (0.2, 0.02, 0.2, 1.25)
    if "mini" in m or "spark" in m:
        return (0.75, 0.075, 0.75, 4.5)
    if "codex" in m:
        return (2.5, 0.25, 2.5, 20.0)
    if "gpt-5.4" in m or "gpt-5-4" in m:
        return (2.5, 0.25, 2.5, 15.0)
    if "gpt" in m or m.startswith("o1") or m.startswith("o3") or m.startswith("o4"):
        return (2.5, 0.25, 2.5, 10.0)

    # Generic fallback
    return (2.0, 0.2, 2.5, 10.0)


def estimate_cost_breakdown_usd(
    model: str,
    input_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    output_tokens: int,
) -> tuple[float, float]:
    """Return (total_cost_usd, cache_cost_usd) where cache_cost = cache_read + cache_write."""
    r_in, r_cr, r_cw, r_out = _model_rates_per_million(model)
    cache_cost = ((cache_read_tokens * r_cr) + (cache_write_tokens * r_cw)) / 1_000_000.0
    total_cost = cache_cost + ((input_tokens * r_in) + (output_tokens * r_out)) / 1_000_000.0
    return total_cost, cache_cost


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    output_tokens: int,
) -> float:
    total_cost, _ = estimate_cost_breakdown_usd(
        model, input_tokens, cache_read_tokens, cache_write_tokens, output_tokens
    )
    return total_cost


def _empty_bucket() -> dict[str, int]:
    return {
        "turns": 0,
        "input": 0,
        "cache_read": 0,
        "cache_write": 0,
        "output": 0,
        "reasoning": 0,
        "web_searches": 0,
    }


def _add_entry(
    days: dict[str, dict[str, dict[str, int]]],
    day_key: str,
    model: str,
    *,
    turns: int = 1,
    inp: int = 0,
    cache_read: int = 0,
    cache_write: int = 0,
    out: int = 0,
    reasoning: int = 0,
    web_searches: int = 0,
) -> None:
    day_models = days.setdefault(day_key, {})
    bucket = day_models.setdefault(model or "unknown", _empty_bucket())
    bucket["turns"] += turns
    bucket["input"] += max(0, inp)
    bucket["cache_read"] += max(0, cache_read)
    bucket["cache_write"] += max(0, cache_write)
    bucket["output"] += max(0, out)
    bucket["reasoning"] += max(0, reasoning)
    bucket["web_searches"] += max(0, web_searches)


def _record_event(
    events_by_sec: dict[int, list[Any]],
    ts_sec: int,
    model: str,
    inp: int,
    cache_read: int,
    cache_write: int,
    out: int,
) -> None:
    total_tokens = max(0, inp) + max(0, cache_read) + max(0, cache_write) + max(0, out)
    if total_tokens <= 0:
        return
    cost_usd = estimate_cost_usd(
        model,
        max(0, inp),
        max(0, cache_read),
        max(0, cache_write),
        max(0, out),
    )
    acc = events_by_sec.get(ts_sec)
    if acc is None:
        events_by_sec[ts_sec] = [total_tokens, cost_usd]
    else:
        acc[0] += total_tokens
        acc[1] += cost_usd


def _finalize_events(events_by_sec: dict[int, list[Any]]) -> list[list[Any]]:
    return [
        [ts_sec, vals[0], round(vals[1], 6)]
        for ts_sec, vals in sorted(events_by_sec.items())
    ]


def parse_claude_session_file(path: Path) -> tuple[dict[str, dict[str, dict[str, int]]], list[list[Any]]]:
    """Parse a Claude Code session JSONL file into ({day: {model: stats}}, [[ts, tokens, cost], ...])."""
    fallback_mtime = path.stat().st_mtime
    # Deduplicate streaming chunks by message.id, keeping the final/largest usage record
    seen_msgs: dict[str, tuple[int, str, str, int, int, int, int, int, int]] = {}
    anon_records: list[tuple[int, str, str, int, int, int, int, int, int]] = []

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}, []

    for line in text.splitlines():
        if '"usage"' not in line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("type") != "assistant":
            continue
        msg = obj.get("message")
        if not isinstance(msg, dict):
            continue
        usage = msg.get("usage")
        if not isinstance(usage, dict):
            continue

        ts_sec, day_key = _parse_epoch_and_local_date(obj.get("timestamp"), fallback_mtime)
        model = str(msg.get("model") or "claude")
        inp = int(usage.get("input_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_write = int(usage.get("cache_creation_input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        out_details = usage.get("output_tokens_details")
        reasoning = (
            int(out_details.get("thinking_tokens") or 0)
            if isinstance(out_details, dict)
            else 0
        )
        tool_use = usage.get("server_tool_use")
        web_searches = (
            int(tool_use.get("web_search_requests") or 0)
            if isinstance(tool_use, dict)
            else 0
        )

        record = (ts_sec, day_key, model, inp, cache_read, cache_write, out, reasoning, web_searches)
        msg_id = msg.get("id")
        if isinstance(msg_id, str) and msg_id:
            prev = seen_msgs.get(msg_id)
            if prev is None or (inp + cache_read + cache_write + out) >= (
                prev[3] + prev[4] + prev[5] + prev[6]
            ):
                seen_msgs[msg_id] = record
        else:
            anon_records.append(record)

    days: dict[str, dict[str, dict[str, int]]] = {}
    events_by_sec: dict[int, list[Any]] = {}
    for rec in list(seen_msgs.values()) + anon_records:
        ts_sec, day_key, model, inp, cache_read, cache_write, out, reasoning, web_searches = rec
        _add_entry(
            days,
            day_key,
            model,
            turns=1,
            inp=inp,
            cache_read=cache_read,
            cache_write=cache_write,
            out=out,
            reasoning=reasoning,
            web_searches=web_searches,
        )
        _record_event(events_by_sec, ts_sec, model, inp, cache_read, cache_write, out)
    return days, _finalize_events(events_by_sec)


def parse_codex_session_file(path: Path) -> tuple[dict[str, dict[str, dict[str, int]]], list[list[Any]]]:
    """Parse a Codex CLI session JSONL file into ({day: {model: stats}}, [[ts, tokens, cost], ...])."""
    fallback_mtime = path.stat().st_mtime
    days: dict[str, dict[str, dict[str, int]]] = {}
    events_by_sec: dict[int, list[Any]] = {}

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}, []

    current_model = "codex"
    prev_total_tuple: tuple[int, int, int, int, int] | None = None

    for line in text.splitlines():
        if '"token_count"' not in line and '"model"' not in line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            continue

        if isinstance(payload.get("model"), str) and payload["model"]:
            current_model = payload["model"]

        if payload.get("type") != "token_count":
            continue
        info = payload.get("info")
        if not isinstance(info, dict):
            continue

        total = info.get("total_token_usage")
        last = info.get("last_token_usage")
        if not isinstance(total, dict):
            continue

        t_in = int(total.get("input_tokens") or 0)
        t_cr = int(total.get("cached_input_tokens") or 0)
        t_cw = int(total.get("cache_write_input_tokens") or 0)
        t_out = int(total.get("output_tokens") or 0)
        t_reas = int(total.get("reasoning_output_tokens") or 0)
        cur_tuple = (t_in, t_cr, t_cw, t_out, t_reas)

        # Skip duplicate token_count emissions with identical cumulative totals
        if cur_tuple == prev_total_tuple:
            continue

        if prev_total_tuple is None:
            d_in, d_cr, d_cw, d_out, d_reas = cur_tuple
        elif (
            t_in >= prev_total_tuple[0]
            and t_out >= prev_total_tuple[3]
        ):
            d_in = t_in - prev_total_tuple[0]
            d_cr = max(0, t_cr - prev_total_tuple[1])
            d_cw = max(0, t_cw - prev_total_tuple[2])
            d_out = t_out - prev_total_tuple[3]
            d_reas = max(0, t_reas - prev_total_tuple[4])
        elif isinstance(last, dict):
            d_in = int(last.get("input_tokens") or 0)
            d_cr = int(last.get("cached_input_tokens") or 0)
            d_cw = int(last.get("cache_write_input_tokens") or 0)
            d_out = int(last.get("output_tokens") or 0)
            d_reas = int(last.get("reasoning_output_tokens") or 0)
        else:
            d_in, d_cr, d_cw, d_out, d_reas = 0, 0, 0, 0, 0

        prev_total_tuple = cur_tuple
        if d_in == 0 and d_out == 0 and d_cr == 0 and d_cw == 0:
            continue

        # Codex input_tokens includes cached_input_tokens
        uncached_in = max(0, d_in - d_cr - d_cw)
        ts_sec, day_key = _parse_epoch_and_local_date(obj.get("timestamp"), fallback_mtime)
        _add_entry(
            days,
            day_key,
            current_model,
            turns=1,
            inp=uncached_in,
            cache_read=d_cr,
            cache_write=d_cw,
            out=d_out,
            reasoning=d_reas,
        )
        _record_event(events_by_sec, ts_sec, current_model, uncached_in, d_cr, d_cw, d_out)

    return days, _finalize_events(events_by_sec)


def parse_antigravity_transcript_file(path: Path) -> tuple[dict[str, dict[str, dict[str, int]]], list[list[Any]]]:
    """Parse an Antigravity CLI transcript.jsonl file into ({day: {model: stats}}, [[ts, tokens, cost], ...])."""
    fallback_mtime = path.stat().st_mtime
    days: dict[str, dict[str, dict[str, int]]] = {}
    events_by_sec: dict[int, list[Any]] = {}

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}, []

    for line in text.splitlines():
        if '"PLANNER_RESPONSE"' not in line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("type") != "PLANNER_RESPONSE":
            continue

        inp = int(obj.get("input_tokens") or 0)
        cache_read = int(obj.get("cache_read_tokens") or 0)
        out = int(obj.get("output_tokens") or 0)
        if inp == 0 and cache_read == 0 and out == 0:
            continue

        ts_sec, day_key = _parse_epoch_and_local_date(obj.get("created_at"), fallback_mtime)
        model = str(obj.get("model") or "antigravity")
        _add_entry(
            days,
            day_key,
            model,
            turns=1,
            inp=inp,
            cache_read=cache_read,
            cache_write=0,
            out=out,
            reasoning=0,
        )
        _record_event(events_by_sec, ts_sec, model, inp, cache_read, 0, out)

    return days, _finalize_events(events_by_sec)


def _load_cache(cache_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("version") == CACHE_VERSION:
            files = data.get("files")
            if isinstance(files, dict):
                return files
    except Exception:
        pass
    return {}


def _save_cache(cache_path: Path, files: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": CACHE_VERSION, "files": files}
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _discover_files(provider: str, home: Path, *, explicit_home: bool = False) -> list[Path]:
    if provider == "claude":
        base = claude_config_dir(home if explicit_home else None) / "projects"
        return list(base.glob("*/*.jsonl")) if base.exists() else []
    if provider == "codex":
        base = home / ".codex" / "sessions"
        return list(base.rglob("*.jsonl")) if base.exists() else []
    if provider == "antigravity":
        base = home / ".gemini" / "antigravity-cli" / "brain"
        return list(base.glob("*/.system_generated/logs/transcript.jsonl")) if base.exists() else []
    return []


_PARSERS = {
    "claude": parse_claude_session_file,
    "codex": parse_codex_session_file,
    "antigravity": parse_antigravity_transcript_file,
}


def collect_local_usage_stats(
    providers: Sequence[str],
    *,
    home_dir: Path | None = None,
    cache_path: Path | None = None,
    today: date | None = None,
    now: datetime | None = None,
) -> dict[str, ProviderLocalStats]:
    home = home_dir or Path.home()
    c_path = cache_path or default_local_stats_cache_path()
    ref_now = now or datetime.now(timezone.utc)
    now_epoch = int(ref_now.timestamp())
    recent_cutoff = now_epoch - RECENT_EVENT_HORIZON_SECONDS
    ref_today = today or ref_now.astimezone().date()
    today_str = ref_today.isoformat()
    week_start_str = (ref_today - timedelta(days=6)).isoformat()

    cached_files = _load_cache(c_path)
    cache_dirty = False

    results: dict[str, ProviderLocalStats] = {}

    for provider in providers:
        parser = _PARSERS.get(provider)
        if parser is None:
            continue

        today_stats = TokenWindowStats()
        week_stats = TokenWindowStats()
        all_stats = TokenWindowStats()
        models_7d: dict[str, list[Any]] = defaultdict(lambda: [0, 0, 0.0])  # [tokens, turns, cost]
        recent_events: list[tuple[int, int, float]] = []

        for fpath in _discover_files(provider, home, explicit_home=home_dir is not None):
            try:
                st = fpath.stat()
            except OSError:
                continue

            key = str(fpath)
            cached_entry = cached_files.get(key)
            if (
                isinstance(cached_entry, dict)
                and cached_entry.get("mtime_ns") == st.st_mtime_ns
                and cached_entry.get("size") == st.st_size
                and isinstance(cached_entry.get("days"), dict)
                and isinstance(cached_entry.get("events"), list)
            ):
                days_data = cached_entry["days"]
                events_data = cached_entry["events"]
            else:
                days_data, events_data = parser(fpath)
                cached_files[key] = {
                    "mtime_ns": st.st_mtime_ns,
                    "size": st.st_size,
                    "days": days_data,
                    "events": events_data,
                }
                cache_dirty = True

            for ev in events_data:
                if isinstance(ev, list) and len(ev) >= 3:
                    ev_ts = int(ev[0])
                    if ev_ts >= recent_cutoff:
                        recent_events.append((ev_ts, int(ev[1]), float(ev[2])))

            if not days_data:
                continue

            in_today = False
            in_week = False
            in_all = False

            for day_key, models_map in days_data.items():
                if not isinstance(models_map, dict):
                    continue
                is_today = day_key == today_str
                is_week = week_start_str <= day_key <= today_str

                for model_name, raw in models_map.items():
                    if not isinstance(raw, dict):
                        continue
                    turns = int(raw.get("turns") or 0)
                    inp = int(raw.get("input") or 0)
                    cr = int(raw.get("cache_read") or 0)
                    cw = int(raw.get("cache_write") or 0)
                    out = int(raw.get("output") or 0)
                    reas = int(raw.get("reasoning") or 0)
                    ws = int(raw.get("web_searches") or 0)
                    if turns == 0 and inp == 0 and cr == 0 and cw == 0 and out == 0:
                        continue

                    cost, cache_cost = estimate_cost_breakdown_usd(model_name, inp, cr, cw, out)
                    in_all = True
                    all_stats.turns += turns
                    all_stats.input_tokens += inp
                    all_stats.cache_read_tokens += cr
                    all_stats.cache_write_tokens += cw
                    all_stats.output_tokens += out
                    all_stats.reasoning_tokens += reas
                    all_stats.web_searches += ws
                    all_stats.estimated_cost_usd += cost
                    all_stats.estimated_cache_cost_usd += cache_cost

                    if is_week:
                        in_week = True
                        week_stats.turns += turns
                        week_stats.input_tokens += inp
                        week_stats.cache_read_tokens += cr
                        week_stats.cache_write_tokens += cw
                        week_stats.output_tokens += out
                        week_stats.reasoning_tokens += reas
                        week_stats.web_searches += ws
                        week_stats.estimated_cost_usd += cost
                        week_stats.estimated_cache_cost_usd += cache_cost

                        m_acc = models_7d[model_name]
                        m_acc[0] += inp + cr + cw + out
                        m_acc[1] += turns
                        m_acc[2] += cost

                    if is_today:
                        in_today = True
                        today_stats.turns += turns
                        today_stats.input_tokens += inp
                        today_stats.cache_read_tokens += cr
                        today_stats.cache_write_tokens += cw
                        today_stats.output_tokens += out
                        today_stats.reasoning_tokens += reas
                        today_stats.web_searches += ws
                        today_stats.estimated_cost_usd += cost
                        today_stats.estimated_cache_cost_usd += cache_cost

            if in_all:
                all_stats.sessions += 1
            if in_week:
                week_stats.sessions += 1
            if in_today:
                today_stats.sessions += 1

        top_models = [
            ModelTokenSummary(
                model=m_name,
                total_tokens=vals[0],
                turns=vals[1],
                estimated_cost_usd=vals[2],
            )
            for m_name, vals in sorted(
                models_7d.items(), key=lambda kv: kv[1][0], reverse=True
            )[:3]
        ]

        recent_events.sort(key=lambda item: item[0])
        results[provider] = ProviderLocalStats(
            provider=provider,
            label=PROVIDER_LABELS.get(provider, provider.capitalize()),
            today=today_stats,
            last_7d=week_stats,
            all_time=all_stats,
            top_models_7d=top_models,
            recent_events=recent_events,
        )

    if cache_dirty:
        _save_cache(c_path, cached_files)

    return results
