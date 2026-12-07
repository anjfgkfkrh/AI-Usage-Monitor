from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_usage_monitor.models import UsageBucket, UsageGroup

CLAUDE_USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
DEFAULT_429_COOLDOWN_SEC = 60


def default_claude_cache_path() -> Path:
    return Path.home() / ".cache" / "ai-usage-monitor" / "claude_usage.json"


def _load_cache(cache_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache_path: Path, data: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _parse_retry_after(headers: Any) -> int:
    if headers is None:
        return DEFAULT_429_COOLDOWN_SEC
    raw = headers.get("Retry-After")
    if raw:
        try:
            return max(15, min(600, int(float(raw))))
        except ValueError:
            pass
    return DEFAULT_429_COOLDOWN_SEC


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt if dt.year > 1970 else None
    except ValueError:
        return None


def parse_claude_payload(
    payload: dict[str, Any],
    plan: str | None = None,
    stale: bool = False,
    note: str | None = None,
) -> UsageGroup:
    plan_label = plan.capitalize() if plan else "Pro"
    buckets: list[UsageBucket] = []

    five_hour = payload.get("five_hour")
    if isinstance(five_hour, dict):
        used = five_hour.get("utilization_precise")
        if used is None:
            used = five_hour.get("utilization", 0.0)
        buckets.append(
            UsageBucket(
                window="5h",
                label="5h Limit",
                used_percent=float(used or 0.0),
                reset_at=_parse_iso_dt(five_hour.get("resets_at")),
            )
        )

    seven_day = payload.get("seven_day")
    if isinstance(seven_day, dict):
        used = seven_day.get("utilization_precise")
        if used is None:
            used = seven_day.get("utilization", 0.0)
        buckets.append(
            UsageBucket(
                window="weekly",
                label="Weekly",
                used_percent=float(used or 0.0),
                reset_at=_parse_iso_dt(seven_day.get("resets_at")),
            )
        )

    extras: dict[str, Any] = {}

    extra_usage = payload.get("extra_usage")
    spend = payload.get("spend")
    if isinstance(extra_usage, dict) or isinstance(spend, dict):
        eu = extra_usage if isinstance(extra_usage, dict) else {}
        sp = spend if isinstance(spend, dict) else {}
        used_obj = sp.get("used") if isinstance(sp.get("used"), dict) else {}
        used_minor = used_obj.get("amount_minor")
        exponent = int(used_obj.get("exponent") or 2)
        used_amount = (
            round(float(used_minor) / (10**exponent), exponent)
            if isinstance(used_minor, (int, float))
            else (
                float(eu.get("used_credits"))
                if isinstance(eu.get("used_credits"), (int, float))
                else 0.0
            )
        )
        currency = str(used_obj.get("currency") or eu.get("currency") or "USD")
        limit_amount = eu.get("monthly_limit")
        if limit_amount is None and isinstance(sp.get("limit"), dict):
            lim_minor = sp["limit"].get("amount_minor")
            lim_exp = int(sp["limit"].get("exponent") or exponent)
            if isinstance(lim_minor, (int, float)):
                limit_amount = round(float(lim_minor) / (10**lim_exp), lim_exp)
        extras["extra_usage"] = {
            "enabled": bool(eu.get("is_enabled") or sp.get("enabled")),
            "used_amount": used_amount,
            "limit_amount": limit_amount,
            "currency": currency,
            "spend_limit_reached": bool(eu.get("spend_limit_reached")),
        }

    additional_limits: dict[str, dict[str, Any]] = {}
    for key, label in (
        ("seven_day_opus", "Weekly Opus"),
        ("seven_day_sonnet", "Weekly Sonnet"),
        ("seven_day_oauth_apps", "Weekly OAuth Apps"),
        ("seven_day_cowork", "Weekly Cowork"),
    ):
        item = payload.get(key)
        if isinstance(item, dict):
            used = item.get("utilization_precise")
            if used is None:
                used = item.get("utilization")
            if used is not None:
                additional_limits[key] = {
                    "label": label,
                    "used_percent": round(float(used), 1),
                    "resets_at": item.get("resets_at"),
                }
    if additional_limits:
        extras["additional_limits"] = additional_limits

    return UsageGroup(
        provider="claude",
        group_id="claude",
        name=f"Claude ({plan_label})",
        plan=plan_label,
        buckets=buckets,
        stale=stale,
        note=note,
        extras=extras,
    )


def _format_cached_age(fetched_at: float, now: float) -> str:
    age = max(0, int(now - fetched_at))
    if age < 60:
        return f"{age}s 전"
    return f"{age // 60}m 전"


def fetch_claude_usage(
    credentials_path: Path | None = None,
    cache_path: Path | None = None,
    min_cache_seconds: float = 0.0,
    timeout: float = 10.0,
) -> list[UsageGroup]:
    cred_path = credentials_path or (Path.home() / ".claude" / ".credentials.json")
    c_path = cache_path or default_claude_cache_path()
    now = time.time()

    if not cred_path.exists():
        return [
            UsageGroup(
                provider="claude",
                group_id="claude",
                name="Claude",
                error="인증 파일 없음 (~/.claude/.credentials.json) — claude를 실행해 로그인해주세요",
            )
        ]

    try:
        data = json.loads(cred_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [
            UsageGroup(
                provider="claude",
                group_id="claude",
                name="Claude",
                error=f"인증 파일 읽기 실패: {exc}",
            )
        ]

    oauth = data.get("claudeAiOauth", {}) if isinstance(data, dict) else {}
    token = oauth.get("accessToken")
    plan = oauth.get("subscriptionType")
    if not token:
        return [
            UsageGroup(
                provider="claude",
                group_id="claude",
                name="Claude",
                error="OAuth 토큰 없음 — claude를 실행해 로그인해주세요",
            )
        ]

    cache = _load_cache(c_path)
    cached_payload = cache.get("payload") if isinstance(cache.get("payload"), dict) else None
    cached_at = float(cache.get("fetched_at") or 0.0)
    retry_after_until = float(cache.get("retry_after_until") or 0.0)

    # Respect active 429 cooldown to avoid repeatedly hammering Anthropic's endpoint
    if cached_payload is not None and now < retry_after_until:
        wait_left = max(1, int(retry_after_until - now))
        return [
            parse_claude_payload(
                cached_payload,
                plan=cache.get("plan") or plan,
                stale=True,
                note=f"캐시 ({_format_cached_age(cached_at, now)}) · 429 대기 {wait_left}s",
            )
        ]

    # Reuse recent cache during short watch intervals (e.g. 10s / 30s)
    if (
        cached_payload is not None
        and min_cache_seconds > 0
        and (now - cached_at) < min_cache_seconds
    ):
        return [
            parse_claude_payload(
                cached_payload,
                plan=cache.get("plan") or plan,
                stale=False,
                note=f"캐시 ({_format_cached_age(cached_at, now)})",
            )
        ]

    req = urllib.request.Request(
        CLAUDE_USAGE_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "anthropic-beta": "oauth-2025-04-20",
            "User-Agent": "claude-code/2.0",
            "Accept": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        _save_cache(
            c_path,
            {
                "fetched_at": now,
                "retry_after_until": 0.0,
                "plan": plan,
                "payload": payload,
            },
        )
        return [parse_claude_payload(payload, plan=plan)]
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            cooldown = _parse_retry_after(exc.headers)
            cache["retry_after_until"] = now + cooldown
            _save_cache(c_path, cache)
            if cached_payload is not None:
                return [
                    parse_claude_payload(
                        cached_payload,
                        plan=cache.get("plan") or plan,
                        stale=True,
                        note=f"캐시 ({_format_cached_age(cached_at, now)}) · HTTP 429 ({cooldown}s 후 재시도)",
                    )
                ]
            msg = f"요청 제한 (HTTP 429) — {cooldown}초 후 다시 시도해주세요"
        elif exc.code in (401, 403):
            msg = "인증 만료 — claude를 한 번 실행해 토큰을 갱신해주세요"
        else:
            msg = f"API 오류 (HTTP {exc.code})"
        return [
            UsageGroup(
                provider="claude",
                group_id="claude",
                name="Claude",
                plan=plan,
                error=msg,
            )
        ]
    except Exception as exc:
        if cached_payload is not None:
            return [
                parse_claude_payload(
                    cached_payload,
                    plan=cache.get("plan") or plan,
                    stale=True,
                    note=f"캐시 ({_format_cached_age(cached_at, now)}) · 연결 오류",
                )
            ]
        return [
            UsageGroup(
                provider="claude",
                group_id="claude",
                name="Claude",
                plan=plan,
                error=f"조회 실패: {exc}",
            )
        ]
