from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_usage_monitor.models import UsageBucket, UsageGroup

CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"


def _parse_unix_ts(ts: int | float | None) -> datetime | None:
    if not ts or ts <= 0:
        return None
    try:
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
        return dt if dt.year > 1970 else None
    except (ValueError, OSError, OverflowError):
        return None


def parse_codex_payload(payload: dict[str, Any]) -> UsageGroup:
    raw_plan = payload.get("plan_type")
    plan_label = str(raw_plan).capitalize() if raw_plan else "Plus"
    rate_limit = payload.get("rate_limit") or {}
    buckets: list[UsageBucket] = []

    primary = rate_limit.get("primary_window")
    if isinstance(primary, dict):
        buckets.append(
            UsageBucket(
                window="5h",
                label="5h Limit",
                used_percent=float(primary.get("used_percent") or 0.0),
                reset_at=_parse_unix_ts(primary.get("reset_at")),
            )
        )

    secondary = rate_limit.get("secondary_window")
    if isinstance(secondary, dict):
        buckets.append(
            UsageBucket(
                window="weekly",
                label="Weekly",
                used_percent=float(secondary.get("used_percent") or 0.0),
                reset_at=_parse_unix_ts(secondary.get("reset_at")),
            )
        )

    extras: dict[str, Any] = {}

    credits = payload.get("credits")
    reset_credits = payload.get("rate_limit_reset_credits")
    if isinstance(credits, dict):
        extras["credits"] = {
            "has_credits": bool(credits.get("has_credits")),
            "unlimited": bool(credits.get("unlimited")),
            "balance": str(credits.get("balance") if credits.get("balance") is not None else "0"),
            "overage_limit_reached": bool(credits.get("overage_limit_reached")),
            "reset_credits_available": int(
                (reset_credits or {}).get("available_count") or 0
            )
            if isinstance(reset_credits, dict)
            else 0,
        }

    spend_control = payload.get("spend_control")
    if isinstance(spend_control, dict):
        extras["spend_control"] = {
            "reached": bool(spend_control.get("reached")),
            "individual_limit": spend_control.get("individual_limit"),
        }

    code_review = payload.get("code_review_rate_limit")
    if isinstance(code_review, dict):
        extras["code_review_rate_limit"] = code_review

    return UsageGroup(
        provider="codex",
        group_id="codex",
        name=f"GPT ({plan_label} / Codex)",
        plan=plan_label,
        buckets=buckets,
        extras=extras,
    )


def fetch_codex_usage(
    auth_path: Path | None = None,
    timeout: float = 10.0,
) -> list[UsageGroup]:
    path = auth_path or (Path.home() / ".codex" / "auth.json")
    if not path.exists():
        return [
            UsageGroup(
                provider="codex",
                group_id="codex",
                name="GPT (Codex)",
                error="인증 파일 없음 (~/.codex/auth.json) — codex를 실행해 로그인해주세요",
            )
        ]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [
            UsageGroup(
                provider="codex",
                group_id="codex",
                name="GPT (Codex)",
                error=f"인증 파일 읽기 실패: {exc}",
            )
        ]

    tokens = data.get("tokens", {}) if isinstance(data, dict) else {}
    access_token = tokens.get("access_token") if isinstance(tokens, dict) else None
    account_id = tokens.get("account_id") if isinstance(tokens, dict) else None
    if not access_token:
        return [
            UsageGroup(
                provider="codex",
                group_id="codex",
                name="GPT (Codex)",
                error="OAuth 토큰 없음 — codex를 실행해 로그인해주세요",
            )
        ]

    headers = {
        "Authorization": f"Bearer {access_token}",
        "User-Agent": "codex-cli",
        "Accept": "application/json",
    }
    if account_id:
        headers["ChatGPT-Account-Id"] = str(account_id)

    req = urllib.request.Request(CODEX_USAGE_URL, headers=headers)

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return [parse_codex_payload(payload)]
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            msg = "인증 만료 — codex를 한 번 실행해 토큰을 갱신해주세요"
        else:
            msg = f"API 오류 (HTTP {exc.code})"
        return [
            UsageGroup(
                provider="codex",
                group_id="codex",
                name="GPT (Codex)",
                error=msg,
            )
        ]
    except Exception as exc:
        return [
            UsageGroup(
                provider="codex",
                group_id="codex",
                name="GPT (Codex)",
                error=f"조회 실패: {exc}",
            )
        ]
