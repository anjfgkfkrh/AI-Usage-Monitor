from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_usage_monitor.models import UsageBucket, UsageGroup

CLAUDE_USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
CLAUDE_KEYCHAIN_SERVICE = "Claude Code-credentials"
DEFAULT_429_COOLDOWN_SEC = 60


def claude_config_dir(home_dir: Path | None = None) -> Path:
    if home_dir is not None:
        return home_dir / ".claude"
    env_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".claude"


def _keychain_service_names(home_dir: Path | None = None) -> list[str]:
    names: list[str] = []
    if home_dir is None:
        env_dir = os.environ.get("CLAUDE_CONFIG_DIR")
        if env_dir:
            cfg = Path(env_dir).expanduser()
            default_cfg = Path.home() / ".claude"
            try:
                resolved = cfg.resolve()
                default_resolved = default_cfg.resolve()
            except OSError:
                resolved, default_resolved = cfg, default_cfg
            if resolved != default_resolved:
                suffix = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
                names.append(f"{CLAUDE_KEYCHAIN_SERVICE}-{suffix}")
    names.append(CLAUDE_KEYCHAIN_SERVICE)
    return names


def _decode_keychain_payload(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass

    # macOS `security find-generic-password -w` can return hex-encoded bytes
    # when the stored value contains certain characters or exceeds a threshold.
    try:
        decoded = bytes.fromhex(text).decode("utf-8")
        data = json.loads(decoded)
        return data if isinstance(data, dict) else None
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _has_macos_keychain_credentials(timeout: float = 3.0) -> bool:
    if sys.platform != "darwin":
        return False
    for service in _keychain_service_names():
        try:
            proc = subprocess.run(
                ["security", "find-generic-password", "-s", service],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            return False
    return False


def _read_macos_keychain_credentials(timeout: float = 5.0) -> dict[str, Any] | None:
    if sys.platform != "darwin":
        return None
    for service in _keychain_service_names():
        try:
            proc = subprocess.run(
                ["security", "find-generic-password", "-s", service, "-w"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode == 0 and proc.stdout:
            parsed = _decode_keychain_payload(proc.stdout)
            if parsed is not None:
                return parsed
    return None


def has_claude_credentials(home_dir: Path | None = None) -> bool:
    cred_path = claude_config_dir(home_dir) / ".credentials.json"
    if cred_path.exists():
        return True
    if home_dir is None and _has_macos_keychain_credentials():
        return True
    return False


def _load_claude_credentials(
    credentials_path: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    cred_path = credentials_path or (claude_config_dir() / ".credentials.json")
    if cred_path.exists():
        try:
            data = json.loads(cred_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data, None
            return None, "인증 파일 형식이 올바르지 않습니다"
        except (OSError, json.JSONDecodeError) as exc:
            return None, f"인증 파일 읽기 실패: {exc}"

    if credentials_path is None and sys.platform == "darwin":
        keychain_data = _read_macos_keychain_credentials()
        if keychain_data is not None:
            return keychain_data, None
        return (
            None,
            "인증 정보 없음 (macOS Keychain / ~/.claude/.credentials.json) — claude를 실행해 로그인해주세요",
        )

    return None, "인증 파일 없음 (~/.claude/.credentials.json) — claude를 실행해 로그인해주세요"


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


def _extract_scoped_limit_identity(scope: Any) -> tuple[str, str] | None:
    if not isinstance(scope, dict):
        return None
    for key in ("model", "surface"):
        target = scope.get(key)
        raw_name: str | None = None
        if isinstance(target, dict):
            for field in ("display_name", "name", "id"):
                val = target.get(field)
                if isinstance(val, str) and val.strip():
                    raw_name = val.strip()
                    break
        elif isinstance(target, str) and target.strip():
            raw_name = target.strip()
        if raw_name:
            slug = "".join(ch if ch.isalnum() else "_" for ch in raw_name.lower()).strip("_")
            if slug:
                return slug, raw_name
    return None


def _format_scoped_weekly_label(display_name: str) -> str:
    clean = display_name.strip()
    if len(clean) <= 6:
        return f"{clean} 7d"
    return clean[:9]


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

    scoped_slugs: set[str] = set()
    limits = payload.get("limits")
    if isinstance(limits, list):
        for item in limits:
            if not isinstance(item, dict):
                continue
            kind = item.get("kind")
            scope = item.get("scope")
            if kind != "weekly_scoped" and not (item.get("group") == "weekly" and isinstance(scope, dict)):
                continue
            identity = _extract_scoped_limit_identity(scope)
            if identity is None:
                continue
            slug, display_name = identity
            if slug in scoped_slugs:
                continue
            used = item.get("percent_precise")
            if used is None:
                used = item.get("percent")
            if used is None:
                used = item.get("utilization_precise")
            if used is None:
                used = item.get("utilization")
            if used is None:
                continue
            scoped_slugs.add(slug)
            buckets.append(
                UsageBucket(
                    window=f"weekly_{slug}",
                    label=_format_scoped_weekly_label(display_name),
                    used_percent=float(used),
                    reset_at=_parse_iso_dt(item.get("resets_at")),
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
        if key.removeprefix("seven_day_") in scoped_slugs:
            continue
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
    c_path = cache_path or default_claude_cache_path()
    now = time.time()

    data, cred_error = _load_claude_credentials(credentials_path=credentials_path)
    if cred_error is not None or data is None:
        return [
            UsageGroup(
                provider="claude",
                group_id="claude",
                name="Claude",
                error=cred_error or "인증 정보를 읽을 수 없습니다",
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
