from __future__ import annotations

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_usage_monitor.models import UsageBucket, UsageGroup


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


def _bucket_sort_key(bucket: UsageBucket) -> int:
    order = {"5h": 0, "weekly": 1}
    return order.get(bucket.window, 99)


def _window_label(window: str, fallback: str) -> str:
    if window == "5h":
        return "5h Limit"
    if window == "weekly":
        return "Weekly"
    return fallback


def _slugify_group(name: str) -> str:
    lower = name.lower()
    if "gemini" in lower:
        return "antigravity-gemini"
    if "claude" in lower or "gpt" in lower:
        return "antigravity-3p"
    slug = "".join(ch if ch.isalnum() else "-" for ch in lower).strip("-")
    return f"antigravity-{slug or 'group'}"


def parse_antigravity_credits_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    command = payload.get("command")
    if not isinstance(command, dict):
        return None
    data = command.get("data")
    if not isinstance(data, dict):
        return None
    remaining = data.get("remaining_credits")
    if remaining is None:
        return None
    result: dict[str, Any] = {
        "remaining_credits": int(remaining) if float(remaining).is_integer() else float(remaining),
    }
    if data.get("upgrade_uri"):
        result["upgrade_uri"] = str(data["upgrade_uri"])
    return result


def parse_antigravity_payload(
    payload: dict[str, Any],
    credits: dict[str, Any] | None = None,
) -> list[UsageGroup]:
    command = payload.get("command") or {}
    data = command.get("data") or {}
    raw_groups = data.get("groups") or []

    groups: list[UsageGroup] = []
    for raw_group in raw_groups:
        if not isinstance(raw_group, dict):
            continue
        group_name = str(raw_group.get("name") or "Models")
        buckets: list[UsageBucket] = []

        for raw_bucket in raw_group.get("buckets") or []:
            if not isinstance(raw_bucket, dict):
                continue
            window = str(raw_bucket.get("window") or "unknown")
            remaining_fraction = raw_bucket.get("remaining_fraction")
            if remaining_fraction is None:
                used_percent = 0.0
            else:
                used_percent = max(0.0, min(100.0, (1.0 - float(remaining_fraction)) * 100.0))

            buckets.append(
                UsageBucket(
                    window=window,
                    label=_window_label(window, str(raw_bucket.get("name") or window)),
                    used_percent=used_percent,
                    reset_at=_parse_iso_dt(raw_bucket.get("reset_time")),
                )
            )

        buckets.sort(key=_bucket_sort_key)
        groups.append(
            UsageGroup(
                provider="antigravity",
                group_id=_slugify_group(group_name),
                name=f"Antigravity — {group_name}",
                plan="Google AI Pro",
                buckets=buckets,
            )
        )

    if not groups:
        return [
            UsageGroup(
                provider="antigravity",
                group_id="antigravity",
                name="Antigravity",
                error="사용량 데이터를 찾을 수 없습니다",
            )
        ]
    if credits is not None:
        groups[-1].extras["credits"] = credits
    return groups


def _find_agy_binary() -> str | None:
    found = shutil.which("agy")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "agy"
    if local_bin.exists():
        return str(local_bin)
    return None


def _fetch_agy_credits(agy_bin: str, timeout: float) -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            [agy_bin, "-p", "/credits", "--output-format", "json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        payload = json.loads(proc.stdout)
        return parse_antigravity_credits_payload(payload)
    except Exception:
        return None


def fetch_antigravity_usage(timeout: float = 15.0) -> list[UsageGroup]:
    agy_bin = _find_agy_binary()
    if not agy_bin:
        return [
            UsageGroup(
                provider="antigravity",
                group_id="antigravity",
                name="Antigravity",
                error="agy CLI를 찾을 수 없습니다 — Antigravity CLI를 설치해주세요",
            )
        ]

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            usage_fut = executor.submit(
                subprocess.run,
                [agy_bin, "usage", "--json"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            credits_fut = executor.submit(_fetch_agy_credits, agy_bin, timeout)
            proc = usage_fut.result()
            credits = credits_fut.result()
    except subprocess.TimeoutExpired:
        return [
            UsageGroup(
                provider="antigravity",
                group_id="antigravity",
                name="Antigravity",
                error="조회 시간 초과 (agy usage --json)",
            )
        ]
    except OSError as exc:
        return [
            UsageGroup(
                provider="antigravity",
                group_id="antigravity",
                name="Antigravity",
                error=f"agy 실행 실패: {exc}",
            )
        ]

    if proc.returncode != 0:
        err_line = (proc.stderr or proc.stdout or "").strip().splitlines()
        detail = err_line[-1] if err_line else f"exit code {proc.returncode}"
        return [
            UsageGroup(
                provider="antigravity",
                group_id="antigravity",
                name="Antigravity",
                error=f"조회 실패 ({detail}) — agy 로그인 상태를 확인해주세요",
            )
        ]

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return [
            UsageGroup(
                provider="antigravity",
                group_id="antigravity",
                name="Antigravity",
                error=f"JSON 파싱 실패: {exc}",
            )
        ]

    return parse_antigravity_payload(payload, credits=credits)
