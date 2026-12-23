from __future__ import annotations

from datetime import datetime
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - fallback for mcp<2
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from ai_usage_monitor.fetcher import fetch_usage_report
from ai_usage_monitor.models import UsageBucket, UsageGroup, UsageReport, _parse_iso_utc

mcp = _MCPServer(
    name="ai-usage-monitor",
    instructions="Live usage limits for the user's Claude, Codex, and Antigravity subscriptions.",
)


def _format_bucket(bucket: UsageBucket, now: datetime) -> str:
    used = round(max(0.0, min(100.0, bucket.used_percent)), 1)
    text = f"{bucket.window} {used:g}%"
    if bucket.reset_at is None:
        return text
    reset = bucket.reset_at.astimezone()
    fmt = "%H:%M" if reset.date() == now.date() else "%m/%d %H:%M"
    return f"{text} ({reset.strftime(fmt)})"


def _additional_buckets(extras: dict[str, Any]) -> list[UsageBucket]:
    return [
        UsageBucket(
            window=key.replace("seven_day_", "weekly_"),
            label=str(info.get("label") or key),
            used_percent=float(info.get("used_percent") or 0.0),
            reset_at=_parse_iso_utc(info.get("resets_at")),
        )
        for key, info in (extras.get("additional_limits") or {}).items()
    ]


def _extra_notes(extras: dict[str, Any]) -> list[str]:
    """Describe extra usage/credits only when enabled, available, or exhausted."""
    notes: list[str] = []

    extra_usage = extras.get("extra_usage") or {}
    if extra_usage.get("enabled"):
        limit = extra_usage.get("limit_amount")
        amount = f"{extra_usage.get('used_amount') or 0:g}"
        if limit is not None:
            amount += f"/{limit:g}"
        notes.append(f"추가 사용 {amount} {extra_usage.get('currency') or 'USD'}")
    if extra_usage.get("spend_limit_reached"):
        notes.append("추가 사용 한도 도달")

    credits = extras.get("credits") or {}
    if credits.get("unlimited"):
        notes.append("크레딧 무제한")
    elif credits.get("has_credits"):
        notes.append(f"크레딧 {credits.get('balance')}")
    elif credits.get("remaining_credits"):
        notes.append(f"크레딧 {credits['remaining_credits']}")
    if credits.get("reset_credits_available"):
        notes.append(f"리셋 크레딧 {credits['reset_credits_available']}")
    if credits.get("overage_limit_reached"):
        notes.append("크레딧 한도 도달")

    if (extras.get("spend_control") or {}).get("reached"):
        notes.append("지출 한도 도달")
    return notes


def _format_group(group: UsageGroup, now: datetime) -> str:
    parts: list[str] = []
    buckets = group.buckets + _additional_buckets(group.extras)
    if buckets:
        parts.append(", ".join(_format_bucket(b, now) for b in buckets))
    parts.extend(_extra_notes(group.extras))
    if group.error:
        parts.append(f"오류: {group.error}")
    elif group.note or group.stale:
        parts.append(group.note or "캐시")
    return f"{group.group_id}: {' | '.join(parts) or '데이터 없음'}"


def format_compact_report(report: UsageReport) -> str:
    """Render subscription limits as a few short lines to keep MCP responses token-cheap."""
    if not report.groups:
        return "조회 가능한 AI 서비스 없음"
    now = report.fetched_at.astimezone()
    header = f"사용률(초기화 시각, 로컬) · {now.strftime('%m/%d %H:%M')} 기준"
    return "\n".join([header, *(_format_group(g, now) for g in report.groups)])


# Structured output would send the same text twice (content + structuredContent).
@mcp.tool(structured_output=False)
def get_ai_usage(provider: str | None = None) -> str:
    """Get used % and reset times of AI subscription limits.

    provider: claude, codex, or antigravity. Omit for all.
    """
    report = fetch_usage_report([provider] if provider else None, include_local_stats=False)
    return format_compact_report(report)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
