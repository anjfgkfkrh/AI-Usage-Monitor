from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _format_local_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone().isoformat(timespec="seconds")


def _resets_in_seconds(dt: datetime | None, now: datetime) -> int | None:
    if dt is None:
        return None
    delta = int((dt - now).total_seconds())
    return max(0, delta)


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


@dataclass
class UsageBucket:
    window: str  # "5h" | "weekly"
    label: str
    used_percent: float
    reset_at: datetime | None = None

    def to_dict(self, now: datetime) -> dict[str, Any]:
        used = round(max(0.0, min(100.0, self.used_percent)), 1)
        remaining = round(max(0.0, 100.0 - used), 1)
        return {
            "window": self.window,
            "label": self.label,
            "used_percent": used,
            "remaining_percent": remaining,
            "reset_at_utc": self.reset_at.astimezone(timezone.utc).isoformat(timespec="seconds")
            if self.reset_at
            else None,
            "reset_at_local": _format_local_iso(self.reset_at),
            "resets_in_seconds": _resets_in_seconds(self.reset_at, now),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UsageBucket:
        return cls(
            window=str(data.get("window") or "unknown"),
            label=str(data.get("label") or ""),
            used_percent=float(data.get("used_percent") or 0.0),
            reset_at=_parse_iso_utc(data.get("reset_at_utc")),
        )


@dataclass
class UsageGroup:
    provider: str  # "claude" | "codex" | "antigravity"
    group_id: str
    name: str
    plan: str | None = None
    buckets: list[UsageBucket] = field(default_factory=list)
    error: str | None = None
    stale: bool = False
    note: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, now: datetime) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "group_id": self.group_id,
            "name": self.name,
            "plan": self.plan,
            "status": "error" if self.error else ("stale" if self.stale else "ok"),
            "stale": self.stale,
            "note": self.note,
            "error": self.error,
            "buckets": [b.to_dict(now) for b in self.buckets],
            "extras": self.extras,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UsageGroup:
        raw_buckets = data.get("buckets") or []
        raw_extras = data.get("extras")
        return cls(
            provider=str(data.get("provider") or ""),
            group_id=str(data.get("group_id") or ""),
            name=str(data.get("name") or ""),
            plan=data.get("plan"),
            buckets=[UsageBucket.from_dict(b) for b in raw_buckets if isinstance(b, dict)],
            error=data.get("error"),
            stale=bool(data.get("stale", False)),
            note=data.get("note"),
            extras=dict(raw_extras) if isinstance(raw_extras, dict) else {},
        )


@dataclass
class TokenWindowStats:
    sessions: int = 0
    turns: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    web_searches: int = 0
    estimated_cost_usd: float = 0.0
    estimated_cache_cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
            + self.output_tokens
        )

    @property
    def cache_hit_rate(self) -> float:
        denom = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        if denom <= 0:
            return 0.0
        return round((self.cache_read_tokens / denom) * 100.0, 1)

    @property
    def cache_cost_share(self) -> float:
        if self.estimated_cost_usd <= 0:
            return 0.0
        return round((self.estimated_cache_cost_usd / self.estimated_cost_usd) * 100.0, 1)

    def add(self, other: TokenWindowStats) -> None:
        self.sessions += other.sessions
        self.turns += other.turns
        self.input_tokens += other.input_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.web_searches += other.web_searches
        self.estimated_cost_usd += other.estimated_cost_usd
        self.estimated_cache_cost_usd += other.estimated_cache_cost_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "sessions": self.sessions,
            "turns": self.turns,
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cache_hit_rate_percent": self.cache_hit_rate,
            "cache_cost_share_percent": self.cache_cost_share,
            "web_searches": self.web_searches,
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
            "estimated_cache_cost_usd": round(self.estimated_cache_cost_usd, 4),
        }


@dataclass
class ModelTokenSummary:
    model: str
    total_tokens: int = 0
    turns: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "total_tokens": self.total_tokens,
            "turns": self.turns,
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
        }


@dataclass
class ProviderLocalStats:
    provider: str
    label: str
    today: TokenWindowStats = field(default_factory=TokenWindowStats)
    last_7d: TokenWindowStats = field(default_factory=TokenWindowStats)
    all_time: TokenWindowStats = field(default_factory=TokenWindowStats)
    top_models_7d: list[ModelTokenSummary] = field(default_factory=list)
    recent_events: list[tuple[int, int, float]] = field(default_factory=list)  # (epoch_sec, total_tokens, cost_usd)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "label": self.label,
            "today": self.today.to_dict(),
            "last_7d": self.last_7d.to_dict(),
            "all_time": self.all_time.to_dict(),
            "top_models_7d": [m.to_dict() for m in self.top_models_7d],
        }


@dataclass
class UsageReport:
    fetched_at: datetime
    groups: list[UsageGroup]
    cached: bool = False
    local_stats: dict[str, ProviderLocalStats] = field(default_factory=dict)
    usage_history: list[Any] = field(default_factory=list)  # history.Sample; not part of to_dict()

    def to_dict(self) -> dict[str, Any]:
        total_today = TokenWindowStats()
        total_7d = TokenWindowStats()
        total_all = TokenWindowStats()
        for stats in self.local_stats.values():
            total_today.add(stats.today)
            total_7d.add(stats.last_7d)
            total_all.add(stats.all_time)

        data: dict[str, Any] = {
            "fetched_at_utc": self.fetched_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
            "fetched_at_local": _format_local_iso(self.fetched_at),
            "cached": self.cached,
            "groups": [g.to_dict(self.fetched_at) for g in self.groups],
        }
        if self.local_stats:
            data["local_usage"] = {
                "providers": {k: v.to_dict() for k, v in self.local_stats.items()},
                "total": {
                    "today": total_today.to_dict(),
                    "last_7d": total_7d.to_dict(),
                    "all_time": total_all.to_dict(),
                },
            }
        return data
