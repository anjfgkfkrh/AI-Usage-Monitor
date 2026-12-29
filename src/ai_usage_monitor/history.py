"""Append-only history of subscription used-percent samples, for the percent graph."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ai_usage_monitor.models import UsageGroup

HISTORY_FILE_NAME = "usage_history.jsonl"
MAX_AGE_SECONDS = 90 * 86400
FULL_DETAIL_SECONDS = 2 * 86400  # older samples are thinned to one per hour per group
COMPACT_BYTES = 5_000_000


@dataclass
class Sample:
    ts: int
    provider: str
    group_id: str
    name: str
    buckets: dict[str, tuple[float, int | None]]  # window -> (used_percent, reset_epoch)

    def to_line(self) -> str:
        data = {"t": self.ts, "p": self.provider, "g": self.group_id, "n": self.name, "b": self.buckets}
        return json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"


def _parse_line(line: str) -> Sample | None:
    try:
        data = json.loads(line)
        buckets = {
            str(window): (float(value[0]), None if value[1] is None else int(value[1]))
            for window, value in data["b"].items()
        }
        return Sample(int(data["t"]), str(data["p"]), str(data["g"]), str(data["n"]), buckets)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None


def load_history(path: Path) -> list[Sample]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    samples = [s for s in map(_parse_line, text.splitlines()) if s is not None]
    samples.sort(key=lambda s: s.ts)
    return samples


def _compact(path: Path, now_ts: int) -> None:
    kept: dict[tuple[str, int], Sample] = {}
    for sample in load_history(path):
        age = now_ts - sample.ts
        if age > MAX_AGE_SECONDS:
            continue
        slot = sample.ts if age <= FULL_DETAIL_SECONDS else sample.ts // 3600 * 3600
        kept[(sample.group_id, slot)] = sample
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(s.to_line() for s in kept.values()), encoding="utf-8")
    os.replace(tmp, path)


def append_samples(path: Path, groups: Sequence[UsageGroup], now_ts: float) -> None:
    """Record freshly fetched groups. Errored or stale (cached fallback) groups are skipped."""
    lines = [
        Sample(
            int(now_ts),
            group.provider,
            group.group_id,
            group.name,
            {
                b.window: (
                    round(max(0.0, min(100.0, b.used_percent)), 1),
                    int(b.reset_at.timestamp()) if b.reset_at else None,
                )
                for b in group.buckets
            },
        ).to_line()
        for group in groups
        if group.buckets and group.error is None and not group.stale
    ]
    if not lines:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write("".join(lines))
        if path.stat().st_size > COMPACT_BYTES:
            _compact(path, int(now_ts))
    except OSError:
        pass
