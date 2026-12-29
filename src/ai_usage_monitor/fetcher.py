from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from ai_usage_monitor.history import HISTORY_FILE_NAME, append_samples, load_history
from ai_usage_monitor.local_stats import collect_local_usage_stats
from ai_usage_monitor.models import UsageGroup, UsageReport
from ai_usage_monitor.providers import (
    fetch_antigravity_usage,
    fetch_claude_usage,
    fetch_codex_usage,
)
from ai_usage_monitor.providers.claude import has_claude_credentials

DEFAULT_CACHE_TTL_SECONDS = 60.0

PROVIDER_ORDER: tuple[str, ...] = ("claude", "codex", "antigravity")

PROVIDER_ALIASES: dict[str, str] = {
    "claude": "claude",
    "codex": "codex",
    "gpt": "codex",
    "openai": "codex",
    "antigravity": "antigravity",
    "agy": "antigravity",
    "gemini": "antigravity",
}

_FETCHERS: dict[str, Callable[[], list[UsageGroup]]] = {
    "claude": fetch_claude_usage,
    "codex": fetch_codex_usage,
    "antigravity": fetch_antigravity_usage,
}


def default_report_cache_path() -> Path:
    return Path.home() / ".cache" / "ai-usage-monitor" / "usage_cache.json"


def _load_report_cache(cache_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_report_cache(cache_path: Path, data: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def is_provider_available(provider: str, home_dir: Path | None = None) -> bool:
    home = home_dir or Path.home()
    if provider == "claude":
        return has_claude_credentials(home_dir=home_dir)
    if provider == "codex":
        return (home / ".codex" / "auth.json").exists()
    if provider == "antigravity":
        return bool(shutil.which("agy") or (home / ".local" / "bin" / "agy").exists())
    return False


def detect_available_providers(home_dir: Path | None = None) -> list[str]:
    return [p for p in PROVIDER_ORDER if is_provider_available(p, home_dir=home_dir)]


def normalize_providers(providers: Sequence[str] | None) -> list[str]:
    if not providers:
        return list(PROVIDER_ORDER)

    selected: list[str] = []
    for raw in providers:
        key = PROVIDER_ALIASES.get(raw.strip().lower())
        if key is None:
            valid = ", ".join(sorted(PROVIDER_ALIASES.keys()))
            raise ValueError(f"Unknown provider '{raw}'. Supported: {valid}")
        if key not in selected:
            selected.append(key)
    return selected


def load_cached_usage_report(
    providers: Sequence[str] | None = None,
    cache_ttl: float = DEFAULT_CACHE_TTL_SECONDS,
    cache_path: Path | None = None,
    include_local_stats: bool = True,
    local_stats_cache_path: Path | None = None,
    home_dir: Path | None = None,
) -> tuple[UsageReport, bool]:
    """Load the latest on-disk cached groups without any network/CLI calls.

    Returns (report, needs_refresh). Even expired cache entries are included so
    watch mode can render immediately while a background refresh runs.
    """
    if providers:
        targets = normalize_providers(providers)
    else:
        targets = detect_available_providers(home_dir=home_dir)

    c_path = cache_path or default_report_cache_path()
    now_ts = time.time()
    now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)

    cache_data = _load_report_cache(c_path)
    cached_providers = cache_data.get("providers") if isinstance(cache_data.get("providers"), dict) else {}

    ordered_groups: list[UsageGroup] = []
    fresh_timestamps: list[float] = []
    any_timestamps: list[float] = []
    needs_refresh = False

    for key in targets:
        entry = cached_providers.get(key)
        if isinstance(entry, dict):
            entry_ts = float(entry.get("fetched_at") or 0.0)
            raw_groups = entry.get("groups")
            if isinstance(raw_groups, list) and raw_groups:
                ordered_groups.extend(UsageGroup.from_dict(g) for g in raw_groups if isinstance(g, dict))
                any_timestamps.append(entry_ts)
                if cache_ttl > 0 and (now_ts - entry_ts) < cache_ttl:
                    fresh_timestamps.append(entry_ts)
                    continue
        needs_refresh = True

    report_dt = (
        datetime.fromtimestamp(min(any_timestamps), tz=timezone.utc)
        if any_timestamps
        else now_dt
    )
    local_stats = (
        collect_local_usage_stats(targets, home_dir=home_dir, cache_path=local_stats_cache_path)
        if include_local_stats and targets
        else {}
    )
    return (
        UsageReport(
            fetched_at=report_dt,
            groups=ordered_groups,
            cached=bool(any_timestamps),
            local_stats=local_stats,
            usage_history=load_history(c_path.parent / HISTORY_FILE_NAME) if include_local_stats else [],
        ),
        needs_refresh and bool(targets),
    )


def fetch_usage_report(
    providers: Sequence[str] | None = None,
    cache_ttl: float = DEFAULT_CACHE_TTL_SECONDS,
    cache_path: Path | None = None,
    include_local_stats: bool = True,
    local_stats_cache_path: Path | None = None,
    home_dir: Path | None = None,
    on_provider_start: Callable[[list[str]], None] | None = None,
    on_provider_done: Callable[[str, list[UsageGroup], datetime], None] | None = None,
) -> UsageReport:
    if providers:
        targets = normalize_providers(providers)
    else:
        targets = detect_available_providers(home_dir=home_dir)
    c_path = cache_path or default_report_cache_path()
    now_ts = time.time()
    now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)

    cache_data = _load_report_cache(c_path) if cache_ttl > 0 else {}
    cached_providers = cache_data.get("providers") if isinstance(cache_data.get("providers"), dict) else {}

    results: dict[str, list[UsageGroup]] = {}
    to_fetch: list[str] = []
    cached_timestamps: list[float] = []

    for key in targets:
        entry = cached_providers.get(key) if cache_ttl > 0 else None
        if isinstance(entry, dict):
            entry_ts = float(entry.get("fetched_at") or 0.0)
            raw_groups = entry.get("groups")
            if isinstance(raw_groups, list) and raw_groups and (now_ts - entry_ts) < cache_ttl:
                results[key] = [UsageGroup.from_dict(g) for g in raw_groups if isinstance(g, dict)]
                cached_timestamps.append(entry_ts)
                continue
        to_fetch.append(key)

    if to_fetch:
        if on_provider_start is not None:
            on_provider_start(list(to_fetch))

        if len(to_fetch) == 1:
            key = to_fetch[0]
            try:
                results[key] = _FETCHERS[key]()
            except Exception as exc:
                results[key] = [
                    UsageGroup(
                        provider=key,
                        group_id=key,
                        name=key.capitalize(),
                        error=f"예상치 못한 오류: {exc}",
                    )
                ]
            if on_provider_done is not None:
                on_provider_done(key, results[key], datetime.now(timezone.utc))
        else:
            with ThreadPoolExecutor(max_workers=len(to_fetch)) as executor:
                future_to_key = {executor.submit(_FETCHERS[key]): key for key in to_fetch}
                for fut in as_completed(future_to_key):
                    key = future_to_key[fut]
                    try:
                        results[key] = fut.result()
                    except Exception as exc:
                        results[key] = [
                            UsageGroup(
                                provider=key,
                                group_id=key,
                                name=key.capitalize(),
                                error=f"예상치 못한 오류: {exc}",
                            )
                        ]
                    if on_provider_done is not None:
                        on_provider_done(key, results[key], datetime.now(timezone.utc))

        # Update cache with newly fetched providers that succeeded (no hard error)
        updated_cache = _load_report_cache(c_path)
        stored = updated_cache.get("providers")
        if not isinstance(stored, dict):
            stored = {}
        for key in to_fetch:
            groups_for_key = results.get(key, [])
            if groups_for_key and all(g.error is None for g in groups_for_key):
                stored[key] = {
                    "fetched_at": now_ts,
                    "groups": [g.to_dict(now_dt) for g in groups_for_key],
                }
        updated_cache["providers"] = stored
        _save_report_cache(c_path, updated_cache)
        append_samples(
            c_path.parent / HISTORY_FILE_NAME,
            [g for key in to_fetch for g in results.get(key, [])],
            now_ts,
        )

    ordered_groups: list[UsageGroup] = []
    for key in targets:
        ordered_groups.extend(results.get(key, []))

    all_from_cache = (len(to_fetch) == 0) and bool(cached_timestamps)
    report_dt = (
        datetime.fromtimestamp(min(cached_timestamps), tz=timezone.utc)
        if all_from_cache
        else now_dt
    )

    local_stats = (
        collect_local_usage_stats(targets, home_dir=home_dir, cache_path=local_stats_cache_path)
        if include_local_stats and targets
        else {}
    )

    return UsageReport(
        fetched_at=report_dt,
        groups=ordered_groups,
        cached=all_from_cache,
        local_stats=local_stats,
        usage_history=load_history(c_path.parent / HISTORY_FILE_NAME) if include_local_stats else [],
    )
