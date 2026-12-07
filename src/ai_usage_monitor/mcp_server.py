from __future__ import annotations

from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - fallback for mcp<2
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from ai_usage_monitor.fetcher import fetch_usage_report

mcp = _MCPServer(
    name="ai-usage-monitor",
    instructions=(
        "Provides live 5-hour and weekly usage percentages, reset times, extra usage/credits, "
        "breakdown info, and local CLI token/cost statistics for the user's Claude Pro (Claude Code), "
        "GPT Plus (Codex), and Google AI Pro (Antigravity / Gemini) subscriptions."
    ),
)


@mcp.tool()
def get_ai_usage(provider: str | None = None) -> dict[str, Any]:
    """Fetch live AI subscription limits, extra usage/credits, and local CLI token statistics.

    Args:
        provider: Optional filter — 'claude', 'codex' (or 'gpt'), or 'antigravity' (or 'gemini').
                  Omit to fetch all registered AI plans at once.
    """
    providers = [provider] if provider else None
    report = fetch_usage_report(providers)
    return report.to_dict()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
