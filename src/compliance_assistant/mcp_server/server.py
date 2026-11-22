"""MCP server exposing the same tools the agents use, so any MCP client (Claude Desktop,
IDEs, other agents) can query regulations and the caller's policies.

The tenant comes from a JWT in `MCP_ACCESS_TOKEN` (same format as the REST API).

    compliance-mcp                 # stdio transport
    compliance-mcp --http 8765     # streamable HTTP transport
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from mcp.server.mcpserver import MCPServer

from compliance_assistant.container import get_container
from compliance_assistant.security import decode_token

mcp = MCPServer(
    name="compliance-assistant",
    instructions=(
        "Tools over EU financial regulation (DORA, MiCA) and the client's internal policies. "
        "Always cite provisions by their citation field. Output is not legal advice."
    ),
    version="0.1.0",
)


def _tenant() -> str:
    token = os.environ.get("MCP_ACCESS_TOKEN")
    if not token:
        raise PermissionError("Set MCP_ACCESS_TOKEN to a JWT issued by the API")
    return decode_token(get_container().settings, token).tenant_id


@mcp.tool()
def search_regulations(
    query: str, celex: str | None = None, top_k: int = 6
) -> list[dict[str, Any]]:
    """Hybrid (BM25 + vector, reranked) search over regulation provisions.
    `celex` optionally restricts to one act, e.g. 32022R2554 (DORA) or 32023R1114 (MiCA)."""
    return get_container().tools.search_regulations(
        query, tenant_id=_tenant(), celex=celex, top_k=min(top_k, 20)
    )


@mcp.tool()
def get_provision(celex: str, ref: str) -> dict[str, Any] | None:
    """Full text of a provision. `ref` is a paragraph ("art_19.4") or an article ("art_19")."""
    _tenant()
    return get_container().tools.get_provision(celex, ref)


@mcp.tool()
def list_obligations(celex: str, articles: list[str] | None = None) -> list[dict[str, Any]]:
    """Obligations from the registry (actor, action, deadline) for an act / articles."""
    _tenant()
    return get_container().tools.list_obligations(celex, articles)


@mcp.tool()
def search_client_policies(query: str, top_k: int = 4) -> list[dict[str, Any]]:
    """Search the caller's own internal policy sections (tenant-isolated)."""
    return get_container().tools.search_client_policies(
        query, tenant_id=_tenant(), top_k=min(top_k, 20)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", type=int, metavar="PORT", help="serve streamable HTTP")
    args = parser.parse_args()
    if args.http:
        import uvicorn

        uvicorn.run(mcp.streamable_http_app(), host="0.0.0.0", port=args.http)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
