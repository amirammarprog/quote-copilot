"""Thin wrapper around the MCP client: structured results, errors and a call log."""

from __future__ import annotations

import os
import sys
import time
from contextlib import asynccontextmanager

from mcp import Client, StdioServerParameters


class ToolCallError(RuntimeError):
    pass


class McpTools:
    def __init__(self, client: Client):
        self.client = client

    async def call(self, name: str, args: dict) -> tuple[dict, dict]:
        """Call a tool. Returns (structured result, log entry). Raises ToolCallError."""
        start = time.perf_counter()
        result = await self.client.call_tool(name, args)
        entry = {
            "name": name,
            "args": args,
            "ok": not result.is_error,
            "ms": round((time.perf_counter() - start) * 1000, 1),
        }
        if result.is_error:
            text = " ".join(getattr(c, "text", "") for c in result.content)
            entry["error"] = text
            raise ToolCallError(text, entry)
        return result.structured_content or {}, entry


@asynccontextmanager
async def connect(server=None):
    """Connect to the MCP server.

    - `server` given (an MCPServer instance): in-process, used by tests and evals.
    - MCP_URL set: Streamable HTTP, used in docker compose.
    - otherwise: spawn `python -m quote_mcp.server` over stdio.
    """
    if server is not None:
        target = server
    elif os.environ.get("MCP_URL"):
        target = os.environ["MCP_URL"]
    else:
        target = StdioServerParameters(
            command=sys.executable, args=["-m", "quote_mcp.server"], env=dict(os.environ)
        )
    async with Client(target) as client:
        yield McpTools(client)
