"""Thin wrapper around the MCP client: structured results, errors, a call log, and the
policy that decides which tools an LLM may call."""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import asynccontextmanager

import jsonschema
from mcp import Client, StdioServerParameters

log = logging.getLogger("quote_agent.tools")

# Tools the LLM may call on its own: read-only lookups. Pricing (price_cut) and writes
# (create_quote) are only ever called by deterministic graph code, never by the model.
LLM_ALLOWED_TOOLS = frozenset({"get_material", "search_stock"})


class ToolCallError(RuntimeError):
    pass


class ToolPolicyError(ToolCallError):
    """The model asked for a tool it may not use, or sent arguments that break the schema."""


class McpTools:
    def __init__(self, client: Client):
        self.client = client
        self._schemas: dict[str, dict] | None = None

    async def input_schemas(self) -> dict[str, dict]:
        if self._schemas is None:
            result = await self.client.list_tools()
            self._schemas = {t.name: t.input_schema for t in result.tools}
        return self._schemas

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
        log.info("tool_call", extra={"tool": name, "ok": entry["ok"], "ms": entry["ms"]})
        if result.is_error:
            text = " ".join(getattr(c, "text", "") for c in result.content)
            entry["error"] = text
            raise ToolCallError(text, entry)
        return result.structured_content or {}, entry

    async def call_for_llm(self, name: str, args: dict, allowed=LLM_ALLOWED_TOOLS) -> tuple[dict, dict]:
        """Run a tool call proposed by the model, after checking the allowlist and the schema."""
        entry = {"name": name, "args": args, "ok": False, "by": "llm"}
        if name not in allowed:
            entry["error"] = f"tool {name!r} is not allowed for the model"
            raise ToolPolicyError(entry["error"], entry)
        schema = (await self.input_schemas()).get(name)
        try:
            jsonschema.validate(args, schema or {"type": "object"})
        except jsonschema.ValidationError as e:
            entry["error"] = f"invalid arguments for {name}: {e.message}"
            raise ToolPolicyError(entry["error"], entry) from e
        result, entry = await self.call(name, args)
        return result, {**entry, "by": "llm"}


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
