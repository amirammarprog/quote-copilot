"""Controlled tool use by the LLM: map a material name the catalog does not know
(e.g. a trade name) to a catalog code.

The model may only call the read-only lookups in LLM_ALLOWED_TOOLS, at most `max_calls`
times, and every call is checked against the allowlist and the tool's JSON schema before it
runs. It never sees pricing or quote creation. If it cannot find a confident match, the graph
asks the customer instead.
"""

from __future__ import annotations

import json

from .llm import LLMClient, LLMError, _first_json_object
from .mcp_tools import McpTools, ToolCallError
from .schemas import Usage

PROMPT = """A customer asked for a material our catalog search did not recognise: {wording!r}.
Find the matching catalog material. You may call get_material with likely names or codes
(for example a trade name's generic polymer). Answer with JSON only:
{{"material_code": "<catalog code or null>", "reason": "<one sentence>"}}
Use null if no catalog material is a clear match. Never pick a material just because it is close."""


class MaterialResolver:
    def __init__(self, client: LLMClient, tools: McpTools, max_calls: int = 3):
        self.client, self.tools, self.max_calls = client, tools, max_calls

    async def _tool_specs(self) -> list[dict]:
        schema = (await self.tools.input_schemas())["get_material"]
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_material",
                    "description": "Look up a catalog material by code, name or alias.",
                    "parameters": schema,
                },
            }
        ]

    async def resolve(self, wording: str) -> tuple[str | None, list[dict], list[Usage]]:
        """Returns (catalog code or None, tool-call log, token usage)."""
        messages: list[dict] = [{"role": "user", "content": PROMPT.format(wording=wording)}]
        calls: list[dict] = []
        usage: list[Usage] = []
        tools = await self._tool_specs()
        try:
            for _ in range(self.max_calls + 1):
                msg, u = await self.client.chat(
                    messages, tools=tools if len(calls) < self.max_calls else None
                )
                usage.append(u)
                tool_calls = getattr(msg, "tool_calls", None) or []
                if not tool_calls:
                    return self._answer(msg.content or "", calls), calls, usage
                if len(calls) >= self.max_calls:
                    return None, calls, usage  # budget spent: the customer gets asked instead
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                            }
                            for tc in tool_calls
                        ],
                    }
                )
                for tc in tool_calls:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                        result, entry = await self.tools.call_for_llm(tc.function.name, args)
                        entry["result_code"] = result.get("code")
                        content = json.dumps({"code": result.get("code"), "name": result.get("name")})
                    except json.JSONDecodeError:
                        entry = {
                            "name": tc.function.name,
                            "ok": False,
                            "by": "llm",
                            "error": "arguments not JSON",
                        }
                        content = json.dumps({"error": entry["error"]})
                    except ToolCallError as e:
                        entry = e.args[1] if len(e.args) > 1 else {"name": tc.function.name, "ok": False}
                        entry = {**entry, "by": "llm"}
                        content = json.dumps({"error": str(e.args[0])})
                    calls.append(entry)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
        except LLMError:
            return None, calls, usage
        return None, calls, usage

    @staticmethod
    def _answer(text: str, calls: list[dict]) -> str | None:
        try:
            code = json.loads(_first_json_object(text)).get("material_code")
        except (json.JSONDecodeError, AttributeError):
            return None
        # Only accept a code that a successful get_material call actually returned.
        confirmed = {c.get("result_code") for c in calls if c.get("ok")}
        return code if code in confirmed else None


def resolver_for(extractor, tools: McpTools) -> MaterialResolver | None:
    """A resolver sharing the extractor's LLM client, or None when extraction is rule-based."""
    client = getattr(extractor, "client", None)
    return MaterialResolver(client, tools) if isinstance(client, LLMClient) else None
