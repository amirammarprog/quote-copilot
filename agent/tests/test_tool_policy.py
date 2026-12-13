"""The model may only call read-only tools, with arguments that match the tool's schema."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from quote_agent.llm import LLMClient, LLMConfig
from quote_agent.mcp_tools import LLM_ALLOWED_TOOLS, ToolPolicyError, connect
from quote_agent.resolver import MaterialResolver
from quote_mcp.db import get_engine
from quote_mcp.seed import seed
from quote_mcp.server import build_server


@asynccontextmanager
async def tools():
    engine = get_engine("sqlite:///:memory:")
    seed(engine)
    async with connect(build_server(engine)) as t:
        yield t


def test_allowlist_has_no_pricing_or_writes():
    assert LLM_ALLOWED_TOOLS == {"get_material", "search_stock"}


@pytest.mark.parametrize("name", ["price_cut", "create_quote", "drop_tables"])
async def test_disallowed_tools_are_refused(name):
    async with tools() as t:
        with pytest.raises(ToolPolicyError, match="not allowed"):
            await t.call_for_llm(name, {})


async def test_arguments_are_checked_against_the_schema():
    async with tools() as t:
        with pytest.raises(ToolPolicyError, match="invalid arguments"):
            await t.call_for_llm("get_material", {"query": 42})
        with pytest.raises(ToolPolicyError, match="invalid arguments"):
            await t.call_for_llm("search_stock", {"material": "PE-HD"})  # required fields missing
        result, entry = await t.call_for_llm("get_material", {"query": "acetal"})
        assert result["code"] == "POM-C" and entry["by"] == "llm"


def tool_call(name, args, call_id="c1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class ScriptedChat:
    def __init__(self, *messages):
        self.messages = list(messages)
        self.seen_tools = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.seen_tools.append([t["function"]["name"] for t in kwargs.get("tools", [])])
        msg = self.messages.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def resolver_with(t, *messages):
    config = LLMConfig(provider="groq", model="m", base_url=None, api_key="k")
    fake = ScriptedChat(*messages)
    return MaterialResolver(LLMClient(config, client=fake), t), fake


async def test_resolver_accepts_only_a_code_a_lookup_returned():
    async with tools() as t:
        resolver, fake = resolver_with(
            t,
            SimpleNamespace(content="", tool_calls=[tool_call("get_material", {"query": "acetal"})]),
            SimpleNamespace(
                content='{"material_code": "POM-C", "reason": "Delrin is acetal"}', tool_calls=None
            ),
        )
        code, calls, usage = await resolver.resolve("Delrin")
        assert code == "POM-C"
        assert [c["name"] for c in calls] == ["get_material"]
        assert fake.seen_tools[0] == ["get_material"]  # only the lookup is offered
        assert len(usage) == 2


async def test_resolver_rejects_an_unverified_code():
    async with tools() as t:
        resolver, _ = resolver_with(t, SimpleNamespace(content='{"material_code": "PEEK"}', tool_calls=None))
        code, calls, _ = await resolver.resolve("Super polymer X")
        assert code is None and calls == []


async def test_resolver_blocks_pricing_calls():
    async with tools() as t:
        resolver, _ = resolver_with(
            t,
            SimpleNamespace(content="", tool_calls=[tool_call("price_cut", {"material": "PE-HD"})]),
            SimpleNamespace(content='{"material_code": null}', tool_calls=None),
        )
        code, calls, _ = await resolver.resolve("whatever")
        assert code is None
        assert calls[0]["ok"] is False and "not allowed" in calls[0]["error"]


async def test_resolver_stops_after_max_calls():
    async with tools() as t:
        loop = [SimpleNamespace(content="", tool_calls=[tool_call("get_material", {"query": "x"})])] * 3
        resolver, fake = resolver_with(
            t, *loop, SimpleNamespace(content='{"material_code": null}', tool_calls=None)
        )
        resolver.max_calls = 2
        code, calls, _ = await resolver.resolve("x")
        assert code is None
        assert len(calls) == 2
        assert fake.seen_tools[-1] == []  # tools withdrawn once the budget is spent
