"""LLM client and extractor, against a fake OpenAI-compatible provider (no network, no key)."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from quote_agent.extract import LLMExtractor, extractor_from_env
from quote_agent.llm import LLMClient, LLMConfig, LLMError, llm_config_from_env, strict_json_schema
from quote_agent.schemas import QuoteExtraction, QuoteRequest

REQ = httpx.Request("POST", "https://llm.invalid/v1/chat/completions")
GOOD = {
    "items": [
        {
            "material": "PE-HD",
            "shape": "plate",
            "thickness_mm": 10,
            "width_mm": 300,
            "length_mm": 500,
            "diameter_mm": None,
            "inner_diameter_mm": None,
            "quantity": 4,
            "tolerance_mm": None,
            "unit": "mm",
            "operation": "cut",
        }
    ],
    "refers_to_previous": False,
    "needs_clarification": False,
    "ambiguities": [],
}


def reply(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
    )


def http_error(cls, status, message="error", headers=None):
    return cls(message, response=httpx.Response(status, headers=headers or {}, request=REQ), body=None)


class FakeProvider:
    """Plays back a script of replies or exceptions and records each request."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return reply(step if isinstance(step, str) else json.dumps(step))


def client(*script, **overrides) -> tuple[LLMClient, FakeProvider]:
    config = LLMConfig(
        provider="groq", model="openai/gpt-oss-20b", base_url=None, api_key="test", **overrides
    )
    fake = FakeProvider(*script)
    return LLMClient(config, client=fake), fake


def request(body="Please quote 4 pcs HDPE plate 500 x 300 x 10 mm") -> QuoteRequest:
    return QuoteRequest(customer_email="a@b.example", body=body)


def test_strict_schema_requires_every_field_and_forbids_extras():
    schema = strict_json_schema(QuoteExtraction)
    assert set(schema["required"]) == set(QuoteExtraction.model_fields)
    item = schema["properties"]["items"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == {
        "material",
        "shape",
        "thickness_mm",
        "width_mm",
        "length_mm",
        "diameter_mm",
        "inner_diameter_mm",
        "quantity",
        "tolerance_mm",
        "unit",
        "operation",
    }
    assert "$defs" not in json.dumps(schema) and '"default"' not in json.dumps(schema)


async def test_valid_answer_is_parsed_and_usage_counted():
    llm, fake = client(GOOD)
    result, usage, warnings = await LLMExtractor(client=llm).extract(request(), None)
    assert result.items[0].thickness_mm == 10 and warnings == []
    assert usage[0].input_tokens == 100 and usage[0].model == "groq/openai/gpt-oss-20b"
    sent = fake.requests[0]
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["model"] == "openai/gpt-oss-20b"


async def test_invalid_json_is_repaired_once():
    llm, fake = client("not json at all", GOOD)
    result, usage, _ = await LLMExtractor(client=llm).extract(request(), None)
    assert result.items[0].material == "PE-HD"
    assert len(fake.requests) == 2 and "invalid" in fake.requests[1]["messages"][-1]["content"]
    assert len(usage) == 2


async def test_wrong_types_twice_falls_back_to_rules():
    bad = {**GOOD, "items": [{**GOOD["items"][0], "quantity": "four"}]}
    llm, _ = client(bad, bad)
    result, _, warnings = await LLMExtractor(client=llm).extract(request(), None)
    assert warnings and warnings[0].startswith("llm_fallback")
    assert result.items[0].quantity == 4  # from the rule extractor


async def test_unsupported_enum_value_is_rejected():
    bad = {**GOOD, "items": [{**GOOD["items"][0], "shape": "hexagon"}]}
    llm, _ = client(bad, bad)
    with pytest.raises(LLMError):
        await llm.structured("s", "u", QuoteExtraction)


async def test_rate_limit_retries_after_retry_after():
    llm, fake = client(http_error(openai.RateLimitError, 429, headers={"retry-after": "0"}), GOOD)
    result, _ = await llm.structured("s", "u", QuoteExtraction)
    assert result.items and len(fake.requests) == 2


async def test_long_rate_limit_fails_fast_then_falls_back():
    llm, fake = client(http_error(openai.RateLimitError, 429, headers={"retry-after": "3600"}))
    result, _, warnings = await LLMExtractor(client=llm).extract(request(), None)
    assert len(fake.requests) == 1
    assert "rate limited" in warnings[0]
    assert result.items[0].material == "PE-HD"


async def test_timeouts_retry_then_give_up():
    llm, fake = client(*[openai.APITimeoutError(request=REQ)] * 2, max_retries=1)
    llm_wait_free = llm
    with pytest.raises(LLMError, match="unavailable"):
        await llm_wait_free.structured("s", "u", QuoteExtraction)
    assert len(fake.requests) == 2


async def test_bad_key_is_not_retried_and_not_leaked():
    llm, fake = client(http_error(openai.AuthenticationError, 401))
    with pytest.raises(LLMError) as err:
        await llm.structured("s", "u", QuoteExtraction)
    assert len(fake.requests) == 1
    assert "test" not in str(err.value).split()  # the key value never appears in errors


async def test_provider_json_validation_failure_is_retried():
    llm, fake = client(http_error(openai.BadRequestError, 400, "json_validate_failed: bad output"), GOOD)
    result, _ = await llm.structured("s", "u", QuoteExtraction)
    assert result.items and len(fake.requests) == 2


async def test_material_names_are_mapped_to_catalog_codes():
    named = {**GOOD, "items": [{**GOOD["items"][0], "material": "HDPE"}]}
    llm, _ = client(named)
    result, _, _ = await LLMExtractor(client=llm).extract(request(), None)
    assert result.items[0].material == "PE-HD"


async def test_previous_order_is_given_to_the_model():
    llm, fake = client(GOOD)
    await LLMExtractor(client=llm).extract(request("same as last time"), [{"material": "PA6"}])
    assert '"PA6"' in fake.requests[0]["messages"][1]["content"]


def test_config_from_env():
    assert llm_config_from_env({}) is None
    groq = llm_config_from_env({"GROQ_API_KEY": "k"})
    assert (groq.provider, groq.model, groq.base_url) == (
        "groq",
        "openai/gpt-oss-20b",
        "https://api.groq.com/openai/v1",
    )
    ollama = llm_config_from_env({"LLM_PROVIDER": "ollama", "LLM_MODEL": "llama3.2:3b"})
    assert (ollama.base_url, ollama.model, ollama.strict) == (
        "http://localhost:11434/v1",
        "llama3.2:3b",
        False,
    )
    assert llm_config_from_env({"LLM_PROVIDER": "openai"}) is None  # no key: not configured
    blank = llm_config_from_env(
        {"GROQ_API_KEY": "k", "LLM_PROVIDER": "", "LLM_STRICT_SCHEMA": "", "LLM_MODEL": " "}
    )
    assert (blank.provider, blank.model, blank.strict) == ("groq", "openai/gpt-oss-20b", True)


def test_extractor_from_env_defaults_to_rules(monkeypatch):
    for var in ("GROQ_API_KEY", "LLM_PROVIDER", "OPENAI_API_KEY", "EXTRACTOR"):
        monkeypatch.delenv(var, raising=False)
    assert extractor_from_env().name == "rules"
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert extractor_from_env().name == "llm:groq/openai/gpt-oss-20b"
    monkeypatch.setenv("EXTRACTOR", "rules")
    assert extractor_from_env().name == "rules"
