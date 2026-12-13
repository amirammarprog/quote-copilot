"""Provider-independent LLM client over the OpenAI-compatible chat API.

One client covers the free options and the paid one:

    LLM_PROVIDER=groq    GROQ_API_KEY=...       (free plan; default model openai/gpt-oss-20b)
    LLM_PROVIDER=ollama  (local, no key; default model qwen2.5:3b at http://localhost:11434/v1)
    LLM_PROVIDER=openai  OPENAI_API_KEY=...     (optional, paid)

Structured outputs use `response_format=json_schema` (strict when the provider supports it) and
every answer is validated with Pydantic. Invalid JSON gets one repair attempt. Rate limits are
retried with the provider's Retry-After; long waits (daily quota) fail fast instead of hanging.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

import openai
from pydantic import BaseModel, ValidationError

from .schemas import Usage

log = logging.getLogger("quote_agent.llm")

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-20b",
        "rpm": 10,
        "strict": True,
        "reasoning_effort": "low",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "key_env": None,
        "model": "qwen2.5:3b",
        "rpm": 0,
        "strict": False,
        "reasoning_effort": None,
    },
    "openai": {
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-5-mini",
        "rpm": 0,
        "strict": True,
        "reasoning_effort": "low",
    },
}


class LLMError(RuntimeError):
    """The provider could not produce a valid answer (after retries)."""


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str | None
    api_key: str
    timeout_s: float = 30.0
    max_retries: int = 3
    max_retry_wait_s: float = 60.0
    requests_per_minute: int = 0
    strict: bool = True
    reasoning_effort: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}"


def llm_config_from_env(env: dict | None = None) -> LLMConfig | None:
    """Build the config from environment variables. Returns None when no provider is usable."""
    env = {k: v for k, v in (os.environ if env is None else env).items() if str(v).strip()}  # "" = unset
    provider = (env.get("LLM_PROVIDER") or "").strip().lower()
    if not provider:
        provider = "groq" if env.get("GROQ_API_KEY") else ""
    if provider not in PROVIDERS:
        return None
    p = PROVIDERS[provider]
    key = env.get(p["key_env"], "") if p["key_env"] else "ollama"
    if not key:
        return None
    return LLMConfig(
        provider=provider,
        model=env.get("LLM_MODEL") or p["model"],
        base_url=env.get("LLM_BASE_URL") or p["base_url"],
        api_key=key,
        timeout_s=float(env.get("LLM_TIMEOUT_S", 30)),
        max_retries=int(env.get("LLM_MAX_RETRIES", 3)),
        max_retry_wait_s=float(env.get("LLM_MAX_RETRY_WAIT_S", 60)),
        requests_per_minute=int(env.get("LLM_REQUESTS_PER_MINUTE", p["rpm"])),
        strict=env.get("LLM_STRICT_SCHEMA", str(p["strict"])).lower() in ("1", "true", "yes"),
        reasoning_effort=env.get("LLM_REASONING_EFFORT", p["reasoning_effort"]) or None,
    )


def strict_json_schema(model: type[BaseModel]) -> dict:
    """Pydantic schema in the strict form providers require: refs inlined, every property
    required (optional ones are nullable), no extra properties, no defaults."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def fix(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return fix(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            node = {k: fix(v) for k, v in node.items() if k not in ("default", "title")}
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            return node
        if isinstance(node, list):
            return [fix(v) for v in node]
        return node

    return fix(schema)


def _retry_after(err: Exception) -> float | None:
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _first_json_object(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


class LLMClient:
    def __init__(self, config: LLMConfig, client=None):
        self.config = config
        self.client = client or openai.AsyncOpenAI(
            api_key=config.api_key, base_url=config.base_url, timeout=config.timeout_s, max_retries=0
        )
        self._lock = asyncio.Lock()
        self._last_call = 0.0
        self.calls = 0

    async def _pace(self) -> None:
        rpm = self.config.requests_per_minute
        if rpm <= 0:
            return
        async with self._lock:
            wait = self._last_call + 60.0 / rpm - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    async def _create(self, **kwargs):
        """One chat completion with pacing and retries on rate limits, timeouts and 5xx."""
        if self.config.reasoning_effort:
            kwargs.setdefault("reasoning_effort", self.config.reasoning_effort)
        delay = 2.0
        for attempt in range(self.config.max_retries + 1):
            await self._pace()
            started = time.perf_counter()
            try:
                resp = await self.client.chat.completions.create(model=self.config.model, **kwargs)
                self.calls += 1
                log.info(
                    "llm_call",
                    extra={"model": self.config.label, "ms": round((time.perf_counter() - started) * 1000)},
                )
                return resp
            except openai.RateLimitError as e:
                wait = _retry_after(e) or delay
                if wait > self.config.max_retry_wait_s or attempt == self.config.max_retries:
                    raise LLMError(f"rate limited by {self.config.provider} (retry after {wait:.0f}s)") from e
            except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as e:
                if attempt == self.config.max_retries:
                    raise LLMError(f"{self.config.provider} unavailable: {type(e).__name__}") from e
                wait = delay
            except openai.AuthenticationError as e:
                raise LLMError(f"{self.config.provider} rejected the API key") from e
            log.warning("llm_retry", extra={"attempt": attempt + 1, "wait_s": wait})
            await asyncio.sleep(wait)
            delay = min(delay * 2, 30)
        raise LLMError("unreachable")  # pragma: no cover

    @staticmethod
    def _usage(resp, model: str) -> Usage:
        u = getattr(resp, "usage", None)
        return Usage(
            model=model,
            input_tokens=getattr(u, "prompt_tokens", 0) or 0,
            output_tokens=getattr(u, "completion_tokens", 0) or 0,
        )

    async def structured(
        self, system: str, user: str, output: type[BaseModel], *, max_tokens: int = 2000
    ) -> tuple[BaseModel, list[Usage]]:
        """Ask for JSON matching `output`, validate it, repair once if needed."""
        schema = strict_json_schema(output)
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": output.__name__, "schema": schema, "strict": self.config.strict},
        }
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        usages: list[Usage] = []
        last_error = ""
        for attempt in range(2):
            try:
                resp = await self._create(
                    messages=messages, response_format=response_format, max_completion_tokens=max_tokens
                )
            except openai.BadRequestError as e:
                body = str(e).lower()
                if "json_schema" in body and ("support" in body or "invalid" in body) and attempt == 0:
                    # Provider/model without json_schema: fall back to JSON mode + schema in the prompt.
                    response_format = {"type": "json_object"}
                    messages[0] = {
                        "role": "system",
                        "content": system
                        + "\n\nReply with JSON only, matching this schema:\n"
                        + json.dumps(schema),
                    }
                    last_error = "json_schema unsupported"
                    continue
                if "json_validate_failed" in body and attempt == 0:
                    last_error = "provider rejected the generated JSON"
                    continue
                raise LLMError(f"{self.config.provider} rejected the request: {e}") from e
            usages.append(self._usage(resp, self.config.label))
            content = resp.choices[0].message.content or ""
            try:
                return output.model_validate_json(_first_json_object(content)), usages
            except (ValidationError, ValueError) as e:
                last_error = str(e)[:500]
                messages += [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"That JSON was invalid: {last_error}\nReply again with valid JSON only.",
                    },
                ]
        raise LLMError(f"no valid structured output after retry: {last_error}")

    async def chat(self, messages: list[dict], *, tools: list[dict] | None = None, max_tokens: int = 1000):
        kwargs = {"messages": messages, "max_completion_tokens": max_tokens}
        if tools:
            kwargs["tools"] = tools
        resp = await self._create(**kwargs)
        return resp.choices[0].message, self._usage(resp, self.config.label)
