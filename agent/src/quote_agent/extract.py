"""Spec extraction from a quote request.

Two implementations share one interface:
- OpenAIExtractor: the real one, using OpenAI structured outputs (Pydantic).
- RuleExtractor: a deterministic regex baseline. It lets the whole pipeline,
  the tests and the CI evals run with no API key, and gives the LLM a
  baseline score to beat.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

from .schemas import ExtractedSpec, QuoteRequest, Usage

# Canonical material codes and the words customers use for them.
MATERIAL_WORDS: dict[str, tuple[str, ...]] = {
    "PE-HD": ("pe-hd", "hdpe", "pehd", "pe500", "pe 500", "polyethylene"),
    "PP-H": ("pp-h", "polypropylene", "pp"),
    "POM-C": ("pom-c", "pom", "acetal", "polyacetal"),
    "PA6": ("pa6", "pa 6", "polyamide", "nylon"),
    "PMMA": ("pmma", "acrylic"),
    "PTFE": ("ptfe",),
    "PEEK": ("peek",),
    "AL-5083": ("al-5083", "al5083", "5083", "aluminium", "aluminum", "alu"),
    "SS-304": ("ss-304", "ss304", "stainless", "inox", "1.4301"),
    "S235": ("s235jr", "s235", "mild steel", "carbon steel", "steel"),
}


class Extractor(Protocol):
    name: str

    async def extract(
        self, request: QuoteRequest, previous: dict | None
    ) -> tuple[ExtractedSpec, Usage | None]: ...


# ---------------------------------------------------------------- rule baseline

_NUM = r"(\d+(?:[.,]\d+)?)"
_X = r"\s*(?:mm)?\s*[x×*]\s*"


def _f(s: str) -> float:
    return float(s.replace(",", "."))


def _search(patterns: list[str], text: str) -> re.Match | None:
    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if m:
            return m
    return None


def find_material(text: str) -> str | None:
    lowered = text.lower()
    best: tuple[int, str] | None = None  # (position, code); earliest mention wins
    pairs = sorted(
        ((w, code) for code, words in MATERIAL_WORDS.items() for w in words),
        key=lambda p: len(p[0]),
        reverse=True,
    )
    taken: list[tuple[int, int]] = []
    for word, code in pairs:
        for m in re.finditer(rf"(?<![\w.-]){re.escape(word)}(?![\w-])", lowered):
            span = (m.start(), m.end())
            if any(s <= span[0] < e for s, e in taken):
                continue  # part of a longer alias already matched ("stainless steel")
            taken.append(span)
            if best is None or span[0] < best[0]:
                best = (span[0], code)
    return best[1] if best else None


class RuleExtractor:
    name = "rules"

    async def extract(
        self, request: QuoteRequest, previous: dict | None
    ) -> tuple[ExtractedSpec, Usage | None]:
        return self.extract_text(request.full_text()), None

    def extract_text(self, text: str) -> ExtractedSpec:
        t = text.replace(" ", " ")
        out: dict = {"material": find_material(t)}
        out["refers_to_previous"] = bool(
            _search(
                [
                    r"same as (?:last time|before|previous|my last|our last|the last)",
                    r"repeat (?:my|our|the) (?:last|previous)",
                    r"as last time",
                ],
                t,
            )
        )

        tol = _search([rf"(?:±|\+/-|\+-)\s*{_NUM}", rf"tolerance\s*(?:of|:)?\s*{_NUM}"], t)
        if tol:
            out["tolerance_mm"] = _f(tol.group(1))
            t = t[: tol.start()] + " " + t[tol.end() :]

        qty = _search(
            [
                r"(?:qty|quantity|quantité)\s*[:=]?\s*(\d+)",
                r"\b(\d+)\s*(?:pcs|pc|pieces|parts|units|off|plates|sheets|rods|bars|tubes|blocks|discs)\b",
                r"\b(\d+)\s*(?:x|×)\s+(?=[a-z])",
                r"\b(?:need|want|order|send)\s+(\d+)\b",
            ],
            t,
        )
        if qty:
            out["quantity"] = int(qty.group(1))

        inner = _search(
            [rf"(?:\bID|inner diameter|bore)\s*[:=]?\s*{_NUM}", rf"{_NUM}\s*mm\s*(?:ID|bore)\b"], t
        )
        dia = _search(
            [
                rf"(?:Ø|ø|\bdia(?:meter)?\.?|\bOD)\s*[:=]?\s*{_NUM}",
                rf"{_NUM}\s*mm\s*(?:dia(?:meter)?|OD)\b",
            ],
            t,
        )
        triple = re.search(rf"{_NUM}{_X}{_NUM}{_X}{_NUM}", t, flags=re.IGNORECASE)
        thick = _search(
            [rf"{_NUM}\s*mm\s*thick", rf"thickness\s*(?:of|:|=)?\s*{_NUM}", rf"{_NUM}\s*mm\s*thickness"],
            t,
        )
        length = _search(
            [
                rf"(?:length|long)\s*(?:of|:|=)?\s*{_NUM}",
                rf"{_NUM}\s*mm\s*(?:long|length|lengths)\b",
                rf"(?:Ø|ø|\bdia(?:meter)?\.?|\bOD)\s*[:=]?\s*\d+(?:[.,]\d+)?\s*(?:mm)?\s*[x×*]\s*{_NUM}",
            ],
            t,
        )

        lowered = t.lower()
        if inner or re.search(r"\b(tube|tubes|pipe|pipes|hollow bar)\b", lowered):
            shape = "tube"
        elif dia or re.search(r"\b(rod|rods|round bar|round bars|bar|bars)\b", lowered):
            shape = "rod"
        elif triple or thick or re.search(r"\b(plate|plates|sheet|sheets|block|blocks|panel)\b", lowered):
            shape = "plate"
        else:
            shape = None
        out["shape"] = shape

        if shape == "plate":
            if triple:
                a, b, c = sorted(_f(g) for g in triple.groups())
                out.update(thickness_mm=a, width_mm=b, length_mm=c)
            else:
                pair = re.search(rf"{_NUM}{_X}{_NUM}", t, flags=re.IGNORECASE)
                if pair:
                    width, length = sorted(_f(g) for g in pair.groups())
                    out.update(width_mm=width, length_mm=length)
            if thick:
                out["thickness_mm"] = _f(thick.group(1))
        elif shape in ("rod", "tube"):
            if dia:
                out["diameter_mm"] = _f(dia.group(1))
            if inner and shape == "tube":
                out["inner_diameter_mm"] = _f(inner.group(1))
            if length:
                out["length_mm"] = _f(length.group(1))
        return ExtractedSpec(**out)


# ---------------------------------------------------------------- OpenAI

SYSTEM_PROMPT = """You extract cut-to-size part specifications from customer quote requests
sent to a plastics and metals distributor.

Rules:
- Return null for anything the customer did not state. Never guess dimensions or quantities.
- All dimensions in millimetres. Convert cm or m if needed.
- For plates, thickness is the smallest dimension, width the middle one, length the largest.
- Use one of these material codes when the material is clear: {codes}.
- Set refers_to_previous to true when the customer refers to an earlier order
  ("same as last time", "repeat our last order"). In that case only fill the fields
  the customer changes; the system merges them onto the previous order.
"""


class OpenAIExtractor:
    name = "openai"

    def __init__(self, model: str | None = None, client=None):
        from openai import AsyncOpenAI

        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-5-mini")
        self.client = client or AsyncOpenAI()

    async def extract(
        self, request: QuoteRequest, previous: dict | None
    ) -> tuple[ExtractedSpec, Usage | None]:
        user = request.full_text()
        if previous:
            user += "\n\n[Customer's previous order, for reference]\n" + json.dumps(previous)
        resp = await self.client.responses.parse(
            model=self.model,
            instructions=SYSTEM_PROMPT.format(codes=", ".join(MATERIAL_WORDS)),
            input=user,
            text_format=ExtractedSpec,
        )
        spec = resp.output_parsed or ExtractedSpec()
        usage = Usage(
            model=self.model,
            input_tokens=getattr(resp.usage, "input_tokens", 0) or 0,
            output_tokens=getattr(resp.usage, "output_tokens", 0) or 0,
        )
        return spec, usage


def extractor_from_env() -> Extractor:
    mode = os.environ.get("EXTRACTOR", "openai" if os.environ.get("OPENAI_API_KEY") else "rules")
    return OpenAIExtractor() if mode == "openai" else RuleExtractor()
