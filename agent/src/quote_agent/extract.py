"""Spec extraction from a quote request.

Two implementations share one interface:
- LLMExtractor: structured outputs from any OpenAI-compatible provider (Groq free plan,
  local Ollama, or OpenAI), validated with Pydantic, with the rule extractor as fallback.
- RuleExtractor: a deterministic regex baseline. It runs with no API key, keeps tests and CI
  free, and gives the LLM a baseline to beat. Its vocabulary and patterns were written from
  the `dev` split of the gold set only.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from .llm import LLMClient, LLMConfig, LLMError, llm_config_from_env
from .schemas import ExtractedSpec, QuoteExtraction, QuoteRequest, Usage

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
        self, request: QuoteRequest, previous: list[dict] | None
    ) -> tuple[QuoteExtraction, list[Usage], list[str]]:
        """Returns (extraction, token usage, warnings such as a fallback)."""
        ...


# ---------------------------------------------------------------- rule baseline

_NUM = r"(\d+(?:[.,]\d+)?)"
_U = r"\s*(mm|cm|m)?\b"
_X = r"\s*[x×*]\s*"
UNIT_FACTOR = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
MACHINING = re.compile(
    r"\b(turned|turning|milled|milling|machined|machining|drilled)\b",
    re.IGNORECASE,
)
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(?=.*\d)")


def _f(s: str) -> float:
    return float(s.replace(",", "."))


def _search(patterns: list[str], text: str) -> re.Match | None:
    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if m:
            return m
    return None


def find_materials(text: str) -> list[str]:
    """Material codes mentioned in the text, in order of first mention."""
    lowered = text.lower()
    pairs = sorted(
        ((w, code) for code, words in MATERIAL_WORDS.items() for w in words),
        key=lambda p: len(p[0]),
        reverse=True,
    )
    taken: list[tuple[int, int, str]] = []
    for word, code in pairs:
        for m in re.finditer(rf"(?<![\w.-]){re.escape(word)}(?![\w-])", lowered):
            if any(s <= m.start() < e for s, e, _ in taken):
                continue  # part of a longer alias already matched ("mild steel")
            taken.append((m.start(), m.end(), code))
    seen: list[str] = []
    for _, _, code in sorted(taken):
        if code not in seen:
            seen.append(code)
    return seen


def find_material(text: str) -> str | None:
    found = find_materials(text)
    return found[0] if found else None


class RuleExtractor:
    name = "rules"

    async def extract(self, request: QuoteRequest, previous: list[dict] | None):
        return self.extract_text(request.full_text()), [], []

    def extract_text(self, text: str) -> QuoteExtraction:
        text = text.replace(" ", " ")
        refers = bool(
            _search(
                [
                    r"same as (?:last time|before|previous|my last|our last|the last)",
                    r"repeat (?:my|our|the) (?:last|previous)",
                    r"as last time",
                ],
                text,
            )
        )
        lines = text.splitlines()
        bullets = [ln for ln in lines if BULLET.match(ln)]
        segments = bullets if len(bullets) >= 2 else [text]
        items, ambiguities = [], []
        for seg in segments:
            item, notes = self._item(seg, whole=text)
            items.append(item)
            ambiguities += notes
        return QuoteExtraction(
            items=items,
            refers_to_previous=refers,
            needs_clarification=bool(ambiguities),
            ambiguities=ambiguities,
        )

    def _item(self, t: str, whole: str) -> tuple[ExtractedSpec, list[str]]:
        out: dict = {}
        notes: list[str] = []
        units: set[str] = set()

        materials = find_materials(t)
        if len(materials) > 1 and re.search(r"\bor\b|\bou\b", t, re.IGNORECASE):
            notes.append(f"customer mentions several materials ({', '.join(materials)})")
        elif materials:
            out["material"] = materials[0]

        tol = _search([rf"(?:±|\+/-|\+-)\s*{_NUM}", rf"tolerance\s*(?:of|:)?\s*{_NUM}"], t)
        if tol:
            out["tolerance_mm"] = _f(tol.group(1))
            t = t[: tol.start()] + " " + t[tol.end() :]

        qty = _search(
            [
                r"(?:qty|quantity|quantité)\s*[:=]?\s*(\d+)",
                r"\b(\d+)\s*(?:pcs|pc|pieces|parts|units|off|plates|plaques|sheets|rods|bars|tubes|blocks|discs)\b",
                r"\b(\d+)\s*(?:x|×)\s+(?=[a-z])",
                r"\b(?:need|want|order|send)\s+(\d+)\b",
            ],
            t,
        )
        if qty:
            out["quantity"] = int(qty.group(1))

        def mm(value: str, unit: str | None) -> float:
            units.add(unit or "mm")
            return _f(value) * UNIT_FACTOR[(unit or "mm").lower()]

        inner = _search([rf"(?:\bID|inner diameter|bore)\s*[:=]?\s*{_NUM}{_U}"], t)
        dia = _search(
            [
                rf"(?:Ø|ø|\bdia(?:meter)?\.?|\bOD)\s*[:=]?\s*{_NUM}{_U}",
                rf"{_NUM}{_U}\s*(?:dia(?:meter)?|OD)\b",
            ],
            t,
        )
        triple = re.search(rf"{_NUM}{_U}{_X}{_NUM}{_U}{_X}{_NUM}{_U}", t, flags=re.IGNORECASE)
        pair = None if triple else re.search(rf"{_NUM}{_U}{_X}{_NUM}{_U}", t, flags=re.IGNORECASE)
        thick = _search(
            [
                rf"{_NUM}{_U}\s*thick",
                rf"thickness\s*(?:of|:|=)?\s*{_NUM}{_U}",
                rf"{_NUM}{_U}\s*thickness",
            ],
            t,
        )
        length = _search(
            [
                rf"(?:length|long)\s*(?:of|:|=)?\s*{_NUM}{_U}",
                rf"{_NUM}{_U}\s*(?:long|length|lengths)\b",
                rf"(?:Ø|ø|\bdia(?:meter)?\.?|\bOD)\s*[:=]?\s*\d+(?:[.,]\d+)?\s*(?:mm)?\s*[x×*]\s*{_NUM}{_U}",
            ],
            t,
        )

        lowered = t.lower()
        if inner or re.search(r"\b(tube|tubes|pipe|pipes|hollow bar)\b", lowered):
            shape = "tube"
        elif dia or re.search(r"\b(rod|rods|round bar|round bars|bar|bars)\b", lowered):
            shape = "rod"
        elif (
            triple
            or thick
            or re.search(r"\b(plate|plates|sheet|sheets|block|blocks|panel|plaque|plaques)\b", lowered)
        ):
            shape = "plate"
        else:
            shape = None
        out["shape"] = shape

        if shape == "plate":
            if triple:
                g = triple.groups()
                a, b, c = sorted(mm(g[i], g[i + 1] or g[5]) for i in (0, 2, 4))
                out.update(thickness_mm=a, width_mm=b, length_mm=c)
            elif pair:
                g = pair.groups()
                width, length_ = sorted(mm(g[i], g[i + 1] or g[3]) for i in (0, 2))
                out.update(width_mm=width, length_mm=length_)
            if thick:
                out["thickness_mm"] = mm(thick.group(1), thick.group(2))
            elif pair and "thickness_mm" not in out:
                # "6 plaques PP 15 mm, format 400 x 250": a lone mm value next to a 2D size
                rest = t[: pair.start()] + " " + t[pair.end() :]
                lone = re.findall(rf"{_NUM}\s*(mm|cm)\b", rest, flags=re.IGNORECASE)
                if len(lone) == 1:
                    out["thickness_mm"] = mm(*lone[0])
        elif shape in ("rod", "tube"):
            if dia:
                out["diameter_mm"] = mm(dia.group(1), dia.group(2))
            if inner and shape == "tube":
                out["inner_diameter_mm"] = mm(inner.group(1), inner.group(2))
            if length:
                out["length_mm"] = mm(length.group(1), length.group(2))

        if units:
            out["unit"] = units.pop() if len(units) == 1 else "mixed"
        out["operation"] = "machine" if MACHINING.search(t) else "cut"
        return ExtractedSpec(**out), notes


# ---------------------------------------------------------------- LLM

SYSTEM_PROMPT = """You read quote requests sent to a distributor of plastic and metal stock that is cut to size.
Extract every requested part as one item, in the order of the email.

Rules:
- Never guess. A value the customer did not state, or left as a choice ("20 or 25 mm",
  "PA6 or POM", "stainless or not"), is null, and you set needs_clarification to true and
  say what is unclear in ambiguities.
- Convert all dimensions to millimetres (1 cm = 10 mm, 1 m = 1000 mm, 1 inch = 25.4 mm).
  unit is the unit the customer wrote: mm, cm, m, in, or mixed when several are used.
  Numbers with no unit are millimetres, unless they make no sense as millimetres: then
  leave them null and ask.
- Plates: thickness is the smallest dimension, width the middle one, length the largest.
  Tubes: diameter_mm is the outer diameter.
- material must be one of these catalog codes when the material is clear: {codes}.
  Common names: HDPE/PE 500 = PE-HD, polypropylene = PP-H, acetal/POM = POM-C,
  nylon/polyamide = PA6, acrylic = PMMA, aluminium 5083 = AL-5083, stainless 304 = SS-304,
  mild steel = S235.
- quantity is the number of parts.
- tolerance_mm is the +/- value in mm.
- operation is "machine" if the customer asks for machining, otherwise "cut".
- Set refers_to_previous when the customer refers to an earlier order ("same as last time").
  Then fill only the fields the customer changes; the system merges them onto the previous order.
- Ignore phone numbers, addresses, order references and signatures.
"""


class LLMExtractor:
    """Structured extraction with any OpenAI-compatible provider. Falls back to rules on failure."""

    def __init__(self, config: LLMConfig | None = None, client: LLMClient | None = None, fallback=None):
        config = config or llm_config_from_env()
        if config is None and client is None:
            raise LLMError("no LLM provider configured (set GROQ_API_KEY or LLM_PROVIDER)")
        self.client = client or LLMClient(config)
        self.config = self.client.config
        self.name = f"llm:{self.config.label}"
        self.model = self.config.label
        self.fallback = fallback if fallback is not None else RuleExtractor()

    async def extract(self, request: QuoteRequest, previous: list[dict] | None):
        user = request.full_text()
        if previous:
            user += "\n\n[Customer's previous order, for reference]\n" + json.dumps(previous)
        system = SYSTEM_PROMPT.format(codes=", ".join(MATERIAL_WORDS))
        try:
            extraction, usage = await self.client.structured(system, user, QuoteExtraction)
            return self._normalise(extraction), usage, []
        except LLMError as e:
            if self.fallback is None:
                raise
            result, usage, _ = await self.fallback.extract(request, previous)
            return result, usage, [f"llm_fallback: {e}"]

    @staticmethod
    def _normalise(extraction: QuoteExtraction) -> QuoteExtraction:
        """Map material names the model returned to catalog codes where the wording is unambiguous."""
        items = []
        for it in extraction.items:
            if it.material and it.material not in MATERIAL_WORDS:
                found = find_materials(it.material)
                if len(found) == 1:
                    it = it.model_copy(update={"material": found[0]})
            items.append(it)
        return extraction.model_copy(update={"items": items})


def extractor_from_env() -> Extractor:
    """EXTRACTOR=rules forces the baseline; otherwise use an LLM when one is configured."""
    import os

    if os.environ.get("EXTRACTOR", "").lower() == "rules":
        return RuleExtractor()
    config = llm_config_from_env()
    return LLMExtractor(config) if config else RuleExtractor()
