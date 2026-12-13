"""Pydantic models shared by the agent, the evals and the reviewer UI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Shape = Literal["plate", "rod", "tube"]
Unit = Literal["mm", "cm", "m", "in", "mixed"]
Operation = Literal["cut", "machine"]

SPEC_FIELDS = (
    "material",
    "shape",
    "thickness_mm",
    "width_mm",
    "length_mm",
    "diameter_mm",
    "inner_diameter_mm",
    "quantity",
    "tolerance_mm",
)
ITEM_FIELDS = (*SPEC_FIELDS, "unit", "operation")
DIMENSION_FIELDS = ("thickness_mm", "width_mm", "length_mm", "diameter_mm", "inner_diameter_mm")

REQUIRED_BY_SHAPE: dict[str, tuple[str, ...]] = {
    "plate": ("material", "thickness_mm", "width_mm", "length_mm", "quantity"),
    "rod": ("material", "diameter_mm", "length_mm", "quantity"),
    "tube": ("material", "diameter_mm", "inner_diameter_mm", "length_mm", "quantity"),
}


class Attachment(BaseModel):
    filename: str
    text: str = Field(description="Extracted text of the attachment (PDF/drawing OCR is on the roadmap)")


class QuoteRequest(BaseModel):
    customer_email: str
    customer_name: str | None = None
    subject: str = ""
    body: str
    attachments: list[Attachment] = Field(default_factory=list)

    def full_text(self) -> str:
        parts = [self.subject, self.body] + [f"[{a.filename}]\n{a.text}" for a in self.attachments]
        return "\n\n".join(p for p in parts if p)


class ExtractedSpec(BaseModel):
    """One requested line item. Unknown or ambiguous values are null, never guessed."""

    material: str | None = Field(
        default=None,
        description="Catalog material code (e.g. 'POM-C', 'SS-304') when the material is clear; "
        "null when it is missing or the customer leaves a choice open",
    )
    shape: Shape | None = Field(
        default=None, description="plate (incl. sheet/block), rod (round bar) or tube"
    )
    thickness_mm: float | None = Field(default=None, description="Plate thickness in mm")
    width_mm: float | None = Field(default=None, description="Plate width in mm (the shorter side)")
    length_mm: float | None = Field(default=None, description="Length in mm (longer side for plates)")
    diameter_mm: float | None = Field(default=None, description="Rod diameter or tube outer diameter in mm")
    inner_diameter_mm: float | None = Field(default=None, description="Tube inner diameter in mm")
    quantity: int | None = Field(default=None, description="Number of parts")
    tolerance_mm: float | None = Field(default=None, description="Requested +/- tolerance in mm")
    unit: Unit | None = Field(
        default=None,
        description="Unit the customer wrote the dimensions in; 'mixed' if several; null if no dimensions",
    )
    operation: Operation = Field(
        default="cut",
        description="'machine' if the customer asks for machining (turned, milled...), else 'cut'",
    )

    def missing_fields(self) -> list[str]:
        if self.shape is None:
            return ["shape"] + [f for f in ("material", "quantity") if getattr(self, f) is None]
        return [f for f in REQUIRED_BY_SHAPE[self.shape] if getattr(self, f) is None]

    def validation_issues(self) -> list[str]:
        """Deterministic checks on values the customer gave (not on missing ones)."""
        issues = []
        for f in DIMENSION_FIELDS:
            v = getattr(self, f)
            if v is not None and v <= 0:
                issues.append(f"{f} must be positive")
        if self.quantity is not None and self.quantity < 1:
            issues.append("quantity must be at least 1")
        if (
            self.shape == "tube"
            and self.diameter_mm is not None
            and self.inner_diameter_mm is not None
            and self.inner_diameter_mm >= self.diameter_mm
        ):
            issues.append("inner diameter must be smaller than outer diameter")
        return issues

    def tool_args(self) -> dict:
        """Arguments for search_stock / price_cut: only the fields that apply to the shape."""
        keep = {"material", "shape", "quantity", "length_mm"}
        if self.shape == "plate":
            keep |= {"thickness_mm", "width_mm"}
        elif self.shape == "rod":
            keep |= {"diameter_mm"}
        elif self.shape == "tube":
            keep |= {"diameter_mm", "inner_diameter_mm"}
        return {k: getattr(self, k) for k in SPEC_FIELDS if k in keep and getattr(self, k) is not None}


class QuoteExtraction(BaseModel):
    """What the extractor returns for one email."""

    items: list[ExtractedSpec] = Field(description="One entry per distinct part requested, in email order")
    refers_to_previous: bool = Field(
        default=False,
        description="True when the customer refers to an earlier order ('same as last time'); then only "
        "fill the fields the customer changes",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True if something must be asked: an open choice, a value without units that "
        "makes no sense, or a requirement without a value",
    )
    ambiguities: list[str] = Field(
        default_factory=list, description="Short notes on what is unclear, empty if nothing"
    )

    def merged_onto(self, previous: list[dict] | dict | None) -> QuoteExtraction:
        """Apply a follow-up ('same as last time but 20 mm thick') to the previous order's items."""
        if not (self.refers_to_previous and previous):
            return self
        prev_items = previous if isinstance(previous, list) else [previous]
        changes = self.items[0].model_dump(exclude_none=True) if self.items else {}
        changes.pop("operation", None)
        changes.pop("unit", None)
        merged = [
            ExtractedSpec(**{**{k: p.get(k) for k in ITEM_FIELDS if k in p}, **changes}) for p in prev_items
        ]
        return self.model_copy(update={"items": merged})

    def missing_fields(self) -> list[list[str]]:
        return [it.missing_fields() for it in self.items]

    def issues(self) -> list[str]:
        out = list(self.ambiguities)
        if not self.items:
            out.append("no part could be identified")
        if self.refers_to_previous and not any(it.shape for it in self.items):
            out.append("refers to a previous order we have no record of")
        for i, it in enumerate(self.items, 1):
            out += [f"item {i}: {msg}" for msg in it.validation_issues()]
        return out

    def requires_clarification(self) -> bool:
        return (
            self.needs_clarification
            or not self.items
            or any(self.missing_fields())
            or any(it.validation_issues() for it in self.items)
        )


class Usage(BaseModel):
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class ReviewDecision(BaseModel):
    action: Literal["approve", "edit", "reject"]
    edits: dict = Field(
        default_factory=dict,
        description="Field changes before re-pricing; 'item' (0-based) picks the line, default 0",
    )
    notes: str | None = None
