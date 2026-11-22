"""Pydantic models shared by the agent, the evals and the reviewer UI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Shape = Literal["plate", "rod", "tube"]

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
    """Structured output the extractor must return. Unknown values are null, never guessed."""

    material: str | None = Field(
        default=None,
        description="Material code if recognised (e.g. 'POM-C', 'SS-304'), otherwise the customer's wording",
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
    refers_to_previous: bool = Field(
        default=False,
        description="True when the customer refers to a previous order, e.g. 'same as last time'",
    )

    def merged_onto(self, previous: dict | None) -> ExtractedSpec:
        """Apply this (follow-up) request on top of the customer's previous spec."""
        if not (self.refers_to_previous and previous):
            return self
        base = {k: previous.get(k) for k in SPEC_FIELDS}
        base.update({k: v for k, v in self.model_dump().items() if k in SPEC_FIELDS and v is not None})
        return ExtractedSpec(**base, refers_to_previous=True)

    def missing_fields(self) -> list[str]:
        if self.shape is None:
            return ["shape"] + [f for f in ("material", "quantity") if getattr(self, f) is None]
        return [f for f in REQUIRED_BY_SHAPE[self.shape] if getattr(self, f) is None]

    def tool_args(self) -> dict:
        args = {k: getattr(self, k) for k in SPEC_FIELDS if k != "tolerance_mm"}
        return {k: v for k, v in args.items() if v is not None}


class Usage(BaseModel):
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class ReviewDecision(BaseModel):
    action: Literal["approve", "edit", "reject"]
    edits: dict = Field(default_factory=dict, description="Spec fields to change before re-pricing")
    notes: str | None = None
