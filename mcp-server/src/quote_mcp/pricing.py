"""Pure pricing and geometry functions. No I/O, so they are easy to test.

Pricing model (documented in the README):

    unit_weight_kg   = density_kg_m3 * volume_m3
    material_cost    = unit_weight_kg * price_per_kg * quantity
                       (x 0.70 when the parts come from offcut stock)
    cutting_cost     = cuts_per_part * cut_cost * quantity
    precision_cost   = 15% of (material_cost + cutting_cost) when the
                       requested tolerance is tighter than what sawing gives
    total            = material_cost + cutting_cost + precision_cost
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Shape = Literal["plate", "rod", "tube"]

KERF_MM = 3.0  # saw blade width lost per cut
OFFCUT_DISCOUNT = 0.30
PRECISION_SURCHARGE = 0.15
# Tightest tolerance (+/- mm) a saw cut achieves without machining.
SAW_TOLERANCE_MM = {"plastic": 0.2, "metal": 0.5}
CUTS_PER_PART: dict[str, int] = {"plate": 2, "rod": 1, "tube": 1}


class PricingError(ValueError):
    """Raised when the dimensions are missing or impossible for the shape."""


@dataclass(frozen=True)
class Dimensions:
    shape: Shape
    length_mm: float
    thickness_mm: float | None = None
    width_mm: float | None = None
    diameter_mm: float | None = None
    inner_diameter_mm: float | None = None

    def validate(self) -> None:
        def positive(name: str, value: float | None) -> float:
            if value is None or value <= 0:
                raise PricingError(f"{self.shape} needs a positive {name}")
            return value

        positive("length_mm", self.length_mm)
        if self.shape == "plate":
            positive("thickness_mm", self.thickness_mm)
            positive("width_mm", self.width_mm)
        elif self.shape == "rod":
            positive("diameter_mm", self.diameter_mm)
        elif self.shape == "tube":
            od = positive("diameter_mm", self.diameter_mm)
            inner = positive("inner_diameter_mm", self.inner_diameter_mm)
            if inner >= od:
                raise PricingError("inner_diameter_mm must be smaller than diameter_mm")
        else:  # pragma: no cover - guarded by the Literal type
            raise PricingError(f"unknown shape {self.shape!r}")


def volume_m3(d: Dimensions) -> float:
    d.validate()
    if d.shape == "plate":
        mm3 = d.thickness_mm * d.width_mm * d.length_mm  # type: ignore[operator]
    elif d.shape == "rod":
        mm3 = math.pi * (d.diameter_mm / 2) ** 2 * d.length_mm  # type: ignore[operator]
    else:
        mm3 = (
            math.pi
            * ((d.diameter_mm / 2) ** 2 - (d.inner_diameter_mm / 2) ** 2)  # type: ignore[operator]
            * d.length_mm
        )
    return mm3 / 1e9


def weight_kg(d: Dimensions, density_kg_m3: float) -> float:
    return density_kg_m3 * volume_m3(d)


def needs_precision(tolerance_mm: float | None, family: str) -> bool:
    if tolerance_mm is None:
        return False
    return tolerance_mm < SAW_TOLERANCE_MM.get(family, 0.5)


@dataclass(frozen=True)
class PriceBreakdown:
    unit_weight_kg: float
    total_weight_kg: float
    material_cost: float
    cutting_cost: float
    precision_cost: float
    total: float
    unit_price: float

    def rounded(self) -> dict[str, float]:
        return {
            "unit_weight_kg": round(self.unit_weight_kg, 3),
            "total_weight_kg": round(self.total_weight_kg, 3),
            "material_cost": round(self.material_cost, 2),
            "cutting_cost": round(self.cutting_cost, 2),
            "precision_cost": round(self.precision_cost, 2),
            "total": round(self.total, 2),
            "unit_price": round(self.unit_price, 2),
        }


def price_parts(
    d: Dimensions,
    quantity: int,
    *,
    density_kg_m3: float,
    price_per_kg: float,
    cut_cost: float,
    family: str,
    tolerance_mm: float | None = None,
    from_offcut: bool = False,
) -> PriceBreakdown:
    if quantity < 1:
        raise PricingError("quantity must be at least 1")
    unit_w = weight_kg(d, density_kg_m3)
    material = unit_w * price_per_kg * quantity
    if from_offcut:
        material *= 1 - OFFCUT_DISCOUNT
    cutting = CUTS_PER_PART[d.shape] * cut_cost * quantity
    precision = PRECISION_SURCHARGE * (material + cutting) if needs_precision(tolerance_mm, family) else 0.0
    total = material + cutting + precision
    return PriceBreakdown(
        unit_weight_kg=unit_w,
        total_weight_kg=unit_w * quantity,
        material_cost=material,
        cutting_cost=cutting,
        precision_cost=precision,
        total=total,
        unit_price=total / quantity,
    )


def parts_per_plate(piece_w: float, piece_l: float, part_w: float, part_l: float) -> int:
    """How many rectangles fit on a plate offcut (grid nesting, rotation allowed)."""

    def grid(across: float, along: float) -> int:
        return math.floor((piece_w + KERF_MM) / (across + KERF_MM)) * math.floor(
            (piece_l + KERF_MM) / (along + KERF_MM)
        )

    return max(grid(part_w, part_l), grid(part_l, part_w))


def parts_per_bar(piece_l: float, part_l: float) -> int:
    return math.floor((piece_l + KERF_MM) / (part_l + KERF_MM))
