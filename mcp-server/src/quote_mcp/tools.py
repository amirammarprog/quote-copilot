"""Tool implementations. Plain functions over a SQLAlchemy engine so they can be
unit-tested without MCP; `server.py` exposes them as MCP tools."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import Engine, and_, insert, select, update

from .catalog import resolve_material
from .db import materials, quotes, stock_pieces
from .pricing import Dimensions, PricingError, parts_per_bar, parts_per_plate, price_parts

Shape = Literal["plate", "rod", "tube"]
CURRENCY = "EUR"


class ToolInputError(ValueError):
    """A problem with the caller's input. The message is safe to show to the model."""


# ---------------------------------------------------------------- models


class Material(BaseModel):
    code: str
    name: str
    family: str
    density_kg_m3: float
    price_per_kg: float
    cut_cost: float
    shapes: list[str]
    datasheet: str


class PartSpec(BaseModel):
    """One requested part. Plates need thickness/width/length, rods need
    diameter/length, tubes need diameter (outer), inner_diameter and length."""

    material: str = Field(description="Material code, name or alias, e.g. 'POM-C' or 'acetal'")
    shape: Shape
    length_mm: float
    thickness_mm: float | None = None
    width_mm: float | None = None
    diameter_mm: float | None = None
    inner_diameter_mm: float | None = None
    quantity: int = Field(default=1, ge=1)
    tolerance_mm: float | None = Field(default=None, description="+/- tolerance in mm")
    from_offcut: bool = False

    def dimensions(self) -> Dimensions:
        return Dimensions(
            shape=self.shape,
            length_mm=self.length_mm,
            thickness_mm=self.thickness_mm,
            width_mm=self.width_mm,
            diameter_mm=self.diameter_mm,
            inner_diameter_mm=self.inner_diameter_mm,
        )


class StockCandidate(BaseModel):
    id: int
    location: str
    shape: str
    thickness_mm: float | None
    width_mm: float | None
    length_mm: float
    diameter_mm: float | None
    inner_diameter_mm: float | None
    parts_per_piece: int


class StockSearchResult(BaseModel):
    material_code: str
    candidates: list[StockCandidate]
    total_parts_available: int
    covers_quantity: bool


class PriceQuote(BaseModel):
    material_code: str
    shape: str
    quantity: int
    from_offcut: bool
    tolerance_mm: float | None
    unit_weight_kg: float
    total_weight_kg: float
    material_cost: float
    cutting_cost: float
    precision_cost: float
    unit_price: float
    total: float
    currency: str = CURRENCY


class CreatedQuote(BaseModel):
    id: int
    number: str
    status: str
    customer_email: str
    total: float
    currency: str = CURRENCY
    lines: list[dict]


# ---------------------------------------------------------------- helpers


def _material_row(engine: Engine, query: str) -> dict:
    spec = resolve_material(query)
    code = spec.code if spec else query.strip().upper()
    with engine.connect() as conn:
        row = conn.execute(select(materials).where(materials.c.code == code)).mappings().first()
    if row is None:
        with engine.connect() as conn:
            known = [r[0] for r in conn.execute(select(materials.c.code))]
        raise ToolInputError(f"Unknown material {query!r}. Known codes: {', '.join(known)}")
    return dict(row)


def _price(engine: Engine, part: PartSpec) -> PriceQuote:
    m = _material_row(engine, part.material)
    if part.shape not in m["shapes"]:
        raise ToolInputError(f"{m['code']} is not stocked as {part.shape} (only {m['shapes']})")
    try:
        b = price_parts(
            part.dimensions(),
            part.quantity,
            density_kg_m3=m["density_kg_m3"],
            price_per_kg=m["price_per_kg"],
            cut_cost=m["cut_cost"],
            family=m["family"],
            tolerance_mm=part.tolerance_mm,
            from_offcut=part.from_offcut,
        )
    except PricingError as e:
        raise ToolInputError(str(e)) from e
    return PriceQuote(
        material_code=m["code"],
        shape=part.shape,
        quantity=part.quantity,
        from_offcut=part.from_offcut,
        tolerance_mm=part.tolerance_mm,
        **b.rounded(),
    )


# ---------------------------------------------------------------- tools


def get_material(engine: Engine, query: str) -> Material:
    m = _material_row(engine, query)
    return Material(**{k: m[k] for k in Material.model_fields})


def search_stock(engine: Engine, part: PartSpec, limit: int = 10) -> StockSearchResult:
    """Find available offcuts that the requested part can be cut from."""
    m = _material_row(engine, part.material)
    try:
        part.dimensions().validate()
    except PricingError as e:
        raise ToolInputError(str(e)) from e
    t = stock_pieces.c
    conds = [t.material_code == m["code"], t.shape == part.shape, t.status == "available"]
    if part.shape == "plate":
        conds.append(t.thickness_mm == part.thickness_mm)
    elif part.shape == "rod":
        conds.append(t.diameter_mm == part.diameter_mm)
    else:
        conds += [t.diameter_mm == part.diameter_mm, t.inner_diameter_mm == part.inner_diameter_mm]
    with engine.connect() as conn:
        rows = conn.execute(select(stock_pieces).where(and_(*conds))).mappings().all()

    fitting: list[StockCandidate] = []
    for r in rows:
        if part.shape == "plate":
            n = parts_per_plate(r["width_mm"], r["length_mm"], part.width_mm, part.length_mm)  # type: ignore[arg-type]
        else:
            n = parts_per_bar(r["length_mm"], part.length_mm)
        if n > 0:
            fitting.append(
                StockCandidate(
                    parts_per_piece=n,
                    **{k: r[k] for k in StockCandidate.model_fields if k != "parts_per_piece"},
                )
            )

    # Smallest pieces first: use up the scraps before cutting into big offcuts.
    def size(c: StockCandidate) -> float:
        return (c.width_mm or 1) * c.length_mm

    fitting.sort(key=lambda c: (size(c), c.id))
    total = sum(c.parts_per_piece for c in fitting)
    return StockSearchResult(
        material_code=m["code"],
        candidates=fitting[:limit],
        total_parts_available=total,
        covers_quantity=total >= part.quantity,
    )


def price_cut(engine: Engine, part: PartSpec) -> PriceQuote:
    """Price a cut part: density x volume x price/kg + cutting (+ precision surcharge)."""
    return _price(engine, part)


def create_quote(
    engine: Engine,
    customer_email: str,
    lines: list[PartSpec],
    customer_name: str | None = None,
    notes: str | None = None,
) -> CreatedQuote:
    """Persist an approved quote. Prices are recomputed here; totals sent by the
    caller are never trusted."""
    if not lines:
        raise ToolInputError("a quote needs at least one line")
    if "@" not in customer_email:
        raise ToolInputError("customer_email must be an email address")
    priced = []
    for part in lines:
        p = _price(engine, part)
        priced.append({**part.model_dump(), **p.model_dump()})
    total = round(sum(line["total"] for line in priced), 2)
    with engine.begin() as conn:
        result = conn.execute(
            insert(quotes).values(
                number=f"TMP-{uuid.uuid4().hex[:12]}",
                customer_email=customer_email,
                customer_name=customer_name,
                status="approved",
                currency=CURRENCY,
                total=total,
                lines=priced,
                notes=notes,
            )
        )
        quote_id = result.inserted_primary_key[0]
        number = f"Q-{datetime.now(UTC).year}-{quote_id:04d}"
        conn.execute(update(quotes).where(quotes.c.id == quote_id).values(number=number))
    return CreatedQuote(
        id=quote_id,
        number=number,
        status="approved",
        customer_email=customer_email,
        total=total,
        lines=priced,
    )
