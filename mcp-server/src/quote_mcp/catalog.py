"""Fictional material catalog used to seed the demo database.

Densities are typical published values for each material family. Prices,
cutting costs and stock levels are invented for this demo and do not
reflect any real supplier.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MaterialSpec:
    code: str
    name: str
    family: str  # "plastic" | "metal"
    density_kg_m3: float
    price_per_kg: float  # fictional, EUR
    cut_cost: float  # fictional, EUR per saw cut
    shapes: tuple[str, ...]
    aliases: tuple[str, ...] = field(default_factory=tuple)
    datasheet: str = ""


MATERIALS: tuple[MaterialSpec, ...] = (
    MaterialSpec(
        code="PE-HD",
        name="Polyethylene HD (PE 500)",
        family="plastic",
        density_kg_m3=950,
        price_per_kg=4.20,
        cut_cost=1.50,
        shapes=("plate", "rod"),
        aliases=("hdpe", "pe-hd", "pehd", "pe500", "pe 500", "polyethylene"),
        datasheet=(
            "Tough, low-friction thermoplastic with very low water absorption. "
            "Food contact grades available. Service temperature -100 to +80 C. "
            "Easy to saw and mill; expect thermal expansion of about 0.2 mm per "
            "metre per 10 C, so tolerances tighter than +/-0.2 mm need machining."
        ),
    ),
    MaterialSpec(
        code="PP-H",
        name="Polypropylene homopolymer",
        family="plastic",
        density_kg_m3=905,
        price_per_kg=4.00,
        cut_cost=1.50,
        shapes=("plate", "rod"),
        aliases=("pp", "pp-h", "polypropylene"),
        datasheet=(
            "Light, chemically resistant thermoplastic used for tanks and "
            "chemical process equipment. Weldable. Service temperature 0 to +100 C. "
            "Becomes brittle below 0 C."
        ),
    ),
    MaterialSpec(
        code="POM-C",
        name="Polyacetal copolymer (POM-C)",
        family="plastic",
        density_kg_m3=1410,
        price_per_kg=7.50,
        cut_cost=2.00,
        shapes=("plate", "rod"),
        aliases=("pom", "pom-c", "acetal", "polyacetal"),
        datasheet=(
            "Stiff engineering plastic with excellent dimensional stability and "
            "machinability. Good choice for gears, bushes and precision parts "
            "where tolerances down to +/-0.05 mm are needed."
        ),
    ),
    MaterialSpec(
        code="PA6",
        name="Polyamide 6 (cast)",
        family="plastic",
        density_kg_m3=1140,
        price_per_kg=8.00,
        cut_cost=2.00,
        shapes=("plate", "rod"),
        aliases=("pa6", "pa 6", "polyamide", "nylon"),
        datasheet=(
            "Wear-resistant engineering plastic for rollers, sliding pads and "
            "sheaves. Absorbs up to 3% moisture, which changes dimensions; "
            "condition parts before tight-tolerance machining."
        ),
    ),
    MaterialSpec(
        code="PMMA",
        name="Acrylic sheet (PMMA, cast)",
        family="plastic",
        density_kg_m3=1190,
        price_per_kg=6.50,
        cut_cost=2.50,
        shapes=("plate", "rod"),
        aliases=("pmma", "acrylic", "acrylic glass"),
        datasheet=(
            "Transparent, UV-stable sheet for guards, displays and windows. "
            "Brittle under impact; saw with fine-tooth blades and polish edges "
            "for optical clarity."
        ),
    ),
    MaterialSpec(
        code="PTFE",
        name="Polytetrafluoroethylene (PTFE, virgin)",
        family="plastic",
        density_kg_m3=2170,
        price_per_kg=22.00,
        cut_cost=2.50,
        shapes=("plate", "rod", "tube"),
        aliases=("ptfe", "fluoropolymer"),
        datasheet=(
            "Highest chemical resistance and lowest friction of common plastics. "
            "Service temperature -200 to +260 C. Soft and prone to creep; not "
            "suitable for structural loads."
        ),
    ),
    MaterialSpec(
        code="PEEK",
        name="Polyetheretherketone (PEEK, natural)",
        family="plastic",
        density_kg_m3=1310,
        price_per_kg=120.00,
        cut_cost=3.00,
        shapes=("plate", "rod"),
        aliases=("peek", "polyetheretherketone"),
        datasheet=(
            "High-performance plastic for continuous use up to +250 C with high "
            "strength and chemical resistance. Expensive: quote offcuts first "
            "whenever they fit."
        ),
    ),
    MaterialSpec(
        code="AL-5083",
        name="Aluminium 5083 H111",
        family="metal",
        density_kg_m3=2660,
        price_per_kg=9.50,
        cut_cost=5.00,
        shapes=("plate", "rod", "tube"),
        aliases=("aluminium", "aluminum", "alu", "5083", "al5083", "al-5083"),
        datasheet=(
            "Marine-grade aluminium alloy with good corrosion resistance and "
            "weldability. Sawn plate edges are within +/-0.5 mm; tighter "
            "tolerances need milling."
        ),
    ),
    MaterialSpec(
        code="SS-304",
        name="Stainless steel 304 (1.4301)",
        family="metal",
        density_kg_m3=7930,
        price_per_kg=6.80,
        cut_cost=8.00,
        shapes=("plate", "rod", "tube"),
        aliases=("stainless", "stainless steel", "inox", "304", "ss304", "ss-304", "1.4301"),
        datasheet=(
            "General-purpose austenitic stainless steel for food and process "
            "equipment. Work-hardens when cut; saw cutting is slower and costs "
            "more per cut than mild steel."
        ),
    ),
    MaterialSpec(
        code="S235",
        name="Structural steel S235JR",
        family="metal",
        density_kg_m3=7850,
        price_per_kg=1.90,
        cut_cost=4.00,
        shapes=("plate", "rod", "tube"),
        aliases=("s235", "s235jr", "mild steel", "carbon steel", "steel"),
        datasheet=(
            "Low-cost structural steel for frames and brackets. Not corrosion "
            "resistant; supplied with mill scale unless otherwise requested."
        ),
    ),
)

MATERIALS_BY_CODE = {m.code: m for m in MATERIALS}

# Fictional customers. Domains use the reserved .example TLD.
CUSTOMERS: tuple[tuple[str, str], ...] = (
    ("Atlas Conveyors", "purchasing@atlas-conveyors.example"),
    ("Brightline Packaging", "buyer@brightline-packaging.example"),
    ("Cedar Marine Works", "orders@cedar-marine.example"),
    ("Delta Food Machines", "procurement@delta-food.example"),
    ("Ember Automation", "parts@ember-automation.example"),
    ("Fjord Labs", "lab@fjord-labs.example"),
)


def resolve_material(query: str) -> MaterialSpec | None:
    """Find a material by code, name or alias (case-insensitive)."""
    q = query.strip().lower()
    if not q:
        return None
    for m in MATERIALS:
        if q == m.code.lower() or q == m.name.lower() or q in m.aliases:
            return m
    # Fall back to substring match on aliases, longest alias first so that
    # "stainless steel" wins over "steel".
    candidates = sorted(
        ((alias, m) for m in MATERIALS for alias in (*m.aliases, m.code.lower())),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    for alias, m in candidates:
        if alias in q:
            return m
    return None
