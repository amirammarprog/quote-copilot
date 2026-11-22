"""Seed the database with fictional, deterministic demo data.

python -m quote_mcp.seed --reset            # 10 materials, 500 offcuts, 24 past quotes
python -m quote_mcp.seed --export ../data/knowledge   # also write RAG documents
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import Engine, delete, insert

from .catalog import CUSTOMERS, MATERIALS, MaterialSpec
from .db import create_schema, get_engine, materials, quotes, stock_pieces
from .pricing import Dimensions, price_parts

SEED = 42
N_PIECES = 500
N_PAST_QUOTES = 24

PLATE_THICKNESSES = (3, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50)
ROD_DIAMETERS = (10, 16, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150)
TUBES = ((40, 30), (50, 40), (60, 40), (80, 60), (100, 80))  # (OD, ID)


def material_rows() -> list[dict]:
    return [
        {
            "code": m.code,
            "name": m.name,
            "family": m.family,
            "density_kg_m3": m.density_kg_m3,
            "price_per_kg": m.price_per_kg,
            "cut_cost": m.cut_cost,
            "shapes": list(m.shapes),
            "aliases": list(m.aliases),
            "datasheet": m.datasheet,
        }
        for m in MATERIALS
    ]


def _random_piece(rng: random.Random, m: MaterialSpec) -> dict:
    shape = rng.choices(m.shapes, weights=[6, 3, 1][: len(m.shapes)])[0]
    row: dict = {
        "material_code": m.code,
        "shape": shape,
        "thickness_mm": None,
        "width_mm": None,
        "diameter_mm": None,
        "inner_diameter_mm": None,
        "location": f"R{rng.randint(1, 12):02d}-{rng.choice('ABCDEF')}",
        "status": "reserved" if rng.random() < 0.1 else "available",
    }
    if shape == "plate":
        row["thickness_mm"] = float(rng.choice(PLATE_THICKNESSES))
        row["width_mm"] = float(rng.randrange(100, 1010, 10))
        row["length_mm"] = float(rng.randrange(max(200, int(row["width_mm"])), 2010, 10))
    elif shape == "rod":
        row["diameter_mm"] = float(rng.choice(ROD_DIAMETERS))
        row["length_mm"] = float(rng.randrange(100, 1010, 10))
    else:
        od, inner = rng.choice(TUBES)
        row["diameter_mm"], row["inner_diameter_mm"] = float(od), float(inner)
        row["length_mm"] = float(rng.randrange(100, 1010, 10))
    return row


def stock_rows(rng: random.Random) -> list[dict]:
    return [_random_piece(rng, rng.choice(MATERIALS)) for _ in range(N_PIECES)]


def past_quote_rows(rng: random.Random) -> list[dict]:
    rows = []
    start = datetime(2025, 9, 1, 9, 0, tzinfo=UTC)
    for i in range(N_PAST_QUOTES):
        m = rng.choice(MATERIALS)
        shape = rng.choice(m.shapes)
        if shape == "plate":
            dims = Dimensions(
                shape="plate",
                thickness_mm=float(rng.choice(PLATE_THICKNESSES)),
                width_mm=float(rng.randrange(50, 410, 10)),
                length_mm=float(rng.randrange(100, 810, 10)),
            )
        elif shape == "rod":
            dims = Dimensions(
                shape="rod",
                diameter_mm=float(rng.choice(ROD_DIAMETERS)),
                length_mm=float(rng.randrange(50, 510, 10)),
            )
        else:
            od, inner = rng.choice(TUBES)
            dims = Dimensions(
                shape="tube",
                diameter_mm=float(od),
                inner_diameter_mm=float(inner),
                length_mm=float(rng.randrange(50, 510, 10)),
            )
        qty = rng.choice((1, 2, 4, 5, 10, 20, 50))
        tolerance = rng.choice((None, None, 0.5, 0.1))
        price = price_parts(
            dims,
            qty,
            density_kg_m3=m.density_kg_m3,
            price_per_kg=m.price_per_kg,
            cut_cost=m.cut_cost,
            family=m.family,
            tolerance_mm=tolerance,
        ).rounded()
        name, email = rng.choice(CUSTOMERS)
        line = {
            "material_code": m.code,
            "shape": shape,
            "thickness_mm": dims.thickness_mm,
            "width_mm": dims.width_mm,
            "length_mm": dims.length_mm,
            "diameter_mm": dims.diameter_mm,
            "inner_diameter_mm": dims.inner_diameter_mm,
            "quantity": qty,
            "tolerance_mm": tolerance,
            "from_offcut": False,
            **price,
        }
        rows.append(
            {
                "number": f"Q-2025-{i + 1:04d}",
                "customer_email": email,
                "customer_name": name,
                "status": "sent",
                "currency": "EUR",
                "total": price["total"],
                "lines": [line],
                "notes": None,
                "created_at": start + timedelta(days=3 * i),
            }
        )
    return rows


def seed(engine: Engine, *, reset: bool = True) -> dict[str, int]:
    rng = random.Random(SEED)
    create_schema(engine, reset=reset)
    stock = stock_rows(rng)
    past = past_quote_rows(rng)
    with engine.begin() as conn:
        for table in (quotes, stock_pieces, materials):
            conn.execute(delete(table))
        conn.execute(insert(materials), material_rows())
        conn.execute(insert(stock_pieces), stock)
        conn.execute(insert(quotes), past)
    return {"materials": len(MATERIALS), "stock_pieces": len(stock), "quotes": len(past)}


def export_knowledge(out_dir: Path) -> None:
    """Write the documents the agent indexes for retrieval (datasheets + past quotes)."""
    rng = random.Random(SEED)
    stock_rows(rng)  # advance the RNG exactly as seed() does
    past = past_quote_rows(rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "datasheets.jsonl").open("w", encoding="utf-8") as f:
        for m in MATERIALS:
            doc = {
                "id": f"datasheet:{m.code}",
                "kind": "datasheet",
                "material_code": m.code,
                "text": f"{m.name} ({m.code}). Density {m.density_kg_m3:g} kg/m3. "
                f"Available as {', '.join(m.shapes)}. {m.datasheet}",
            }
            f.write(json.dumps(doc) + "\n")
    with (out_dir / "past_quotes.jsonl").open("w", encoding="utf-8") as f:
        for q in past:
            ln = q["lines"][0]
            if ln["shape"] == "plate":
                size = f"{ln['thickness_mm']:g} x {ln['width_mm']:g} x {ln['length_mm']:g} mm"
            elif ln["shape"] == "rod":
                size = f"dia {ln['diameter_mm']:g} x {ln['length_mm']:g} mm"
            else:
                size = f"OD {ln['diameter_mm']:g} / ID {ln['inner_diameter_mm']:g} x {ln['length_mm']:g} mm"
            doc = {
                "id": f"quote:{q['number']}",
                "kind": "past_quote",
                "material_code": ln["material_code"],
                "customer_email": q["customer_email"],
                "text": f"Quote {q['number']} for {q['customer_name']}: {ln['quantity']} x "
                f"{ln['material_code']} {ln['shape']} {size}, tolerance "
                f"{ln['tolerance_mm'] if ln['tolerance_mm'] is not None else 'standard'}, "
                f"total {q['total']:.2f} EUR.",
            }
            f.write(json.dumps(doc) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--reset", action="store_true", help="drop and recreate tables")
    parser.add_argument("--export", type=Path, default=None, help="write RAG documents here")
    args = parser.parse_args()
    counts = seed(get_engine(args.database_url), reset=args.reset)
    print(f"Seeded: {counts}")
    if args.export:
        export_knowledge(args.export)
        print(f"Exported knowledge documents to {args.export}")


if __name__ == "__main__":
    main()
