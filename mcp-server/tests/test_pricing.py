import math

import pytest

from quote_mcp.catalog import resolve_material
from quote_mcp.pricing import (
    Dimensions,
    PricingError,
    parts_per_bar,
    parts_per_plate,
    price_parts,
    volume_m3,
    weight_kg,
)


def test_plate_weight_by_hand():
    # 10 x 300 x 500 mm = 1.5e6 mm3 = 0.0015 m3; x 950 kg/m3 = 1.425 kg
    d = Dimensions(shape="plate", thickness_mm=10, width_mm=300, length_mm=500)
    assert volume_m3(d) == pytest.approx(0.0015)
    assert weight_kg(d, 950) == pytest.approx(1.425)


def test_rod_and_tube_volume():
    rod = Dimensions(shape="rod", diameter_mm=50, length_mm=1000)
    assert volume_m3(rod) == pytest.approx(math.pi * 25**2 * 1000 / 1e9)
    tube = Dimensions(shape="tube", diameter_mm=60, inner_diameter_mm=40, length_mm=1000)
    assert volume_m3(tube) == pytest.approx(math.pi * (30**2 - 20**2) * 1000 / 1e9)


def test_price_plate_by_hand():
    # 4 x HDPE 10x300x500: material 1.425 * 4.20 * 4 = 23.94; cuts 2 * 1.50 * 4 = 12.00
    d = Dimensions(shape="plate", thickness_mm=10, width_mm=300, length_mm=500)
    b = price_parts(d, 4, density_kg_m3=950, price_per_kg=4.20, cut_cost=1.50, family="plastic")
    assert b.rounded() == {
        "unit_weight_kg": 1.425,
        "total_weight_kg": 5.7,
        "material_cost": 23.94,
        "cutting_cost": 12.0,
        "precision_cost": 0.0,
        "total": 35.94,
        "unit_price": 8.98,
    }


def test_offcut_discount_and_precision_surcharge():
    d = Dimensions(shape="plate", thickness_mm=10, width_mm=300, length_mm=500)
    kw = dict(density_kg_m3=950, price_per_kg=4.20, cut_cost=1.50, family="plastic")
    offcut = price_parts(d, 4, from_offcut=True, **kw)
    assert offcut.material_cost == pytest.approx(23.94 * 0.7)
    tight = price_parts(d, 4, tolerance_mm=0.1, **kw)
    assert tight.precision_cost == pytest.approx(0.15 * 35.94)
    loose = price_parts(d, 4, tolerance_mm=0.5, **kw)
    assert loose.precision_cost == 0


def test_metal_saw_tolerance_is_looser():
    d = Dimensions(shape="rod", diameter_mm=20, length_mm=100)
    kw = dict(density_kg_m3=7930, price_per_kg=6.80, cut_cost=8.0, family="metal")
    assert price_parts(d, 1, tolerance_mm=0.3, **kw).precision_cost > 0
    assert price_parts(d, 1, tolerance_mm=0.5, **kw).precision_cost == 0


@pytest.mark.parametrize(
    "dims",
    [
        Dimensions(shape="plate", length_mm=100, width_mm=100),
        Dimensions(shape="rod", length_mm=100),
        Dimensions(shape="tube", length_mm=100, diameter_mm=40, inner_diameter_mm=40),
        Dimensions(shape="plate", length_mm=-1, width_mm=10, thickness_mm=10),
    ],
)
def test_invalid_dimensions(dims):
    with pytest.raises(PricingError):
        volume_m3(dims)


def test_nesting_counts_kerf_and_rotation():
    # Two 300 mm parts need 300 + 3 (kerf) + 300 = 603 mm.
    assert parts_per_plate(600, 600, 300, 300) == 1
    assert parts_per_plate(603, 603, 300, 300) == 4
    # A 150 x 400 part only fits a 1000 x 200 strip when rotated: 2 parts.
    assert parts_per_plate(1000, 200, 150, 400) == 2
    assert parts_per_plate(100, 100, 300, 500) == 0
    assert parts_per_bar(1000, 247) == 4
    assert parts_per_bar(100, 247) == 0


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("inox", "SS-304"),
        ("Stainless steel 304", "SS-304"),
        ("mild steel", "S235"),
        ("acetal", "POM-C"),
        ("PE 500", "PE-HD"),
        ("nylon", "PA6"),
        ("black POM-C rod", "POM-C"),
    ],
)
def test_resolve_material_aliases(query, code):
    m = resolve_material(query)
    assert m is not None and m.code == code


def test_resolve_material_unknown():
    assert resolve_material("unobtainium") is None
    assert resolve_material("") is None
