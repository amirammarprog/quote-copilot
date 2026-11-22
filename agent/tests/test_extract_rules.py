import pytest

from quote_agent.extract import RuleExtractor, find_material
from quote_agent.schemas import ExtractedSpec

rules = RuleExtractor()


def test_plate_triple_dimensions_sorted():
    s = rules.extract_text("Please quote 4 pcs of HDPE plate, 500 x 300 x 10 mm.")
    assert (s.material, s.shape, s.thickness_mm, s.width_mm, s.length_mm, s.quantity) == (
        "PE-HD",
        "plate",
        10,
        300,
        500,
        4,
    )
    assert s.missing_fields() == []


def test_rod_with_diameter_symbol_and_tolerance():
    s = rules.extract_text("We need 12 acetal rods Ø40 x 250 mm, tolerance ±0.05 mm")
    assert (s.material, s.shape, s.diameter_mm, s.length_mm, s.quantity, s.tolerance_mm) == (
        "POM-C",
        "rod",
        40,
        250,
        12,
        0.05,
    )


def test_tube_od_id():
    s = rules.extract_text("Qty: 3 stainless tube OD 60 ID 40, length 400 mm")
    assert (s.material, s.shape, s.diameter_mm, s.inner_diameter_mm, s.length_mm, s.quantity) == (
        "SS-304",
        "tube",
        60,
        40,
        400,
        3,
    )


def test_follow_up_only_sets_changed_fields():
    s = rules.extract_text("Same as last time but 20 mm thick please")
    assert s.refers_to_previous
    assert s.thickness_mm == 20
    assert s.material is None and s.quantity is None


def test_merge_follow_up_onto_previous():
    previous = {
        "material": "PE-HD",
        "shape": "plate",
        "thickness_mm": 10,
        "width_mm": 300,
        "length_mm": 500,
        "quantity": 4,
        "tolerance_mm": None,
    }
    s = ExtractedSpec(refers_to_previous=True, thickness_mm=20).merged_onto(previous)
    assert s.thickness_mm == 20 and s.width_mm == 300 and s.quantity == 4 and s.material == "PE-HD"


def test_missing_fields_reported():
    s = rules.extract_text("Can you quote some PTFE plate 300 x 300?")
    assert s.shape == "plate"
    assert set(s.missing_fields()) == {"thickness_mm", "quantity"}


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("stainless steel sheet", "SS-304"),
        ("mild steel flat", "S235"),
        ("cast nylon blocks", "PA6"),
        ("PE 500 strips", "PE-HD"),
        ("no material named here", None),
    ],
)
def test_find_material(text, code):
    assert find_material(text) == code
