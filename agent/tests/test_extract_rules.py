import pytest

from quote_agent.extract import RuleExtractor, find_material, find_materials
from quote_agent.schemas import ExtractedSpec, QuoteExtraction

rules = RuleExtractor()


def one(text: str) -> ExtractedSpec:
    result = rules.extract_text(text)
    assert len(result.items) == 1
    return result.items[0]


def test_plate_triple_dimensions_sorted():
    s = one("Please quote 4 pcs of HDPE plate, 500 x 300 x 10 mm.")
    assert (s.material, s.shape, s.thickness_mm, s.width_mm, s.length_mm, s.quantity, s.unit) == (
        "PE-HD",
        "plate",
        10,
        300,
        500,
        4,
        "mm",
    )
    assert s.missing_fields() == []


def test_rod_with_diameter_symbol_tolerance_and_machining():
    s = one("We need 12 acetal rods Ø40 x 250 mm for turned bushes, tolerance ±0.05 mm")
    assert (s.material, s.shape, s.diameter_mm, s.length_mm, s.quantity, s.tolerance_mm) == (
        "POM-C",
        "rod",
        40,
        250,
        12,
        0.05,
    )
    assert s.operation == "machine"


def test_tube_od_id():
    s = one("Qty: 3 stainless tube OD 60 ID 40, length 400 mm")
    assert (s.material, s.shape, s.diameter_mm, s.inner_diameter_mm, s.length_mm, s.quantity) == (
        "SS-304",
        "tube",
        60,
        40,
        400,
        3,
    )


def test_centimetres_converted():
    s = one("We need 4 acrylic sheets 50 x 40 cm, 5 mm thick")
    assert (s.thickness_mm, s.width_mm, s.length_mm, s.unit) == (5, 400, 500, "mixed")


def test_bullet_list_gives_one_item_per_line():
    result = rules.extract_text(
        "Please quote:\n- 2 x PA6 plate 20 x 300 x 600 mm\n- 5 x PA6 rod dia 60 x 150 mm"
    )
    assert [(i.shape, i.quantity) for i in result.items] == [("plate", 2), ("rod", 5)]
    assert result.items[1].diameter_mm == 60 and result.items[1].length_mm == 150


def test_open_material_choice_is_not_guessed():
    result = rules.extract_text("Nylon or acetal rod, 30 mm dia, 10 pieces 200 long")
    assert result.items[0].material is None
    assert result.requires_clarification()
    assert result.ambiguities


def test_follow_up_only_sets_changed_fields():
    result = rules.extract_text("Same as last time but 20 mm thick please")
    assert result.refers_to_previous
    s = result.items[0]
    assert s.thickness_mm == 20
    assert s.material is None and s.quantity is None


def test_merge_follow_up_onto_previous():
    previous = [
        {
            "material": "PE-HD",
            "shape": "plate",
            "thickness_mm": 10,
            "width_mm": 300,
            "length_mm": 500,
            "quantity": 4,
        }
    ]
    merged = QuoteExtraction(items=[ExtractedSpec(thickness_mm=20)], refers_to_previous=True).merged_onto(
        previous
    )
    s = merged.items[0]
    assert s.thickness_mm == 20 and s.width_mm == 300 and s.quantity == 4 and s.material == "PE-HD"


def test_follow_up_without_history_needs_clarification():
    result = rules.extract_text("Same as last time please, but 10 pieces.").merged_onto(None)
    assert result.requires_clarification()
    assert any("previous order" in i for i in result.issues())


def test_missing_fields_reported():
    s = one("Can you quote some PTFE plate 300 x 300?")
    assert s.shape == "plate"
    assert set(s.missing_fields()) == {"thickness_mm", "quantity"}


def test_impossible_tube_is_flagged():
    s = ExtractedSpec(
        material="AL-5083", shape="tube", diameter_mm=40, inner_diameter_mm=50, length_mm=300, quantity=4
    )
    assert s.missing_fields() == []
    assert s.validation_issues() == ["inner diameter must be smaller than outer diameter"]
    assert QuoteExtraction(items=[s]).requires_clarification()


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


def test_find_materials_in_order():
    assert find_materials("PA6 plate and PTFE rod") == ["PA6", "PTFE"]
