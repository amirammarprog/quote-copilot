import pytest
from sqlalchemy import func, select

from quote_mcp import tools
from quote_mcp.db import materials, quotes, stock_pieces
from quote_mcp.tools import PartSpec, ToolInputError


def test_seed_counts(engine):
    with engine.connect() as conn:
        assert conn.scalar(select(func.count()).select_from(materials)) == 10
        assert conn.scalar(select(func.count()).select_from(stock_pieces)) == 500
        assert conn.scalar(select(func.count()).select_from(quotes)) == 24


def test_seed_is_deterministic(engine):
    from quote_mcp.seed import seed

    with engine.connect() as conn:
        first = conn.execute(select(stock_pieces).order_by(stock_pieces.c.id).limit(5)).all()
    seed(engine, reset=True)
    with engine.connect() as conn:
        second = conn.execute(select(stock_pieces).order_by(stock_pieces.c.id).limit(5)).all()
    assert [r[1:] for r in first] == [r[1:] for r in second]


def test_get_material_by_alias(engine):
    m = tools.get_material(engine, "inox")
    assert m.code == "SS-304"
    assert m.density_kg_m3 == 7930
    assert "plate" in m.shapes


def test_get_material_unknown_lists_codes(engine):
    with pytest.raises(ToolInputError, match="Known codes: .*POM-C"):
        tools.get_material(engine, "unobtainium")


def _any_plate(engine):
    with engine.connect() as conn:
        return (
            conn.execute(
                select(stock_pieces)
                .where(stock_pieces.c.shape == "plate", stock_pieces.c.status == "available")
                .order_by(stock_pieces.c.id)
            )
            .mappings()
            .first()
        )


def test_search_stock_finds_fitting_offcut(engine):
    piece = _any_plate(engine)
    part = PartSpec(
        material=piece["material_code"],
        shape="plate",
        thickness_mm=piece["thickness_mm"],
        width_mm=50,
        length_mm=50,
        quantity=1,
    )
    result = tools.search_stock(engine, part, limit=100)
    assert result.material_code == piece["material_code"]
    assert piece["id"] in [c.id for c in result.candidates]
    assert result.covers_quantity
    assert all(c.thickness_mm == piece["thickness_mm"] for c in result.candidates)
    # smallest pieces first
    sizes = [c.width_mm * c.length_mm for c in result.candidates]
    assert sizes == sorted(sizes)


def test_search_stock_skips_reserved_and_too_small(engine):
    piece = _any_plate(engine)
    huge = PartSpec(
        material=piece["material_code"],
        shape="plate",
        thickness_mm=piece["thickness_mm"],
        width_mm=5000,
        length_mm=5000,
    )
    result = tools.search_stock(engine, huge)
    assert result.candidates == []
    assert result.total_parts_available == 0
    assert not result.covers_quantity


def test_search_stock_rejects_bad_dimensions(engine):
    with pytest.raises(ToolInputError, match="thickness_mm"):
        tools.search_stock(engine, PartSpec(material="PP", shape="plate", width_mm=10, length_mm=10))


def test_price_cut_matches_hand_calculation(engine):
    part = PartSpec(material="HDPE", shape="plate", thickness_mm=10, width_mm=300, length_mm=500, quantity=4)
    p = tools.price_cut(engine, part)
    assert p.material_code == "PE-HD"
    assert p.unit_weight_kg == 1.425
    assert p.total == 35.94
    assert p.currency == "EUR"


def test_price_cut_rejects_unstocked_shape(engine):
    part = PartSpec(material="POM-C", shape="tube", diameter_mm=40, inner_diameter_mm=30, length_mm=100)
    with pytest.raises(ToolInputError, match="not stocked as tube"):
        tools.price_cut(engine, part)


def test_create_quote_recomputes_and_persists(engine):
    line = PartSpec(material="HDPE", shape="plate", thickness_mm=10, width_mm=300, length_mm=500, quantity=4)
    q = tools.create_quote(engine, "buyer@example.test", [line, line], customer_name="Test Buyer")
    assert q.total == pytest.approx(71.88)
    assert q.number.startswith("Q-") and q.number.endswith(f"{q.id:04d}")
    with engine.connect() as conn:
        row = conn.execute(select(quotes).where(quotes.c.id == q.id)).mappings().one()
    assert row["status"] == "approved"
    assert row["total"] == pytest.approx(71.88)
    assert len(row["lines"]) == 2


def test_create_quote_validates_input(engine):
    with pytest.raises(ToolInputError):
        tools.create_quote(engine, "buyer@example.test", [])
    line = PartSpec(material="PP", shape="rod", diameter_mm=20, length_mm=100)
    with pytest.raises(ToolInputError):
        tools.create_quote(engine, "not-an-email", [line])
