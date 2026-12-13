"""Integrity checks on the gold set: schema, split, coverage, label consistency, and that the
hand-computed prices agree with the real pricing tool."""

import json
from collections import Counter
from pathlib import Path

import jsonschema
import pytest

from evals.run import CASES, load_cases
from quote_agent.schemas import ExtractedSpec
from quote_mcp.db import get_engine
from quote_mcp.seed import seed
from quote_mcp.tools import PartSpec, price_cut, search_stock

SCHEMA = json.loads((Path(CASES).parent / "case.schema.json").read_text(encoding="utf-8"))
ALL = load_cases()


def test_forty_unique_cases():
    assert len(ALL) == 40
    assert len({c["id"] for c in ALL}) == 40
    assert len({c["request"]["body"] for c in ALL}) == 40  # no duplicated emails


@pytest.mark.parametrize("case", ALL, ids=[c["id"] for c in ALL])
def test_case_matches_schema(case):
    jsonschema.validate(case, SCHEMA)


def test_split_and_coverage():
    splits = Counter(c["split"] for c in ALL)
    assert splits == {"dev": 10, "test": 30}
    assert all(c["id"].startswith(c["split"] + "-") for c in ALL)
    test = [c for c in ALL if c["split"] == "test"]
    assert set(Counter(c["category"] for c in test)) == {
        "straightforward",
        "multi_item",
        "incomplete",
        "ambiguous",
    }
    assert min(Counter(c["category"] for c in test).values()) >= 5
    assert Counter(c["language"] for c in test)["fr"] >= 5
    assert sum(len(c["expected"]["items"]) > 1 for c in ALL) >= 6


@pytest.mark.parametrize("case", ALL, ids=[c["id"] for c in ALL])
def test_labels_are_consistent(case):
    exp = case["expected"]
    items = [ExtractedSpec(**i) for i in exp["items"]]
    assert exp["missing_fields"] == [i.missing_fields() for i in items]
    problems = any(exp["missing_fields"]) or any(i.validation_issues() for i in items) or not items
    if problems:
        assert exp["needs_clarification"]
    quotable = not exp["needs_clarification"]
    assert (case["expected_lines"] is not None) == quotable
    if quotable:
        assert len(case["expected_lines"]) == len(items)
        assert case["expected_tools"] == ["get_material", "search_stock", "price_cut"] * len(items)
    if case.get("memory"):
        assert exp["refers_to_previous"]
    if case["category"] == "multi_item":
        assert len(items) > 1


@pytest.fixture(scope="module")
def engine():
    e = get_engine("sqlite:///:memory:")
    seed(e)
    return e


QUOTABLE = [c for c in ALL if c["expected_lines"]]


@pytest.mark.parametrize("case", QUOTABLE, ids=[c["id"] for c in QUOTABLE])
def test_hand_computed_prices_match_the_pricing_tool(case, engine):
    for item, line in zip(case["expected"]["items"], case["expected_lines"], strict=True):
        spec = ExtractedSpec(**item)
        stock = search_stock(engine, PartSpec(**spec.tool_args()))
        assert stock.covers_quantity == line["from_offcut"], "offcut availability"
        part = PartSpec(**spec.tool_args(), tolerance_mm=spec.tolerance_mm, from_offcut=line["from_offcut"])
        price = price_cut(engine, part)
        assert price.total == pytest.approx(line["total"], abs=0.011)
