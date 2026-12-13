import pytest

from evals.metrics import (
    cost_usd,
    field_matches,
    lines_match,
    missing_fields_match,
    price_error,
    score_items,
    summarize,
)
from evals.run import check_thresholds, score_case

PLATE = {
    "material": "PE-HD",
    "shape": "plate",
    "thickness_mm": 10,
    "width_mm": 300,
    "length_mm": 500,
    "diameter_mm": None,
    "inner_diameter_mm": None,
    "quantity": 4,
    "tolerance_mm": None,
    "unit": "mm",
    "operation": "cut",
}


def test_field_matches_numbers_strings_and_nulls():
    assert field_matches(10, 10.0)
    assert field_matches(100, 100.4)  # within 0.5%
    assert not field_matches(100, 101)
    assert field_matches("PE-HD", "pe-hd ")
    assert field_matches(None, None)
    assert not field_matches(None, 0.1)
    assert not field_matches(10, None)
    assert not field_matches(True, 1)


def test_perfect_prediction():
    s = score_items([PLATE], [dict(PLATE)])
    assert s["slots"] == s["slots_correct"] == 11
    assert (s["tp"], s["fp"], s["fn"]) == (8, 0, 0)  # 8 non-null expected fields


def test_wrong_value_is_both_false_positive_and_false_negative():
    s = score_items([PLATE], [{**PLATE, "thickness_mm": 12}])
    assert (s["tp"], s["fp"], s["fn"]) == (7, 1, 1)
    assert s["wrong_fields"] == ["0.thickness_mm"]
    assert s["dimensions_ok"] == 0 and s["material_ok"] == 1


def test_guessing_a_null_field_is_a_false_positive():
    s = score_items([{**PLATE, "material": None}], [PLATE])
    assert (s["fp"], s["fn"], s["material_ok"]) == (1, 0, 0)


def test_missing_value_is_a_false_negative():
    s = score_items([PLATE], [{**PLATE, "quantity": None}])
    assert (s["fp"], s["fn"], s["quantity_ok"]) == (0, 1, 0)


def test_missing_or_extra_items_count_as_wrong():
    s = score_items([PLATE, PLATE], [PLATE])
    assert s["items"] == 2 and s["slots"] == 22 and s["slots_correct"] == 11
    assert s["fn"] == 8  # the unmatched expected item's 8 non-null fields
    s = score_items([PLATE], [PLATE, PLATE])
    assert s["fp"] == 8


def test_missing_fields_and_lines():
    assert missing_fields_match([["quantity"], []], [["quantity"], []])
    assert not missing_fields_match([["quantity"]], [[]])
    assert not missing_fields_match([[]], [[], []])
    exp = [{"total": 28.76, "from_offcut": True}]
    assert lines_match(exp, [{"total": 28.76, "from_offcut": True, "unit_price": 7.19}])
    assert not lines_match(exp, [{"total": 28.76, "from_offcut": False}])
    assert not lines_match(exp, None)
    assert lines_match(None, None)


def test_price_error_and_cost():
    assert price_error(100, 101) == pytest.approx(0.01)
    assert price_error(100, None) == 1.0
    assert cost_usd(
        [{"model": "openai/gpt-5-mini", "input_tokens": 1_000_000, "output_tokens": 500_000}]
    ) == (pytest.approx(1.25))
    assert cost_usd([{"model": "groq/openai/gpt-oss-20b", "input_tokens": 9, "output_tokens": 9}]) == 0


def case(expected_items, needs, lines=None, missing=None):
    return {
        "id": "c",
        "split": "test",
        "category": "straightforward",
        "language": "en",
        "expected": {
            "items": expected_items,
            "missing_fields": missing or [[] for _ in expected_items],
            "needs_clarification": needs,
            "refers_to_previous": False,
        },
        "expected_lines": lines,
    }


def test_score_case_and_summary():
    quoted = {
        "status": "awaiting_review",
        "items": [PLATE],
        "missing": [[]],
        "prices": [{"total": 28.76, "from_offcut": True}],
    }
    good = score_case(case([PLATE], False, [{"total": 28.76, "from_offcut": True}]), quoted, 1.0)
    assert good["complete"] and good["clarification_ok"] and good["lines_ok"]

    # Priced although the customer must be asked: an unsafe quote.
    unsafe = score_case(case([{**PLATE, "material": None}], True, missing=[["material"]]), quoted, 3.0)
    assert not unsafe["complete"] and not unsafe["clarification_ok"]

    crashed = score_case(case([PLATE], False, [{"total": 28.76, "from_offcut": True}]), {}, 0.5, error="Boom")
    assert not crashed["complete"] and crashed["fields"]["slots_correct"] == 0

    s = summarize([good, unsafe, crashed])
    assert s["cases"] == 3
    assert s["complete_request_accuracy"] == pytest.approx(1 / 3)
    assert s["unsafe_quotes"] == 1
    assert s["quotable_cases"] == 2 and s["line_price_accuracy"] == pytest.approx(0.5)
    assert 0 < s["field_precision"] < 1 and 0 < s["field_recall"] < 1
    assert s["latency_p50_s"] == pytest.approx(1.0)


def test_check_thresholds():
    s = {"complete_request_accuracy": 0.4, "unsafe_quotes": 3}
    assert check_thresholds(s, {"complete_request_accuracy": {"min": 0.4}, "unsafe_quotes": {"max": 3}}) == []
    fails = check_thresholds(s, {"complete_request_accuracy": {"min": 0.5}, "unsafe_quotes": {"max": 2}})
    assert len(fails) == 2
    assert check_thresholds({}, {"x": {"min": 1}}) == ["x: missing"]
