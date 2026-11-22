import pytest

from metrics import (
    cost_usd,
    field_accuracy,
    field_matches,
    price_error,
    summarize,
    tool_calls_correct,
)
from run_evals import check_thresholds


def test_field_matches_numbers_strings_and_nulls():
    assert field_matches(10, 10.0)
    assert field_matches(100, 100.4)  # within 0.5%
    assert not field_matches(100, 101)
    assert field_matches("PE-HD", "pe-hd ")
    assert field_matches(None, None)
    assert not field_matches(None, 0.1)
    assert not field_matches(10, None)


def test_field_accuracy_reports_wrong_fields():
    acc, wrong = field_accuracy(
        {"material": "PE-HD", "thickness_mm": 10, "quantity": 4, "tolerance_mm": None},
        {"material": "PE-HD", "thickness_mm": 12, "quantity": 4, "tolerance_mm": None},
    )
    assert acc == pytest.approx(0.75)
    assert wrong == ["thickness_mm"]
    assert field_accuracy({"quantity": 1}, None) == (0.0, ["quantity"])


def test_price_error():
    assert price_error(100, 101) == pytest.approx(0.01)
    assert price_error(100, None) == 1.0


def test_tool_calls_correct():
    calls = [
        {"name": "get_material", "args": {}, "ok": True},
        {"name": "search_stock", "args": {}, "ok": True},
        {"name": "price_cut", "args": {"from_offcut": True}, "ok": True},
    ]
    expected = ["get_material", "search_stock", "price_cut"]
    assert tool_calls_correct(expected, calls, True)
    assert not tool_calls_correct(expected, calls, False)
    assert not tool_calls_correct(expected, calls[:2])
    assert not tool_calls_correct(expected, [*calls[:2], {**calls[2], "ok": False}])


def test_cost_usd():
    usage = [{"model": "gpt-5-mini", "input_tokens": 1_000_000, "output_tokens": 500_000}]
    assert cost_usd(usage) == pytest.approx(0.25 + 1.0)
    assert cost_usd([{"model": "unknown", "input_tokens": 5, "output_tokens": 5}]) == 0


def test_summarize_and_thresholds():
    rows = [
        {
            "field_accuracy": 1.0,
            "price_error": 0.0,
            "tool_calls_correct": True,
            "cost_usd": 0.001,
            "latency_s": 1.0,
        },
        {
            "field_accuracy": 0.5,
            "price_error": 0.02,
            "tool_calls_correct": False,
            "cost_usd": 0.003,
            "latency_s": 3.0,
        },
    ]
    s = summarize(rows)
    assert s["field_accuracy"] == pytest.approx(0.75)
    assert s["exact_spec_rate"] == pytest.approx(0.5)
    assert s["tool_call_accuracy"] == pytest.approx(0.5)
    assert s["cost_per_request_usd"] == pytest.approx(0.002)
    assert s["latency_p50_s"] == pytest.approx(2.0)
    failures = check_thresholds(s, {"field_accuracy": {"min": 0.9}, "latency_p95_s": {"max": 10}})
    assert len(failures) == 1 and failures[0].startswith("field_accuracy")
