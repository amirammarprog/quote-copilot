"""Scoring for the gold set. Pure functions, unit-tested in tests/test_metrics.py.

Items are aligned by position (the gold set lists items in email order). A predicted item with
no expected counterpart, or the reverse, counts as wrong on every field.

Definitions (per item field, over the 11 fields in ITEM_FIELDS):
- exact field accuracy: share of field slots where prediction == expected, nulls included.
- precision / recall / F1 over non-null values, as in slot filling:
    TP = expected non-null and predicted equal
    FP = predicted non-null and (expected null or different)
    FN = expected non-null and (predicted null or different)
- material / quantity / unit / operation accuracy: share of items with that field right.
- dimension accuracy: share of items with all five dimension fields right.
- missing-field detection: share of cases whose per-item missing-field sets match exactly.
- clarification accuracy: share of cases where "ask the customer" was decided correctly.
- complete request accuracy: item count, every field, the clarification decision and, for
  quotable cases, every line price (within 0.5%) and offcut choice right.
"""

from __future__ import annotations

import math
import statistics

ITEM_FIELDS = (
    "material",
    "shape",
    "thickness_mm",
    "width_mm",
    "length_mm",
    "diameter_mm",
    "inner_diameter_mm",
    "quantity",
    "tolerance_mm",
    "unit",
    "operation",
)
DIMENSION_FIELDS = ("thickness_mm", "width_mm", "length_mm", "diameter_mm", "inner_diameter_mm")

# USD per 1M tokens (input, output). The Groq free plan and local Ollama cost nothing; paid
# rates are listed only for the optional OpenAI adapter. Unknown models count as 0.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-5-mini": (0.25, 2.00),
}


def field_matches(expected, actual, rel_tol: float = 0.005) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=rel_tol, abs_tol=1e-9)
    return str(expected).strip().lower() == str(actual).strip().lower()


def _pairs(expected: list[dict], predicted: list[dict]) -> list[tuple[dict, dict]]:
    n = max(len(expected), len(predicted))
    return [
        (expected[i] if i < len(expected) else {}, predicted[i] if i < len(predicted) else {})
        for i in range(n)
    ]


def score_items(expected: list[dict], predicted: list[dict]) -> dict:
    """Field counts for one case."""
    out = {
        "slots": 0,
        "slots_correct": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "items": 0,
        "material_ok": 0,
        "dimensions_ok": 0,
        "quantity_ok": 0,
        "unit_ok": 0,
        "operation_ok": 0,
        "wrong_fields": [],
    }
    for i, (exp, pred) in enumerate(_pairs(expected, predicted)):
        out["items"] += 1
        unmatched = not exp or not pred
        for f in ITEM_FIELDS:
            e, p = exp.get(f), pred.get(f)
            ok = not unmatched and field_matches(e, p)
            out["slots"] += 1
            out["slots_correct"] += ok
            if ok and e is not None:
                out["tp"] += 1
            if p is not None and not ok:
                out["fp"] += 1
            if e is not None and not ok:
                out["fn"] += 1
            if not ok:
                out["wrong_fields"].append(f"{i}.{f}")
        if not unmatched:
            out["material_ok"] += field_matches(exp.get("material"), pred.get("material"))
            out["dimensions_ok"] += all(field_matches(exp.get(f), pred.get(f)) for f in DIMENSION_FIELDS)
            out["quantity_ok"] += field_matches(exp.get("quantity"), pred.get("quantity"))
            out["unit_ok"] += field_matches(exp.get("unit"), pred.get("unit"))
            out["operation_ok"] += field_matches(exp.get("operation"), pred.get("operation"))
    return out


def missing_fields_match(expected: list[list[str]], predicted: list[list[str]]) -> bool:
    return len(expected) == len(predicted) and all(
        set(e) == set(p) for e, p in zip(expected, predicted, strict=True)
    )


def lines_match(expected: list[dict] | None, prices: list[dict] | None, rel_tol: float = 0.005) -> bool:
    if not expected:
        return True
    if not prices or len(prices) != len(expected):
        return False
    return all(
        field_matches(e["total"], p["total"], rel_tol) and bool(e["from_offcut"]) == bool(p["from_offcut"])
        for e, p in zip(expected, prices, strict=True)
    )


def price_error(expected_total: float, actual_total: float | None) -> float:
    """Absolute relative error. A missing price counts as 100% error."""
    if actual_total is None:
        return 1.0
    return abs(actual_total - expected_total) / expected_total


def cost_usd(usage: list[dict]) -> float:
    total = 0.0
    for u in usage:
        inp, out = MODEL_PRICES.get(u["model"], (0.0, 0.0))
        total += u["input_tokens"] / 1e6 * inp + u["output_tokens"] / 1e6 * out
    return total


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def summarize(rows: list[dict]) -> dict:
    """Aggregate per-case rows (as produced by evals.run.score_case)."""
    n = len(rows)
    if not n:
        return {"cases": 0}
    t = {k: sum(r["fields"][k] for r in rows) for k in rows[0]["fields"] if k != "wrong_fields"}
    precision = _ratio(t["tp"], t["tp"] + t["fp"])
    recall = _ratio(t["tp"], t["tp"] + t["fn"])
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    quotable = [r for r in rows if r["expected_lines"]]
    latencies = [r["latency_s"] for r in rows]
    return {
        "cases": n,
        "exact_field_accuracy": t["slots_correct"] / t["slots"],
        "field_precision": precision,
        "field_recall": recall,
        "field_f1": f1,
        "material_accuracy": t["material_ok"] / t["items"],
        "dimension_accuracy": t["dimensions_ok"] / t["items"],
        "quantity_accuracy": t["quantity_ok"] / t["items"],
        "unit_accuracy": t["unit_ok"] / t["items"],
        "operation_accuracy": t["operation_ok"] / t["items"],
        "item_count_accuracy": sum(r["item_count_ok"] for r in rows) / n,
        "missing_field_detection_accuracy": sum(r["missing_ok"] for r in rows) / n,
        "clarification_accuracy": sum(r["clarification_ok"] for r in rows) / n,
        "unsafe_quotes": sum(r["expected_clarification"] and not r["predicted_clarification"] for r in rows),
        "quotable_cases": len(quotable),
        "line_price_accuracy": _ratio(sum(r["lines_ok"] for r in quotable), len(quotable)),
        "complete_request_accuracy": sum(r["complete"] for r in rows) / n,
        "llm_fallbacks": sum(bool(r["warnings"]) for r in rows),
        "input_tokens": sum(u["input_tokens"] for r in rows for u in r["usage"]),
        "output_tokens": sum(u["output_tokens"] for r in rows for u in r["usage"]),
        "llm_requests": sum(len(r["usage"]) for r in rows),
        "total_cost_usd": sum(cost_usd(r["usage"]) for r in rows),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
    }
