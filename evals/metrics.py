"""Scoring functions for the eval harness. Pure functions, unit-tested."""

from __future__ import annotations

import math
import statistics

# USD per 1M tokens (input, output). Edit to match current OpenAI pricing.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
}


def field_matches(expected, actual, rel_tol: float = 0.005) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=rel_tol, abs_tol=1e-9)
    return str(expected).strip().lower() == str(actual).strip().lower()


def field_accuracy(expected: dict, actual: dict | None) -> tuple[float, list[str]]:
    """Share of expected fields extracted correctly, plus the names of the wrong ones."""
    actual = actual or {}
    wrong = [k for k, v in expected.items() if not field_matches(v, actual.get(k))]
    return (1 - len(wrong) / len(expected)) if expected else 1.0, wrong


def price_error(expected_total: float, actual_total: float | None) -> float:
    """Absolute relative error. A missing price counts as 100% error."""
    if actual_total is None:
        return 1.0
    return abs(actual_total - expected_total) / expected_total


def tool_calls_correct(
    expected_tools: list[str], calls: list[dict], expected_from_offcut: bool | None = None
) -> bool:
    """Right tools, right order, all succeeded, and price_cut used offcut stock iff expected."""
    names = [c["name"] for c in calls]
    if names != expected_tools or not all(c.get("ok") for c in calls):
        return False
    if expected_from_offcut is not None:
        price_calls = [c for c in calls if c["name"] == "price_cut"]
        if not price_calls or bool(price_calls[-1]["args"].get("from_offcut")) != expected_from_offcut:
            return False
    return True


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


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    latencies = [r["latency_s"] for r in rows]
    return {
        "cases": len(rows),
        "field_accuracy": sum(r["field_accuracy"] for r in rows) / n,
        "exact_spec_rate": sum(r["field_accuracy"] == 1.0 for r in rows) / n,
        "mean_price_error": sum(r["price_error"] for r in rows) / n,
        "price_within_1pct": sum(r["price_error"] <= 0.01 for r in rows) / n,
        "tool_call_accuracy": sum(r["tool_calls_correct"] for r in rows) / n,
        "total_cost_usd": sum(r["cost_usd"] for r in rows),
        "cost_per_request_usd": sum(r["cost_usd"] for r in rows) / n,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
    }
