"""Run the gold set through the agent and score it.

    python evals/run_evals.py                       # offline rule-based extractor (CI default)
    python evals/run_evals.py --extractor openai    # real LLM, needs OPENAI_API_KEY

Each case runs against a freshly seeded in-memory database and an in-process MCP
server, with the human review step auto-approved. Exits 1 if any threshold fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from metrics import cost_usd, field_accuracy, price_error, summarize, tool_calls_correct
from quote_agent import runner
from quote_agent.extract import OpenAIExtractor, RuleExtractor
from quote_agent.graph import MEMORY_NS, build_graph
from quote_agent.mcp_tools import connect
from quote_agent.retrieval import LocalRetriever
from quote_agent.schemas import QuoteRequest
from quote_mcp.db import get_engine
from quote_mcp.seed import seed
from quote_mcp.server import build_server

HERE = Path(__file__).resolve().parent


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def run_case(case: dict, extractor) -> dict:
    engine = get_engine("sqlite:///:memory:")
    seed(engine)
    store = InMemoryStore()
    request = QuoteRequest(**case["request"])
    if case.get("memory"):
        store.put((MEMORY_NS,), request.customer_email.lower(), case["memory"])
    async with connect(build_server(engine)) as tools:
        graph = build_graph(tools, extractor, LocalRetriever(), checkpointer=InMemorySaver(), store=store)
        start = time.perf_counter()
        error = None
        try:
            result = await runner.start(graph, request)
            state = result.state
        except Exception as e:  # a crash is a failed case, not a failed run
            state, error = {}, f"{type(e).__name__}: {e}"
        latency = time.perf_counter() - start

    calls = [c for c in state.get("tool_calls", []) if c["name"] != "create_quote"]
    acc, wrong = field_accuracy(case["expected"], state.get("spec"))
    total = (state.get("price") or {}).get("total")
    return {
        "id": case["id"],
        "status": state.get("status", "error"),
        "error": error,
        "field_accuracy": acc,
        "wrong_fields": wrong,
        "expected_total": case["expected_total"],
        "total": total,
        "price_error": price_error(case["expected_total"], total),
        "tool_calls": [c["name"] for c in calls],
        "tool_calls_correct": tool_calls_correct(
            case["expected_tools"], calls, case.get("expected_from_offcut")
        ),
        "cost_usd": cost_usd(state.get("usage", [])),
        "latency_s": latency,
    }


def markdown(summary: dict, rows: list[dict], meta: dict) -> str:
    out = [
        f"### Eval results: `{meta['extractor']}` extractor, {summary['cases']} cases",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Field extraction accuracy | {summary['field_accuracy']:.1%} |",
        f"| Requests with every field right | {summary['exact_spec_rate']:.1%} |",
        f"| Mean price error | {summary['mean_price_error']:.2%} |",
        f"| Prices within 1% | {summary['price_within_1pct']:.1%} |",
        f"| Tool-call correctness | {summary['tool_call_accuracy']:.1%} |",
        f"| Cost per request | ${summary['cost_per_request_usd']:.5f} |",
        f"| Latency p50 / p95 | {summary['latency_p50_s']:.2f} s / {summary['latency_p95_s']:.2f} s |",
        "",
        "| Case | Fields | Wrong fields | Expected | Got | Tools OK |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        got = f"{r['total']:.2f}" if r["total"] is not None else r["status"]
        out.append(
            f"| {r['id']} | {r['field_accuracy']:.0%} | {', '.join(r['wrong_fields']) or '-'} "
            f"| {r['expected_total']:.2f} | {got} | {'yes' if r['tool_calls_correct'] else 'no'} |"
        )
    return "\n".join(out) + "\n"


def check_thresholds(summary: dict, thresholds: dict) -> list[str]:
    failures = []
    for key, rule in thresholds.items():
        value = summary[key]
        if "min" in rule and value < rule["min"]:
            failures.append(f"{key} = {value:.4f} < min {rule['min']}")
        if "max" in rule and value > rule["max"]:
            failures.append(f"{key} = {value:.4f} > max {rule['max']}")
    return failures


async def main_async(args) -> int:
    extractor = OpenAIExtractor() if args.extractor == "openai" else RuleExtractor()
    cases = load_cases(args.cases)
    rows = [await run_case(c, extractor) for c in cases]
    summary = summarize(rows)
    meta = {
        "extractor": extractor.name,
        "model": getattr(extractor, "model", None),
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{extractor.name}.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "cases": rows}, indent=2), encoding="utf-8"
    )
    md = markdown(summary, rows, meta)
    (args.out / f"{extractor.name}.md").write_text(md, encoding="utf-8")
    print(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md)

    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8")).get(extractor.name, {})
    failures = check_thresholds(summary, thresholds)
    for f in failures:
        print(f"THRESHOLD FAILED: {f}", file=sys.stderr)
    return 1 if failures else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extractor", choices=["rules", "openai"], default="rules")
    p.add_argument("--cases", type=Path, default=HERE / "gold" / "cases.jsonl")
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--thresholds", type=Path, default=HERE / "thresholds.json")
    sys.exit(asyncio.run(main_async(p.parse_args())))


if __name__ == "__main__":
    main()
