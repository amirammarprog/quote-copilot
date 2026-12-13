"""Run the gold set through the agent and score it.

    python -m evals.run                      # rule baseline, plus the LLM if one is configured
    python -m evals.run --extractor llm      # LLM only (GROQ_API_KEY or LLM_PROVIDER=ollama)
    python -m evals.run --split test         # held-out cases only

Each case runs the real graph up to the human-review stop, against a freshly seeded SQLite
database and the in-process MCP server, so prices come from the real `price_cut` tool.
Writes evals/results/<extractor>.json (every case and every group) and .md, and prints a table.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from quote_agent import runner
from quote_agent.env import load_dotenv
from quote_agent.extract import LLMExtractor, RuleExtractor
from quote_agent.graph import MEMORY_NS, build_graph
from quote_agent.llm import llm_config_from_env
from quote_agent.mcp_tools import connect
from quote_agent.resolver import resolver_for
from quote_agent.retrieval import HashingEmbedder, VectorRetriever, load_documents
from quote_agent.schemas import QuoteRequest
from quote_mcp.db import get_engine
from quote_mcp.seed import seed
from quote_mcp.server import build_server

from .metrics import lines_match, missing_fields_match, score_items, summarize

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "evals" / "gold" / "cases.jsonl"
RESULTS = ROOT / "evals" / "results"
GROUPS = ("all", "dev", "test", "straightforward", "multi_item", "incomplete", "ambiguous")
REPORT_ROWS = (
    ("exact_field_accuracy", "Exact field accuracy"),
    ("field_precision", "Field precision"),
    ("field_recall", "Field recall"),
    ("field_f1", "Field F1"),
    ("material_accuracy", "Material accuracy"),
    ("dimension_accuracy", "Dimension accuracy"),
    ("quantity_accuracy", "Quantity accuracy"),
    ("unit_accuracy", "Unit accuracy"),
    ("operation_accuracy", "Operation accuracy"),
    ("item_count_accuracy", "Item count accuracy"),
    ("missing_field_detection_accuracy", "Missing-field detection"),
    ("clarification_accuracy", "Clarification decision"),
    ("line_price_accuracy", "Line price accuracy"),
    ("complete_request_accuracy", "Complete request accuracy"),
    ("unsafe_quotes", "Unsafe quotes (should ask)"),
    ("llm_fallbacks", "LLM fallbacks to rules"),
    ("cases", "Cases"),
)


def load_cases(path: Path = CASES, split: str = "all") -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [c for c in cases if split == "all" or c["split"] == split]


def score_case(case: dict, state: dict, latency_s: float, error: str | None = None) -> dict:
    exp = case["expected"]
    predicted = state.get("items") or []
    fields = score_items(exp["items"], predicted)
    predicted_clarification = state.get("status") != "awaiting_review"
    clarification_ok = predicted_clarification == exp["needs_clarification"]
    missing_ok = missing_fields_match(exp["missing_fields"], state.get("missing") or [])
    lines_ok = (not predicted_clarification) and lines_match(case["expected_lines"], state.get("prices"))
    item_count_ok = len(predicted) == len(exp["items"])
    complete = (
        error is None
        and item_count_ok
        and fields["slots_correct"] == fields["slots"]
        and clarification_ok
        and (lines_ok if case["expected_lines"] else True)
    )
    return {
        "id": case["id"],
        "split": case["split"],
        "category": case["category"],
        "language": case["language"],
        "status": state.get("status"),
        "error": error,
        "fields": fields,
        "item_count_ok": item_count_ok,
        "missing_ok": missing_ok,
        "expected_clarification": exp["needs_clarification"],
        "predicted_clarification": predicted_clarification,
        "clarification_ok": clarification_ok,
        "expected_lines": case["expected_lines"],
        "lines_ok": lines_ok,
        "complete": complete,
        "predicted_items": predicted,
        "issues": state.get("issues") or [],
        "prices": [{"total": p["total"], "from_offcut": p["from_offcut"]} for p in state.get("prices") or []],
        "tools": [c["name"] for c in state.get("tool_calls") or []],
        "warnings": state.get("warnings") or [],
        "usage": state.get("usage") or [],
        "latency_s": round(latency_s, 3),
    }


async def run_case(case: dict, extractor, retriever) -> dict:
    engine = get_engine("sqlite:///:memory:")
    seed(engine)
    store = InMemoryStore()
    request = QuoteRequest(**case["request"])
    if case.get("memory"):
        store.put((MEMORY_NS,), request.customer_email.lower(), {"items": [case["memory"]]})
    started = time.perf_counter()
    try:
        async with connect(build_server(engine)) as tools:
            graph = build_graph(
                tools,
                extractor,
                retriever,
                checkpointer=InMemorySaver(),
                store=store,
                resolver=resolver_for(extractor, tools),
            )
            result = await runner.start(graph, request)
        return score_case(case, result.state, time.perf_counter() - started)
    except Exception as e:  # a crash is scored as a failed case, never hidden
        return score_case(case, {}, time.perf_counter() - started, error=f"{type(e).__name__}: {e}")


def group_rows(rows: list[dict], group: str) -> list[dict]:
    if group == "all":
        return rows
    if group in ("dev", "test"):
        return [r for r in rows if r["split"] == group]
    return [r for r in rows if r["category"] == group]


def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v * 100:.1f}%"
    return str(v)


def table(groups: dict[str, dict], markdown: bool) -> str:
    header = ["Metric", *GROUPS]
    body = [[label, *(_fmt(groups[g].get(key)) for g in GROUPS)] for key, label in REPORT_ROWS]
    if markdown:
        lines = ["| " + " | ".join(header) + " |", "|---" + "|---:" * len(GROUPS) + "|"]
        return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in body])
    widths = [max(len(r[i]) for r in [header, *body]) for i in range(len(header))]
    fmt = lambda r: "  ".join(c.ljust(widths[0]) if i == 0 else c.rjust(widths[i]) for i, c in enumerate(r))  # noqa: E731
    return "\n".join([fmt(header), "-" * (sum(widths) + 2 * len(widths)), *map(fmt, body)])


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


async def evaluate(name: str, extractor, cases: list[dict], out_dir: Path, dataset: Path) -> dict:
    retriever = VectorRetriever.from_documents(load_documents(), HashingEmbedder())
    rows = []
    for i, case in enumerate(cases, 1):
        row = await run_case(case, extractor, retriever)
        mark = "ok " if row["complete"] else ("ERR" if row["error"] else "-- ")
        print(f"  [{i:>2}/{len(cases)}] {mark} {case['id']}", file=sys.stderr)
        rows.append(row)
    groups = {g: summarize(group_rows(rows, g)) for g in GROUPS}
    for g in GROUPS:
        groups[g]["errors"] = sum(bool(r["error"]) for r in group_rows(rows, g))
    report = {
        "extractor": extractor.name,
        "status": "measured",
        "dataset": str(dataset.relative_to(ROOT)) if dataset.is_relative_to(ROOT) else str(dataset),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "git_commit": git_commit(),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "groups": groups,
        "cases": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = f"### Gold set: `{extractor.name}`\n\n{table(groups, markdown=True)}\n"
    failed = [r["id"] for r in rows if not r["complete"]]
    if failed:
        md += "\nNot fully correct: " + ", ".join(f"`{x}`" for x in failed) + "\n"
    (out_dir / f"{name}.md").write_text(md, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    print(f"\n{extractor.name}\n{table(groups, markdown=False)}")
    return report


def skipped(name: str, reason: str, out_dir: Path) -> dict:
    report = {"extractor": name, "status": "skipped", "reason": reason}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    msg = f"### Gold set: `{name}`\n\nSkipped: {reason}\n"
    (out_dir / f"{name}.md").write_text(msg, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    print(f"\n{name}: skipped ({reason})")
    return report


def check_thresholds(summary: dict, limits: dict) -> list[str]:
    failures = []
    for metric, rule in limits.items():
        value = summary.get(metric)
        if value is None:
            failures.append(f"{metric}: missing")
        elif "min" in rule and value < rule["min"]:
            failures.append(f"{metric} = {value:.3f} < {rule['min']}")
        elif "max" in rule and value > rule["max"]:
            failures.append(f"{metric} = {value:.3f} > {rule['max']}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--extractor", choices=["auto", "rules", "llm"], default="auto")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--check-thresholds", action="store_true", help="fail if the rule baseline regresses")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    loaded = load_dotenv(ROOT / ".env")
    if loaded:
        print(f"Loaded from .env: {', '.join(loaded)}", file=sys.stderr)  # names only, never values
    cases = load_cases(args.cases, args.split)
    print(f"{len(cases)} cases from {args.cases.name} (split={args.split})", file=sys.stderr)
    failures: list[str] = []

    if args.extractor in ("auto", "rules"):
        report = asyncio.run(evaluate("rules", RuleExtractor(), cases, args.out, args.cases))
        if args.check_thresholds:
            limits = json.loads((ROOT / "evals" / "thresholds.json").read_text(encoding="utf-8"))["rules"]
            failures += check_thresholds(report["groups"]["all"], limits)

    if args.extractor in ("auto", "llm"):
        config = llm_config_from_env()
        if config is None:
            skipped("llm", "no LLM provider configured (set GROQ_API_KEY, or LLM_PROVIDER=ollama)", args.out)
        else:
            extractor = LLMExtractor(config, fallback=RuleExtractor())
            asyncio.run(evaluate("llm", extractor, cases, args.out, args.cases))

    for f in failures:
        print(f"THRESHOLD FAILED: {f}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
