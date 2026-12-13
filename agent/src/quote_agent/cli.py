"""Run one quote request from the command line.

python -m quote_agent.cli samples/request_plate.json            # stops at review
python -m quote_agent.cli samples/request_plate.json --approve  # end to end
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from . import runner
from .extract import extractor_from_env
from .graph import build_graph
from .mcp_tools import connect
from .resolver import resolver_for
from .retrieval import retriever_from_env
from .schemas import QuoteRequest, ReviewDecision


async def main_async(path: Path, approve: bool) -> None:
    request = QuoteRequest(**json.loads(path.read_text(encoding="utf-8")))
    extractor, retriever = extractor_from_env(), retriever_from_env()
    async with connect() as tools:
        graph = build_graph(
            tools,
            extractor,
            retriever,
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
            resolver=resolver_for(extractor, tools),
        )
        result = await runner.start(graph, request)
        print(f"extractor={extractor.name} retriever={retriever.name}")
        print("Extracted items:", json.dumps(result.state.get("items"), indent=2))
        for warning in result.state.get("warnings", []):
            print("Warning:", warning)
        print("Tool calls:", [c["name"] for c in result.state.get("tool_calls", [])])
        print("\n--- draft ---\n" + result.state.get("draft", {}).get("body", ""))
        if result.review is None:
            print(f"\nStatus: {result.status}")
            return
        if not approve:
            print("\nStatus: awaiting human review (re-run with --approve to send)")
            return
        result = await runner.resume(graph, result.thread_id, ReviewDecision(action="approve"))
        quote = result.state["quote"]
        print(f"\nStatus: {result.status}. Saved {quote['number']}, total {quote['total']:.2f} EUR")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="JSON file with a QuoteRequest")
    parser.add_argument("--approve", action="store_true", help="approve the draft automatically")
    args = parser.parse_args()
    asyncio.run(main_async(args.request, args.approve))


if __name__ == "__main__":
    main()
