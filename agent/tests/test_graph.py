"""End-to-end graph tests against the real MCP server (in-process) and a seeded SQLite DB."""

from contextlib import asynccontextmanager

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from quote_agent import runner
from quote_agent.extract import RuleExtractor
from quote_agent.graph import build_graph
from quote_agent.mcp_tools import connect
from quote_agent.retrieval import LocalRetriever
from quote_agent.schemas import QuoteRequest, ReviewDecision
from quote_mcp.db import get_engine
from quote_mcp.seed import seed
from quote_mcp.server import build_server

CUSTOMER = "purchasing@atlas-conveyors.example"


@asynccontextmanager
async def make_graph():
    engine = get_engine("sqlite:///:memory:")
    seed(engine)
    async with connect(build_server(engine)) as tools:
        yield build_graph(
            tools,
            RuleExtractor(),
            LocalRetriever(),
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
        )


def req(body: str) -> QuoteRequest:
    return QuoteRequest(customer_email=CUSTOMER, customer_name="Atlas Conveyors", body=body)


async def test_stops_for_human_review_then_sends():
    async with make_graph() as graph:
        r = await runner.start(graph, req("Please quote 4 pcs HDPE plate 500 x 300 x 10 mm"))
        assert r.review is not None and r.review["type"] == "review_quote"
        assert r.status == "awaiting_review"
        assert "quote" not in r.state  # nothing saved before approval
        assert [c["name"] for c in r.state["tool_calls"]] == ["get_material", "search_stock", "price_cut"]
        assert r.state["context_docs"][0]["material_code"] == "PE-HD"

        done = await runner.resume(graph, r.thread_id, ReviewDecision(action="approve"))
        assert done.status == "sent"
        assert done.state["quote"]["number"].startswith("Q-")
        assert done.state["quote"]["total"] == r.state["price"]["total"]
        assert done.state["tool_calls"][-1]["name"] == "create_quote"


async def test_memory_same_as_last_time_but_thicker():
    async with make_graph() as graph:
        first = await runner.run_auto_approve(graph, req("4 pcs HDPE plate 500 x 300 x 10 mm"))
        assert first.status == "sent"
        second = await runner.start(graph, req("Same as last time but 20 mm thick"))
        spec = second.state["spec"]
        assert spec["thickness_mm"] == 20
        assert (spec["material"], spec["width_mm"], spec["length_mm"], spec["quantity"]) == (
            "PE-HD",
            300,
            500,
            4,
        )


async def test_edit_reprices():
    async with make_graph() as graph:
        r = await runner.start(graph, req("4 pcs HDPE plate 500 x 300 x 10 mm"))
        edited = await runner.resume(graph, r.thread_id, ReviewDecision(action="edit", edits={"quantity": 8}))
        assert edited.review is not None  # back at review with a new price
        assert edited.state["spec"]["quantity"] == 8
        assert edited.state["price"]["quantity"] == 8


async def test_reject_saves_nothing():
    async with make_graph() as graph:
        r = await runner.start(graph, req("4 pcs HDPE plate 500 x 300 x 10 mm"))
        done = await runner.resume(graph, r.thread_id, ReviewDecision(action="reject"))
        assert done.status == "rejected"
        assert "quote" not in done.state


async def test_missing_fields_ask_the_customer():
    async with make_graph() as graph:
        r = await runner.start(graph, req("Can you quote some PTFE plate 300 x 300?"))
        assert r.status == "needs_info"
        assert r.review is None
        assert "thickness_mm" in r.state["draft"]["body"]
