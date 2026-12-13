"""End-to-end graph tests against the real MCP server (in-process) and a seeded SQLite DB."""

from contextlib import asynccontextmanager

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from quote_agent import runner
from quote_agent.extract import RuleExtractor
from quote_agent.graph import build_graph
from quote_agent.mcp_tools import connect
from quote_agent.retrieval import HashingEmbedder, VectorRetriever, load_documents
from quote_agent.schemas import ExtractedSpec, QuoteExtraction, QuoteRequest, ReviewDecision
from quote_mcp.db import get_engine
from quote_mcp.seed import seed
from quote_mcp.server import build_server

CUSTOMER = "purchasing@atlas-conveyors.example"
RETRIEVER = VectorRetriever.from_documents(load_documents(), HashingEmbedder())


@asynccontextmanager
async def make_graph(extractor=None, resolver_factory=None):
    engine = get_engine("sqlite:///:memory:")
    seed(engine)
    async with connect(build_server(engine)) as tools:
        yield build_graph(
            tools,
            extractor or RuleExtractor(),
            RETRIEVER,
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
            resolver=resolver_factory(tools) if resolver_factory else None,
        )


def req(body: str) -> QuoteRequest:
    return QuoteRequest(customer_email=CUSTOMER, customer_name="Atlas Conveyors", body=body)


def names(state) -> list[str]:
    return [c["name"] for c in state["tool_calls"]]


async def test_stops_for_human_review_then_sends():
    async with make_graph() as graph:
        r = await runner.start(graph, req("Please quote 4 pcs HDPE plate 500 x 300 x 10 mm"))
        assert r.review is not None and r.review["type"] == "review_quote"
        assert r.status == "awaiting_review"
        assert "quote" not in r.state  # nothing saved before approval
        assert names(r.state) == ["get_material", "search_stock", "price_cut"]
        assert r.state["context_docs"][0]["id"] == "datasheet:PE-HD"
        assert r.state["context_docs"][0]["source"].startswith("datasheets.jsonl:")

        done = await runner.resume(graph, r.thread_id, ReviewDecision(action="approve"))
        assert done.status == "sent"
        assert done.state["quote"]["number"].startswith("Q-")
        assert done.state["quote"]["total"] == r.state["draft"]["total"] == r.state["prices"][0]["total"]
        assert names(done.state)[-1] == "create_quote"


async def test_multi_item_request_prices_every_line():
    body = "Please quote:\n- 2 x PA6 plate 20 x 300 x 600 mm\n- 5 x PA6 rod dia 60 x 150 mm\nThanks"
    async with make_graph() as graph:
        r = await runner.start(graph, req(body))
        assert r.status == "awaiting_review"
        assert names(r.state) == ["get_material", "search_stock"] * 2 + ["price_cut"] * 2
        totals = [p["total"] for p in r.state["prices"]]
        assert r.state["draft"]["total"] == round(sum(totals), 2)
        assert "1. 2 x" in r.state["draft"]["body"] and "2. 5 x" in r.state["draft"]["body"]
        done = await runner.resume(graph, r.thread_id, ReviewDecision(action="approve"))
        assert len(done.state["quote"]["lines"]) == 2
        assert done.state["quote"]["total"] == r.state["draft"]["total"]


async def test_memory_same_as_last_time_but_thicker():
    async with make_graph() as graph:
        first = await runner.run_auto_approve(graph, req("4 pcs HDPE plate 500 x 300 x 10 mm"))
        assert first.status == "sent"
        second = await runner.start(graph, req("Same as last time but 20 mm thick"))
        (spec,) = second.state["items"]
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
        assert edited.state["items"][0]["quantity"] == 8
        assert edited.state["prices"][0]["quantity"] == 8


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
        assert "thickness" in r.state["draft"]["body"] and "quantity" in r.state["draft"]["body"]
        assert r.state["tool_calls"] == []  # nothing priced


async def test_impossible_size_is_sent_back_not_priced():
    async with make_graph() as graph:
        r = await runner.start(graph, req("Quote 4 aluminium tubes OD 40 mm, ID 50 mm, 300 mm long."))
        assert r.status == "needs_info"
        assert "inner diameter must be smaller" in r.state["draft"]["body"]
        assert r.state["tool_calls"] == []


class FixedExtractor:
    name = "fixed"

    def __init__(self, extraction: QuoteExtraction):
        self.extraction = extraction

    async def extract(self, request, previous):
        return self.extraction, [], []


async def test_unknown_material_without_resolver_asks():
    item = ExtractedSpec(material="Delrin", shape="rod", diameter_mm=30, length_mm=500, quantity=4)
    async with make_graph(FixedExtractor(QuoteExtraction(items=[item]))) as graph:
        r = await runner.start(graph, req("4 Delrin rods 30 x 500"))
        assert r.status == "needs_info"
        assert "unknown material" in r.state["draft"]["body"]
        assert [c["ok"] for c in r.state["tool_calls"]] == [False]


class FakeResolver:
    def __init__(self, tools):
        self.tools = tools

    async def resolve(self, wording):
        result, entry = await self.tools.call_for_llm("get_material", {"query": "acetal"})
        return result["code"], [entry], []


async def test_unknown_material_resolved_by_controlled_lookup_then_priced():
    item = ExtractedSpec(material="Delrin", shape="rod", diameter_mm=30, length_mm=500, quantity=4)
    async with make_graph(FixedExtractor(QuoteExtraction(items=[item])), FakeResolver) as graph:
        r = await runner.start(graph, req("4 Delrin rods 30 x 500"))
        assert r.status == "awaiting_review"
        assert r.state["items"][0]["material"] == "POM-C"
        by_llm = [c for c in r.state["tool_calls"] if c.get("by") == "llm"]
        assert [c["name"] for c in by_llm] == ["get_material"]
        assert names(r.state)[-1] == "price_cut"  # pricing is still called by graph code
