"""The quoting agent as a LangGraph state graph.

    load_memory -> extract -> retrieve -> call_tools -> price -> draft -> human_review -> send
                      |                       |           |                  |
                      +-> clarify <-----------+-----------+     edit -> call_tools

Design rules:
- The LLM only extracts fields (and, when a material name is unknown, may look it up with
  read-only tools under an allowlist). Weights and prices always come from the MCP
  `price_cut` tool, so every number on a quote is deterministic and testable.
- Whether to ask the customer is decided by code: missing required fields, impossible values
  (inner diameter >= outer), or ambiguities the extractor reported.
- Nothing is saved or sent before a human approves.
"""

import logging
import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from .extract import Extractor
from .mcp_tools import McpTools, ToolCallError
from .retrieval import Retriever
from .schemas import ITEM_FIELDS, ExtractedSpec, QuoteExtraction, QuoteRequest, ReviewDecision

MEMORY_NS = "last_spec_by_customer"  # key = customer email; value = {"items": [...]}
log = logging.getLogger("quote_agent.graph")


class QuoteState(TypedDict, total=False):
    request: dict
    previous_items: list[dict] | None
    extraction: dict
    items: list[dict]
    missing: list[list[str]]
    issues: list[str]
    materials: list[dict]
    stock: list[dict]
    prices: list[dict]
    context_docs: list[dict]
    draft: dict
    decision: dict
    quote: dict
    status: str
    tool_calls: Annotated[list[dict], operator.add]
    usage: Annotated[list[dict], operator.add]
    warnings: Annotated[list[str], operator.add]


def _dims_text(spec: dict) -> str:
    s = spec.get("shape")
    if s == "plate":
        return f"{spec['thickness_mm']:g} x {spec['width_mm']:g} x {spec['length_mm']:g} mm"
    if s == "rod":
        return f"dia {spec['diameter_mm']:g} x {spec['length_mm']:g} mm"
    if s == "tube":
        return f"OD {spec['diameter_mm']:g} / ID {spec['inner_diameter_mm']:g} x {spec['length_mm']:g} mm"
    return "?"


def _timed(name, fn):
    """Structured log line per node: name and duration."""

    async def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return await fn(*args, **kwargs)
        finally:
            log.info("node", extra={"node": name, "ms": round((time.perf_counter() - started) * 1000, 1)})

    wrapper.__signature__ = __import__("inspect").signature(fn)
    return wrapper


def build_graph(
    tools: McpTools,
    extractor: Extractor,
    retriever: Retriever,
    *,
    checkpointer=None,
    store=None,
    resolver=None,
):
    # ------------------------------------------------------------ nodes

    async def load_memory(state: QuoteState, runtime: Runtime) -> dict:
        email = state["request"]["customer_email"].lower()
        item = runtime.store.get((MEMORY_NS,), email) if runtime.store else None
        value = item.value if item else None
        # {"items": [...]}; M1 stored one item as a flat dict
        previous = (value.get("items") or [value]) if value else None
        return {"previous_items": previous, "tool_calls": [], "usage": [], "warnings": []}

    async def extract(state: QuoteState) -> dict:
        request = QuoteRequest(**state["request"])
        previous = state.get("previous_items")
        extraction, usage, warnings = await extractor.extract(request, previous)
        merged = extraction.merged_onto(previous)
        return {
            "extraction": merged.model_dump(),
            "items": [it.model_dump() for it in merged.items],
            "missing": merged.missing_fields(),
            "issues": merged.issues(),
            "usage": [u.model_dump() for u in usage],
            "warnings": warnings,
        }

    async def retrieve(state: QuoteState) -> dict:
        body = QuoteRequest(**state["request"]).body[:500]
        docs: dict[str, dict] = {}
        for code in dict.fromkeys(it.get("material") for it in state["items"]):
            for d in await retriever.search(f"{code} {body}", material_code=code, k=3):
                docs.setdefault(d["id"], d)  # per material: datasheet first, then similar quotes
        return {"context_docs": list(docs.values())[:6]}

    async def call_tools(state: QuoteState) -> Command:
        items = [ExtractedSpec(**it) for it in state["items"]]
        calls: list[dict] = []
        usage: list[dict] = []
        materials, stock = [], []
        for i, item in enumerate(items):
            try:
                material, entry = await tools.call("get_material", {"query": item.material})
                calls.append(entry)
            except ToolCallError as e:
                calls.append(e.args[1])
                code = None
                if resolver is not None:
                    code, llm_calls, llm_usage = await resolver.resolve(item.material)
                    calls += llm_calls
                    usage += [u.model_dump() for u in llm_usage]
                if code is None:
                    return Command(
                        goto="clarify",
                        update={
                            "tool_calls": calls,
                            "usage": usage,
                            "issues": [
                                *state.get("issues", []),
                                f"item {i + 1}: unknown material {item.material!r}",
                            ],
                        },
                    )
                material, entry = await tools.call("get_material", {"query": code})
                calls.append(entry)
            item = item.model_copy(update={"material": material["code"]})
            items[i] = item
            try:
                found, entry = await tools.call("search_stock", {**item.tool_args(), "limit": 5})
            except ToolCallError as e:
                calls.append(e.args[1])
                return Command(
                    goto="clarify",
                    update={
                        "tool_calls": calls,
                        "usage": usage,
                        "issues": [*state.get("issues", []), f"item {i + 1}: {e.args[0]}"],
                    },
                )
            calls.append(entry)
            materials.append(material)
            stock.append(found)
        return Command(
            goto="price",
            update={
                "items": [it.model_dump() for it in items],
                "materials": materials,
                "stock": stock,
                "tool_calls": calls,
                "usage": usage,
            },
        )

    async def price(state: QuoteState) -> Command:
        prices, calls = [], []
        for i, (it, found) in enumerate(zip(state["items"], state["stock"], strict=True)):
            item = ExtractedSpec(**it)
            args = {
                **item.tool_args(),
                "tolerance_mm": item.tolerance_mm,
                "from_offcut": bool(found.get("covers_quantity")),
            }
            try:
                result, entry = await tools.call("price_cut", args)
            except ToolCallError as e:
                calls.append(e.args[1])
                return Command(
                    goto="clarify",
                    update={
                        "tool_calls": calls,
                        "issues": [*state.get("issues", []), f"item {i + 1}: {e.args[0]}"],
                    },
                )
            calls.append(entry)
            prices.append(result)
        return Command(goto="draft", update={"prices": prices, "tool_calls": calls})

    async def draft(state: QuoteState) -> dict:
        req = state["request"]
        total = round(sum(p["total"] for p in state["prices"]), 2)
        lines = [
            f"Dear {req.get('customer_name') or 'customer'},",
            "",
            "Thank you for your request. Our quote:",
            "",
        ]
        for n, (spec, p, m) in enumerate(
            zip(state["items"], state["prices"], state["materials"], strict=True), 1
        ):
            lines += [
                f"{n}. {spec['quantity']} x {m['name']} {spec['shape']}, {_dims_text(spec)}"
                + (f", tolerance +/-{spec['tolerance_mm']:g} mm" if spec.get("tolerance_mm") else ""),
                f"   Weight: {p['unit_weight_kg']:.3f} kg each, {p['total_weight_kg']:.3f} kg total",
                f"   Material: {p['material_cost']:.2f} EUR"
                + (" (cut from offcut stock, -30%)" if p["from_offcut"] else ""),
                f"   Cutting: {p['cutting_cost']:.2f} EUR",
            ]
            if p["precision_cost"]:
                lines.append(f"   Precision machining: {p['precision_cost']:.2f} EUR")
            lines += [f"   Line total: {p['total']:.2f} EUR ({p['unit_price']:.2f} EUR per part)", ""]
        lines += [
            f"Total excl. VAT: {total:.2f} EUR",
            "",
            "Prices valid for 30 days. Delivery 3-5 working days after order.",
            "",
            "Kind regards,",
            "Sales team",
        ]
        first = state["items"][0]
        subject = f"Quote: {first['quantity']} x {first['material']} {first['shape']} {_dims_text(first)}"
        if len(state["items"]) > 1:
            subject += f" and {len(state['items']) - 1} more line(s)"
        return {
            "draft": {"subject": subject, "body": "\n".join(lines), "total": total, "currency": "EUR"},
            "status": "awaiting_review",
        }

    async def human_review(state: QuoteState) -> Command:
        raw: Any = interrupt(
            {
                "type": "review_quote",
                "items": state["items"],
                "prices": state["prices"],
                "draft": state["draft"],
                "context_docs": state.get("context_docs", []),
            }
        )
        decision = ReviewDecision.model_validate(raw)
        if decision.action == "reject":
            return Command(goto=END, update={"decision": decision.model_dump(), "status": "rejected"})
        if decision.action == "edit":
            edits = dict(decision.edits)
            idx = int(edits.pop("item", 0))
            items = list(state["items"])
            items[idx] = ExtractedSpec(**{**items[idx], **edits}).model_dump()
            return Command(goto="call_tools", update={"decision": decision.model_dump(), "items": items})
        return Command(goto="send", update={"decision": decision.model_dump()})

    async def send(state: QuoteState, runtime: Runtime) -> dict:
        req = state["request"]
        lines = []
        for it, p in zip(state["items"], state["prices"], strict=True):
            item = ExtractedSpec(**it)
            lines.append(
                {**item.tool_args(), "tolerance_mm": item.tolerance_mm, "from_offcut": p["from_offcut"]}
            )
        quote, entry = await tools.call(
            "create_quote",
            {
                "customer_email": req["customer_email"],
                "customer_name": req.get("customer_name"),
                "lines": lines,
                "notes": (state.get("decision") or {}).get("notes"),
            },
        )
        if runtime.store is not None:
            runtime.store.put(
                (MEMORY_NS,),
                req["customer_email"].lower(),
                {"items": [{k: it.get(k) for k in ITEM_FIELDS} for it in state["items"]]},
            )
        # Sending is simulated: the email is stored on the state (outbox) for the UI.
        email = {
            "to": req["customer_email"],
            "subject": f"[{quote['number']}] " + state["draft"]["subject"],
            "body": state["draft"]["body"],
        }
        return {"quote": {**quote, "email": email}, "tool_calls": [entry], "status": "sent"}

    async def clarify(state: QuoteState) -> dict:
        req = state["request"]
        asks = []
        for n, fields in enumerate(state.get("missing") or [], 1):
            if fields:
                prefix = f"item {n}: " if len(state.get("missing") or []) > 1 else ""
                asks.append(prefix + ", ".join(f.replace("_mm", "").replace("_", " ") for f in fields))
        asks += state.get("issues") or []
        bullet_list = "\n".join(f"- {a}" for a in asks) or "- a few more details"
        return {
            "draft": {
                "subject": "Quote request: a few details needed",
                "body": (
                    f"Dear {req.get('customer_name') or 'customer'},\n\nThank you for your request. "
                    f"To prepare an accurate quote we still need:\n{bullet_list}\n\nKind regards,\nSales team"
                ),
                "total": None,
            },
            "status": "needs_info",
        }

    # ------------------------------------------------------------ wiring

    def after_extract(state: QuoteState) -> str:
        extraction = QuoteExtraction(**state["extraction"])
        return "clarify" if extraction.requires_clarification() else "retrieve"

    g = StateGraph(QuoteState)
    g.add_node("load_memory", _timed("load_memory", load_memory))
    g.add_node("extract", _timed("extract", extract))
    g.add_node("retrieve", _timed("retrieve", retrieve))
    g.add_node("call_tools", _timed("call_tools", call_tools), destinations=("price", "clarify"))
    g.add_node("price", _timed("price", price), destinations=("draft", "clarify"))
    g.add_node("draft", _timed("draft", draft))
    g.add_node("human_review", human_review, destinations=("send", "call_tools", END))
    g.add_node("send", _timed("send", send))
    g.add_node("clarify", _timed("clarify", clarify))

    g.add_edge(START, "load_memory")
    g.add_edge("load_memory", "extract")
    g.add_conditional_edges("extract", after_extract, ["clarify", "retrieve"])
    g.add_edge("retrieve", "call_tools")
    g.add_edge("draft", "human_review")
    g.add_edge("send", END)
    g.add_edge("clarify", END)
    return g.compile(checkpointer=checkpointer, store=store)
