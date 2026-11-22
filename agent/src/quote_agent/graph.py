"""The quoting agent as a LangGraph state graph.

    load_memory -> extract -> retrieve -> call_tools -> price -> draft -> human_review -> send
                       \\-> clarify (missing fields)          ^ edit loops back to call_tools

Design rule: the LLM only extracts fields. Weights and prices always come from
the MCP `price_cut` tool, so the numbers are deterministic and testable.
"""

import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from .extract import Extractor
from .mcp_tools import McpTools, ToolCallError
from .retrieval import Retriever
from .schemas import ExtractedSpec, QuoteRequest, ReviewDecision

MEMORY_NS = "last_spec_by_customer"  # key = customer email


class QuoteState(TypedDict, total=False):
    request: dict
    previous_spec: dict | None
    spec: dict
    missing: list[str]
    material: dict
    context_docs: list[dict]
    stock: dict
    price: dict
    draft: dict
    decision: dict
    quote: dict
    status: str
    tool_calls: Annotated[list[dict], operator.add]
    usage: Annotated[list[dict], operator.add]


def _dims_text(spec: dict) -> str:
    s = spec.get("shape")
    if s == "plate":
        return f"{spec['thickness_mm']:g} x {spec['width_mm']:g} x {spec['length_mm']:g} mm"
    if s == "rod":
        return f"dia {spec['diameter_mm']:g} x {spec['length_mm']:g} mm"
    if s == "tube":
        return f"OD {spec['diameter_mm']:g} / ID {spec['inner_diameter_mm']:g} x {spec['length_mm']:g} mm"
    return "?"


def build_graph(
    tools: McpTools,
    extractor: Extractor,
    retriever: Retriever,
    *,
    checkpointer=None,
    store=None,
):
    # ------------------------------------------------------------ nodes

    async def load_memory(state: QuoteState, runtime: Runtime) -> dict:
        email = state["request"]["customer_email"].lower()
        item = runtime.store.get((MEMORY_NS,), email) if runtime.store else None
        return {"previous_spec": item.value if item else None, "tool_calls": [], "usage": []}

    async def extract(state: QuoteState) -> dict:
        request = QuoteRequest(**state["request"])
        spec, usage = await extractor.extract(request, state.get("previous_spec"))
        spec = spec.merged_onto(state.get("previous_spec"))
        return {
            "spec": spec.model_dump(),
            "missing": spec.missing_fields(),
            "usage": [usage.model_dump()] if usage else [],
        }

    async def retrieve(state: QuoteState) -> dict:
        spec = state["spec"]
        query = (
            f"{spec.get('material')} {spec.get('shape')} tolerance machining "
            + QuoteRequest(**state["request"]).body[:500]
        )
        docs = await retriever.search(query, material_code=spec.get("material"), k=4)
        return {"context_docs": docs}

    async def call_tools(state: QuoteState) -> Command:
        spec = ExtractedSpec(**state["spec"])
        calls: list[dict] = []
        try:
            material, log = await tools.call("get_material", {"query": spec.material})
            calls.append(log)
            spec = spec.model_copy(update={"material": material["code"]})
            stock, log = await tools.call("search_stock", {**spec.tool_args(), "limit": 5})
            calls.append(log)
        except ToolCallError as e:
            calls.append(e.args[1])
            return Command(
                goto="clarify",
                update={"tool_calls": calls, "missing": ["material"], "status": "needs_info"},
            )
        return Command(
            goto="price",
            update={
                "spec": spec.model_dump(),
                "material": material,
                "stock": stock,
                "tool_calls": calls,
            },
        )

    async def price(state: QuoteState) -> Command:
        spec = ExtractedSpec(**state["spec"])
        args = {
            **spec.tool_args(),
            "tolerance_mm": spec.tolerance_mm,
            "from_offcut": bool(state["stock"].get("covers_quantity")),
        }
        try:
            result, log = await tools.call("price_cut", args)
        except ToolCallError as e:
            return Command(
                goto="clarify",
                update={"tool_calls": [e.args[1]], "status": "needs_info", "missing": [str(e.args[0])]},
            )
        return Command(goto="draft", update={"price": result, "tool_calls": [log]})

    async def draft(state: QuoteState) -> dict:
        spec, p, m = state["spec"], state["price"], state["material"]
        req = state["request"]
        lines = [
            f"Dear {req.get('customer_name') or 'customer'},",
            "",
            "Thank you for your request. Our quote:",
            "",
            f"  {spec['quantity']} x {m['name']} {spec['shape']}, {_dims_text(spec)}"
            + (f", tolerance +/-{spec['tolerance_mm']:g} mm" if spec.get("tolerance_mm") else ""),
            f"  Weight: {p['unit_weight_kg']:.3f} kg each, {p['total_weight_kg']:.3f} kg total",
            f"  Material: {p['material_cost']:.2f} EUR"
            + (" (cut from offcut stock, -30%)" if p["from_offcut"] else ""),
            f"  Cutting: {p['cutting_cost']:.2f} EUR",
        ]
        if p["precision_cost"]:
            lines.append(f"  Precision machining: {p['precision_cost']:.2f} EUR")
        lines += [
            f"  Total excl. VAT: {p['total']:.2f} EUR ({p['unit_price']:.2f} EUR per part)",
            "",
            "Prices valid for 30 days. Delivery 3-5 working days after order.",
            "",
            "Kind regards,",
            "Sales team",
        ]
        return {
            "draft": {
                "subject": f"Quote: {spec['quantity']} x {m['code']} {spec['shape']} {_dims_text(spec)}",
                "body": "\n".join(lines),
                "total": p["total"],
                "currency": p.get("currency", "EUR"),
            },
            "status": "awaiting_review",
        }

    async def human_review(state: QuoteState) -> Command:
        raw: Any = interrupt(
            {
                "type": "review_quote",
                "spec": state["spec"],
                "price": state["price"],
                "draft": state["draft"],
                "context_docs": state.get("context_docs", []),
            }
        )
        decision = ReviewDecision.model_validate(raw)
        if decision.action == "reject":
            return Command(goto=END, update={"decision": decision.model_dump(), "status": "rejected"})
        if decision.action == "edit":
            spec = ExtractedSpec(**{**state["spec"], **decision.edits})
            return Command(
                goto="call_tools",
                update={"decision": decision.model_dump(), "spec": spec.model_dump()},
            )
        return Command(goto="send", update={"decision": decision.model_dump()})

    async def send(state: QuoteState, runtime: Runtime) -> dict:
        spec = ExtractedSpec(**state["spec"])
        req = state["request"]
        line = {
            **spec.tool_args(),
            "tolerance_mm": spec.tolerance_mm,
            "from_offcut": bool(state["price"]["from_offcut"]),
        }
        quote, log = await tools.call(
            "create_quote",
            {
                "customer_email": req["customer_email"],
                "customer_name": req.get("customer_name"),
                "lines": [line],
                "notes": (state.get("decision") or {}).get("notes"),
            },
        )
        if runtime.store is not None:
            runtime.store.put(
                (MEMORY_NS,),
                req["customer_email"].lower(),
                {k: v for k, v in spec.model_dump().items() if k != "refers_to_previous"},
            )
        # Sending is simulated: the email is stored on the state (outbox) for the UI.
        email = {
            "to": req["customer_email"],
            "subject": f"[{quote['number']}] " + state["draft"]["subject"],
            "body": state["draft"]["body"],
        }
        return {"quote": {**quote, "email": email}, "tool_calls": [log], "status": "sent"}

    async def clarify(state: QuoteState) -> dict:
        missing = ", ".join(state.get("missing") or ["details"])
        req = state["request"]
        return {
            "draft": {
                "subject": "Quote request: a few details needed",
                "body": (
                    f"Dear {req.get('customer_name') or 'customer'},\n\nThank you for your request. "
                    f"To prepare an accurate quote we still need: {missing}.\n\nKind regards,\nSales team"
                ),
                "total": None,
            },
            "status": "needs_info",
        }

    # ------------------------------------------------------------ wiring

    def after_extract(state: QuoteState) -> str:
        return "clarify" if state["missing"] else "retrieve"

    g = StateGraph(QuoteState)
    g.add_node("load_memory", load_memory)
    g.add_node("extract", extract)
    g.add_node("retrieve", retrieve)
    g.add_node("call_tools", call_tools, destinations=("price", "clarify"))
    g.add_node("price", price, destinations=("draft", "clarify"))
    g.add_node("draft", draft)
    g.add_node("human_review", human_review, destinations=("send", "call_tools", END))
    g.add_node("send", send)
    g.add_node("clarify", clarify)

    g.add_edge(START, "load_memory")
    g.add_edge("load_memory", "extract")
    g.add_conditional_edges("extract", after_extract, ["clarify", "retrieve"])
    g.add_edge("retrieve", "call_tools")
    g.add_edge("draft", "human_review")
    g.add_edge("send", END)
    g.add_edge("clarify", END)
    return g.compile(checkpointer=checkpointer, store=store)
