"""Reviewer UI (Streamlit, first version): inbox -> extracted fields -> quote preview -> approve/edit.

streamlit run web/app.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from quote_agent import runner
from quote_agent.extract import extractor_from_env
from quote_agent.graph import build_graph
from quote_agent.mcp_tools import connect
from quote_agent.resolver import resolver_for
from quote_agent.retrieval import retriever_from_env
from quote_agent.schemas import QuoteRequest, ReviewDecision

ROOT = Path(__file__).resolve().parents[1]
INBOX = Path(os.environ.get("INBOX_FILE", ROOT / "evals" / "gold" / "cases.jsonl"))
EDITABLE = (
    "quantity",
    "thickness_mm",
    "width_mm",
    "length_mm",
    "diameter_mm",
    "inner_diameter_mm",
    "tolerance_mm",
)

st.set_page_config(page_title="Quote Copilot", layout="wide")


@st.cache_resource
def shared():
    """Checkpointer + memory store shared across reruns, so a paused run can be resumed."""
    return {
        "checkpointer": InMemorySaver(),
        "store": InMemoryStore(),
        "extractor": extractor_from_env(),
        "retriever": retriever_from_env(),
    }


def load_inbox() -> list[dict]:
    if not INBOX.exists():
        return []
    rows = [json.loads(line) for line in INBOX.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [{"id": r.get("id", str(i)), **r.get("request", r)} for i, r in enumerate(rows)]


async def _call(fn, *args):
    s = shared()
    async with connect() as tools:
        graph = build_graph(
            tools,
            s["extractor"],
            s["retriever"],
            checkpointer=s["checkpointer"],
            store=s["store"],
            resolver=resolver_for(s["extractor"], tools),
        )
        return await fn(graph, *args)


def call(fn, *args) -> runner.RunResult:
    return asyncio.run(_call(fn, *args))


def esc(value) -> str:
    """Escape customer-controlled text before it goes into Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>])", r"\\\1", str(value))


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(esc(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


# ------------------------------------------------------------------ layout

s = shared()
st.title("Quote Copilot")
st.caption(
    f"Extractor: `{s['extractor'].name}` · Retriever: `{s['retriever'].name}` · Nothing is sent without approval."
)

inbox = load_inbox()
results: dict = st.session_state.setdefault("results", {})

with st.sidebar:
    st.header("Inbox")
    if not inbox:
        st.info(f"No requests found in {INBOX}")
    labels = {
        m["id"]: f"{m.get('customer_name') or m['customer_email']}: {m.get('subject') or m['body'][:30]}"
        for m in inbox
    }
    selected = (
        st.radio(
            "Requests",
            list(labels),
            format_func=lambda k: ("✅ " if results.get(k, {}).get("status") == "sent" else "") + labels[k],
        )
        if inbox
        else None
    )

if selected is None:
    st.stop()

msg = next(m for m in inbox if m["id"] == selected)
left, right = st.columns([1, 1])

with left:
    st.subheader("Email")
    st.markdown(f"**From:** {esc(msg['customer_email'])}  \n**Subject:** {esc(msg.get('subject', ''))}")
    st.text(msg["body"])
    if st.button("Run agent", type="primary", key=f"run-{selected}"):
        request = QuoteRequest(**{k: v for k, v in msg.items() if k != "id"})
        r = call(runner.start, request)
        results[selected] = {
            "thread_id": r.thread_id,
            "state": r.state,
            "review": r.review,
            "status": r.status,
        }

res = results.get(selected)
if not res:
    st.stop()

state = res["state"]
with left:
    st.subheader("Extracted fields")
    items = state.get("items") or []
    for n, item in enumerate(items, 1):
        if len(items) > 1:
            st.markdown(f"**Line {n}**")
        st.markdown(md_table(["Field", "Value"], [[k, v] for k, v in item.items() if v not in (None, False)]))
    for issue in state.get("issues") or []:
        st.warning(issue)
    for warning in state.get("warnings") or []:
        st.caption(f"⚠ {warning}")
    spec = items[0] if items else {}
    if state.get("tool_calls"):
        st.subheader("Tool calls (MCP)")
        st.markdown(
            md_table(
                ["Tool", "OK", "ms", "Error"],
                [[c["name"], c.get("ok"), c.get("ms"), c.get("error") or ""] for c in state["tool_calls"]],
            )
        )
    if state.get("context_docs"):
        with st.expander("Retrieved context"):
            for d in state["context_docs"]:
                st.markdown(f"- **{esc(d.get('kind'))}** {esc(d.get('text'))} ({esc(d.get('source'))})")

with right:
    st.subheader("Quote preview")
    st.caption(f"Status: `{res['status']}`")
    draft = state.get("draft") or {}
    st.markdown(f"**{esc(draft.get('subject', ''))}**")
    st.text(draft.get("body", ""))
    if state.get("prices"):
        st.json(state["prices"], expanded=False)

    if res["review"] is not None:
        c1, c2 = st.columns(2)
        if c1.button("Approve and send", type="primary"):
            r = call(runner.resume, res["thread_id"], ReviewDecision(action="approve"))
            results[selected] = {
                "thread_id": r.thread_id,
                "state": r.state,
                "review": r.review,
                "status": r.status,
            }
            st.rerun()
        if c2.button("Reject"):
            r = call(runner.resume, res["thread_id"], ReviewDecision(action="reject"))
            results[selected] = {
                "thread_id": r.thread_id,
                "state": r.state,
                "review": r.review,
                "status": r.status,
            }
            st.rerun()
        with st.form("edit"):
            st.markdown("**Edit line 1 and re-price**" if len(items) > 1 else "**Edit and re-price**")
            edits = {}
            for field in EDITABLE:
                if spec.get(field) is not None or field == "tolerance_mm":
                    value = st.number_input(
                        field,
                        value=float(spec.get(field) or 0),
                        min_value=0.0,
                        step=1.0 if field != "tolerance_mm" else 0.05,
                    )
                    edits[field] = int(value) if field == "quantity" else (value or None)
            if st.form_submit_button("Re-price"):
                changed = {k: v for k, v in edits.items() if v != spec.get(k)}
                r = call(runner.resume, res["thread_id"], ReviewDecision(action="edit", edits=changed))
                results[selected] = {
                    "thread_id": r.thread_id,
                    "state": r.state,
                    "review": r.review,
                    "status": r.status,
                }
                st.rerun()

    if res["status"] == "sent":
        q = state["quote"]
        st.success(
            f"Saved {q['number']} ({q['total']:.2f} EUR). Email to {q['email']['to']} is in the outbox (sending is simulated)."
        )
