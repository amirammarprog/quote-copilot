"""Helpers to start a quote run, stop at human review, and resume it."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from langgraph.types import Command

from .schemas import QuoteRequest, ReviewDecision


@dataclass
class RunResult:
    thread_id: str
    state: dict
    review: dict | None = None  # interrupt payload while waiting for a human
    extra: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        return self.state.get("status", "unknown")


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _result(thread_id: str, out: dict) -> RunResult:
    interrupts = out.get("__interrupt__") or []
    review = interrupts[0].value if interrupts else None
    state = {k: v for k, v in out.items() if k != "__interrupt__"}
    return RunResult(thread_id=thread_id, state=state, review=review)


async def start(graph, request: QuoteRequest, thread_id: str | None = None) -> RunResult:
    thread_id = thread_id or uuid.uuid4().hex
    out = await graph.ainvoke({"request": request.model_dump()}, _config(thread_id))
    return _result(thread_id, out)


async def resume(graph, thread_id: str, decision: ReviewDecision) -> RunResult:
    out = await graph.ainvoke(Command(resume=decision.model_dump()), _config(thread_id))
    return _result(thread_id, out)


async def run_auto_approve(graph, request: QuoteRequest, thread_id: str | None = None) -> RunResult:
    """Run a request end-to-end, approving the draft automatically (CLI demo, evals)."""
    result = await start(graph, request, thread_id)
    if result.review is not None:
        result = await resume(graph, result.thread_id, ReviewDecision(action="approve"))
    return result
