"""The full flow: route -> (tool -> LLM) or a constant message -> final answer.

Fail closed: when the router errors or is unsure, no tool is called.
"""

import datetime as dt
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda

from system1_router import config
from system1_router.llm import generate_answer, load_local_llm
from system1_router.router import Router, RouterError
from system1_router.tools import run_tool

log = logging.getLogger(__name__)


@dataclass
class RoutingRecord:
    """One log record per request (see router_failures.5_logging in the spec)."""

    question: str
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float | None = None
    chosen_route: str | None = None
    reason: str = "ok"  # ok | low_confidence | timeout | error | genuine_not_applicable
    tool_result: dict[str, Any] | None = None
    router_name: str = ""
    # Milliseconds per stage that ran ("router", "tool", "llm"), plus "total" = their sum. The sum,
    # not the wall time, so pauses between stages (the web demo waits for a click) don't count.
    timings_ms: dict[str, float] = field(default_factory=dict)
    # Tokens per model call ("router", "llm"): {input_tokens, output_tokens, estimated}, or None
    # when they can't be counted. A stage that didn't run has no key.
    tokens: dict[str, dict[str, Any] | None] = field(default_factory=dict)


@dataclass
class Result:
    answer: str
    record: RoutingRecord


@dataclass
class Step:
    """One stage of a run, for step-by-step demos (see `iter_steps`).

    stage: "router" | "tool" | "constant" | "llm".
    node: the diagram node that lights up (a route, or the name of a constant message).
    The last step of a run has `done=True` and the final `answer`.
    """

    stage: str
    record: RoutingRecord
    node: str | None = None
    answer: str | None = None
    done: bool = False


def iter_steps(
    question: str,
    router: Router,
    llm: BaseChatModel | None = None,
    today: dt.date | None = None,
    threshold: float = config.CONFIDENCE_THRESHOLD,
) -> Iterator[Step]:
    """Answer one question, yielding after each stage: router, then tool or constant, then LLM.

    Each stage only runs when the generator is advanced, so a UI can pause between stages.
    `llm` defaults to the local HF model, loaded lazily (constant answers never load it).
    """
    today = today or dt.date.today()
    record = RoutingRecord(
        question=question, router_name=getattr(router, "name", type(router).__name__)
    )

    t0 = time.perf_counter()
    try:
        decision = router(question)
    except RouterError as e:
        _timed(record, "router", t0)
        record.reason = "timeout" if e.timeout else "error"
        yield Step("router", record, node="router")
        yield _constant(record, "ROUTER_ERROR_MESSAGE")
        return
    _timed(record, "router", t0)

    record.probabilities = dict(decision.probabilities)
    record.confidence = decision.confidence
    record.chosen_route = decision.choice
    record.tokens["router"] = decision.usage.model_dump() if decision.usage else None
    yield Step("router", record, node="router")

    if decision.confidence < threshold:
        record.reason = "low_confidence"
        yield _constant(record, "CLARIFICATION_MESSAGE")
        return

    if decision.choice == "not_applicable":
        record.reason = "genuine_not_applicable"
        yield _constant(record, "NOT_APPLICABLE_MESSAGE")
        return

    t0 = time.perf_counter()
    tool_result = run_tool(decision.choice, question, today)
    _timed(record, "tool", t0)
    record.tool_result = tool_result.model_dump(mode="json")
    yield Step("tool", record, node=decision.choice)

    t0 = time.perf_counter()  # includes the first-time model load: that is a real cost too
    if llm is None:
        llm = load_local_llm()  # loaded only when a tool path needs it
    text, usage = generate_answer(
        llm,
        # ensure_ascii=False: the LLM must see "Reunión", not "Reuni\u00f3n", to copy it.
        {"question": question, "tool_result": json.dumps(record.tool_result, ensure_ascii=False)},
    )
    _timed(record, "llm", t0)
    record.tokens["llm"] = usage.model_dump() if usage else None
    yield _final(Step("llm", record, node="llm", answer=text.strip()))


def _timed(record: RoutingRecord, stage: str, t0: float) -> None:
    """Record a stage's duration and keep "total" as the sum of the stages."""
    record.timings_ms[stage] = round((time.perf_counter() - t0) * 1000, 2)
    record.timings_ms["total"] = round(
        sum(v for k, v in record.timings_ms.items() if k != "total"), 2
    )


def _constant(record: RoutingRecord, name: str) -> Step:
    return _final(Step("constant", record, node=name, answer=getattr(config, name)))


def _final(step: Step) -> Step:
    step.done = True
    log.info("routing %s", json.dumps(asdict(step.record), default=str))
    return step


def run(
    question: str,
    router: Router,
    llm: BaseChatModel | None = None,
    today: dt.date | None = None,
    threshold: float = config.CONFIDENCE_THRESHOLD,
) -> Result:
    """Answer one question and return the answer together with its routing record."""
    for step in iter_steps(question, router, llm, today, threshold):
        if step.done:
            return Result(answer=step.answer, record=step.record)
    raise AssertionError("iter_steps ended without a final step")  # unreachable


def answer(
    question: str,
    router: Router,
    llm: BaseChatModel | None = None,
    today: dt.date | None = None,
    threshold: float = config.CONFIDENCE_THRESHOLD,
) -> str:
    """Answer one question (final answer text only)."""
    return run(question, router, llm, today, threshold).answer


def build_chain(
    router: Router,
    llm: BaseChatModel | None = None,
    threshold: float = config.CONFIDENCE_THRESHOLD,
) -> Runnable:
    """The pipeline as a LangChain Runnable: question (str) -> final answer (str)."""
    return RunnableLambda(
        lambda q: answer(q, router, llm, threshold=threshold), name="system1_router_pipeline"
    )
