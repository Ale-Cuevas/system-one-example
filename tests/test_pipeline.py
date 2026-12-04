import datetime as dt
import json

import httpx
import pytest
from langchain_core.language_models import FakeListChatModel

from system1_router import config
from system1_router.pipeline import build_chain, iter_steps, run
from system1_router.router import FakeRouter, RouterError, StrandsDeciderRouter
from system1_router.schemas import RouterResponse

TODAY = dt.date(2026, 11, 7)


class FixedRouter:
    def __init__(self, choice, confidence=0.9):
        self.response = RouterResponse(
            choice=choice,
            probabilities={"weather": 0.0, "calendar": 0.0, "todo": 0.0, "not_applicable": 0.0}
            | {choice: 1.0},
            confidence=confidence,
        )

    def __call__(self, question):
        return self.response


class FailingRouter:
    def __init__(self, timeout=False):
        self.timeout = timeout

    def __call__(self, question):
        raise RouterError("boom", timeout=self.timeout)


class ExplodingLLM(FakeListChatModel):
    """Fails the test if the LLM is called on a path that must skip it."""

    responses: list[str] = ["unused"]

    def _call(self, *args, **kwargs):
        raise AssertionError("LLM must not be called on this path")


def fake_llm():
    return FakeListChatModel(responses=["final answer"])


@pytest.mark.parametrize(
    ("route", "question"),
    [
        ("weather", "Will it rain in Madrid tomorrow?"),
        ("calendar", "Meetings on November 9?"),
        ("todo", "Which tasks are pending?"),
    ],
)
def test_tool_routes_call_llm(route, question):
    result = run(question, FixedRouter(route), fake_llm(), today=TODAY)
    assert result.answer == "final answer"
    assert result.record.chosen_route == route
    assert result.record.reason == "ok"
    assert result.record.tool_result["ok"] is True


def test_llm_receives_question_and_tool_result():
    llm = FakeListChatModel(responses=["x"])
    seen = []
    llm_with_spy = llm.with_listeners(on_start=lambda run: seen.append(run.inputs))
    run("Meetings on November 9?", FixedRouter("calendar"), llm_with_spy, today=TODAY)
    prompt_text = json.dumps(seen, ensure_ascii=False)
    assert "Meetings on November 9?" in prompt_text
    assert "Reunión diaria del equipo" in prompt_text  # unescaped, so the LLM can copy it
    assert "siempre contesta en español" in prompt_text


def test_constant_messages_are_spanish():
    for message in (
        config.NOT_APPLICABLE_MESSAGE,
        config.CLARIFICATION_MESSAGE,
        config.ROUTER_ERROR_MESSAGE,
    ):
        assert not any(w in message.lower().split() for w in ("the", "please", "this", "i"))


def test_tool_error_still_goes_to_llm():
    result = run("¿Lloverá mañana?", FixedRouter("weather"), fake_llm(), today=TODAY)
    assert result.answer == "final answer"
    assert result.record.tool_result == {"ok": False, "data": None, "error": "lugar no encontrado"}


def test_not_applicable_skips_llm():
    result = run("Tell me a joke", FixedRouter("not_applicable"), ExplodingLLM(), today=TODAY)
    assert result.answer == config.NOT_APPLICABLE_MESSAGE
    assert result.record.reason == "genuine_not_applicable"


def test_low_confidence_asks_for_clarification():
    result = run("hmm", FixedRouter("weather", confidence=0.1), ExplodingLLM(), threshold=0.3)
    assert result.answer == config.CLARIFICATION_MESSAGE
    assert result.record.reason == "low_confidence"
    assert result.record.tool_result is None  # fail closed: no tool called


@pytest.mark.parametrize(("timeout", "reason"), [(False, "error"), (True, "timeout")])
def test_router_failure_returns_error_message(timeout, reason):
    result = run("anything", FailingRouter(timeout), ExplodingLLM())
    assert result.answer == config.ROUTER_ERROR_MESSAGE
    assert result.record.reason == reason


def test_build_chain_is_a_runnable():
    chain = build_chain(FixedRouter("not_applicable"), ExplodingLLM())
    assert chain.invoke("Tell me a joke") == config.NOT_APPLICABLE_MESSAGE


# --- Router -----------------------------------------------------------------


def test_fake_router_routes_by_keywords():
    router = FakeRouter()
    assert router("Will it rain in Madrid tomorrow?").choice == "weather"
    assert router("Any meetings on Monday?").choice == "calendar"
    assert router("Which tasks are done?").choice == "todo"
    assert router("Tell me a joke").choice == "not_applicable"


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("¿Lloverá en Madrid mañana?", "weather"),
        ("¿Qué tiempo va a hacer el sábado?", "weather"),
        ("¿Tengo reuniones el lunes?", "calendar"),
        ("¿Qué tareas están pendientes?", "todo"),
        ("Cuéntame un chiste", "not_applicable"),
    ],
)
def test_fake_router_routes_spanish(question, route):
    assert FakeRouter()(question).choice == route


def _strands(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return StrandsDeciderRouter(base_url="http://test", client=client)


def test_strands_router_parses_response():
    body = {
        "model": "strands-decider-2B-hobson-v19",
        "answers": {
            "route": {
                "type": "choice",
                "choice": "todo",
                "probabilities": {
                    "weather": 0.02, "calendar": 0.03, "todo": 0.9, "not_applicable": 0.05,
                },
                "confidence": 0.87,
            }
        },
        "usage": {"input_tokens": 90, "output_tokens": 1},
        "latency_ms": 480.0,
    }
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    decision = _strands(handler)("my tasks?")
    assert decision.choice == "todo" and decision.confidence == 0.87
    assert requests[0]["state"] == "my tasks?"
    question = requests[0]["questions"]["route"]
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {"weather", "calendar", "todo", "not_applicable"}


def test_strands_router_retries_once_then_raises():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500)

    with pytest.raises(RouterError) as exc:
        _strands(handler)("q")
    assert len(calls) == 2
    assert exc.value.timeout is False


def test_strands_router_flags_timeouts():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(RouterError) as exc:
        _strands(handler)("q")
    assert exc.value.timeout is True


def test_strands_router_rejects_bad_shape():
    bad = {"answers": {"route": {"type": "choice", "choice": "pizza", "probabilities": {},
                                 "confidence": 0.9}}}
    for body in (bad, {"answers": {}}, {"choice": "todo"}):
        with pytest.raises(RouterError):
            _strands(lambda r, body=body: httpx.Response(200, json=body))("q")


def test_strands_router_recovers_on_retry():
    responses = iter([
        httpx.Response(503),
        httpx.Response(200, json={"answers": {"route": {
            "type": "choice",
            "choice": "weather",
            "probabilities": {"weather": 1.0, "calendar": 0, "todo": 0, "not_applicable": 0},
            "confidence": 1.0,
        }}}),
    ])
    assert _strands(lambda r: next(responses))("q").choice == "weather"


# --- Step-by-step runs (demo UI) ---------------------------------------------


def stages(steps):
    return [(s.stage, s.node, s.done) for s in steps]


def test_iter_steps_tool_path():
    steps = list(iter_steps("Which tasks are pending?", FixedRouter("todo"), fake_llm(), TODAY))
    assert stages(steps) == [("router", "router", False), ("tool", "todo", False), ("llm", "llm", True)]
    assert steps[-1].answer == "final answer"


@pytest.mark.parametrize(
    ("router", "node"),
    [
        (FixedRouter("not_applicable"), "NOT_APPLICABLE_MESSAGE"),
        (FixedRouter("weather", confidence=0.1), "CLARIFICATION_MESSAGE"),
        (FailingRouter(), "ROUTER_ERROR_MESSAGE"),
    ],
)
def test_iter_steps_constant_paths_skip_llm(router, node):
    steps = list(iter_steps("q", router, ExplodingLLM(), TODAY, threshold=0.3))
    assert stages(steps) == [("router", "router", False), ("constant", node, True)]
    assert steps[-1].answer == getattr(config, node)


def test_iter_steps_is_lazy():
    """Nothing after the router runs until the generator is advanced (the UI pauses here)."""
    steps = iter_steps("Which tasks are pending?", FixedRouter("todo"), ExplodingLLM(), TODAY)
    assert next(steps).stage == "router"
    assert next(steps).stage == "tool"  # the LLM would explode only on the next step


# --- Time and token measurement ----------------------------------------------


def test_tool_path_records_timings_and_tokens():
    rec = run("Which tasks are pending?", FixedRouter("todo"), fake_llm(), today=TODAY).record
    assert set(rec.timings_ms) == {"router", "tool", "llm", "total"}
    assert all(v >= 0 for v in rec.timings_ms.values())
    assert rec.timings_ms["total"] == pytest.approx(
        rec.timings_ms["router"] + rec.timings_ms["tool"] + rec.timings_ms["llm"], abs=0.05
    )
    assert rec.tokens == {"router": None, "llm": None}  # fakes can't count tokens
    assert rec.router_name == "FixedRouter"


def test_llm_tokens_counted_with_tokenizer():
    from fakes import TokenizedFakeLLM

    rec = run("Which tasks are pending?", FixedRouter("todo"), TokenizedFakeLLM(responses=["a b c"]),
              today=TODAY).record
    assert rec.tokens["llm"]["output_tokens"] == 3
    assert rec.tokens["llm"]["input_tokens"] > 0


@pytest.mark.parametrize(
    "router", [FixedRouter("not_applicable"), FixedRouter("weather", confidence=0.1), FailingRouter()]
)
def test_constant_paths_time_only_the_router(router):
    rec = run("q", router, ExplodingLLM(), threshold=0.3).record
    assert set(rec.timings_ms) == {"router", "total"}
    assert "llm" not in rec.tokens


_ROUTE_BODY = {"answers": {"route": {
    "type": "choice", "choice": "todo",
    "probabilities": {"weather": 0, "calendar": 0, "todo": 1.0, "not_applicable": 0},
    "confidence": 1.0,
}}}


def test_strands_router_estimates_tokens_with_counter():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_ROUTE_BODY)))
    seen = []
    router = StrandsDeciderRouter(
        base_url="http://test", client=client, token_counter=lambda text: seen.append(text) or 42
    )
    usage = router("my tasks?").usage
    assert (usage.input_tokens, usage.output_tokens, usage.estimated) == (42, 0, True)
    assert seen[0].startswith("my tasks?") and "not_applicable:" in seen[0]
    assert router.name == "strands_decider"


def test_strands_router_prefers_server_usage():
    body = _ROUTE_BODY | {"usage": {"input_tokens": 90, "output_tokens": 1}}
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    router = StrandsDeciderRouter(base_url="http://test", client=client, token_counter=lambda t: 1)
    usage = router("q").usage
    assert (usage.input_tokens, usage.output_tokens, usage.estimated) == (90, 1, False)


def test_strands_router_without_tokenizer_has_no_usage():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_ROUTE_BODY)))
    assert StrandsDeciderRouter(base_url="http://test", client=client)("q").usage is None
