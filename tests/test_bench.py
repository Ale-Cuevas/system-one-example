from langchain_core.language_models import FakeListChatModel

from system1_router.bench import (
    Sample, bench, format_report, load_questions, savings, summarize,
)
from system1_router.llm_router import LLMRouter
from system1_router.router import FakeRouter
from system1_router.schemas import ROUTES

from fakes import TokenizedFakeLLM


def test_questions_cover_every_route():
    rows = load_questions()
    assert {label for _, label in rows} == set(ROUTES)
    assert all(q.strip() for q, _ in rows)


def test_summary_maths():
    samples = [
        Sample("a", "todo", "todo", 10.0, 100, 2),
        Sample("b", "todo", "weather", 30.0, 200, 4),
        Sample("c", "todo", None, 20.0, None, None),
    ]
    s = summarize("llm", samples)
    assert (s.n, s.correct, s.errors) == (3, 1, 1)
    assert s.mean_ms == 20.0 and s.p50_ms == 20.0
    assert (s.mean_input_tokens, s.mean_output_tokens) == (150.0, 3.0)


def test_savings():
    llm = summarize("llm", [Sample("a", "todo", "todo", 100.0, 150, 3)])
    dec = summarize("decider", [Sample("a", "todo", "todo", 25.0, 50, 0, estimated=True)])
    sv = savings(llm, dec)
    assert sv == {"ms_saved_per_question": 75.0, "speedup": 4.0,
                  "input_tokens_saved_per_question": 100.0, "output_tokens_saved_per_question": 3.0}


def test_bench_router_only_and_report():
    questions = [("Which tasks are pending?", "todo"), ("Tell me a joke", "not_applicable")]
    routers = {"fake": FakeRouter(), "llm": LLMRouter(TokenizedFakeLLM(responses=["todo"]))}
    summaries = bench(routers, questions, warmup=1)
    fake, llm = summaries
    assert fake.accuracy == 1.0 and fake.mean_input_tokens is None
    assert llm.correct == 1 and llm.mean_output_tokens == 1.0 and llm.mean_input_tokens > 0
    report = format_report(summaries, full=False)
    assert "Savings of 'fake' vs 'llm'" in report


def test_bench_full_pipeline():
    questions = [("Which tasks are pending?", "todo")]
    llm = FakeListChatModel(responses=["respuesta"])
    (s,) = bench({"fake": FakeRouter()}, questions, warmup=0, full=True, llm=llm)
    assert s.correct == 1 and s.mean_ms > 0


def test_report_compares_against_every_llm_baseline():
    questions = [("Which tasks are pending?", "todo")]
    routers = {
        "fake": FakeRouter(),
        "llm": LLMRouter(TokenizedFakeLLM(responses=["todo"])),
        "llm-qwen3.5": LLMRouter(TokenizedFakeLLM(responses=["todo"]), name="llm-qwen3.5"),
    }
    report = format_report(bench(routers, questions, warmup=0), full=False)
    assert "Savings of 'fake' vs 'llm'" in report
    assert "Savings of 'fake' vs 'llm-qwen3.5'" in report
