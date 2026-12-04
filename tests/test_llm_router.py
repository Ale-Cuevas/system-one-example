import pytest
from langchain_core.language_models import FakeListChatModel

from system1_router import config
from system1_router.llm_router import SYSTEM_PROMPT, LLMRouter, parse_label
from system1_router.pipeline import run
from system1_router.router import CRITERIA, RouterError

from fakes import TokenizedFakeLLM


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("weather", "weather"),
        ("Calendar.", "calendar"),
        ("The answer is: todo", "todo"),
        ("To-Do", "todo"),
        ("not_applicable", "not_applicable"),
        ("Not applicable", "not_applicable"),
        ("NOT-APPLICABLE", "not_applicable"),
        ("  weather\ncalendar", "weather"),  # first label wins
    ],
)
def test_parse_label(text, label):
    assert parse_label(text) == label


@pytest.mark.parametrize("text", ["", "pizza", "I am not sure", "weatherman"])
def test_parse_label_rejects_unknown(text):
    assert parse_label(text) is None


def test_prompt_has_same_criteria_as_decider():
    for route, desc in CRITERIA.items():
        assert f"- {route}: {desc}" in SYSTEM_PROMPT


def test_llm_router_returns_one_hot_with_usage():
    llm = TokenizedFakeLLM(responses=["calendar"])
    decision = LLMRouter(llm, max_new_tokens=7)("Meetings on Monday?")
    assert decision.choice == "calendar"
    assert decision.confidence == 1.0
    assert decision.probabilities == {"weather": 0, "calendar": 1, "todo": 0, "not_applicable": 0}
    assert decision.usage.output_tokens == 1
    assert decision.usage.input_tokens == len((SYSTEM_PROMPT + " Meetings on Monday?").split())
    assert decision.usage.estimated is False
    assert llm.seen_kwargs[0]["pipeline_kwargs"] == {"max_new_tokens": 7}


def test_llm_router_without_tokenizer_has_no_usage():
    decision = LLMRouter(FakeListChatModel(responses=["todo"]))("tasks?")
    assert decision.choice == "todo" and decision.usage is None


def test_unparseable_output_is_a_router_error():
    with pytest.raises(RouterError):
        LLMRouter(FakeListChatModel(responses=["no idea"]))("q")


def test_unparseable_output_fails_closed_in_pipeline():
    router = LLMRouter(FakeListChatModel(responses=["no idea"]))
    result = run("q", router, FakeListChatModel(responses=["must not be used"]))
    assert result.answer == config.ROUTER_ERROR_MESSAGE
    assert result.record.reason == "error"
    assert result.record.router_name == "llm"


def test_second_baseline_has_its_own_name_and_model_id():
    from system1_router.router import make_router

    r = make_router("llm-qwen3.5")
    assert r.name == "llm-qwen3.5" and r.model_id == config.ROUTER_LLM_QWEN35_MODEL_ID
    assert make_router("llm").model_id == config.LLM_MODEL_ID
