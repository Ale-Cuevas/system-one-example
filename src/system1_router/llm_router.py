"""LLM router: the usual alternative to a System 1 model, kept here as the baseline to compare with.

An instruct LLM (by default the same local Qwen as the final answer) is prompted to name one route.
It gets the same instructions and criteria as the decider, generates a few tokens, and the first
route label in its output is taken. Nothing to parse means a router error (fail closed).

It has no real probabilities: the chosen route gets 1.0 and the confidence is always 1.0, so the
confidence threshold never filters it.
"""

import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from system1_router import config
from system1_router.llm import count_usage, load_local_llm
from system1_router.router import CRITERIA, INSTRUCTIONS, RouterError, normalize
from system1_router.schemas import ROUTES, Route, RouterResponse

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a router. "
    + INSTRUCTIONS
    + "\nOptions:\n"
    + "\n".join(f"- {route}: {desc}" for route, desc in CRITERIA.items())
    + "\nAnswer with exactly one option name ("
    + ", ".join(ROUTES)
    + ") and nothing else."
)

_LABEL_RE = re.compile(r"\b(" + "|".join(ROUTES) + r")\b")


def parse_label(text: str) -> Route | None:
    """First route label in the model output ("Calendar." -> "calendar"), or None."""
    text = normalize(text)
    text = re.sub(r"not[\s-]+applicable", "not_applicable", text)
    text = re.sub(r"\bto-do\b", "todo", text)
    m = _LABEL_RE.search(text)
    return m.group(1) if m else None  # type: ignore[return-value]


class LLMRouter:
    """Route with a prompted chat model. Same `Router` interface as the decider client."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        max_new_tokens: int = config.ROUTER_LLM_MAX_NEW_TOKENS,
        model_id: str = config.LLM_MODEL_ID,
        name: str = "llm",
    ) -> None:
        self._llm = llm
        self.model_id = model_id
        self.name = name
        self.max_new_tokens = max_new_tokens

    @property
    def llm(self) -> BaseChatModel:
        if self._llm is None:
            # Loaded on the first question. The default model is shared with the final LLM (cached).
            # lru_cache keys differ for load_local_llm() and load_local_llm(default id): keep the default call
            # bare so the router and the final LLM share one loaded model.
            self._llm = (
                load_local_llm()
                if self.model_id == config.LLM_MODEL_ID
                else load_local_llm(self.model_id)
            )
        return self._llm

    def __call__(self, question: str) -> RouterResponse:
        messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
        # A label needs a few tokens; the cap overrides the final LLM's max_new_tokens per call.
        capped = self.llm.bind(pipeline_kwargs={"max_new_tokens": self.max_new_tokens})
        try:
            output = capped.invoke(messages)
        except Exception as e:
            raise RouterError(repr(e)) from e
        label = parse_label(str(output.content))
        if label is None:
            log.warning("LLM router output has no route label: %r", output.content)
            raise RouterError("unparseable router output")
        return RouterResponse(
            choice=label,
            probabilities=dict.fromkeys(ROUTES, 0.0) | {label: 1.0},
            confidence=1.0,
            usage=count_usage(self.llm, messages, output),
        )
