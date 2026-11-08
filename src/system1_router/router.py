"""System 1 router: one "choice" question over the 4 routes, answered by Strands Decider 2B.

The decider runs as a separate local server (see CLAUDE.md for the uv command). It generates no
text; it returns per-label probabilities and a confidence score.

Wire format (strands-decider 0.3.0, `strands_decider/schema.py`):

    POST /v1/systemone
    {"state": "<question>", "questions": {"route": {"type": "choice", "instructions": ...,
                                                    "criteria": {option: description}}}}
    -> {"model": ..., "answers": {"route": {"type": "choice", "choice": ...,
                                            "probabilities": {...}, "confidence": ...}}, ...}
"""

import logging
import os
import re
import unicodedata
from typing import Any, Protocol

import httpx
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from system1_router import config
from system1_router.schemas import ROUTES, Route, RouterResponse

log = logging.getLogger(__name__)

ROUTER_PATH = os.environ.get("S1_ROUTER_PATH", "/v1/systemone")
QUESTION_NAME = "route"

INSTRUCTIONS = "Which capability does the user's question need?"
# Option -> description. This wording is effectively the router's prompt; tune it.
CRITERIA: dict[Route, str] = {
    "weather": "weather forecast or conditions for a place and date",
    "calendar": "events, meetings or schedule on a given date",
    "todo": "to-do tasks and whether they are done",
    "not_applicable": "anything else, not covered by the other options",
}


class RouterError(Exception):
    """The router failed (error, timeout, or a response with an unexpected shape)."""

    def __init__(self, message: str, timeout: bool = False) -> None:
        super().__init__(message)
        self.timeout = timeout


class Router(Protocol):
    def __call__(self, question: str) -> RouterResponse: ...


def build_request(question: str) -> dict[str, Any]:
    """SystemOneRequest body with a single `choice` question named "route"."""
    return {
        "state": question,
        "questions": {
            QUESTION_NAME: {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CRITERIA},
        },
    }


def parse_response(payload: dict[str, Any]) -> RouterResponse:
    """Validate the SystemOneResponse and return the "route" answer (raises on a bad shape)."""
    try:
        answer = payload["answers"][QUESTION_NAME]
    except (KeyError, TypeError) as e:
        raise ValueError(f"no '{QUESTION_NAME}' answer in router response") from e
    return RouterResponse.model_validate(answer)


class StrandsDeciderRouter:
    """HTTP client for the local Strands Decider server: retries once, then raises RouterError."""

    def __init__(
        self,
        base_url: str = config.ROUTER_URL,
        timeout_s: float = config.ROUTER_TIMEOUT_S,
        retries: int = config.ROUTER_RETRIES,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = base_url.rstrip("/") + ROUTER_PATH
        self.retries = retries
        self.client = client or httpx.Client(timeout=timeout_s)

    def __call__(self, question: str) -> RouterResponse:
        last_error: Exception | None = None
        for attempt in range(1 + self.retries):
            try:
                resp = self.client.post(self.url, json=build_request(question))
                resp.raise_for_status()
                return parse_response(resp.json())
            except (httpx.HTTPError, ValueError, ValidationError) as e:
                last_error = e
                log.warning("router attempt %d failed: %r", attempt + 1, e)
        timed_out = isinstance(last_error, httpx.TimeoutException)
        raise RouterError(repr(last_error), timeout=timed_out) from last_error


class FakeRouter:
    """Keyword-based stand-in for tests and demos without the decider server.

    Matches English and Spanish keywords; accents are stripped before matching.
    """

    KEYWORDS: dict[Route, tuple[str, ...]] = {
        "weather": (
            "weather", "rain", "sunny", "temperature", "forecast", "cold", "hot", "snow",
            "tiempo", "clima", "lluvia", "llover", "llovera", "llueve", "soleado", "temperatura",
            "pronostico", "frio", "calor", "nieve", "nevara",
        ),
        "calendar": (
            "calendar", "meeting", "schedule", "event", "appointment", "agenda", "busy",
            "calendario", "reunion", "evento", "cita", "ocupado", "ocupada",
        ),
        "todo": (
            "to-do", "todo", "task", "done", "pending",
            "tarea", "pendiente", "hecha", "hecho",  # not "hacer": "¿qué tiempo va a hacer?"
        ),
    }

    def __call__(self, question: str) -> RouterResponse:
        text = unicodedata.normalize("NFKD", question.lower())
        text = "".join(c for c in text if not unicodedata.combining(c))
        words = set()
        for w in re.findall(r"[a-z-]+", text):
            # Singular forms: "tasks" -> "task", "reuniones" -> "reunion", "tareas" -> "tarea".
            words |= {w, w.removesuffix("s"), w.removesuffix("es")}
        hits = {route: len(words.intersection(kws)) for route, kws in self.KEYWORDS.items()}
        total = sum(hits.values())
        if total == 0:
            probs = dict.fromkeys(ROUTES, 0.05) | {"not_applicable": 0.85}
        else:
            probs = {r: 0.9 * hits.get(r, 0) / total + 0.025 for r in ROUTES}
        choice = max(probs, key=probs.__getitem__)
        n = len(ROUTES)
        # Same definition as the spec: top probability rescaled so even split = 0, certain = 1.
        confidence = max(0.0, (probs[choice] - 1 / n) / (1 - 1 / n))
        return RouterResponse(choice=choice, probabilities=probs, confidence=round(confidence, 4))


def as_runnable(router: Router) -> RunnableLambda:
    """Expose a router as a LangChain Runnable: question -> RouterResponse."""
    return RunnableLambda(router, name="system1_router")
