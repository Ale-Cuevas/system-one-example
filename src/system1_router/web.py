"""Local step-by-step demo UI: `uv run system1-router-web --fake-router`, then open the page.

The page sends a question, and the server runs `pipeline.iter_steps` one stage per request, so the
diagram can pause after each stage until the user presses "Siguiente".
"""

import argparse
import logging
import threading
import uuid
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from system1_router import config
from system1_router.pipeline import Step, iter_steps
from system1_router.router import FakeRouter, Router, StrandsDeciderRouter

STATIC_DIR = Path(__file__).parent / "web_static"
MAX_RUNS = 20  # abandoned runs (page reloaded mid-run) are dropped, oldest first


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def step_to_json(step: Step) -> dict[str, Any]:
    return {
        "stage": step.stage,
        "node": step.node,
        "answer": step.answer,
        "done": step.done,
        "record": asdict(step.record),
    }


def create_app(
    router: Router,
    llm: BaseChatModel | None = None,
    threshold: float = config.CONFIDENCE_THRESHOLD,
) -> FastAPI:
    app = FastAPI(title="System 1 Router demo")
    runs: dict[str, Iterator[Step]] = {}
    lock = threading.Lock()

    def advance(run_id: str, steps: Iterator[Step]) -> dict[str, Any]:
        try:
            step = next(steps)
        except ValueError:  # "generator already executing": a second click during a stage
            raise HTTPException(status_code=409, detail="stage still running") from None
        if step.done:
            with lock:
                runs.pop(run_id, None)
        return step_to_json(step)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/api/runs")
    def start_run(body: Question) -> dict[str, Any]:
        run_id = uuid.uuid4().hex
        steps = iter_steps(body.question.strip(), router, llm, threshold=threshold)
        with lock:
            while len(runs) >= MAX_RUNS:
                runs.pop(next(iter(runs)))
            runs[run_id] = steps
        return {"run_id": run_id, "step": advance(run_id, steps)}

    @app.post("/api/runs/{run_id}/next")
    def next_step(run_id: str) -> dict[str, Any]:
        with lock:
            steps = runs.get(run_id)
        if steps is None:
            raise HTTPException(status_code=404, detail="run not found")
        return {"run_id": run_id, "step": advance(run_id, steps)}

    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(prog="system1-router-web", description=__doc__)
    parser.add_argument(
        "--fake-router",
        action="store_true",
        help="use the keyword router instead of the Strands Decider server",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=config.CONFIDENCE_THRESHOLD,
        help=f"router confidence threshold (default {config.CONFIDENCE_THRESHOLD}, untuned)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080, help="default 8080 (the decider uses 8000)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    router = FakeRouter() if args.fake_router else StrandsDeciderRouter()
    print(f"Demo en http://{args.host}:{args.port}")
    uvicorn.run(create_app(router, threshold=args.threshold), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
