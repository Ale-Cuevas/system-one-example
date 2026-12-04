"""Benchmark: time and tokens per router on a labelled question set.

    uv run system1-router-bench --routers decider,llm          # router stage only (default)
    uv run system1-router-bench --routers decider,llm --full   # whole pipeline, final LLM included

Router-only mode isolates what the choice of router costs; the final LLM is the same either way.
Decider tokens are an estimate (see `router.decider_token_count`); LLM tokens are counted exactly.
"""

import argparse
import csv
import datetime as dt
import json
import logging
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from system1_router import config
from system1_router.pipeline import run
from system1_router.router import ROUTER_KINDS, Router, RouterError, make_router
from system1_router.schemas import ROUTES

QUESTIONS_CSV = Path(__file__).parent / "data" / "bench_questions.csv"


@dataclass
class Sample:
    question: str
    expected: str
    chosen: str | None  # None: router error
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    estimated: bool = False


@dataclass
class Summary:
    router: str
    n: int
    correct: int
    errors: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    mean_input_tokens: float | None  # None: no sample had a token count
    mean_output_tokens: float | None
    tokens_estimated: bool
    samples: list[Sample] = field(default_factory=list, repr=False)

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0


def load_questions(path: Path = QUESTIONS_CSV) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = [(r["question"], r["expected_route"]) for r in csv.DictReader(f)]
    bad = [label for _, label in rows if label not in ROUTES]
    if bad:
        raise ValueError(f"unknown routes in {path}: {sorted(set(bad))}")
    return rows


def measure_router(router: Router, question: str, expected: str) -> Sample:
    t0 = time.perf_counter()
    try:
        resp = router(question)
    except RouterError:
        return Sample(question, expected, None, (time.perf_counter() - t0) * 1000, None, None)
    ms = (time.perf_counter() - t0) * 1000
    u = resp.usage
    return Sample(
        question, expected, resp.choice, ms,
        u.input_tokens if u else None, u.output_tokens if u else None, bool(u and u.estimated),
    )


def measure_full(
    router: Router, question: str, expected: str, llm: BaseChatModel | None, today: dt.date
) -> Sample:
    """Whole pipeline: latency = sum of stage times, tokens = router + final LLM."""
    rec = run(question, router, llm, today=today).record
    used = [t for t in rec.tokens.values() if t]
    return Sample(
        question, expected, rec.chosen_route, rec.timings_ms.get("total", 0.0),
        sum(t["input_tokens"] for t in used) if used else None,
        sum(t["output_tokens"] for t in used) if used else None,
        any(t["estimated"] for t in used),
    )


def _percentile(values: list[float], q: float) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def summarize(name: str, samples: list[Sample]) -> Summary:
    lat = [s.latency_ms for s in samples]
    ins = [s.input_tokens for s in samples if s.input_tokens is not None]
    outs = [s.output_tokens for s in samples if s.output_tokens is not None]
    return Summary(
        router=name,
        n=len(samples),
        correct=sum(s.chosen == s.expected for s in samples),
        errors=sum(s.chosen is None for s in samples),
        mean_ms=statistics.fmean(lat) if lat else 0.0,
        p50_ms=statistics.median(lat) if lat else 0.0,
        p95_ms=_percentile(lat, 95) if lat else 0.0,
        mean_input_tokens=statistics.fmean(ins) if ins else None,
        mean_output_tokens=statistics.fmean(outs) if outs else None,
        tokens_estimated=any(s.estimated for s in samples),
        samples=samples,
    )


def bench(
    routers: dict[str, Router],
    questions: list[tuple[str, str]],
    warmup: int = 1,
    full: bool = False,
    llm: BaseChatModel | None = None,
    today: dt.date | None = None,
) -> list[Summary]:
    """Run every question through every router. The first `warmup` questions are run but not counted."""
    today = today or dt.date.today()
    summaries = []
    for name, router in routers.items():
        for q, label in questions[:warmup]:
            measure_full(router, q, label, llm, today) if full else measure_router(router, q, label)
        samples = [
            measure_full(router, q, label, llm, today) if full else measure_router(router, q, label)
            for q, label in questions
        ]
        summaries.append(summarize(name, samples))
    return summaries


def savings(baseline: Summary, other: Summary) -> dict[str, float | None]:
    """What `other` (e.g. the decider) saves per question compared with `baseline` (the LLM router)."""

    def diff(a: float | None, b: float | None) -> float | None:
        return None if a is None or b is None else a - b

    return {
        "ms_saved_per_question": baseline.mean_ms - other.mean_ms,
        "speedup": baseline.mean_ms / other.mean_ms if other.mean_ms else None,
        "input_tokens_saved_per_question": diff(baseline.mean_input_tokens, other.mean_input_tokens),
        "output_tokens_saved_per_question": diff(
            baseline.mean_output_tokens, other.mean_output_tokens
        ),
    }


def _fmt(v: float | None, est: bool = False, digits: int = 1) -> str:
    if v is None:
        return "n/a"
    return ("~" if est else "") + f"{v:.{digits}f}"


def _ratio(x: float) -> str:
    return ">1000x" if x > 1000 else f"{x:.1f}x"


def format_report(summaries: list[Summary], full: bool) -> str:
    mode = "full pipeline" if full else "router only"
    head = f"{'router':<16}{'n':>4}{'accuracy':>10}{'errors':>8}{'mean ms':>11}{'p50 ms':>10}{'p95 ms':>10}{'tok in':>9}{'tok out':>9}"
    lines = [f"Benchmark ({mode})", head, "-" * len(head)]
    for s in summaries:
        lines.append(
            f"{s.router:<16}{s.n:>4}{s.accuracy:>10.0%}{s.errors:>8}{s.mean_ms:>11.1f}{s.p50_ms:>10.1f}"
            f"{s.p95_ms:>10.1f}{_fmt(s.mean_input_tokens, s.tokens_estimated):>9}"
            f"{_fmt(s.mean_output_tokens, s.tokens_estimated):>9}"
        )
    baselines = [b for b in summaries if b.router.startswith("llm")]
    for b in baselines:
        for s in summaries:
            if s is b or s.router.startswith("llm"):
                continue
            sv = savings(b, s)
            lines += [
                "",
                f"Savings of {s.router!r} vs {b.router!r}, per question:",
                f"  time: {sv['ms_saved_per_question']:.1f} ms"
                + (f" ({_ratio(sv['speedup'])} faster)" if sv["speedup"] else ""),
                f"  input tokens: {_fmt(sv['input_tokens_saved_per_question'], s.tokens_estimated)}"
                f" · output tokens: {_fmt(sv['output_tokens_saved_per_question'], s.tokens_estimated)}",
            ]
            tin, tout = sv["input_tokens_saved_per_question"], sv["output_tokens_saved_per_question"]
            if tin is not None and tout is not None:
                lines.append(f"  per 1000 questions: {(tin + tout) * 1000:,.0f} tokens")
    if any(s.tokens_estimated for s in summaries):
        lines += ["", "~ = estimated: decider tokens counted with its tokenizer (the server adds its own template)."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="system1-router-bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--routers", default="decider,llm",
        help=f"comma-separated, from {', '.join(ROUTER_KINDS)} (default decider,llm; add llm-qwen3.5 for the same-base baseline)",
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS_CSV, help="CSV: question,expected_route")
    parser.add_argument("--warmup", type=int, default=1, help="questions run first and not counted (default 1)")
    parser.add_argument("--full", action="store_true", help="run the whole pipeline, final LLM included")
    parser.add_argument("--json", action="store_true", help="print JSON (summaries + samples) instead of a table")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    kinds = [k.strip() for k in args.routers.split(",") if k.strip()]
    unknown = [k for k in kinds if k not in ROUTER_KINDS]
    if unknown:
        parser.error(f"unknown routers: {unknown}")

    summaries = bench({k: make_router(k) for k in kinds}, load_questions(args.questions),
                      warmup=args.warmup, full=args.full)
    if args.json:
        out: dict[str, Any] = {
            "mode": "full" if args.full else "router",
            "threshold": config.CONFIDENCE_THRESHOLD,
            "summaries": [asdict(s) | {"accuracy": s.accuracy} for s in summaries],
        }
        out["savings"] = {
            f"{s.router}_vs_{b.router}": savings(b, s)
            for b in summaries if b.router.startswith("llm")
            for s in summaries if not s.router.startswith("llm")
        }
        json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
        print()
    else:
        print(format_report(summaries, args.full))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
