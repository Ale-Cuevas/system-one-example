"""Command line entry point: `uv run system1-router "Will it rain in Madrid tomorrow?"`."""

import argparse
import json
import logging
import sys
from dataclasses import asdict

from system1_router import config
from system1_router.pipeline import RoutingRecord, run
from system1_router.router import ROUTER_KINDS, Router, make_router


def add_router_args(parser: argparse.ArgumentParser) -> None:
    """--router {decider,fake,llm}; --fake-router is kept as a shortcut for --router fake."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--router",
        choices=ROUTER_KINDS,
        default="decider",
        help="decider: Strands Decider server (default); fake: keyword router; "
        "llm: prompt the local LLM to pick the route (baseline to compare with)",
    )
    group.add_argument(
        "--fake-router",
        dest="router",
        action="store_const",
        const="fake",
        help="same as --router fake",
    )


def router_from_args(args: argparse.Namespace) -> Router:
    return make_router(args.router)


def summary_line(record: RoutingRecord) -> str:
    """One line with time and tokens per model stage, e.g. `router=llm 812 ms in=143 out=3 | ...`."""

    def part(stage: str, label: str) -> str | None:
        if stage not in record.timings_ms:
            return None
        text = f"{label} {record.timings_ms[stage]:.0f} ms"
        usage = record.tokens.get(stage)
        if usage:
            est = "~" if usage.get("estimated") else ""
            text += f" in={est}{usage['input_tokens']} out={usage['output_tokens']}"
        return text

    parts = [
        part("router", f"router={record.router_name}"),
        part("tool", "tool"),
        part("llm", "llm"),
        f"total {record.timings_ms.get('total', 0):.0f} ms",
    ]
    return " | ".join(p for p in parts if p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="system1-router", description=__doc__)
    parser.add_argument("question", help="the user question")
    add_router_args(parser)
    parser.add_argument(
        "--threshold",
        type=float,
        default=config.CONFIDENCE_THRESHOLD,
        help=f"router confidence threshold (default {config.CONFIDENCE_THRESHOLD}, untuned)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="print the routing record and a timing summary"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    result = run(args.question, router_from_args(args), threshold=args.threshold)

    if args.verbose:
        print(json.dumps(asdict(result.record), indent=2, default=str), file=sys.stderr)
        print(summary_line(result.record), file=sys.stderr)
    print(result.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
