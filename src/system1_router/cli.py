"""Command line entry point: `uv run system1-router "Will it rain in Madrid tomorrow?"`."""

import argparse
import json
import logging
import sys
from dataclasses import asdict

from system1_router import config
from system1_router.pipeline import run
from system1_router.router import FakeRouter, StrandsDeciderRouter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="system1-router", description=__doc__)
    parser.add_argument("question", help="the user question")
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
    parser.add_argument("-v", "--verbose", action="store_true", help="print the routing record")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    router = FakeRouter() if args.fake_router else StrandsDeciderRouter()
    result = run(args.question, router, threshold=args.threshold)

    if args.verbose:
        print(json.dumps(asdict(result.record), indent=2, default=str), file=sys.stderr)
    print(result.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
