# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

This repo is a small demo of tool routing with a "System 1" model. A local Strands Decider 2B classifies each question into one of four routes. A LangChain tool fetches data for that route, and a local Hugging Face LLM (Qwen2.5-1.5B-Instruct) writes the answer. The design spec is [system1-router-diagram.md](system1-router-diagram.md) (currently v11), and the code in `src/system1_router/` follows it.

## Language

- The agent answers **only in Spanish**, whatever language the question is in. Everything a user can read in an answer is Spanish: the LLM prompt in `llm.py`, the constants in `config.py`, tool error texts, and the mock data the LLM copies (weather conditions, to-dos, calendar titles).
- Questions may be in Spanish or English. Parsers and `FakeRouter.KEYWORDS` handle both.
- Code identifiers, route labels and comments stay in **English**.
- Design `.md` files (the spec) are written in **Spanish**; their YAML keys stay in English because they mirror code names.

When the design changes, update the spec in the same change:

- bump its version and add a changelog line;
- keep the Mermaid flow (section 1) and the YAML components (section 2) in sync;
- add approved choices to `decisions_log` and unresolved ones to `open_questions`.

## Commands (uv only)

```bash
uv sync                                                     # install (torch comes from the PyTorch CPU index, see pyproject.toml)
uv run pytest                                               # all tests; offline, no model download, < 1 s
uv run pytest tests/test_tools.py::test_calendar_success    # a single test
uv run system1-router --fake-router -v "¿Lloverá en Madrid mañana?"   # keyword router + real LLM
uv run system1-router -v "¿Qué tareas están pendientes?"               # needs the decider server
uv run system1-router --router llm -v "¿Lloverá en Madrid mañana?"     # LLM router baseline
uv run system1-router-web --fake-router                                 # demo UI on http://127.0.0.1:8080
uv run system1-router-bench --routers decider,llm [--full] [--json]     # time/tokens/accuracy per router
```

- The first LLM run downloads about 3 GB into the HF cache. After that, an answer takes about 25 s on CPU.
- `-v` prints the routing record and a one-line time/tokens summary to stderr.
- `--router {decider,fake,llm,llm-qwen3.5}` picks the router in the CLI, the web app and the bench; `--fake-router` = `--router fake`. `llm-qwen3.5` is an LLM router on `Qwen/Qwen3.5-2B-Base`, the decider's own base, for a like-for-like speed comparison (`S1_ROUTER_LLM_QWEN35_MODEL_ID`).

Run the router server (install it once, with CPU-only torch):

```bash
uv tool install strands-decider --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
strands-decider serve StrandsAgents/strands-decider-2B-hobson-v19 --device cpu --port 8000
```

On CPU the server's warm-up takes more than 5 minutes. Add `--no-warmup` to start it at once; the bench does its own warm-up call.

Settings are overridden with environment variables (see `config.py`): `S1_ROUTER_URL`, `S1_ROUTER_TIMEOUT_S`, `S1_CONFIDENCE_THRESHOLD`, `S1_LLM_MODEL_ID`, `S1_LLM_MAX_NEW_TOKENS`, `S1_CALENDAR_CSV`, `S1_DECIDER_TOKENIZER_ID` (empty = no decider token estimate), `S1_ROUTER_LLM_MAX_NEW_TOKENS`.

## Architecture

`pipeline.run()` handles a question in this order. Every early return is a constant from `config.py`; they skip the LLM and never load it.

1. Call the router. On an error or timeout (after one retry), return `ROUTER_ERROR_MESSAGE`.
2. If `confidence < CONFIDENCE_THRESHOLD`, return `CLARIFICATION_MESSAGE`.
3. If the route is `not_applicable`, return `NOT_APPLICABLE_MESSAGE`.
4. Otherwise run the tool with `tools.run_tool()`, then send `{question, tool_result}` to the LLM chain.

Each run logs one `RoutingRecord`. `build_chain()` wraps the whole pipeline as a LangChain Runnable.

The steps are implemented once, in the generator `pipeline.iter_steps()`. It yields one `Step` per stage (`router`, then `tool` or `constant`, then `llm`), and the last step has `done=True` and the answer. `run()` just consumes it. The demo UI (`web.py` + `web_static/index.html`) keeps one generator per run in memory and advances it one stage per `POST /api/runs/{id}/next`, so the diagram pauses between stages. `Step.node` is the diagram node id: a route, `"router"`, `"llm"`, or a constant's name in `config`.

**Measurement.** `RoutingRecord` also has the fields `router_name`, `timings_ms` and `tokens`:
- `timings_ms` covers the stages that ran, and `total` is the sum of the stages, so pauses in the UI don't count.
- `tokens` has an entry for `router` and for `llm`. Each entry is a `TokenUsage` dict, or `None`.
- A local `ChatHuggingFace` reports no `usage_metadata`. `llm.count_usage` therefore renders the prompt with `llm._to_chat_prompt` and counts it with `llm.tokenizer`.
- Decider tokens come from the server's top-level `usage`, which strands-decider 0.3.0 sends. If it's missing, they are estimated with the decider's tokenizer on `router.routing_text()`, output = 0, `estimated=True`.
- `LLMRouter` (`llm_router.py`) is the baseline:
  - it uses the same Qwen and the same `INSTRUCTIONS`/`CRITERIA`, with a per-call cap of `pipeline_kwargs={"max_new_tokens": N}`;
  - it takes the first route label in the output; no label raises `RouterError`;
  - its probabilities are one-hot and its confidence is always 1.0.
- `bench.py` runs `data/bench_questions.csv` through each router (router only, or `--full`).

How the pieces fit together, across files:

- **The router returns only a label.** It never extracts arguments. Each tool pulls its own arguments out of the raw question in `tools.py` (`_weather_args`, `_calendar_args`), using the rule-based parsers in `parsing.py`: dateparser with an explicit `today`, and an `in <Place>` regex with a known-city fallback.
- **Tool contract:** `run_tool` never raises.
  - It always returns a `schemas.ToolResult` (`ok` / `data` / `error`).
  - A missing argument gives `"place not found"` or `"date not found"`. The calendar never defaults to today.
  - Exceptions become a short error that includes no internal details.
  - An empty calendar day is `ok=True, data=[]`.
- **Tools** are `StructuredTool`s whose `args_schema` is a Pydantic model from `schemas.py`. To add a route, change all of these:
  - the `Route` literal and `ROUTES` in `schemas.py`;
  - `CRITERIA` in `router.py`, whose wording acts as the router's prompt;
  - `FakeRouter.KEYWORDS`;
  - the tool, its argument extractor and its `TOOLS` entry in `tools.py`;
  - `data/bench_questions.csv`;
  - the spec.
- **Router wire format** (strands-decider 0.3.0): `POST /v1/systemone` with `{"state": question, "questions": {"route": {"type": "choice", "instructions", "criteria"}}}`. The answer is read from `answers.route`. Only `build_request` and `parse_response` in `router.py` know this format. A reply with the wrong shape is treated as a router error.
- **The LLM** (`llm.py`) is created by `load_local_llm()`, which is cached and loaded lazily, as `HuggingFacePipeline` plus `ChatHuggingFace` on CPU.
  - The 1.5B model gets numbers wrong when it has to convert them itself. For example, it turned 16:00 into "2:00 PM". So tools give it ready-to-show values, such as `CalendarEntry.start_time_24h`, and the prompt tells it to copy them. The tool result is sent as JSON with `ensure_ascii=False`, so accents reach it unescaped.
  - Check any prompt change by running the CLI for real. The tests use `FakeListChatModel`.
- **Tests** never touch the network or the model:
  - `FixedRouter`, `FailingRouter` and `ExplodingLLM` in `tests/test_pipeline.py` cover each branch. `ExplodingLLM` fails the test if a constant path calls the LLM.
  - The HTTP client is tested with `httpx.MockTransport`.
  - `tests/conftest.py` sets `config.DECIDER_TOKENIZER_ID = ""`, so no test downloads the tokenizer.
  - `tests/fakes.py` has `TokenizedFakeLLM`, a fake chat model with a word tokenizer that is used to test token counting.

## Known gaps

- `CONFIDENCE_THRESHOLD = 0.3` is a placeholder. Tune it on a labelled set of questions.
- The real decider server has been run against this code only in router-only bench mode (see the spec, `open_questions`).
- Weather is a deterministic stub.
