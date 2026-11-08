"""The three tools as LangChain StructuredTools, plus the wrapper that runs them from a raw question.

Each tool's input is validated by its Pydantic args_schema. `run_tool` extracts the arguments
from the question with rule-based parsers, invokes the tool, and always returns a ToolResult:
exceptions are caught here and passed on to the LLM as {"ok": false, "error": ...}.
"""

import csv
import datetime as dt
import hashlib
import logging
from collections.abc import Callable
from typing import Any

from langchain_core.tools import StructuredTool

from system1_router import config
from system1_router.parsing import parse_date, parse_place
from system1_router.schemas import (
    CalendarEntry,
    CalendarInput,
    Route,
    TodoInput,
    ToolResult,
    Weather,
    WeatherInput,
)

log = logging.getLogger(__name__)

# --- Tool implementations ----------------------------------------------------

# User-facing values are in Spanish: the LLM copies them into its (Spanish-only) answer.
_CONDITIONS = ("soleado", "parcialmente nublado", "nublado", "lluvia ligera", "lluvia", "ventoso")

TODOS: dict[str, str] = {
    "Hacer la compra": "hecha",
    "Preparar la presentación de System 1": "pendiente",
    "Llamar al dentista": "pendiente",
    "Pagar la factura de la luz": "hecha",
}


def get_weather(place: str, date: dt.date) -> dict[str, Any]:
    """STUB: deterministic fake weather, the same for a given place and date on every run."""
    seed = int(hashlib.sha256(f"{place.lower()}|{date.isoformat()}".encode()).hexdigest(), 16)
    temp_min = 5 + seed % 15
    weather = Weather(
        place=place,
        date=date,
        condition=_CONDITIONS[seed % len(_CONDITIONS)],
        temp_min_c=temp_min,
        temp_max_c=temp_min + 4 + (seed >> 8) % 10,
        precipitation_chance=(seed >> 16) % 101,
    )
    return weather.model_dump(mode="json")


def get_calendar(date: dt.date) -> list[dict[str, Any]]:
    """Calendar entries on exactly that day, read from the mock CSV (date,start_time,title)."""
    with open(config.CALENDAR_CSV, newline="", encoding="utf-8") as f:
        entries = [CalendarEntry.model_validate(row) for row in csv.DictReader(f)]
    matches = sorted((e for e in entries if e.date == date), key=lambda e: e.start_time)
    return [e.model_dump(mode="json") for e in matches]


def get_todos() -> dict[str, str]:
    """All to-do tasks with their status ("hecha" or "pendiente")."""
    return dict(TODOS)


weather_tool = StructuredTool.from_function(
    func=get_weather,
    name="weather",
    description="Weather forecast or conditions for a place and date.",
    args_schema=WeatherInput,
)
calendar_tool = StructuredTool.from_function(
    func=get_calendar,
    name="calendar",
    description="Events, meetings or schedule on a given date.",
    args_schema=CalendarInput,
)
todo_tool = StructuredTool.from_function(
    func=get_todos,
    name="todo",
    description="To-do tasks and whether they are done.",
    args_schema=TodoInput,
)

# --- Argument extraction -----------------------------------------------------


class MissingArgument(Exception):
    """An argument could not be extracted from the question; the message is the user-facing error."""


# Error texts go to the LLM, which explains them in Spanish, so they are Spanish too.
PLACE_NOT_FOUND = "lugar no encontrado"
DATE_NOT_FOUND = "fecha no encontrada"


def _weather_args(question: str, today: dt.date) -> dict[str, Any]:
    place = parse_place(question)
    if place is None:
        raise MissingArgument(PLACE_NOT_FOUND)
    date = parse_date(question, today)
    if date is None:
        raise MissingArgument(DATE_NOT_FOUND)
    return {"place": place, "date": date}


def _calendar_args(question: str, today: dt.date) -> dict[str, Any]:
    date = parse_date(question, today)
    if date is None:
        raise MissingArgument(DATE_NOT_FOUND)  # no default to today, by design
    return {"date": date}


def _no_args(question: str, today: dt.date) -> dict[str, Any]:
    return {}


ArgExtractor = Callable[[str, dt.date], dict[str, Any]]

TOOLS: dict[Route, tuple[StructuredTool, ArgExtractor]] = {
    "weather": (weather_tool, _weather_args),
    "calendar": (calendar_tool, _calendar_args),
    "todo": (todo_tool, _no_args),
}

# --- Wrapper -----------------------------------------------------------------


def run_tool(route: Route, question: str, today: dt.date) -> ToolResult:
    """Extract arguments for `route`'s tool from the question, run it, and never raise."""
    tool, extract = TOOLS[route]
    try:
        args = extract(question, today)
    except MissingArgument as e:
        return ToolResult(ok=False, error=str(e))
    try:
        data = tool.invoke(args)
    except FileNotFoundError:
        log.exception("tool %s failed", tool.name)
        return ToolResult(ok=False, error=f"los datos de {tool.name} no están disponibles")
    except Exception as e:  # noqa: BLE001 - every tool failure becomes a tool result
        log.exception("tool %s failed", tool.name)
        return ToolResult(ok=False, error=f"la herramienta {tool.name} ha fallado ({type(e).__name__})")
    return ToolResult(ok=True, data=data)
