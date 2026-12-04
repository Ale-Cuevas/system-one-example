"""Pydantic schemas shared by the router, the tools and the pipeline."""

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

Route = Literal["weather", "calendar", "todo", "not_applicable"]
ROUTES: tuple[Route, ...] = ("weather", "calendar", "todo", "not_applicable")


class TokenUsage(BaseModel):
    """Tokens one model call used. `estimated`: counted outside the model (e.g. the decider)."""

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated: bool = False


class RouterResponse(BaseModel):
    """What the router returns: the top label, per-label probabilities and a confidence score.

    `usage` is not part of the decider wire format; the router client fills it in.
    """

    choice: Route
    probabilities: dict[Route, float]
    confidence: float = Field(ge=0.0, le=1.0)
    usage: TokenUsage | None = None


# --- Tool inputs -------------------------------------------------------------


class WeatherInput(BaseModel):
    place: str = Field(description="City or place to get the weather for")
    date: dt.date = Field(description="Day to get the weather for")


class CalendarInput(BaseModel):
    date: dt.date = Field(description="Day to list calendar entries for")


class TodoInput(BaseModel):
    """The to-do tool takes no arguments."""


# --- Tool outputs ------------------------------------------------------------


class Weather(BaseModel):
    place: str
    date: dt.date
    condition: str
    temp_min_c: int
    temp_max_c: int
    precipitation_chance: int = Field(ge=0, le=100)


class CalendarEntry(BaseModel):
    date: dt.date
    start_time: dt.time
    title: str

    @computed_field
    @property
    def start_time_24h(self) -> str:
        """Pre-formatted for the LLM ("16:00", the Spanish convention): small models get time
        conversions wrong, and the raw value carries seconds ("16:00:00")."""
        return self.start_time.strftime("%H:%M")


class ToolResult(BaseModel):
    """Uniform tool result: {"ok": true, "data": ...} or {"ok": false, "error": "..."}."""

    ok: bool
    data: Any = None
    error: str | None = None
