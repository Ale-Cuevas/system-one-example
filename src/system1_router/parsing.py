"""Rule-based argument extraction from the raw question (no LLM).

Questions may be in Spanish or English; answers are always in Spanish (see llm.py).
"""

import re
from datetime import date, datetime

from dateparser.search import search_dates

KNOWN_CITIES = (
    # Spanish names first, so a Spanish question keeps its own spelling.
    "Madrid", "Barcelona", "Valencia", "Sevilla", "Bilbao", "Lisboa", "París", "Londres",
    "Berlín", "Roma", "Nueva York", "Ciudad de México", "Buenos Aires", "Bogotá",
    "Santiago", "Lima", "Tokio",
    # English names.
    "Seville", "Lisbon", "Paris", "London", "Berlin", "Rome", "New York", "Los Angeles",
    "Mexico City", "Bogota", "Tokyo",
)

_CAP = r"[A-ZÁÉÍÓÚÑ][\w'-]*"
# "in Madrid", "en Nueva York", "en Ciudad de México"; stops at the first non-capitalized word,
# except for the Spanish connectors "de" / "del" / "de la" between capitalized words.
_IN_PLACE = re.compile(
    rf"\b(?:in|at|for|en|para)\s+({_CAP}(?:\s+(?:(?:de|del|de la)\s+)?{_CAP})*)"
)
# Capitalized words that follow "in"/"en" but are not places.
_NOT_PLACES = {
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "Sunday",
    "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre",
    "Setiembre", "Octubre", "Noviembre", "Diciembre", "Lunes", "Martes", "Miércoles", "Jueves",
    "Viernes", "Sábado", "Domingo",
}


def parse_date(question: str, today: date) -> date | None:
    """Return the first date mentioned in the question, resolving relative dates against `today`."""
    base = datetime.combine(today, datetime.min.time())
    found = search_dates(
        question,
        languages=["es", "en"],
        settings={"RELATIVE_BASE": base, "PREFER_DATES_FROM": "future"},
    )
    if not found:
        return None
    return found[0][1].date()


def parse_place(question: str) -> str | None:
    """Return a place from an 'in/en <Place>' pattern, else the first known city mentioned."""
    for match in _IN_PLACE.finditer(question):
        candidate = match.group(1)
        if candidate.split()[0] not in _NOT_PLACES:
            return candidate
    lowered = question.lower()
    for city in KNOWN_CITIES:
        if re.search(rf"\b{re.escape(city.lower())}\b", lowered):
            return city
    return None
