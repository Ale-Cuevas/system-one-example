import datetime as dt

import pytest

from system1_router.parsing import parse_date, parse_place

TODAY = dt.date(2026, 11, 7)  # a Saturday


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Will it rain in Madrid tomorrow?", dt.date(2026, 11, 8)),
        ("What's on my calendar today?", TODAY),
        ("Any meetings on 2026-11-11?", dt.date(2026, 11, 11)),
        ("What's the weather in Paris on November 20?", dt.date(2026, 11, 20)),
        ("¿Lloverá en Madrid mañana?", dt.date(2026, 11, 8)),
        ("¿Qué tengo hoy en el calendario?", TODAY),
        ("¿Qué tiempo hará en París el 20 de noviembre?", dt.date(2026, 11, 20)),
    ],
)
def test_parse_date(question, expected):
    assert parse_date(question, TODAY) == expected


@pytest.mark.parametrize("question", ["What's on my calendar?", "¿Qué tengo en el calendario?"])
def test_parse_date_missing(question):
    assert parse_date(question, TODAY) is None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Will it rain in Madrid tomorrow?", "Madrid"),
        ("Weather in New York today", "New York"),
        ("is lisbon sunny tomorrow", "Lisbon"),  # known-city fallback, any case
        ("¿Lloverá en Madrid mañana?", "Madrid"),
        ("¿Qué tiempo hace hoy en Ciudad de México?", "Ciudad de México"),
        ("¿hace sol en lisboa mañana?", "Lisboa"),
        ("¿Nevará en Ávila el lunes?", "Ávila"),
    ],
)
def test_parse_place(question, expected):
    assert parse_place(question) == expected


@pytest.mark.parametrize(
    "question", ["What was the weather in November?", "¿Qué tiempo hizo en Noviembre?"]
)
def test_parse_place_ignores_month_after_in(question):
    assert parse_place(question) is None


@pytest.mark.parametrize("question", ["Will it rain tomorrow?", "¿Lloverá mañana?"])
def test_parse_place_missing(question):
    assert parse_place(question) is None
