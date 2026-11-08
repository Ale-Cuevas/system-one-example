import datetime as dt

import pytest

from system1_router import config, tools
from system1_router.tools import run_tool

TODAY = dt.date(2026, 11, 7)


def test_weather_success_and_deterministic():
    first = run_tool("weather", "Will it rain in Madrid tomorrow?", TODAY)
    second = run_tool("weather", "Will it rain in Madrid tomorrow?", TODAY)
    assert first.ok and first == second
    assert first.data["place"] == "Madrid"
    assert first.data["date"] == "2026-11-08"
    assert first.data["temp_min_c"] < first.data["temp_max_c"]


def test_weather_spanish_question():
    result = run_tool("weather", "¿Lloverá en Madrid mañana?", TODAY)
    assert result.ok
    assert result.data["place"] == "Madrid"
    assert result.data["date"] == "2026-11-08"
    assert result.data["condition"] in tools._CONDITIONS


def test_weather_place_not_found():
    result = run_tool("weather", "Will it rain tomorrow?", TODAY)
    assert result.model_dump() == {"ok": False, "data": None, "error": "lugar no encontrado"}


def test_weather_date_not_found():
    result = run_tool("weather", "¿Qué tiempo hace en Madrid?", TODAY)
    assert result.error == "fecha no encontrada"


def test_calendar_success():
    result = run_tool("calendar", "What meetings do I have on November 9?", TODAY)
    assert result.ok
    assert [e["title"] for e in result.data] == [
        "Reunión diaria del equipo",
        "Ensayo de la demo del router System 1",
        "1:1 con mi responsable",
    ]
    assert result.data[2]["start_time"] == "16:00:00"
    assert result.data[2]["start_time_24h"] == "16:00"


def test_calendar_spanish_question():
    result = run_tool("calendar", "¿Qué reuniones tengo el 9 de noviembre?", TODAY)
    assert result.ok and len(result.data) == 3


def test_calendar_empty_day_is_ok():
    result = run_tool("calendar", "¿Qué tengo en el calendario mañana?", TODAY)
    assert result.ok and result.data == []


def test_calendar_date_not_found_does_not_default_to_today():
    result = run_tool("calendar", "¿Qué tengo en el calendario?", TODAY)
    assert result.error == "fecha no encontrada"


def test_calendar_missing_csv_is_caught(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CALENDAR_CSV", tmp_path / "missing.csv")
    result = run_tool("calendar", "Meetings today?", TODAY)
    assert result.ok is False
    assert result.error == "los datos de calendar no están disponibles"


def test_todo_success():
    result = run_tool("todo", "Which tasks are not done?", TODAY)
    assert result.ok and result.data == tools.TODOS


def test_unexpected_exception_is_caught(monkeypatch):
    def boom():
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(tools.todo_tool, "func", boom)
    result = run_tool("todo", "My tasks?", TODAY)
    assert result.ok is False
    assert result.error == "la herramienta todo ha fallado (RuntimeError)"
    assert "secret" not in result.error


@pytest.mark.parametrize("tool", [tools.weather_tool, tools.calendar_tool, tools.todo_tool])
def test_tools_expose_pydantic_schemas(tool):
    assert tool.args_schema is not None
    assert tool.args_schema.model_json_schema()["type"] == "object"
