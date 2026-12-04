from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel

from system1_router import config
from system1_router.router import FakeRouter
from system1_router.web import create_app


def client(llm=None):
    return TestClient(create_app(FakeRouter(), llm or FakeListChatModel(responses=["respuesta"])))


def test_index_serves_page():
    resp = client().get("/")
    assert resp.status_code == 200
    assert "Siguiente" in resp.text


def test_tool_run_walks_three_steps():
    c = client()
    data = c.post("/api/runs", json={"question": "¿Qué tareas están pendientes?"}).json()
    run_id, step = data["run_id"], data["step"]
    assert (step["stage"], step["done"]) == ("router", False)
    assert step["record"]["chosen_route"] == "todo"

    step = c.post(f"/api/runs/{run_id}/next").json()["step"]
    assert (step["stage"], step["node"]) == ("tool", "todo")
    assert step["record"]["tool_result"]["ok"] is True

    step = c.post(f"/api/runs/{run_id}/next").json()["step"]
    assert (step["stage"], step["done"], step["answer"]) == ("llm", True, "respuesta")

    assert c.post(f"/api/runs/{run_id}/next").status_code == 404  # finished runs are dropped


def test_constant_run_ends_after_two_steps():
    c = client()
    run_id = c.post("/api/runs", json={"question": "Cuéntame un chiste"}).json()["run_id"]
    step = c.post(f"/api/runs/{run_id}/next").json()["step"]
    assert (step["stage"], step["node"], step["done"]) == ("constant", "NOT_APPLICABLE_MESSAGE", True)
    assert step["answer"] == config.NOT_APPLICABLE_MESSAGE


def test_unknown_run_and_empty_question():
    c = client()
    assert c.post("/api/runs/nope/next").status_code == 404
    assert c.post("/api/runs", json={"question": ""}).status_code == 422


def test_info_names_the_router_and_steps_carry_stats():
    c = client()
    assert c.get("/api/info").json() == {"router_name": "fake"}
    step = c.post("/api/runs", json={"question": "Cuéntame un chiste"}).json()["step"]
    assert step["record"]["router_name"] == "fake"
    assert "router" in step["record"]["timings_ms"]
