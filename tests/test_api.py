import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

import api.main as api_main


@pytest.fixture
def client():
    return TestClient(api_main.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_counts_returns_count(client, monkeypatch):
    monkeypatch.setattr(api_main, "count_complaints", lambda **kwargs: 7)

    response = client.post("/counts", json={"make": "FORD", "since": "2020-01-01"})

    assert response.status_code == 200
    assert response.json() == {"count": 7}


def test_counts_rejects_bad_date(client):
    response = client.post("/counts", json={"make": "FORD", "since": "01/01/2020"})

    assert response.status_code == 422


def test_classify_returns_components(client, monkeypatch):
    fake = {"top_components": [{"component": "ENGINE", "probability": 0.9}]}
    monkeypatch.setattr(api_main, "predict_component", lambda text: fake)

    response = client.post("/classify", json={"text": "engine stalls on the highway"})

    assert response.status_code == 200
    assert response.json() == fake


def test_ask_returns_answer_and_tool_calls(client, monkeypatch):
    def fake_agent(question, chat_fn, tool_fn, tools, trace=None):
        trace.append(("count_complaints", {"make": "FORD"}, "{}"))
        return "Ford has 7 complaints."

    monkeypatch.setattr(api_main, "run_agent", fake_agent)

    response = client.post("/ask", json={"question": "How many Ford complaints?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Ford has 7 complaints.",
        "tool_calls": [{"name": "count_complaints", "args": {"make": "FORD"}}],
    }


def test_alerts_returns_alerts(client, monkeypatch):
    fake = {"month": "2026-12", "alerts": [{"make": "HONDA", "list": "B"}], "note": "x"}
    seen = {}

    def fake_alerts(**kwargs):
        seen.update(kwargs)
        return fake

    monkeypatch.setattr(api_main, "get_current_alerts", fake_alerts)

    response = client.get(
        "/alerts", params={"alert_list": "B", "make": "honda", "limit": 5}
    )

    assert response.status_code == 200
    assert response.json() == fake
    assert seen == {"alert_list": "B", "make": "honda", "limit": 5}


def test_alerts_rejects_unknown_list(client):
    assert client.get("/alerts", params={"alert_list": "C"}).status_code == 422


def test_alerts_reports_missing_alerts(client, monkeypatch):
    def missing(**kwargs):
        raise RuntimeError("No alerts yet.")

    monkeypatch.setattr(api_main, "get_current_alerts", missing)
    assert client.get("/alerts").status_code == 503
