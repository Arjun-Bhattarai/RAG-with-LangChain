from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.main import app
import api.routes.chat as chat_route


def test_chat_api_validates_blank_query():
    client = TestClient(app)
    response = client.post("/chat/", json={"query": "   "})
    assert response.status_code == 422


def test_chat_api_returns_structured_result(monkeypatch):
    monkeypatch.setattr(
        chat_route,
        "rag_service",
        SimpleNamespace(query=lambda query: {"answer": "grounded", "route": "LOCAL", "queries": [query]}),
    )
    response = TestClient(app).post("/chat/", json={"query": " question "})
    assert response.status_code == 200
    assert response.json() == {"answer": "grounded", "route": "LOCAL", "queries": ["question"]}


def test_chat_api_hides_service_exception(monkeypatch):
    def fail(_query):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(chat_route, "rag_service", SimpleNamespace(query=fail))
    response = TestClient(app).post("/chat/", json={"query": "question"})
    assert response.status_code == 503
    assert "internal detail" not in response.text

