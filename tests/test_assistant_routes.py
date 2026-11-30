"""HTTP contract tests without an ML model, Ollama, or raw files."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from olist_logistics import assistant_routes


def test_ask_returns_evidence(monkeypatch):
    monkeypatch.setattr(
        assistant_routes, "answer_question", lambda question, use_llm: {
            "answer": "Two cases", "answer_mode": "deterministic",
            "tool": "cases", "evidence": {"counts": {"total": 2}}, "limitations": [],
        }
    )
    app = FastAPI()
    app.include_router(assistant_routes.router)
    res = TestClient(app).post("/assistant/ask", json={"question": "How many cases?"})
    assert res.status_code == 200
    assert res.json()["evidence"]["counts"]["total"] == 2


def test_ask_rejects_invalid_query():
    app = FastAPI()
    app.include_router(assistant_routes.router)
    assert TestClient(app).post("/assistant/ask", json={"question": ""}).status_code == 422
