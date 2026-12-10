"""Tests for the FastAPI app (injected test service, no model download)."""

from fastapi.testclient import TestClient

from lakehouse_rag.app import create_app


def test_health(qa_service):
    client = TestClient(create_app(qa_service))
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0
    assert "extractive" in body["mode"]


def test_ask_returns_answer_and_sources(qa_service):
    client = TestClient(create_app(qa_service))
    response = client.post("/ask", json={"question": "What is Delta Lake?"})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "What is Delta Lake?"
    assert body["answer"]
    assert body["sources"]
    assert body["sources"][0]["doc_id"] == "delta-lake"
    assert "Source:" in body["answer"]


def test_index_serves_ui(qa_service):
    client = TestClient(create_app(qa_service))
    response = client.get("/")
    assert response.status_code == 200
    assert "Lakehouse RAG" in response.text
    assert "<form" in response.text
