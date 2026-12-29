from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_docs_endpoint():
    res = client.get("/docs")
    assert res.status_code == 200
    assert "Swagger UI" in res.text


def test_ask_rejects_missing_or_invalid_api_key():
    assert client.post("/ask", json={"question": "Policy?"}).status_code == 401
    assert client.post(
        "/ask",
        headers={"X-API-Key": "wrong"},
        json={"question": "Policy?"},
    ).status_code == 401


def test_ask_succeeds_with_valid_api_key(monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", "test-secret-key")
    monkeypatch.setenv("GROQ_API_KEY", "")
    res = client.post(
        "/ask",
        headers={"X-API-Key": "test-secret-key"},
        json={"question": "What is the deadline?"},
    )
    assert res.status_code == 200
    assert res.json()["fallback_used"] is True
