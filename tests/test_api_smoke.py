from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"


def test_version_endpoint() -> None:
    response = client.get("/api/version")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "legal-rag-service"
    assert "dataset_version" in body
    assert "index_version" in body


def test_ask_endpoint_returns_structured_response() -> None:
    payload = {"query": "What is GDPR Art. 6?", "jurisdiction": "EU", "top_k": 3}
    response = client.post("/api/ask", json=payload)
    assert response.status_code == 200

    body = response.json()
    assert body["query"] == payload["query"]
    assert "answer" in body
    assert "retrieval" in body
    assert isinstance(body["citations"], list)


def test_ui_route_serves_html() -> None:
    response = client.get("/ui")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Visa Legal Intelligence Studio" in response.text
