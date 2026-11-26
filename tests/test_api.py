from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["categories_count"] == 10


def test_valid_ticket_analysis():
    res = client.post(
        "/analyze",
        json={
            "ticket": "The ceramic plate in #CF-4016 arrived shattered into pieces.",
            "prompt_version": "v2",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["category"] == "damaged_item"
    assert body["needs_human_review"] is True
    assert len(body["summary"]) >= 10


def test_blank_input_rejected():
    res = client.post("/analyze", json={"ticket": "    ", "prompt_version": "v2"})
    assert res.status_code == 422


def test_invalid_model_output_handled():
    res = client.post(
        "/analyze",
        json={"ticket": "Test ticket __SIMULATE_BAD_OUTPUT__", "prompt_version": "v2"},
    )
    assert res.status_code == 502
    assert "validation" in res.json()["detail"].lower()


def test_backend_unavailable_handled():
    res = client.post(
        "/analyze",
        json={"ticket": "Test ticket __SIMULATE_BACKEND_DOWN__", "prompt_version": "v2"},
    )
    assert res.status_code == 503