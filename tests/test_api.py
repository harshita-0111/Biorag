import pytest
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "indexed_chunks" in data
    assert isinstance(data["indexed_chunks"], int)
    assert "model" in data


def test_query_post_valid():
    payload = {"query": "metformin cardiovascular risk", "k": 3}
    response = client.post("/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "metformin cardiovascular risk"
    assert data["k"] == 3
    assert "results" in data
    assert isinstance(data["results"], list)
    if len(data["results"]) > 0:
        first = data["results"][0]
        assert "score" in first
        assert "text" in first
        assert "pmid" in first
        assert "title" in first
        assert "journal" in first
        assert "year" in first
        assert "url" in first
        assert "chunk_index" in first


def test_query_get_valid():
    response = client.get("/query?q=insulin+resistance&k=2")
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "insulin resistance"
    assert data["k"] == 2
    assert isinstance(data["results"], list)


def test_query_empty_query():
    # Empty query body string
    response = client.post("/query", json={"query": "   ", "k": 3})
    assert response.status_code == 400

    # Missing query field entirely
    response_missing = client.post("/query", json={"k": 3})
    assert response_missing.status_code == 422


def test_query_invalid_k():
    # k must be >= 1 and <= 50
    response_low = client.post("/query", json={"query": "diabetes", "k": 0})
    assert response_low.status_code == 422

    response_high = client.post("/query", json={"query": "diabetes", "k": 100})
    assert response_high.status_code == 422


def test_answer_valid():
    payload = {"query": "Are complex coronary lesions more frequent in patients with diabetes mellitus?"}
    response = client.post("/answer", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == payload["query"]
    assert "answer" in data
    assert "citations" in data
    assert isinstance(data["citations"], list)
    assert "refused" in data
    assert "n_chunks" in data


def test_answer_empty_query():
    response = client.post("/answer", json={})
    assert response.status_code == 422

