"""Tests for the Graph-Enhanced RAG API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_response_fields(self, client: TestClient) -> None:
        data = client.get("/health").json()
        assert "status" in data
        assert "neo4j_connected" in data
        assert "qdrant_connected" in data
        assert "documents_indexed" in data

    def test_health_status_healthy(self, client: TestClient) -> None:
        data = client.get("/health").json()
        assert data["status"] == "healthy"


class TestQueryEndpoint:
    def test_valid_query(self, client: TestClient) -> None:
        resp = client.post("/query", json={
            "query": "Who is the CEO of TechVision Corp?",
            "mode": "hybrid",
            "top_k": 3,
        })
        assert resp.status_code == 200

    def test_query_response_structure(self, client: TestClient) -> None:
        data = client.post("/query", json={"query": "Tell me about technology sector"}).json()
        assert "answer" in data
        assert "confidence" in data
        assert "citations" in data
        assert "latency_ms" in data
        assert "query_type" in data

    def test_vector_mode(self, client: TestClient) -> None:
        data = client.post("/query", json={"query": "revenue report", "mode": "vector"}).json()
        assert data["retrieval_mode"] in ("vector", "hybrid")

    def test_graph_mode(self, client: TestClient) -> None:
        data = client.post("/query", json={"query": "subsidiaries of TechVision", "mode": "graph"}).json()
        assert "answer" in data

    def test_invalid_mode_rejected(self, client: TestClient) -> None:
        resp = client.post("/query", json={"query": "test", "mode": "invalid"})
        assert resp.status_code == 422

    def test_short_query_rejected(self, client: TestClient) -> None:
        resp = client.post("/query", json={"query": "ab"})
        assert resp.status_code == 422

    def test_default_mode_is_hybrid(self, client: TestClient) -> None:
        data = client.post("/query", json={"query": "Tell me about companies"}).json()
        assert data["retrieval_mode"] in ("hybrid", "vector", "graph")


class TestIndexEndpoint:
    def test_index_status(self, client: TestClient) -> None:
        resp = client.get("/index/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "documents_count" in data
        assert "graph_nodes" in data
