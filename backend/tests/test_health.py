"""Tests for health and root endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_root_endpoint(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["name"] == "OPPORTUNITY++ Activity Recognition Studio"
    assert payload["health"] == "/api/health"


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["dataset_available"] is True
    assert data["sessions_detected"] == 24
    assert isinstance(data["trained_models"], list)
