"""Smoke & security tests for yugayu_ai FastAPI service (MOCK_MODE=true)."""

from __future__ import annotations

import os

os.environ["MOCK_MODE"] = "true"

from fastapi.testclient import TestClient

import main as app_module


def test_health_endpoint():
    with TestClient(app_module.app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mock_mode"] is True


def test_db_health_mock():
    with TestClient(app_module.app) as client:
        resp = client.get("/db/health")
    assert resp.status_code == 200


def test_api_key_auth_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("API_AUTH_KEY", "super-secret-test-key")
    with TestClient(app_module.app) as client:
        # Public health endpoint remains accessible
        assert client.get("/health").status_code == 200
        # Protected endpoints require X-API-Key
        assert client.get("/db/health").status_code == 401
        assert client.get("/db/health", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/db/health", headers={"X-API-Key": "super-secret-test-key"}).status_code == 200


def test_cors_blocks_unlisted_origin():
    with TestClient(app_module.app) as client:
        resp = client.options(
            "/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
    assert resp.headers.get("access-control-allow-origin") != "*"
    assert resp.headers.get("access-control-allow-origin") != "https://evil.example.com"
