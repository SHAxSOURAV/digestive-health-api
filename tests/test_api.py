"""Smoke, route-parity, package-import, and security tests for yugayu_ai (MOCK_MODE=true)."""

from __future__ import annotations

import importlib
import os

os.environ["MOCK_MODE"] = "true"

from fastapi.testclient import TestClient

import main as root_main
from app.main import app as pkg_app

EXPECTED_MODULES = [
    "app.main",
    "app.db.database",
    "app.core.text_context_parser",
    "app.clients.usda_client",
    "app.clients.scanner",
    "app.scoring.scorer",
    "app.scoring.nutrition_scorer",
    "app.scoring.food_tag_classifier",
    "app.scoring.diet_symptom_risk",
    "app.services.culprit_food_finder",
    "app.services.food_recommender",
    "app.services.food_symptom_predictor",
    "app.services.food_text_to_usda",
    "app.services.meal_symptom_forecast",
    "app.services.symptom_note_analyser",
    "app.services.user_symptom_memory",
]


def test_all_package_modules_import_cleanly():
    for mod_name in EXPECTED_MODULES:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_backward_compatible_main_entrypoint():
    assert root_main.app is pkg_app


def test_route_count_preserved():
    routes = {
        f"{m}:{r.path}"
        for r in pkg_app.routes
        if hasattr(r, "methods")
        for m in r.methods
        if m not in ("HEAD", "OPTIONS")
    }
    assert len(routes) == 25
    assert "GET:/health" in routes
    assert "GET:/db/health" in routes
    assert "POST:/score" in routes
    assert "POST:/culprit-foods" in routes


def test_health_endpoint():
    with TestClient(pkg_app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mock_mode"] is True


def test_db_health_mock():
    with TestClient(pkg_app) as client:
        resp = client.get("/db/health")
    assert resp.status_code == 200


def test_api_key_auth_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("API_AUTH_KEY", "super-secret-test-key")
    with TestClient(pkg_app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/db/health").status_code == 401
        assert client.get("/db/health", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/db/health", headers={"X-API-Key": "super-secret-test-key"}).status_code == 200


def test_cors_blocks_unlisted_origin():
    with TestClient(pkg_app) as client:
        resp = client.options(
            "/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
    assert resp.headers.get("access-control-allow-origin") != "*"
    assert resp.headers.get("access-control-allow-origin") != "https://evil.example.com"
