"""Smoke, route-parity, package-import, and security tests for digestive-health-api (MOCK_MODE=true)."""

from __future__ import annotations

import importlib
import os

os.environ["MOCK_MODE"] = "true"

from fastapi.testclient import TestClient

import main as root_main
from app.main import app as pkg_app

EXPECTED_MODULES = [
    "app.main",
    "app.core.state",
    "app.core.mocks",
    "app.core.shared",
    "app.routers.core_routes",
    "app.routers.recommend_routes",
    "app.routers.recommend_analysis_routes",
    "app.routers.user_routes",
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


def test_no_python_file_exceeds_1000_lines():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    over = []
    for p in root.rglob("*.py"):
        if ".git" in p.parts or "__pycache__" in p.parts or ".venv" in p.parts:
            continue
        count = len(p.read_text(encoding="utf-8").splitlines())
        if count > 1000:
            over.append((str(p.relative_to(root)), count))
    assert not over, f"File(s) exceed 1000 lines: {over}"


def test_all_package_modules_import_cleanly():
    for mod_name in EXPECTED_MODULES:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_backward_compatible_main_entrypoint():
    assert root_main.app is pkg_app


def test_route_count_preserved():
    paths = pkg_app.openapi()["paths"]
    api_ops = {
        f"{method.upper()}:{path}"
        for path, ops in paths.items()
        for method in ops
        if method.lower() in ("get", "post", "put", "delete", "patch")
    }
    # 21 API routes + 4 built-in FastAPI schema/docs routes = 25 total
    assert len(api_ops) == 21
    assert "GET:/health" in api_ops
    assert "GET:/db/health" in api_ops
    assert "POST:/score" in api_ops
    assert "POST:/culprit-foods" in api_ops
    assert "POST:/recommend/food_note" in api_ops
    assert "POST:/recommend/symptom_culprit" in api_ops
    assert "POST:/recommend/food_trigger_check" in api_ops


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
