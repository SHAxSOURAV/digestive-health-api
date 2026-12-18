"""FastAPI application entry point for Digestive Health API (digestive-health-api)."""

from __future__ import annotations

import hmac as _hmac
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse as _JSONResponse

from app.core.state import _MOCK_MODE, _state, lifespan, log  # noqa: F401
from app.routers import core_routes, recommend_analysis_routes, recommend_routes, user_routes

_railway_domain = os.getenv("RAILWAY_PUBLIC_DOMAIN", "")
_servers = (
    [{"url": f"https://{_railway_domain}", "description": "Production (Railway)"}]
    if _railway_domain
    else []
)

app = FastAPI(
    title="Digestive Health API",
    version="4.0.0",
    lifespan=lifespan,
    servers=_servers or None,
)

_allowed_origins_raw = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
).strip()
_allowed_origins = [o.strip() for o in _allowed_origins_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

_PUBLIC_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json"}


@app.middleware("http")
async def api_key_auth_middleware(request, call_next):
    expected_key = os.getenv("API_AUTH_KEY", "").strip()
    if expected_key and request.method != "OPTIONS" and request.url.path not in _PUBLIC_PATHS:
        provided = request.headers.get("x-api-key", "").strip()
        if not provided or not _hmac.compare_digest(provided, expected_key):
            return _JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing X-API-Key header."},
            )
    return await call_next(request)


@app.get("/health", tags=["Health"])
def health_check():
    """Fast DB-independent liveness probe for container/cloud healthchecks."""
    return {
        "status": "ok",
        "mock_mode": _MOCK_MODE,
        "version": app.version,
        "auth_enabled": bool(os.getenv("API_AUTH_KEY", "").strip()),
    }


app.include_router(core_routes.router)
app.include_router(recommend_routes.router)
app.include_router(recommend_analysis_routes.router)
app.include_router(user_routes.router)
