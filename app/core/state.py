"""
main.py
───────
Digestive Health API — 21 API endpoints.

Startup: < 2 seconds (was 60 s). No model downloads. No RAM for ML weights.
AI:      Claude API (claude-sonnet-4-6) via ANTHROPIC key from .env
USDA:    FoodData Central REST API via USDA_API_KEY from .env
"""

from __future__ import annotations


import json
import hashlib
import re
import os
import sys
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from bisect import bisect_left, bisect_right
from typing import List, Optional

from dotenv import load_dotenv
load_dotenv()

_MOCK_MODE: bool = os.getenv("MOCK_MODE", "false").lower() == "true"

import anthropic
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.scoring.scorer import DigestiveInput, DigestiveResult, calculate_score
from app.core.text_context_parser import utc_now_iso
from app.services.culprit_food_finder import find_culprit_foods, CulpritResult, CulpritFood

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# App state
# ─────────────────────────────────────────────────────────────────────────────

class _State:
    claude_client                  = None   # anthropic.Anthropic
    usda_client                    = None   # USDAClient

    usda_ready:       bool         = False
    usda_error:       Optional[str] = None
    text_to_usda                   = None   # callable

    nutrition_ready:  bool         = False
    nutrition_error:  Optional[str] = None
    analyse_food_log_batch         = None
    analyse_symptom_log            = None

    predictor_ready:  bool         = False
    predictor_error:  Optional[str] = None
    predict_food_symptom_causes    = None

    memory_store                   = None
    auto_update_from_logs          = None

    recommender_ready: bool        = False
    recommender_error: Optional[str] = None
    recommend_safe_foods           = None

    meal_forecast_ready: bool      = False
    meal_forecast_error: Optional[str] = None
    forecast_meal_symptoms         = None

    analyse_symptom_note           = None

    _mongo_db                      = None

_state = _State()


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan — all startup logic
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()

    if _MOCK_MODE:
        log.info("⚠️  MOCK_MODE=true — Claude/AI endpoints return fake data. USDA still uses real API.")
        # USDA is free — always init it even in mock mode so real food data is available
        usda_key = os.getenv("USDA_API_KEY")
        try:
            from app.clients.usda_client import USDAClient
            _state.usda_client = USDAClient(api_key=usda_key, mongo_col=None)
            _state.usda_ready  = True
            log.info("USDA client ready (mock mode — no MongoDB cache).")
        except Exception as exc:
            log.warning(f"USDA client failed in mock mode: {exc}")
        yield
        log.info("Shutdown (mock mode).")
        return


    # ── 1. Claude client ──────────────────────────────────────────────────────
    claude_key = (
        os.getenv("CLAUDE_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("CLAUDE_API_key")
    )
    if not claude_key:
        log.error("CLAUDE_API_KEY is missing from .env — all AI features will fail.")
    elif not os.getenv("CLAUDE_API_KEY") and os.getenv("CLAUDE_API_key"):
        log.warning("Legacy env var 'CLAUDE_API_key' is deprecated; rename it to 'CLAUDE_API_KEY'.")
    else:
        _state.claude_client = anthropic.Anthropic(api_key=claude_key)
        log.info("Claude client ready.")


    # ── 2. USDA client ────────────────────────────────────────────────────────
    usda_key = os.getenv("USDA_API_KEY")
    
    try:
        from app.clients.usda_client import USDAClient
        from app.db.database import db as _mongo_db_ref
        # Try to connect to MongoDB to get the cache collection; gracefully fall back
        try:
            _mongo_db_ref.connect()
            _state._mongo_db = _mongo_db_ref
            usda_col        = _mongo_db_ref._col("usda_cache")
            usda_search_col = _mongo_db_ref._col("usda_search_cache")
            log.info("MongoDB connected. USDA nutrient + search cache enabled.")
        except Exception as mongo_exc:
            log.warning(f"MongoDB unavailable ({mongo_exc}) — USDA cache disabled, in-process cache only.")
            usda_col        = None
            usda_search_col = None

        _state.usda_client = USDAClient(
            api_key    = usda_key,
            mongo_col  = usda_col,
            search_col = usda_search_col,
        )
        _state.usda_ready  = True
        log.info("USDA client ready.")
    except Exception as exc:
        _state.usda_error = str(exc)
        log.error(f"USDA client failed: {exc}")

    # ── 3. Food text-to-USDA pipeline ────────────────────────────────────────
    try:
        import app.services.food_text_to_usda as _ft
        _ft.init(_state.claude_client, _state.usda_client,
                 mongo_db=getattr(_state, "_mongo_db", None))
        _state.text_to_usda = _ft.text_to_usda
        log.info("food_text_to_usda ready.")
    except Exception as exc:
        _state.usda_error = str(exc)
        log.error(f"food_text_to_usda failed: {exc}")

    # ── 4. Nutrition scorer ───────────────────────────────────────────────────
    try:
        import app.scoring.nutrition_scorer as _ns
        _ns.init(_state.claude_client, _state.usda_client,
                 mongo_db=getattr(_state, "_mongo_db", None))
        _state.analyse_food_log_batch = _ns.analyse_food_log_batch
        _state.analyse_symptom_log    = _ns.analyse_symptom_log
        _state.nutrition_ready        = True
        log.info("nutrition_scorer ready.")
    except Exception as exc:
        _state.nutrition_error = str(exc)
        log.error(f"nutrition_scorer failed: {exc}")

    # ── 5. Food-symptom predictor ─────────────────────────────────────────────
    try:
        import app.services.food_symptom_predictor as _fsp
        _fsp.init(_state.claude_client, _state.usda_client)
        _state.predict_food_symptom_causes = _fsp.predict_food_symptom_causes
        _state.predictor_ready             = True
        log.info("food_symptom_predictor ready.")
    except Exception as exc:
        _state.predictor_error = str(exc)
        log.error(f"food_symptom_predictor failed: {exc}")

    # ── 6. MongoDB + Bayesian memory store ────────────────────────────────────
    if _state._mongo_db is not None:
        try:
            from app.db.database import MongoUserMemoryStore
            from app.services.user_symptom_memory import auto_update_from_logs
            _state.memory_store          = MongoUserMemoryStore()
            _state.auto_update_from_logs = auto_update_from_logs
            log.info("MongoUserMemoryStore ready.")
        except Exception as exc:
            log.warning(f"MongoUserMemoryStore failed ({exc}) — falling back to in-memory.")

    if _state.memory_store is None:
        try:
            from app.services.user_symptom_memory import UserMemoryStore, auto_update_from_logs
            _state.memory_store          = UserMemoryStore()
            _state.auto_update_from_logs = auto_update_from_logs
            log.info("In-memory UserMemoryStore active (no persistence).")
        except Exception as exc:
            log.error(f"Memory store failed: {exc}")

    # ── 7. Food recommender ───────────────────────────────────────────────────
    try:
        import app.services.food_recommender as _fr
        _fr.init(_state.claude_client, _state.usda_client)
        _state.recommend_safe_foods = _fr.recommend_safe_foods
        _state.recommender_ready    = True
        log.info("food_recommender ready.")
    except Exception as exc:
        _state.recommender_error = str(exc)
        log.error(f"food_recommender failed: {exc}")

    # ── 8. Meal symptom forecast ──────────────────────────────────────────────
    try:
        import app.services.meal_symptom_forecast as _msf
        _msf.init(_state.usda_client)
        _state.forecast_meal_symptoms = _msf.forecast_meal_symptoms
        _state.meal_forecast_ready    = True
        log.info("meal_symptom_forecast ready.")
    except Exception as exc:
        _state.meal_forecast_error = str(exc)
        log.error(f"meal_symptom_forecast failed: {exc}")

    # ── 9. Symptom note analyser (keyword-based, no model) ────────────────────
    try:
        import app.services.symptom_note_analyser as _sna
        _sna.init_classifier(None)   # no-op; keyword matching only
        _state.analyse_symptom_note = _sna.analyse_symptom_note
        log.info("symptom_note_analyser ready.")
    except Exception as exc:
        log.warning(f"symptom_note_analyser failed ({exc}) — notes stored but not scored.")

    # ── 10. Food tag classifier ───────────────────────────────────────────────
    try:
        import app.scoring.food_tag_classifier as _ftc
        _ftc.init(_state.claude_client, _state.usda_client)
        log.info("food_tag_classifier ready.")
    except Exception as exc:
        log.warning(f"food_tag_classifier failed: {exc}")

    # ── 11. Diet symptom risk ─────────────────────────────────────────────────
    try:
        import app.scoring.diet_symptom_risk as _dsr
        _dsr.init(_state.claude_client)
        log.info("diet_symptom_risk ready.")
    except Exception as exc:
        log.warning(f"diet_symptom_risk failed: {exc}")

    log.info(f"✅ All modules ready in {time.time()-t0:.1f}s")
    yield
    log.info("Shutdown.")

