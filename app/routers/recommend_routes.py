from __future__ import annotations

import hashlib
import json
import os
import re
import time
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.core.mocks import *  # noqa: F401,F403
from app.core.state import _MOCK_MODE, _state, log
from app.core.text_context_parser import utc_now_iso
from app.core.shared import (
    FoodLogInput, FoodNameLogInput, SymptomLogInput,
    _clean_food_label, _endpoint_cache_get, _endpoint_cache_set,
    _expand_food_name_log, _expand_food_name_logs_batch,
    _looks_like_sentence_meal_text, _natural_join, _normalise_intensity,
    _request_cache_key, _resolve_food_logs, _usda_id_to_short_name,
)
from app.services.food_symptom_predictor import group_composite_meals

router = APIRouter()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION A — ENDPOINT 8  POST /predict/food-symptom
# ENDPOINT — POST /recommend/safe_food
# ─────────────────────────────────────────────────────────────────────────────

from app.services.food_recommender import recommend_safe_from_logs, safe_history_foods_only


# Shared request model — used by /recommend/risky_food
class FoodAnalysisRequest(BaseModel):
    food_logs:    List[FoodLogInput]    = Field(..., min_length=1,
                                               description="Food entries (usda_id + weight_g + logged_at)")
    symptom_logs: List[SymptomLogInput] = Field(default_factory=list,
                                               description="Symptom entries (symptom + intensity + logged_at)")
    n:            int                   = Field(default=5, ge=1, le=10,
                                               description="Number of safe food recommendations (safe_food only)")


class SafeFoodRequest(BaseModel):
    food_logs:    List[FoodNameLogInput] = Field(
        default_factory=list,
        description="Food entries (food_name + weight_g + logged_at)",
    )
    symptom_logs: List[SymptomLogInput] = Field(default_factory=list)
    n:            int = Field(default=5, ge=1, le=20)
 
 
class SafeFoodResponse(BaseModel):
    safe_foods:              List[str]
    foods_analysed:          int
    composite_meals_detected: int
    symptoms_considered:     int
    source_note:             str
 
 
@router.post(
    "/recommend/safe_food",
    response_model=SafeFoodResponse,
    summary="Get safe food recommendations based on your food and symptom history",
    description=(
        "Pass your food logs (food_name + weight_g + logged_at) and symptom logs. "
        "Foods logged at the same timestamp are grouped as composite meals. "
        "Deterministic digestion-window logic identifies foods from your history that did NOT "
        "trigger symptoms and returns up to top 10 when enough safe-history data exists. "
        "Returns a list of 5 safe food names. "
        "Intensity is case-insensitive."
    ),
)
def recommend_safe_foods_endpoint(req: SafeFoodRequest) -> SafeFoodResponse:
 
    if _MOCK_MODE:
        return SafeFoodResponse(**_mk_mock_safe_food(req))
    # ── Validate ──────────────────────────────────────────────────────────────
    if not _state.recommender_ready:
        raise HTTPException(503, f"Recommender unavailable: {_state.recommender_error or 'unknown'}")
    if not _state.usda_ready:
        raise HTTPException(503, "USDA client unavailable — cannot resolve food names.")
 
    for sl in req.symptom_logs:
        normalised = _normalise_intensity(sl.intensity)
        if normalised not in _VALID_PREDICT_SEVERITIES:
            raise HTTPException(
                422,
                f"Invalid intensity '{sl.intensity}'. "
                f"Accepted: Mild, Moderate, Severe (case-insensitive).",
            )
 
    cache_key = _request_cache_key("recommend_safe_food", req.food_logs, req.symptom_logs, req.n)
    cached_payload = _endpoint_cache_get(cache_key)
    if cached_payload is not None:
        return SafeFoodResponse(**cached_payload)
 
    mongo_db = getattr(_state, "_mongo_db", None)
    food_logs_named = _expand_food_name_logs_batch(req.food_logs, mongo_db)
 
    symptom_logs_plain = [
        {
            "symptom":   sl.symptom,
            "intensity": _normalise_intensity(sl.intensity),
            "logged_at": sl.logged_at,
        }
        for sl in req.symptom_logs
    ]
 
    # ── Count composites for metadata ─────────────────────────────────────────
    grouped       = group_composite_meals(food_logs_named)
    composite_cnt = sum(1 for m in grouped if m["is_composite"])
 
    # ── History-only safe foods (count < 3 associations) ───────────────────────
    try:
        # Respect user's n, cap at 20
        n_limit = min(req.n, 20)
        safe_foods = recommend_safe_from_logs(
            food_logs_named=food_logs_named,
            symptom_logs=symptom_logs_plain,
            n=n_limit,
        )
    except Exception as exc:
        log.exception("recommend/safe-foods — recommendation failed")
        raise HTTPException(500, f"Recommendation error: {exc}")

    # ── Source Note Logic ─────────────────────────────────────────────────────
    # User requirements:
    # 1. if no food log: "You dont have enough logs, add more food and symptom to find safe food."
    # 2. if safe food list < 5: "add more food and symptom logs to find more safe food."
    # 3. else: default note
    if not req.food_logs:
        source_note = "You dont have enough logs, add more food and symptom to find safe food."
    elif len(safe_foods) < 5:
        source_note = "add more food and symptom logs to find more safe food."
    else:
        source_note = (
            "Recommendations based on foods logged at least 3 times with zero symptom associations."
            + (f" {composite_cnt} composite meal(s) detected." if composite_cnt else "")
        )

    response_payload = {
        "safe_foods": safe_foods,
        "foods_analysed": len(req.food_logs),
        "composite_meals_detected": composite_cnt,
        "symptoms_considered": len(req.symptom_logs),
        "source_note": source_note,
    }
    _endpoint_cache_set(cache_key, response_payload)
    return SafeFoodResponse(**response_payload)
 
# ══════════════════════════════════════════════════════════════════════════════
 
class FoodSymptomPredictRequest(BaseModel):
    food_logs:    List[FoodNameLogInput] = Field(
        ..., min_length=1,
        description="Food entries (food_name + weight_g + logged_at)",
    )
    symptom_logs: List[SymptomLogInput] = Field(default_factory=list)
 
 
class FoodSymptomPredictResponse(BaseModel):
    predictions:             dict[str, List[str]]
    food_logs_processed:     int
    symptom_logs_processed:  int
    composite_meals_detected: int
    evaluated_at:            str
 
 
_VALID_PREDICT_SEVERITIES = {"Mild", "Moderate", "Severe"}
 
 
@router.post(
    "/recommend/risky_food",
    response_model=FoodSymptomPredictResponse,
    summary="Predict which foods triggered which symptoms (risky food analysis)",
    description=(
        "Pass food logs (food_name + weight_g + logged_at) and symptom logs "
        "(symptom + intensity + logged_at). Foods logged at the same timestamp "
        "are automatically grouped as a composite meal. Claude reads the full "
        "timeline and uses clinical digestion windows to identify which foods "
        "most plausibly caused each symptom. "
        "Returns {symptom: [foods]}. "
        "Intensity is case-insensitive (mild/Mild/MILD all accepted)."
    ),
)
def predict_food_symptom(req: FoodSymptomPredictRequest) -> FoodSymptomPredictResponse:
 
    if _MOCK_MODE:
        return FoodSymptomPredictResponse(**_mk_mock_risky_food(req))
    # ── Validate ──────────────────────────────────────────────────────────────
    if not _state.predictor_ready:
        raise HTTPException(503, f"Predictor unavailable: {_state.predictor_error or 'unknown'}")
    if not _state.usda_ready:
        raise HTTPException(503, "USDA client unavailable — cannot resolve food names.")
 
    for sl in req.symptom_logs:
        normalised = _normalise_intensity(sl.intensity)
        if normalised not in _VALID_PREDICT_SEVERITIES:
            raise HTTPException(
                422,
                f"Invalid intensity '{sl.intensity}'. "
                f"Accepted values: Mild, Moderate, Severe (case-insensitive).",
            )
 
    cache_key = _request_cache_key("recommend_risky_food", req.food_logs, req.symptom_logs)
    cached_payload = _endpoint_cache_get(cache_key)
    if cached_payload is not None:
        return FoodSymptomPredictResponse(**cached_payload)
 
    # ── Resolve food_name inputs (supports sentence-style meal text) ─────────
    mongo_db = getattr(_state, "_mongo_db", None)
    food_logs_named = _expand_food_name_logs_batch(req.food_logs, mongo_db)
 
    symptom_logs_plain = [
        {
            "symptom":   sl.symptom,
            "intensity": _normalise_intensity(sl.intensity),
            "logged_at": sl.logged_at,
        }
        for sl in req.symptom_logs
    ]
 
    # ── Detect composites (for response metadata) ─────────────────────────────
    grouped = group_composite_meals(food_logs_named)
    composite_count = sum(1 for m in grouped if m["is_composite"])
 
    # ── Claude temporal causation ─────────────────────────────────────────────
    try:
        predictions = predict_causation_by_time(
            food_logs_named = food_logs_named,
            symptom_logs    = symptom_logs_plain,
        )
    except Exception as exc:
        log.exception("predict/food-symptom — temporal analysis failed")
        raise HTTPException(500, f"Prediction error: {exc}")

    response_payload = {
        "predictions": predictions,
        "food_logs_processed": len(req.food_logs),
        "symptom_logs_processed": len(req.symptom_logs),
        "composite_meals_detected": composite_count,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    _endpoint_cache_set(cache_key, response_payload)
    return FoodSymptomPredictResponse(**response_payload)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT — POST /recommend/triggers_food
# ─────────────────────────────────────────────────────────────────────────────

class TriggersFoodRequest(BaseModel):
    symptom_name: str = Field(..., min_length=2, max_length=100,
                               description="The gut symptom being investigated",
                               examples=["Bloating"])
    food_name:    List[str] = Field(..., min_length=1, max_length=20,
                               description="Foods suspected of triggering this symptom",
                               examples=[["Beans", "Onion", "Dairy"]])


class TriggersFoodResponse(BaseModel):
    symptom_name: str
    trigger_foods: List[str]
    insight:       str   # 2-line, 17-20 word Claude-generated summary


_TRIGGERS_SYSTEM = (
    "You are a clinical gut-health dietitian AI. "
    "Given a symptom and a list of foods that trigger it, write exactly 1 lines "
    "totalling 17-20 words. Be direct and clinical. No bullet points, no markdown, "
    "no preamble. Return only the two lines of text, nothing else."
)


@router.post(
    "/recommend/triggers_food",
    response_model=TriggersFoodResponse,
    summary="Get a 1-line AI insight about foods that trigger a specific symptom",
)
def recommend_triggers_food(req: TriggersFoodRequest) -> TriggersFoodResponse:
    if _MOCK_MODE:
        return TriggersFoodResponse(**_mk_mock_triggers_food(req))
    if _state.claude_client is None:
        raise HTTPException(503, "Claude client not available — check CLAUDE_API_KEY in .env")

    foods_str = ", ".join(req.food_name)
    user_msg  = (
        f"Symptom: {req.symptom_name}\n"
        f"Trigger foods: {foods_str}"
    )

    try:
        msg = _state.claude_client.messages.create(
            model      = "claude-sonnet-4-6",
            max_tokens = 60,
            system     = _TRIGGERS_SYSTEM,
            messages   = [{"role": "user", "content": user_msg}],
        )
        insight = msg.content[0].text.strip()
    except Exception as exc:
        log.exception("recommend/triggers_food — Claude call failed")
        raise HTTPException(500, f"AI insight generation failed: {exc}")

    return TriggersFoodResponse(
        symptom_name  = req.symptom_name,
        trigger_foods = req.food_name,
        insight       = insight,
    )

# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT — POST /recommend/gentle_note
# ─────────────────────────────────────────────────────────────────────────────

import hashlib as _hashlib

_GENTLE_NOTE_SYSTEM = (
    "You are a warm, encouraging gut-health coach. "
    "Given a short summary of a user's recent diet and symptoms, "
    "write exactly ONE gentle, supportive sentence of advice (15-20 words). "
    "Be specific to what they ate and felt. No lists, no markdown, no preamble. "
    "Return only the sentence."
)


class GentleNoteResponse(BaseModel):
    note:             str   # the one gentle sentence
    symptoms_found:   int
    trigger_foods:    int
    cached:           bool


@router.post(
    "/recommend/gentle_note",
    response_model=GentleNoteResponse,
    summary="One gentle sentence of gut-health advice based on food and symptom logs",
    description=(
        "Pass food_logs (usda_id + weight_g + logged_at) and symptom_logs "
        "(symptom + intensity + logged_at). Returns a single warm, encouraging "
        "sentence of advice tailored to the user's actual trigger foods and symptoms. "
        "Zero Claude calls on a cache hit. Haiku model on a miss."
    ),
)
def recommend_gentle_note(req: FoodAnalysisRequest) -> GentleNoteResponse:

    if _MOCK_MODE:
        return GentleNoteResponse(
            note="Keep up the great work — your balanced meals are supporting your gut health well.",
            symptoms_found=len(req.symptom_logs),
            trigger_foods=0,
            cached=False,
        )

    if not _state.predictor_ready:
        raise HTTPException(503, f"Predictor unavailable: {_state.predictor_error or 'unknown'}")
    if not _state.usda_ready:
        raise HTTPException(503, "USDA client unavailable.")

    # ── Resolve usda_id → food names (uses USDA search cache) ────────────────
    food_logs_named = _resolve_food_logs(req.food_logs)

    symptom_logs_plain = [
        {
            "symptom":   sl.symptom,
            "intensity": _normalise_intensity(sl.intensity),
            "logged_at": sl.logged_at,
        }
        for sl in req.symptom_logs
    ]

    # ── Run pure-logic trigger finder (zero Claude calls) ─────────────────────
    from app.services.food_symptom_predictor import predict_causation_by_time
    predictions: dict[str, list[str]] = predict_causation_by_time(
        food_logs_named, symptom_logs_plain
    )

    # Build compact trigger summary: top 2 symptoms + their top 2 trigger foods
    # This is what we feed Claude — never the full 168-entry log
    trigger_lines: list[str] = []
    all_trigger_foods: set[str] = set()
    for symptom, foods in list(predictions.items())[:2]:
        top_foods = foods[:2]
        all_trigger_foods.update(top_foods)
        if top_foods:
            trigger_lines.append(f"{symptom}: {', '.join(top_foods)}")

    n_symptoms = len([s for s, f in predictions.items() if f])
    n_triggers = len(all_trigger_foods)

    # If no triggers found — a gentle positive note still helps
    if not trigger_lines:
        dominant_symptom = req.symptom_logs[0].symptom if req.symptom_logs else None
        summary = (
            f"The user logged {len(req.food_logs)} food entries "
            + (f"and reported {dominant_symptom}. " if dominant_symptom else "with no symptoms reported. ")
            + "No clear dietary trigger was identified."
        )
    else:
        summary = (
            f"The user logged {len(req.food_logs)} food entries. "
            f"Likely triggers — {'; '.join(trigger_lines)}."
        )

    # ── Cache key: SHA-256 of the compact trigger summary (not the raw logs) ──
    cache_key = _hashlib.sha256(summary.encode()).hexdigest()

    # ── Cache lookup ──────────────────────────────────────────────────────────
    mongo_db = getattr(_state, "_mongo_db", None)
    if mongo_db is not None:
        try:
            cached_note = mongo_db.get_gentle_note(cache_key)
            if cached_note:
                log.info(f"gentle_note cache HIT key={cache_key[:12]}…")
                return GentleNoteResponse(
                    note=cached_note,
                    symptoms_found=n_symptoms,
                    trigger_foods=n_triggers,
                    cached=True,
                )
        except Exception as exc:
            log.warning(f"gentle_note cache read failed: {exc}")

    # ── Claude call — Haiku, max 60 tokens (one sentence) ────────────────────
    if _state.claude_client is None:
        raise HTTPException(503, "Claude client unavailable.")

    try:
        msg = _state.claude_client.messages.create(
            model      = "claude-haiku-4-5-20251001",
            max_tokens = 60,
            system     = _GENTLE_NOTE_SYSTEM,
            messages   = [{"role": "user", "content": summary}],
        )
        note = msg.content[0].text.strip().strip('"')
    except Exception as exc:
        log.exception("gentle_note — Claude call failed")
        raise HTTPException(500, f"Note generation failed: {exc}")

    # ── Store in cache ────────────────────────────────────────────────────────
    if mongo_db is not None:
        try:
            mongo_db.set_gentle_note(cache_key, note)
            log.info(f"gentle_note cache SET key={cache_key[:12]}…")
        except Exception as exc:
            log.warning(f"gentle_note cache write failed: {exc}")

    return GentleNoteResponse(
        note=note,
        symptoms_found=n_symptoms,
        trigger_foods=n_triggers,
        cached=False,
    )

# ─────────────────────────────────────────────────────────────────────────────
