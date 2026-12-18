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
from app.core.shared import _endpoint_cache_get, _endpoint_cache_set, _normalise_intensity
from app.services.culprit_food_finder import CulpritFood, CulpritResult, find_culprit_foods

router = APIRouter()

# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 9 — POST /predict/feedback
# ─────────────────────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    user_id: str; usda_id: int; symptom: str; confirmed: bool


class FeedbackResponse(BaseModel):
    user_id: str; usda_id: int; symptom: str; confirmed: bool
    updated_prior: float; prior_observations: int; prior_confirmations: int
    prior_confidence: float; personalisation_weight: float; message: str


@router.post("/predict/feedback", response_model=FeedbackResponse,
          summary="Submit explicit feedback to improve personalised predictions")
def predict_feedback(req: FeedbackRequest) -> FeedbackResponse:
    if _MOCK_MODE:
        return FeedbackResponse(**_mk_mock_feedback(req))
    if _state.memory_store is None:
        raise HTTPException(503, "Memory store unavailable.")
    memory = _state.memory_store.load(req.user_id)
    memory.apply_explicit_feedback(req.usda_id, req.symptom, req.confirmed)
    _state.memory_store.save(memory)
    prior  = memory.get_prior(req.usda_id, req.symptom)
    action = "confirmed ✅" if req.confirmed else "denied ✗"
    return FeedbackResponse(
        user_id=req.user_id, usda_id=req.usda_id, symptom=req.symptom,
        confirmed=req.confirmed, updated_prior=round(prior.posterior_mean, 4),
        prior_observations=prior.observations, prior_confirmations=prior.confirmations,
        prior_confidence=round(prior.confidence, 4),
        personalisation_weight=memory.personalisation_weight,
        message=(
            f"Feedback recorded — {action}. Prior for this food→{req.symptom} pair "
            f"updated to {prior.posterior_mean:.0%} based on {prior.observations} observations."
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 10 — GET /user/{user_id}/learning-summary
# ─────────────────────────────────────────────────────────────────────────────

class SensitivityItem(BaseModel):
    food_symptom_pair: str; causation_probability: float
    observations: int; confirmations: int; confidence: float; last_updated: str


class LearningSummaryResponse(BaseModel):
    user_id: str; total_food_logs: int; total_symptom_logs: int; total_log_entries: int
    personalisation_weight: float; model_weight: float; personalisation_stage: str
    learned_pairs: int; top_sensitivities: List[SensitivityItem]; learning_message: str


def _personalisation_stage(weight: float) -> str:
    if   weight >= 0.75: return "Personalised — strong personal data, minimal model reliance"
    elif weight >= 0.60: return "Developing — personal data growing, balanced with model"
    elif weight >= 0.40: return "Learning — personal patterns emerging"
    else:                return "New user — model-led predictions, keep logging daily"


@router.get("/user/{user_id}/learning-summary", response_model=LearningSummaryResponse,
         summary="View what the model has learned about this user's food sensitivities")
def learning_summary(user_id: str) -> LearningSummaryResponse:
    if _MOCK_MODE:
        return LearningSummaryResponse(**_mk_mock_learning_summary(user_id))
    if _state.memory_store is None:
        raise HTTPException(503, "Memory store unavailable.")
    summary = _state.memory_store.summary(user_id)
    if summary.get("status") == "no data yet":
        return LearningSummaryResponse(
            user_id=user_id, total_food_logs=0, total_symptom_logs=0, total_log_entries=0,
            personalisation_weight=0.20, model_weight=0.80,
            personalisation_stage="New user — model-led predictions, keep logging daily",
            learned_pairs=0, top_sensitivities=[],
            learning_message="No data yet. Start logging meals and symptoms.",
        )
    total = summary["total_food_logs"] + summary["total_symptom_logs"]
    pw    = summary["personalisation_weight"]
    return LearningSummaryResponse(
        user_id=user_id, total_food_logs=summary["total_food_logs"],
        total_symptom_logs=summary["total_symptom_logs"], total_log_entries=total,
        personalisation_weight=pw, model_weight=round(1.0 - pw, 2),
        personalisation_stage=_personalisation_stage(pw),
        learned_pairs=summary["learned_pairs"],
        top_sensitivities=[SensitivityItem(**p) for p in summary["top_sensitivities"]],
        learning_message=(
            f"Model is {_personalisation_stage(pw).lower()}. "
            f"{summary['learned_pairs']} food→symptom pattern(s) identified. "
            + ("Keep logging — predictions improve daily." if pw < 0.60
               else "Strong personal profile — predictions are highly personalised.")
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 12 — GET /user/{user_id}/dashboard
# ─────────────────────────────────────────────────────────────────────────────

class SensitivitySummary(BaseModel):
    pair: str; probability: float; observations: int


class DashboardResponse(BaseModel):
    user_id: str; name: str; current_score: int; grade: str
    food_logs_this_week: int; symptom_logs_this_week: int
    unique_foods_eaten: List[str]; symptom_frequency: dict
    score_history: List[dict]; personalisation_weight: float
    personalisation_stage: str; top_sensitivities: List[SensitivitySummary]


@router.get("/user/{user_id}/dashboard", response_model=DashboardResponse,
         summary="Full 7-day user dashboard from MongoDB")
def user_dashboard(user_id: str) -> DashboardResponse:
    if _MOCK_MODE:
        d = _mk_mock_dashboard(user_id)
        return DashboardResponse(**d)
    mongo = _state._mongo_db
    if mongo is None:
        raise HTTPException(503, "MongoDB not connected.")
    user = mongo.get_user(user_id)
    if user is None:
        raise HTTPException(404, f"User '{user_id}' not found.")
    data  = mongo.user_dashboard(user_id)
    pw    = data["personalisation_weight"]
    return DashboardResponse(
        user_id=user_id, name=data["name"], current_score=data["current_score"],
        grade=data["grade"], food_logs_this_week=data["food_logs_this_week"],
        symptom_logs_this_week=data["symptom_logs_this_week"],
        unique_foods_eaten=data["unique_foods_eaten"],
        symptom_frequency=data["symptom_frequency"],
        score_history=data["score_history"], personalisation_weight=pw,
        personalisation_stage=_personalisation_stage(pw),
        top_sensitivities=[SensitivitySummary(**s) for s in data["top_sensitivities"]],
    )


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 13 — GET /db/health
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/db/health", summary="MongoDB connection health and collection stats")
def db_health():
    if _MOCK_MODE:
        return _mk_mock_db_health()
    mongo = _state._mongo_db
    if mongo is None:
        return {"status": "disconnected", "error": "MongoDB not initialised"}
    try:
        mongo._client.admin.command("ping")
        users = mongo.list_users()
        return {
            "status": "connected",
            "database": mongo._db().name,
            "collections": {
                "users":         len(users),
                "food_logs":     mongo._col("food_logs").count_documents({}),
                "symptom_logs":  mongo._col("symptom_logs").count_documents({}),
                "user_memories": mongo._col("user_memories").count_documents({}),
                "score_history": mongo._col("score_history").count_documents({}),
                "usda_cache":    mongo._col("usda_cache").count_documents({}),
            },
            "users": [
                {"user_id": u["user_id"], "name": u.get("name"),
                 "score": u.get("current_score"), "grade": u.get("grade"),
                 "food_logs": mongo.count_food_logs(u["user_id"]),
                 "symptom_logs": mongo.count_symptom_logs(u["user_id"])}
                for u in users
            ],
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 14 — POST /predict/meal-symptom-forecast
# ─────────────────────────────────────────────────────────────────────────────

from app.services.meal_symptom_forecast import ProposedFoodItem


class ProposedFoodIn(BaseModel):
    usda_id: int; quantity_g: float = Field(..., gt=0)


class FoodScoreBreakdown(BaseModel):
    usda_id: int; food_name: str; quantity_g: float
    nli_entailment: float; nutrient_risk_score: float; quantity_weight: float
    base_score: float; personalised_score: float; personal_prior: float
    prior_confidence: float; prior_observations: int; top_risk_nutrients: List[str]


class MealSymptomForecastOut(BaseModel):
    symptom: str; risk_score: float; risk_level: str; risk_pct: str
    top_trigger_food: str; top_trigger_usda_id: int; top_trigger_score: float
    top_risk_nutrients: List[str]; per_food_scores: List[FoodScoreBreakdown]
    personalised: bool; explanation: str


class MealForecastRequest(BaseModel):
    user_id: str
    proposed_foods: List[ProposedFoodIn] = Field(..., min_length=1, max_length=20)


class MealForecastResponse(BaseModel):
    user_id: str; proposed_foods_count: int; food_logs_used: int
    symptom_logs_used: int; personalised: bool; personalisation_weight: float
    high_risk_symptoms: List[str]; medium_risk_symptoms: List[str]
    forecasts: List[MealSymptomForecastOut]; evaluated_at: str


@router.post("/predict/meal-symptom-forecast", response_model=MealForecastResponse,
          summary="Predict which symptoms a hypothetical uneaten meal might cause")
def meal_symptom_forecast(req: MealForecastRequest) -> MealForecastResponse:
    if _MOCK_MODE:
        d = _mk_mock_forecast(req)
        forecasts = [MealSymptomForecastOut(**f) for f in d.pop("forecasts")]
        return MealForecastResponse(**d, forecasts=forecasts)
    if not _state.meal_forecast_ready:
        raise HTTPException(503, f"Meal forecast unavailable: {_state.meal_forecast_error or 'unknown'}")
    if not _state.usda_ready:
        raise HTTPException(503, "USDA dataset unavailable.")
    mongo = _state._mongo_db
    if mongo is None:
        raise HTTPException(503, "MongoDB not connected — user history unavailable.")

    try:
        food_logs    = mongo.get_food_logs(req.user_id, days=90, limit=400)
        symptom_logs = mongo.get_symptom_logs(req.user_id, days=90, limit=400)
    except Exception as exc:
        log.exception(f"MongoDB fetch failed for user={req.user_id!r}")
        raise HTTPException(500, f"Database error: {exc}")

    user_memory = None; p_weight = 0.20; is_personalised = False
    if _state.memory_store is not None:
        try:
            user_memory     = _state.memory_store.load(req.user_id)
            p_weight        = getattr(user_memory, "personalisation_weight", 0.20)
            is_personalised = getattr(user_memory, "total_food_logs", 0) > 0
        except Exception as exc:
            log.warning(f"Memory load failed for {req.user_id!r}: {exc}")

    proposed = [ProposedFoodItem(usda_id=f.usda_id, quantity_g=f.quantity_g)
                for f in req.proposed_foods]

    try:
        raw_forecasts = _state.forecast_meal_symptoms(
            proposed_foods=proposed, user_memory=user_memory,
        )
    except Exception as exc:
        log.exception(f"Meal forecast failed for user={req.user_id!r}")
        raise HTTPException(500, f"Forecast error: {exc}")

    return MealForecastResponse(
        user_id=req.user_id, proposed_foods_count=len(req.proposed_foods),
        food_logs_used=len(food_logs), symptom_logs_used=len(symptom_logs),
        personalised=is_personalised, personalisation_weight=round(p_weight, 2),
        high_risk_symptoms=[f.symptom for f in raw_forecasts if f.risk_level == "High"],
        medium_risk_symptoms=[f.symptom for f in raw_forecasts if f.risk_level == "Medium"],
        forecasts=[
            MealSymptomForecastOut(
                symptom=f.symptom, risk_score=f.risk_score, risk_level=f.risk_level,
                risk_pct=f.risk_pct, top_trigger_food=f.top_trigger_food,
                top_trigger_usda_id=f.top_trigger_usda_id, top_trigger_score=f.top_trigger_score,
                top_risk_nutrients=f.top_risk_nutrients,
                per_food_scores=[
                    FoodScoreBreakdown(
                        usda_id=s.usda_id, food_name=s.food_name, quantity_g=s.quantity_g,
                        nli_entailment=s.nli_entailment, nutrient_risk_score=s.nutrient_risk_score,
                        quantity_weight=s.quantity_weight, base_score=s.base_score,
                        personalised_score=s.personalised_score, personal_prior=s.personal_prior,
                        prior_confidence=s.prior_confidence, prior_observations=s.prior_observations,
                        top_risk_nutrients=s.top_risk_nutrients,
                    )
                    for s in f.per_food_scores
                ],
                personalised=f.personalised, explanation=f.explanation,
            )
            for f in raw_forecasts
        ],
        evaluated_at=datetime.now(timezone.utc).isoformat(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT (existing) — POST /scan/barcode
# ─────────────────────────────────────────────────────────────────────────────

from app.clients.scanner import fetch_product


class BarcodeRequest(BaseModel):
    code: str


class BarcodeResponse(BaseModel):
    barcode: str; product_name: str; quantity: Optional[str]


@router.post("/scan/barcode", response_model=BarcodeResponse)
def scan_barcode(req: BarcodeRequest):
    if _MOCK_MODE:
        return BarcodeResponse(**_mk_mock_barcode(req))
    try:
        product = fetch_product(req.code.strip())
    except Exception as e:
        raise HTTPException(404, str(e))
    return BarcodeResponse(barcode=req.code.strip(),
                            product_name=product["name"],
                            quantity=product.get("quantity"))


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT (existing) — POST /culprit-foods
# ─────────────────────────────────────────────────────────────────────────────

class SimpleFoodLog(BaseModel):
    usda_id: int; quantity_g: float; logged_at: datetime


class SimpleSymptomLog(BaseModel):
    symptom: str; severity: str = "Moderate"; logged_at: datetime


class CulpritRequest(BaseModel):
    food_logs: List[SimpleFoodLog]; symptom_logs: List[SimpleSymptomLog]


class CulpritFoodOut(BaseModel):
    usda_id: int; food_name: str; score: float; confidence: str
    occurrence_count: int; linked_symptoms: List[str]; top_symptom: str


class CulpritResponse(BaseModel):
    total_foods: int; total_symptoms: int
    culprit_foods: List[CulpritFoodOut]; summary: str


@router.post("/culprit-foods", response_model=CulpritResponse,
          summary="Find which foods most likely caused symptoms (NO user_id needed)")
def culprit_foods(req: CulpritRequest) -> CulpritResponse:
    if _MOCK_MODE:
        d = _mk_mock_culprit(req)
        culprits = [CulpritFoodOut(**f) for f in d.pop("culprit_foods")]
        return CulpritResponse(**d, culprit_foods=culprits)
    if not _state.usda_ready:
        raise HTTPException(503, "USDA client unavailable.")
    try:
        food_logs = []
        for f in req.food_logs:
            food_name = _state.usda_client.get_description(f.usda_id)
            food_logs.append({
                "usda_id": f.usda_id, "usda_description": food_name,
                "quantity_g": f.quantity_g, "logged_at": f.logged_at,
            })
        result = find_culprit_foods(
            food_logs=food_logs,
            symptom_logs=[s.model_dump() for s in req.symptom_logs],
        )
    except Exception as e:
        raise HTTPException(500, str(e))

    return CulpritResponse(
        total_foods=len(req.food_logs), total_symptoms=len(req.symptom_logs),
        culprit_foods=[
            CulpritFoodOut(usda_id=f.usda_id, food_name=f.food_name, score=f.aggregate_score,
                           confidence=f.confidence_label, occurrence_count=f.occurrence_count,
                           linked_symptoms=f.linked_symptoms, top_symptom=f.top_symptom)
            for f in result.culprit_foods
        ],
        summary=result.method_summary,
    )
