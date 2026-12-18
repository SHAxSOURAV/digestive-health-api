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
from app.core.shared import _VALID_MEAL_TYPES, _blend_with_meal_quality, _grade, _grade_summary, _light_normalise_text, _sf
from app.scoring.scorer import DigestiveInput, DigestiveResult, calculate_score

router = APIRouter()

# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 1 — POST /score
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/score", response_model=DigestiveResult,
          summary="Calculate onboarding digestion score (call once at onboarding)")
def score(data: DigestiveInput) -> DigestiveResult:
    if _MOCK_MODE:
        return _mk_mock_score()
    return calculate_score(data)

# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 3 — POST /log/food
# ─────────────────────────────────────────────────────────────────────────────




class FoodLogRequest(BaseModel):
    current_score: int = Field(..., ge=0, le=100,
                               description="User's current gut health score")
    meal_type:     str = Field(..., description="Breakfast | Lunch | Dinner | Snack")
    foods:         str = Field(..., min_length=2, max_length=500,
                               description="Any meal text — single or composite food",
                               examples=["chicken biriyani", "rice and egg fry"])
    quantity:      str = Field(..., min_length=1, max_length=100,
                               description="Amount the user ate",
                               examples=["400g", "1 cup", "4 pieces"])


class FoodLogItem(BaseModel):
    normalised_name: str
    usda_id:         int
    weight_g:        float


class FoodLogResponse(BaseModel):
    updated_score:        int
    food_score:           int = Field(..., description="Meal quality score (0-100). Higher is better.")
    food_detected:        int
    logged_at:            str
    normalised_names:     List[str]
    results:              List[FoodLogItem]
    meal_type:            str
    users_given_food_name: Optional[str] = None


@router.post(
    "/log/food",
    response_model=FoodLogResponse,
    summary="Log a meal in plain text and get an updated gut health score",
    description=(
        "Send a meal description and quantity in plain text. Claude parses and decomposes "
        "the food, looks up USDA IDs, evaluates gut health impact (meal timing, nutritional "
        "quality, gut irritants), applies a score multiplier that neutralises around 80-90, "
        "and returns the updated score with a 10-12 word note."
    ),
)
def log_food(req: FoodLogRequest) -> FoodLogResponse:
    if _MOCK_MODE:
        d = _mk_mock_log_food(req)
        return FoodLogResponse(**d)
    if req.meal_type not in _VALID_MEAL_TYPES:
        raise HTTPException(422,
            f"Invalid meal_type '{req.meal_type}'. Must be one of: {sorted(_VALID_MEAL_TYPES)}")
    if not _state.usda_ready:
        raise HTTPException(503, f"USDA pipeline unavailable: {_state.usda_error or 'unknown'}")

    # ── Step 1: parse food text via existing text_to_usda ────────────────────
    # Combine quantity + food so Claude can distribute weights intelligently
    combined_text = f"{req.quantity} {req.foods} for {req.meal_type.lower()}"
    try:
        raw = _state.text_to_usda(combined_text)
    except RuntimeError as exc:
        # Claude auth errors are raised as RuntimeError by food_text_to_usda
        raise HTTPException(503, str(exc))
    except Exception as exc:
        log.exception(f"log/food parse error: {combined_text!r}")
        raise HTTPException(500, f"Food parsing error: {exc}")

    if not raw:
        raise HTTPException(
            422,
            "No recognisable food found in the description. "
            "If this keeps happening check your Claude API key is valid and "
            "matches the variable name in your .env (CLAUDE_API_KEY).",
        )

    logged_at        = raw[0].get("logged_at", utc_now_iso())
    normalised_names = [r["normalised_name"].split(",")[0].strip() for r in raw]

    # ── Step 2: score the meal via USDA-only deterministic logic ─────────────
    meal_quality = 50
    if _state.nutrition_ready:
        try:
            import app.scoring.nutrition_scorer as _ns
            foods_for_scoring = [
                {"usda_id": r["usda_id"], "weight_g": r["weight_g"]}
                for r in raw
            ]
            meal_quality, _ = _ns.score_meal_usda(
                foods=foods_for_scoring,
                meal_type=req.meal_type,
            )
        except Exception as exc:
            log.warning(f"log/food scoring failed: {exc}")

    # ── Step 3: blend current score with USDA meal quality ───────────────────
    updated_score = _blend_with_meal_quality(req.current_score, meal_quality)
    # food_score is the quality (0=toxic, 100=perfect)
    food_score = meal_quality

    # ── Step 4: composite food detection + cache ──────────────────────────────
    # All items from one parse call share the same logged_at — if there are 2+
    # items they came from decomposing one composite dish (e.g. "chicken biryani").
    # Store the user's original food name so future responses can surface it.
    users_given_food_name: Optional[str] = None
    mongo_db = getattr(_state, "_mongo_db", None)
    if mongo_db is not None:
        cache_key = hashlib.sha256(
            _light_normalise_text(combined_text).encode()
        ).hexdigest()
        try:
            if len(raw) >= 2:
                mongo_db.set_composite_food_name(
                    cache_key       = cache_key,
                    user_given_name = req.foods.strip(),
                    usda_ids        = [r["usda_id"] for r in raw],
                )
            users_given_food_name = mongo_db.get_composite_food_name(cache_key)
        except Exception as exc:
            log.warning(f"composite_food_cache error: {exc}")

    return FoodLogResponse(
        updated_score         = updated_score,
        food_score            = food_score,
        food_detected         = len(raw),
        logged_at             = logged_at,
        normalised_names      = normalised_names,
        results               = [
            FoodLogItem(
                normalised_name = r["normalised_name"].split(",")[0].strip(),
                usda_id         = r["usda_id"],
                weight_g        = r["weight_g"],
            )
            for r in raw
        ],
        meal_type             = req.meal_type,
        users_given_food_name = users_given_food_name,
    )
# ENDPOINT 4 — POST /log/symptom
# ─────────────────────────────────────────────────────────────────────────────

_VALID_SYMPTOMS   = {"Bloating","Abdominal Pain","Nausea","Constipation","Heartburn",
                     "Gas","Fatigue","Acid Reflux","Cramps","Diarrhea"}
_VALID_SEVERITIES = {"Mild","Moderate","Severe"}


class SymptomLogRequest(BaseModel):
    current_score: int         = Field(..., ge=0, le=100,
                                       description="User's current digestion score (0–100).")
    symptoms:      List[str]   = Field(..., min_length=1, max_length=12,
                                       description="One or more symptoms. Max 12.",
                                       examples=[["Bloating", "Heartburn"]])
    severity:      str         = Field(..., description="Mild | Moderate | Severe",
                                       examples=["Moderate"])
    note:          Optional[str] = Field(default=None, max_length=1000,
                                         description="Optional free-text description.")
    logged_at:     Optional[datetime] = Field(default=None,
                                              description="When the symptom occurred. Defaults to now.")


class SymptomLogResponse(BaseModel):
    updated_score:      int        = Field(..., description="Score after penalty applied (0–100).")
    detected_symptoms:  List[str]  = Field(..., description="Validated, deduplicated symptom list.")
    logged_at:          str        = Field(..., description="UTC ISO-8601 timestamp used for this entry.")


@router.post("/log/symptom", response_model=SymptomLogResponse,
          summary="Log symptoms and get an updated digestion score")
def log_symptom(req: SymptomLogRequest) -> SymptomLogResponse:
    """
    Log one or more gut symptoms and receive an **updated digestion score**.

    Claude scores the full symptom picture in one call — taking into account
    symptom count, severity, and the optional free-text note together — and
    returns a penalty in [0, 40] that is subtracted from the current score.

    **Penalty scale (approximate):**

    | Situation | Penalty |
    |---|---|
    | 1 symptom, Mild, no note | 3–5 |
    | 1 symptom, Moderate, no note | 6–9 |
    | 1 symptom, Severe, no note | 10–13 |
    | 2–3 symptoms, Moderate | 10–16 |
    | 4–6 symptoms, Moderate | 17–24 |
    | 7–9 symptoms, Severe | 25–32 |
    | 10–12 symptoms, Severe + severe note | 33–40 |

    **Allowed `symptoms`:** `Bloating` · `Abdominal Pain` · `Nausea` · `Constipation`
    · `Heartburn` · `Gas` · `Fatigue` · `Acid Reflux` · `Cramps` · `Diarrhea`

    **Allowed `severity`:** `Mild` · `Moderate` · `Severe`
    """
    if _MOCK_MODE:
        return SymptomLogResponse(**_mk_mock_log_symptom(req))
    # ── Validate ──────────────────────────────────────────────────────────────
    invalid = [s for s in req.symptoms if s not in _VALID_SYMPTOMS]
    if invalid:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid symptom(s): {invalid}. Allowed: {sorted(_VALID_SYMPTOMS)}",
        )
    if req.severity not in _VALID_SEVERITIES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid severity '{req.severity}'. Allowed: {sorted(_VALID_SEVERITIES)}",
        )

    # Deduplicate while preserving order
    seen: set[str] = set(); deduped: list[str] = []
    for s in req.symptoms:
        if s not in seen:
            seen.add(s); deduped.append(s)

    logged_at = req.logged_at or datetime.now(timezone.utc)
    logged_at_str = (
        logged_at.strftime("%Y-%m-%dT%H:%M:%SZ")
        if hasattr(logged_at, "strftime") else str(logged_at)
    )

    # ── Score with deterministic symptom rules ───────────────────────────────
    try:
        from app.scoring.nutrition_scorer import score_symptom_log_rules
        penalty, _ = score_symptom_log_rules(
            symptoms  = deduped,
            severity  = req.severity,
            note      = req.note,
        )
    except Exception as exc:
        log.exception("score_symptom_log_rules failed")
        raise HTTPException(500, f"Scoring error: {exc}")

    updated_score = max(0, min(100, req.current_score - penalty))

    return SymptomLogResponse(
        updated_score     = updated_score,
        detected_symptoms = deduped,
        logged_at         = logged_at_str,
    )
# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 1 — POST /food/parse
# ─────────────────────────────────────────────────────────────────────────────

class FoodParseRequest(BaseModel):
    text:          str = Field(..., min_length=3, max_length=1000,
                               examples=["I had eat 200g rice and egg fry in lunch"])
    current_score: Optional[int] = Field(None, ge=0, le=100,
                               description="Pass your current score to also get score_impact and updated_score")


class FoodParseItem(BaseModel):
    normalised_name: str
    usda_id:         int
    weight_g:        float


class FoodParseResponse(BaseModel):
    Food_detected:         int
    Logged_at:             str
    normalised_names:      List[str]
    results:               List[FoodParseItem]
    meal_type:             Optional[str] = None
    food_score:            Optional[int] = Field(None, description="Meal quality score (0-100). Higher is better.")
    score_impact:          Optional[int] = None
    updated_score:         Optional[int] = None
    users_given_food_name: Optional[str] = None


@router.post(
    "/food/parse",
    response_model=FoodParseResponse,
    summary="Parse natural meal text → USDA IDs + optional gut health score",
    description=(
        "Parse any meal description. Pass current_score to also receive "
        "score_impact, updated_score, and a gut health note."
    ),
)
def food_parse(req: FoodParseRequest) -> FoodParseResponse:
    if _MOCK_MODE:
        return FoodParseResponse(**_mk_mock_food_parse(req))
    if not _state.usda_ready:
        raise HTTPException(503, f"USDA pipeline unavailable: {_state.usda_error or 'unknown'}")
    try:
        raw = _state.text_to_usda(req.text)
    except Exception as exc:
        log.exception(f"food/parse pipeline error for: {req.text!r}")
        raise HTTPException(500, f"Pipeline error: {exc}")

    if not raw:
        return FoodParseResponse(
            Food_detected=0, Logged_at=utc_now_iso(),
            normalised_names=[], results=[], meal_type=None,
            food_score=None,
        )

    logged_at        = raw[0].get("logged_at", utc_now_iso())
    meal_type        = raw[0].get("meal_type")
    normalised_names = [r["normalised_name"].split(",")[0].strip() for r in raw]

    score_impact:  Optional[int] = None
    updated_score: Optional[int] = None
    food_score:    Optional[int] = None

    if _state.nutrition_ready:
        try:
            import app.scoring.nutrition_scorer as _ns
            foods_for_scoring = [
                {"usda_id": r["usda_id"], "weight_g": r["weight_g"]}
                for r in raw
            ]
            meal_quality, _ = _ns.score_meal_usda(
                foods=foods_for_scoring,
                meal_type=meal_type or "Lunch",
            )
            food_score = meal_quality

            if req.current_score is not None:
                updated_score = _blend_with_meal_quality(req.current_score, meal_quality)
                score_impact = updated_score - req.current_score
        except Exception as exc:
            log.warning(f"food/parse scoring failed: {exc}")

    # ── Composite food detection + cache ─────────────────────────────────────
    # 2+ items from one parse call → composite dish. Store user's original text.
    users_given_food_name: Optional[str] = None
    mongo_db = getattr(_state, "_mongo_db", None)
    if mongo_db is not None:
        parse_key = hashlib.sha256(
            _light_normalise_text(req.text).encode()
        ).hexdigest()
        try:
            if len(raw) >= 2:
                mongo_db.set_composite_food_name(
                    cache_key       = parse_key,
                    user_given_name = req.text.strip(),
                    usda_ids        = [r["usda_id"] for r in raw],
                )
            users_given_food_name = mongo_db.get_composite_food_name(parse_key)
        except Exception as exc:
            log.warning(f"food/parse composite_food_cache error: {exc}")

    return FoodParseResponse(
        Food_detected         = len(raw),
        Logged_at             = logged_at,
        normalised_names      = normalised_names,
        results               = [
            FoodParseItem(
                normalised_name = r["normalised_name"].split(",")[0].strip(),
                usda_id         = r["usda_id"],
                weight_g        = r["weight_g"],
            )
            for r in raw
        ],
        meal_type             = meal_type,
        food_score            = food_score,
        score_impact          = score_impact,
        updated_score         = updated_score,
        users_given_food_name = users_given_food_name,
    )

# ─────────────────────────────────────────────────────────────────────────────


class FoodLookupInputItem(BaseModel):
    usda_id:  int
    weight_g: float = Field(..., gt=0, description="Portion weight in grams")


class FoodLookupRequest(BaseModel):
    usda_ids: List[FoodLookupInputItem]


class FoodLookupItem(BaseModel):
    usda_id:         int
    normalised_name: str
    weight_g:        float
    calories:        Optional[float] = None
    carbohydrate:    Optional[float] = None
    protein:         Optional[float] = None
    fat:             Optional[float] = None


class FoodLookupResponse(BaseModel):
    food_detected:         int
    foods_macros:          List[FoodLookupItem]
    total_calories:        float
    total_carb:            float
    total_protein:         float
    total_fat:             float
    total_normalised_name: str
    total_weight_g:        float


@router.post("/food/lookup", response_model=FoodLookupResponse,
          summary="Lookup macros for one or multiple USDA IDs, scaled to portion weight")
def food_lookup(req: FoodLookupRequest) -> FoodLookupResponse:
    if _MOCK_MODE:
        return FoodLookupResponse(**_mk_mock_food_lookup(req))
    if not _state.usda_ready:
        raise HTTPException(503, f"USDA dataset unavailable: {_state.usda_error or 'unknown'}")
    if not req.usda_ids:
        raise HTTPException(422, "usda_ids list is empty.")

    foods_macros: List[FoodLookupItem] = []
    names: List[str] = []

    for item in req.usda_ids:
        data = _state.usda_client.get_nutrients(item.usda_id)
        if data is None:
            raise HTTPException(404, f"USDA ID {item.usda_id} not found.")

        ratio = item.weight_g / 100.0

        def _scale(key: str) -> Optional[float]:
            val = _sf(data.get(key))
            return round(val * ratio, 4) if val is not None else None

        name = data.get("description", f"USDA ID {item.usda_id}")
        names.append(name)

        foods_macros.append(
            FoodLookupItem(
                usda_id         = item.usda_id,
                normalised_name = name,
                weight_g        = item.weight_g,
                calories        = _scale("calories"),
                carbohydrate    = _scale("carbs"),
                protein         = _scale("protein"),
                fat             = _scale("total_fat"),
            )
        )

    total_weight_g = round(sum(i.weight_g for i in foods_macros), 1)
    total_normalised_name = ", ".join(n.split()[0] for n in names) + f" — {total_weight_g} g"

    return FoodLookupResponse(
        food_detected         = len(foods_macros),
        foods_macros          = foods_macros,
        total_calories        = round(sum(i.calories     or 0.0 for i in foods_macros), 4),
        total_carb            = round(sum(i.carbohydrate or 0.0 for i in foods_macros), 4),
        total_protein         = round(sum(i.protein      or 0.0 for i in foods_macros), 4),
        total_fat             = round(sum(i.fat          or 0.0 for i in foods_macros), 4),
        total_normalised_name = total_normalised_name,
        total_weight_g        = total_weight_g,
    )

# _____________________
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 7 — POST /food/tags
# ─────────────────────────────────────────────────────────────────────────────

class FoodTagsRequest(BaseModel):
    usda_ids: List[int] = Field(
        ..., min_length=1, max_length=500,
        description="USDA food IDs to analyse (e.g. all foods that caused gut problems).",
        examples=[[171477, 169704, 172687, 173944, 170379]],
    )


class CategoryItem(BaseModel):
    category:   str
    food_count: int
    insight:    str
    severity:   str   # "Low" | "Medium" | "High" — AI-generated


class FoodTagsResponse(BaseModel):
    foods_analysed:     int
    categorised_count:  int   # foods that had a USDA category
    top_categories:     List[CategoryItem]


# Claude evaluates USDA category names → insight (5-7 words) + severity
_CATEGORY_EVAL_SYSTEM = (
    "You are a clinical gut-health dietitian AI.\n\n"
    "You will receive a list of USDA food category names with their food counts.\n"
    "For each category, return:\n\n"
    "  insight  — exactly 5-7 words, specific gut effect, no punctuation at end\n"
    "             Good: 'Elevates intestinal permeability and inflammation risk'\n"
    "             Bad:  'This is bad for your gut'\n\n"
    "  severity — gut-health severity for most people:\n"
    "     'Low'    → gut-friendly or neutral (vegetables, fruits, lean proteins, whole grains)\n"
    "     'Medium' → moderate concern for sensitive individuals (dairy, eggs, legumes, nuts)\n"
    "     'High'   → significant gut irritant (fried foods, fast food, processed snacks, sweets)\n\n"
    "Return ONLY valid JSON — no markdown:\n"
    '{"results": [{"category": "<name>", "insight": "<5-7 words>", "severity": "Low|Medium|High"}, ...]}\n'
    "Include ALL categories provided, in the same order."
)


def _claude_category_eval(
    category_counts: list[tuple[str, int]],
    claude_client,
) -> dict[str, dict]:
    """
    Send USDA category names + counts to Claude.
    Returns dict: category_name → {insight, severity}
    """
    fallback = {
        cat: {"insight": "Monitor intake for gut sensitivity", "severity": "Medium"}
        for cat, _ in category_counts
    }
    if not category_counts or claude_client is None:
        return fallback

    lines = "\n".join(
        f"{i+1}. {cat} ({count} food{'s' if count != 1 else ''})"
        for i, (cat, count) in enumerate(category_counts)
    )
    try:
        msg = claude_client.messages.create(
            model      = "claude-haiku-4-5-20251001",
            max_tokens = 60 * len(category_counts) + 80,
            system     = _CATEGORY_EVAL_SYSTEM,
            messages   = [{"role": "user", "content": f"Evaluate these USDA food categories:\n\n{lines}"}],
        )
        raw = msg.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        results = json.loads(raw).get("results", [])
        return {
            r["category"]: {
                "insight":  r.get("insight", fallback.get(r["category"], {}).get("insight", "")),
                "severity": r.get("severity", "Medium"),
            }
            for r in results
            if "category" in r
        }
    except Exception as exc:
        log.warning(f"Claude category evaluation failed: {exc}")
        return fallback


@router.post(
    "/food/tags",
    response_model=FoodTagsResponse,
    summary="Top USDA food categories from a food list with AI-generated gut-health insight and severity",
)
def food_tags_batch(req: FoodTagsRequest) -> FoodTagsResponse:
    """
    Pass a list of USDA food IDs — typically all foods linked to a user's gut
    symptoms. Each ID is resolved via the USDA API (cache-first) to get its
    official **USDA food category** (e.g. "Dairy and Egg Products", "Fast Foods").

    The top 5 categories by frequency are then sent to **Claude** in one call,
    which returns:
    - a **5-7 word clinical gut-health insight** per category
    - a **severity rating** (Low / Medium / High) based on how harmful that
      category typically is for gut health

    Both insight and severity are fully AI-generated — nothing is hardcoded.
    """
    if _MOCK_MODE:
        return FoodTagsResponse(**_mk_mock_food_tags(req))
    if not _state.usda_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"USDA client unavailable: {_state.usda_error or 'unknown'}",
        )
    if _state.claude_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Claude client not available — check CLAUDE_API_KEY in .env",
        )

    from collections import Counter
    category_counter: Counter = Counter()
    resolved = 0

    for usda_id in req.usda_ids:
        try:
            data = _state.usda_client.get_nutrients(usda_id)
            if not data:
                continue
            resolved += 1
            cat = data.get("food_category")
            if cat:
                category_counter[cat] += 1
        except Exception as exc:
            log.warning(f"food_tags_batch: USDA lookup failed for {usda_id}: {exc}")

    if not category_counter:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "No USDA food categories found for the provided IDs. "
                "This usually means the foods are not yet in the USDA cache — "
                "try fetching them via /food/lookup/{usda_id} first."
            ),
        )

    top5: list[tuple[str, int]] = category_counter.most_common(5)
    claude_data = _claude_category_eval(top5, _state.claude_client)

    return FoodTagsResponse(
        foods_analysed    = len(req.usda_ids),
        categorised_count = sum(category_counter.values()),
        top_categories    = [
            CategoryItem(
                category   = cat,
                food_count = count,
                insight    = claude_data.get(cat, {}).get("insight", ""),
                severity   = claude_data.get(cat, {}).get("severity", "Medium"),
            )
            for cat, count in top5
        ],
    )

from app.services.food_symptom_predictor import (FoodLogEntry, SymptomLogEntry, FoodCausationResult,SymptomPrediction, SYMPTOM_WINDOWS,predict_causation_by_time,group_composite_meals,)

