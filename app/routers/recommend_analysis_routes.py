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
    _request_cache_key, _light_normalise_text, _resolve_food_logs, _sf, _usda_id_to_short_name,
)

router = APIRouter()

# ENDPOINT — POST /recommend/food_trigger_check
# ─────────────────────────────────────────────────────────────────────────────

import hashlib as _hashlib2

_TRIGGER_NOTE_SYSTEM = (
    "You are a concise gut-health coach. "
    "Write exactly ONE sentence (15-22 words) explaining why a specific food "
    "may trigger specific symptoms, based on its nutritional content. "
    "Be specific and warm. No markdown, no preamble, no lists. Return only the sentence."
)


class FoodTriggerCheckRequest(BaseModel):
    predictions: dict[str, list[str]] = Field(

        description="Symptom → list of food names (output from /recommend/risky_food)",
        example={
            "Heartburn": ["Fish"],
            "Bloating":  ["Beans"],
            "Gas":       ["Beans", "Egg"],
            "Fatigue":   ["Nuts + Snacks", "Chicken + Rice"],
        },
    )
    target_food: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Food name to check (case-insensitive, partial match supported)",
        example="Egg",
    )


class SymptomRiskDetail(BaseModel):
    symptom:          str
    nutrient_risk:    float   # 0-1 from SYMPTOM_NUTRIENT_RISK logic
    keyword_risk:     float   # 0-1 from _FOOD_RISK_KEYWORDS heuristic
    combined_risk:    float   # weighted blend
    risk_level:       str     # Low / Moderate / High
    risk_nutrients:   list[str]  # which nutrients are over threshold


class FoodTriggerCheckResponse(BaseModel):
    target_food:          str
    usda_description:     str         # resolved USDA name (or food name if not found)
    triggered_count:      int         # x — symptoms where this food appeared
    total_symptoms:       int         # y — total symptoms in predictions
    triggered_symptoms:   list[str]   # which symptoms the food appeared in
    symptom_risks:        list[SymptomRiskDetail]  # nutrient risk per triggered symptom
    note:                 str         # one Claude Haiku sentence
    cached:               bool


def _risk_level_label(score: float) -> str:
    if score >= 0.60: return "High"
    if score >= 0.35: return "Moderate"
    return "Low"


def _build_nutrient_snapshot_from_usda(
    data: dict, portion_g: float = 100.0
) -> "NutrientSnapshot":
    """Build NutrientSnapshot from usda_client.get_nutrients() result at 100g."""
    from app.services.food_symptom_predictor import NutrientSnapshot
    def sv(k):
        v = data.get(k)
        return round(float(v), 3) if v is not None else None
    return NutrientSnapshot(
        description  = data.get("description", ""),
        calories     = sv("calories"),   protein  = sv("protein"),
        total_fat    = sv("total_fat"),  carbs    = sv("carbs"),
        sodium       = sv("sodium"),     sat_fat  = sv("sat_fat"),
        cholesterol  = sv("cholesterol"),sugar    = sv("sugar"),
        portion_g    = portion_g,
    )


@router.post(
    "/recommend/food_trigger_check",
    response_model=FoodTriggerCheckResponse,
    summary="Check how many symptoms a specific food triggered and why (nutrient-based, no Claude except 1-sentence note)",
    description=(
        "Pass the predictions dict from /recommend/risky_food and a target food name. "
        "Returns x/y symptom count, per-symptom nutrient risk scores from USDA data, "
        "and one Claude Haiku sentence summarising the finding. "
        "All risk scoring is pure logic — no Claude for analysis."
    ),
)
def food_trigger_check(req: FoodTriggerCheckRequest) -> FoodTriggerCheckResponse:

    if _MOCK_MODE:
        return FoodTriggerCheckResponse(
            target_food="Egg", usda_description="Egg, whole, raw",
            triggered_count=1, total_symptoms=4,
            triggered_symptoms=["Gas"],
            symptom_risks=[SymptomRiskDetail(
                symptom="Gas", nutrient_risk=0.32, keyword_risk=0.0,
                combined_risk=0.32, risk_level="Low", risk_nutrients=[],
            )],
            note="Eggs are generally gentle on the gut but can cause mild gas in sensitive individuals.",
            cached=False,
        )

    if not _state.usda_ready:
        raise HTTPException(503, f"USDA client unavailable: {_state.usda_error or 'unknown'}")

    target = req.target_food.strip()
    target_lower = target.lower()

    # ── Step 1: find which symptoms contain the target food (substring match) ──
    triggered_symptoms: list[str] = []
    for symptom, foods in req.predictions.items():
        for food in foods:
            if target_lower in food.lower() or food.lower() in target_lower:
                triggered_symptoms.append(symptom)
                break

    total_symptoms   = len(req.predictions)
    triggered_count  = len(triggered_symptoms)

    # ── Step 2: USDA search → get nutrients (uses existing search cache) ───────
    usda_data        = None
    usda_description = target
    usda_matches     = _state.usda_client.search(target, top_k=1)

    if usda_matches:
        best_id  = usda_matches[0]["usda_id"]
        usda_data = _state.usda_client.get_nutrients(best_id)
        if usda_data:
            usda_description = usda_data.get("description", target)

    # Build NutrientSnapshot at 100g baseline
    if usda_data:
        nutrients = _build_nutrient_snapshot_from_usda(usda_data, portion_g=100.0)
    else:
        from app.services.food_symptom_predictor import NutrientSnapshot
        nutrients = NutrientSnapshot(description=target, portion_g=100.0)

    # ── Step 3: pure-logic risk scoring per triggered symptom ─────────────────
    from app.services.food_symptom_predictor import _nutrient_risk, _keyword_risk_score

    symptom_risks: list[SymptomRiskDetail] = []
    for symptom in triggered_symptoms:
        n_risk, risk_notes = _nutrient_risk(nutrients, symptom)
        k_risk             = _keyword_risk_score(usda_description, symptom)
        # weighted blend: nutrient data is primary when available
        if usda_data:
            combined = round(n_risk * 0.70 + k_risk * 0.30, 4)
        else:
            # no USDA data — rely entirely on keyword heuristic
            combined = round(k_risk, 4)

        symptom_risks.append(SymptomRiskDetail(
            symptom       = symptom,
            nutrient_risk = round(n_risk, 4),
            keyword_risk  = round(k_risk, 4),
            combined_risk = combined,
            risk_level    = _risk_level_label(combined),
            risk_nutrients= risk_notes,
        ))

    # Sort by combined risk descending
    symptom_risks.sort(key=lambda r: r.combined_risk, reverse=True)

    # ── Step 4: build compact summary for Claude (not the raw logs) ────────────
    top_symptom   = symptom_risks[0].symptom if symptom_risks else (triggered_symptoms[0] if triggered_symptoms else "no symptoms")
    top_nutrients = symptom_risks[0].risk_nutrients[:2] if symptom_risks else []

    nutrient_hint = (
        f" Key nutrients involved: {'; '.join(top_nutrients)}." if top_nutrients else ""
    )
    summary = (
        f"Food: {usda_description}. "
        f"Triggered {triggered_count} out of {total_symptoms} tracked symptoms "
        f"({', '.join(triggered_symptoms) if triggered_symptoms else 'none'}). "
        f"Highest risk symptom: {top_symptom}.{nutrient_hint}"
    )

    # ── Step 5: cache key based on compact summary (not raw input) ─────────────
    cache_key  = _hashlib2.sha256(summary.encode()).hexdigest()
    mongo_db   = getattr(_state, "_mongo_db", None)

    if mongo_db is not None:
        try:
            cached_note = mongo_db.get_gentle_note(cache_key)
            if cached_note:
                log.info(f"food_trigger_check cache HIT key={cache_key[:12]}…")
                return FoodTriggerCheckResponse(
                    target_food       = target,
                    usda_description  = usda_description,
                    triggered_count   = triggered_count,
                    total_symptoms    = total_symptoms,
                    triggered_symptoms= triggered_symptoms,
                    symptom_risks     = symptom_risks,
                    note              = cached_note,
                    cached            = True,
                )
        except Exception as exc:
            log.warning(f"food_trigger_check cache read failed: {exc}")

    # ── Step 6: Claude Haiku — one sentence only ───────────────────────────────
    if _state.claude_client is None:
        note = (
            f"{target} appeared in {triggered_count} of {total_symptoms} tracked symptoms."
        )
    else:
        try:
            msg = _state.claude_client.messages.create(
                model      = "claude-haiku-4-5-20251001",
                max_tokens = 60,
                system     = _TRIGGER_NOTE_SYSTEM,
                messages   = [{"role": "user", "content": summary}],
            )
            note = msg.content[0].text.strip().strip('"')
        except Exception as exc:
            log.exception("food_trigger_check — Claude call failed")
            note = (
                f"{target} appeared in {triggered_count} of {total_symptoms} tracked symptoms."
            )

    # ── Step 7: store in cache ────────────────────────────────────────────────
    if mongo_db is not None:
        try:
            mongo_db.set_gentle_note(cache_key, note)
            log.info(f"food_trigger_check cache SET key={cache_key[:12]}…")
        except Exception as exc:
            log.warning(f"food_trigger_check cache write failed: {exc}")

    return FoodTriggerCheckResponse(
        target_food        = target,
        usda_description   = usda_description,
        triggered_count    = triggered_count,
        total_symptoms     = total_symptoms,
        triggered_symptoms = triggered_symptoms,
        symptom_risks      = symptom_risks,
        note               = note,
        cached             = False,
    )

# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT — POST /recommend/symptom_culprit
# ─────────────────────────────────────────────────────────────────────────────

class SymptomCulpritRequest(BaseModel):
    food_logs:    List[FoodNameLogInput]    = Field(
        default_factory=list,
        description="Food entries (food_name + weight_g + logged_at)",
    )
    symptom_logs: List[SymptomLogInput] = Field(
        ...,
        min_length=1,
        description="One or more symptom events to investigate (symptom + intensity + logged_at)",
    )


class CulpritFoodDetail(BaseModel):
    usda_id:       int
    food_name:     str
    weight_g:      float
    hours_before:  float   # how many hours before the symptom this food was eaten
    nutrient_risk: float   # 0-1 from SYMPTOM_NUTRIENT_RISK logic
    keyword_risk:  float   # 0-1 from _FOOD_RISK_KEYWORDS heuristic
    combined_risk: float   # weighted blend
    risk_level:    str     # Low / Moderate / High
    risk_nutrients: list[str]


class SymptomCulpritResponse(BaseModel):
    symptom:          str
    intensity:        str
    culprit_foods:    list[int]              # just the usda_ids as requested
    culprit_details:  list[CulpritFoodDetail]
    foods_in_window:  int
    foods_scanned:    int
    message:          str


# Digestion windows in MINUTES — per clinical reference (image)
_CULPRIT_WINDOW: dict[str, tuple[int, int]] = {
    "Heartburn":      (15,  180),   # 0.25–3 h
    "Acid Reflux":    (15,  180),   # 0.25–3 h
    "Bloating":       (30,  360),   # 0.5–6 h
    "Gas":            (30,  360),   # 0.5–6 h
    "Cramps":         (30,  360),   # 0.5–6 h
    "Abdominal Pain": (30,  480),   # 0.5–8 h
    "Nausea":         (30,  240),   # 0.5–4 h
    "Diarrhea":       (60,  720),   # 1–12 h
    "Constipation":   (720, 4320),  # 12–72 h
    "Fatigue":        (60,  720),   # 1–12 h
}
_CULPRIT_DEFAULT_WINDOW = (30, 360)


@router.post(
    "/recommend/symptom_culprit",
    response_model=SymptomCulpritResponse,
    summary="Given food logs and one symptom event, identify which foods likely caused it",
    description=(
        "Filters foods eaten within the clinical digestion window before the symptom, "
        "then ranks them by nutrient-risk + keyword-risk scores using USDA data. "
        "Zero Claude calls — pure logic only."
    ),
)
def symptom_culprit(req: SymptomCulpritRequest) -> SymptomCulpritResponse:
    first_symptom = req.symptom_logs[0].symptom.strip()
    first_intensity = _normalise_intensity(req.symptom_logs[0].intensity)
    symptom_label = first_symptom if len(req.symptom_logs) == 1 else "Multiple"
    intensity_label = first_intensity if len(req.symptom_logs) == 1 else "Mixed"

    # ── No food logs provided ────────────────────────────────────────────────
    if not req.food_logs:
        return SymptomCulpritResponse(
            symptom          = symptom_label,
            intensity        = intensity_label,
            culprit_foods    = [],
            culprit_details  = [],
            foods_in_window  = 0,
            foods_scanned    = 0,
            message          = "No food logs provided. Cannot identify culprit foods.",
        )

    # ── Request-level cache (fast replay) ─────────────────────────────────
    culprit_cache_key = _request_cache_key(
        "recommend_symptom_culprit",
        req.food_logs,
        req.symptom_logs,
    )
    cached_payload = _endpoint_cache_get(culprit_cache_key)
    if cached_payload is not None:
        return SymptomCulpritResponse(**cached_payload)

    mongo_db = getattr(_state, "_mongo_db", None)
    expanded_logs: list[dict] = _expand_food_name_logs_batch(req.food_logs, mongo_db)

    # ── Step 1: collect candidates across all symptom windows ─────────────────
    foods_sorted: list[tuple[datetime, dict]] = []
    for fl in expanded_logs:
        ft = fl.get("logged_at")
        if ft is None:
            continue
        if ft.tzinfo is None:
            ft = ft.replace(tzinfo=timezone.utc)
        foods_sorted.append((ft, fl))
    foods_sorted.sort(key=lambda x: x[0])
    food_times = [t for t, _ in foods_sorted]

    candidates: list[dict] = []
    for sl in req.symptom_logs:
        symptom = sl.symptom.strip()
        sym_time = sl.logged_at
        if sym_time.tzinfo is None:
            sym_time = sym_time.replace(tzinfo=timezone.utc)
        win_min, win_max = _CULPRIT_WINDOW.get(symptom, _CULPRIT_DEFAULT_WINDOW)  # minutes

        # food_time satisfies: win_min <= (sym_time - food_time) <= win_max
        t_start = sym_time - timedelta(minutes=win_max)
        t_end = sym_time - timedelta(minutes=win_min)

        l = bisect_left(food_times, t_start)
        r = bisect_right(food_times, t_end)

        intensity = _normalise_intensity(sl.intensity)
        for i in range(l, r):
            food_time, fl = foods_sorted[i]
            delta_minutes = (sym_time - food_time).total_seconds() / 60.0
            if win_min <= delta_minutes <= win_max:
                original_name = fl.get("display_name") or fl.get("food_name", "Unknown food")
                candidates.append({
                    "symptom": symptom,
                    "intensity": intensity,
                    "window_min": win_min,
                    "window_max": win_max,
                    "usda_id": fl.get("usda_id", 0),
                    "food_name": original_name,
                    "original_food_name": original_name,
                    "weight_g": fl.get("weight_g", 0),
                    "logged_at": food_time,
                    "hours_before": round(delta_minutes / 60.0, 2),
                })

    foods_scanned = len(expanded_logs)
    unique_in_window = {(c["usda_id"], c["food_name"]) for c in candidates}
    foods_in_window = len(unique_in_window)

    if not candidates:
        # message references first symptom window for readability
        win_min, win_max = _CULPRIT_WINDOW.get(first_symptom, _CULPRIT_DEFAULT_WINDOW)
        win_h_min = int(win_min)
        win_h_max = int(win_max / 60)
        return SymptomCulpritResponse(
            symptom          = symptom_label,
            intensity        = intensity_label,
            culprit_foods    = [],
            culprit_details  = [],
            foods_in_window  = 0,
            foods_scanned    = foods_scanned,
            message          = (
                f"No food was eaten within the clinical digestion window "
                f"last {win_h_min} minutes-{win_h_max} hours before this {first_symptom}."
            ),
        )

    # ── Step 2: resolve USDA descriptions (search cache → MongoDB → API) ──────
    if not _state.usda_ready:
        raise HTTPException(503, f"USDA client unavailable: {_state.usda_error or 'unknown'}")

    name_cache: dict[int, str] = {}
    nutrient_cache: dict[int, Optional[dict]] = {}
    unique_uids = {c.get("usda_id", 0) for c in candidates}
    for uid in unique_uids:
        if uid and uid > 0:
            name_cache[uid] = _state.usda_client.get_description(uid)
            nutrient_cache[uid] = _state.usda_client.get_nutrients(uid)

    # ── Step 3: nutrient-risk + keyword-risk per candidate ────────────────────
    from app.services.food_symptom_predictor import (
        NutrientSnapshot, _nutrient_risk, _keyword_risk_score,
    )

    scored_raw: list[dict] = []
    for c in candidates:
        uid       = c["usda_id"]
        food_name = name_cache.get(uid, c["food_name"]) or "Unknown food"
        original_food_name = c.get("original_food_name", c["food_name"])
        weight_g  = c["weight_g"]
        symptom   = c["symptom"]
        sev_mult  = {"Mild": 0.9, "Moderate": 1.0, "Severe": 1.15}.get(c["intensity"], 1.0)

        # Fetch USDA nutrients (3-tier cache: in-process → MongoDB → API)
        usda_data = nutrient_cache.get(uid) if uid and uid > 0 else None
        if usda_data:
            scale = weight_g / 100.0
            def sv(k):
                v = usda_data.get(k)
                return round(float(v) * scale, 3) if v is not None else None
            nutrients = NutrientSnapshot(
                description  = food_name,
                calories     = sv("calories"),    protein  = sv("protein"),
                total_fat    = sv("total_fat"),   carbs    = sv("carbs"),
                sodium       = sv("sodium"),      sat_fat  = sv("sat_fat"),
                cholesterol  = sv("cholesterol"), sugar    = sv("sugar"),
                portion_g    = weight_g,
            )
            n_risk, risk_notes = _nutrient_risk(nutrients, symptom)
            k_risk             = _keyword_risk_score(food_name, symptom)
            combined           = round((n_risk * 0.70 + k_risk * 0.30) * sev_mult, 4)
        else:
            # No USDA data — keyword heuristic only
            nutrients  = NutrientSnapshot(description=food_name, portion_g=weight_g)
            n_risk     = 0.0
            risk_notes = []
            k_risk     = _keyword_risk_score(food_name, symptom)
            combined   = round(k_risk * sev_mult, 4)

        scored_raw.append({
            "usda_id": uid,
            "food_name": food_name,
            "original_food_name": original_food_name,
            "weight_g": weight_g,
            "hours_before": c["hours_before"],
            "nutrient_risk": round(n_risk, 4),
            "keyword_risk": round(k_risk, 4),
            "combined_risk": combined,
            "risk_nutrients": risk_notes,
        })

    # ── Step 4: aggregate across multiple symptom events by food ──────────────
    merged: dict[tuple[int, str], dict] = {}
    for r in scored_raw:
        key = (r["usda_id"], r["food_name"])
        if key not in merged:
            merged[key] = {
                "usda_id": r["usda_id"],
                "food_name": r["food_name"],
                "original_food_name": r.get("original_food_name", r["food_name"]),
                "weight_g": r["weight_g"],
                "hours_before": r["hours_before"],
                "nutrient_risk_sum": 0.0,
                "keyword_risk_sum": 0.0,
                "combined_risk_sum": 0.0,
                "count": 0,
                "risk_nutrients": set(),
            }
        m = merged[key]
        m["weight_g"] = max(m["weight_g"], r["weight_g"])
        m["hours_before"] = min(m["hours_before"], r["hours_before"])
        m["nutrient_risk_sum"] += r["nutrient_risk"]
        m["keyword_risk_sum"] += r["keyword_risk"]
        m["combined_risk_sum"] += r["combined_risk"]
        m["count"] += 1
        m["risk_nutrients"].update(r["risk_nutrients"])

    scored: list[CulpritFoodDetail] = []
    original_names_map: dict[str, str] = {}  # Map USDA name -> original name
    for m in merged.values():
        cnt = max(1, m["count"])
        combined = round(m["combined_risk_sum"] / cnt, 4)
        scored.append(CulpritFoodDetail(
            usda_id       = m["usda_id"],
            food_name     = m["food_name"],
            weight_g      = m["weight_g"],
            hours_before  = m["hours_before"],
            nutrient_risk = round(m["nutrient_risk_sum"] / cnt, 4),
            keyword_risk  = round(m["keyword_risk_sum"] / cnt, 4),
            combined_risk = combined,
            risk_level    = _risk_level_label(combined),
            risk_nutrients= sorted(m["risk_nutrients"]),
        ))
        # Track original food name for message generation
        original_names_map[m["food_name"]] = m.get("original_food_name", m["food_name"])

    scored.sort(key=lambda x: x.combined_risk, reverse=True)

    culprit_ids = [d.usda_id for d in scored]

    # Use original food names in message, not normalized USDA names
    original_names = [original_names_map.get(d.food_name, d.food_name) for d in scored]
    associated = _natural_join(list(dict.fromkeys(original_names)))
    message = f"{associated} is associated with {symptom.lower()}."

    response_payload = {
        "symptom": symptom_label,
        "intensity": intensity_label,
        "culprit_foods": culprit_ids,
        "culprit_details": scored,
        "foods_in_window": foods_in_window,
        "foods_scanned": foods_scanned,
        "message": message,
    }
    _endpoint_cache_set(culprit_cache_key, response_payload)
    return SymptomCulpritResponse(**response_payload)

# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT — POST /recommend/food_note
# ─────────────────────────────────────────────────────────────────────────────

_FOOD_NOTE_NO_SYMPTOMS_SYSTEM = (
    "You are a concise gut-health coach. "
    "Write exactly ONE sentence of 8-10 words warning a user about a food "
    "they eat frequently but have no symptom history for yet. "
    "Always mention the food name and its likely gut symptom by name. "
    "No markdown, no preamble. Return only the sentence."
)


class FoodNoteLogItem(BaseModel):
    food_name: str      = Field(..., min_length=1, max_length=200,
                                description="Food name as typed by the user")
    weight_g:  float    = Field(..., gt=0)
    logged_at: datetime


class FoodNoteRequest(BaseModel):
    food_logs:    List[FoodNoteLogItem]   = Field(
        default_factory=list,
        description="Last 3 months of food logs with food_name (not usda_id)",
    )
    symptom_logs: List[SymptomLogInput]  = Field(
        default_factory=list,
        description="Symptom logs. Empty = user has not logged any symptoms yet.",
    )
    target_food:  str                    = Field(
        ..., min_length=1, max_length=200,
        description="The food name to generate a note about",
    )


class FoodNoteResponse(BaseModel):
    target_food: str
    case:        str    # "with_symptoms" | "no_symptoms" | "no_logs"
    severity:    str    # "Low" | "Medium" | "High" | "Early Signal - Log more to confirm"
    note:        str
    cached:      bool


def _food_name_key(name: str) -> str:
    """Normalised cache key for a food name string."""
    return hashlib.sha256(" ".join(name.lower().split()).encode()).hexdigest()


def _compute_food_note_severity(top_sym: str, x: int, pct: float) -> str:
    """
    Compute severity label for /recommend/food_note case 1.

    Rules (applied in order):
      1. Fatigue symptom        → always "Low"
      2. x < 4 occurrences     → "Early Signal - Log more to confirm"
      3. pct < 40%             → "Low"
      4. 40% <= pct < 70%      → "Medium"
      5. pct >= 70%            → "High"
    """
    if top_sym.lower() == "fatigue":
        return "Low"
    if x < 4:
        return "Early Signal - Log more to confirm"
    if pct < 40.0:
        return "Low"
    if pct < 70.0:
        return "Medium"
    return "High"


def _resolve_food_name_to_usda(
    food_name: str,
    mongo_db,
) -> tuple[Optional[int], Optional[str]]:
    """
    food_name → (usda_id, usda_description).
    Cache order: MongoDB food_name_usda_cache → USDA search API.
    Returns (None, None) if nothing found.
    """
    name_key = _food_name_key(food_name)

    # 1. MongoDB food_name_usda_cache
    if mongo_db is not None:
        try:
            cached = mongo_db.get_food_name_usda(name_key)
            if cached:
                return cached["usda_id"], cached["usda_description"]
        except Exception as exc:
            log.warning(f"food_name_usda_cache read failed: {exc}")

    # 2. USDA search — top_k=3, then pick the match whose description most
    #    closely matches the user's food name (shortest description length
    #    is a reliable proxy for "plain" food vs processed variant).
    #    E.g. "Rice" → prefer "Rice, white, long-grain, cooked" over "Rice crackers"
    if not _state.usda_ready:
        return None, None

    matches = _state.usda_client.search(food_name, top_k=3)
    if not matches:
        return None, None

    # Score each candidate: prefer descriptions where the query appears as a
    # standalone word (not part of a compound like "Rice crackers").
    food_name_lower = food_name.lower().strip()

    def _match_score(desc: str) -> tuple:
        dl = desc.lower()
        words = dl.replace(",", " ").split()
        # Exact word match in description is best
        exact = food_name_lower in words
        # Shorter description = less processed / more generic
        return (not exact, len(desc))

    best = min(matches, key=lambda m: _match_score(m["usda_description"]))
    usda_id   = best["usda_id"]
    usda_desc = best["usda_description"]

    if mongo_db is not None:
        try:
            mongo_db.set_food_name_usda(name_key, usda_id, usda_desc)
        except Exception as exc:
            log.warning(f"food_name_usda_cache write failed: {exc}")

    return usda_id, usda_desc


@router.post(
    "/recommend/food_note",
    response_model=FoodNoteResponse,
    summary="Generate a personalised note about a target food based on 3-month food + symptom logs",
    description=(
        "Three cases handled:\n"
        "1. food_logs + symptom_logs → temporal analysis, count how often target_food "
        "preceded symptoms, return factual note. Zero Claude calls.\n"
        "2. food_logs but no symptom_logs → USDA category + nutrient risk → "
        "Claude Haiku 15-18 word warning. Cached by food+frequency.\n"
        "3. No food_logs → static response, no Claude, no USDA.\n"
        "All food_name → usda_id resolutions are cached in MongoDB permanently."
    ),
)
def recommend_food_note(req: FoodNoteRequest) -> FoodNoteResponse:

    if _MOCK_MODE:
        return FoodNoteResponse(
            target_food = "chicken",
            case        = "with_symptoms",
            severity    = "Low",
            note        = "Maybe 'chicken' triggered Heartburn about 2 times in the last 30 days.",
            cached      = False,
        )

    mongo_db   = getattr(_state, "_mongo_db", None)
    target     = req.target_food.strip()
    target_low = target.lower()

    # ── CASE 3: no food logs at all ──────────────────────────────────────────
    if not req.food_logs:
        return FoodNoteResponse(
            target_food = target,
            case        = "no_logs",
            severity    = "Early Signal - Log more to confirm",
            note        = f"Not enough logs to analyse '{target}' yet.",
            cached      = False,
        )

    # ── Request-level cache (fast replay) ─────────────────────────────────
    endpoint_cache_key = _request_cache_key(
        "recommend_food_note|" + _light_normalise_text(target),
        req.food_logs,
        req.symptom_logs,
    )
    cached_payload = _endpoint_cache_get(endpoint_cache_key)
    if cached_payload is not None:
        return FoodNoteResponse(**cached_payload)

    # Fast early return: no symptom logs => we don't need USDA resolution.
    if not req.symptom_logs:
        payload = {
            "target_food": target,
            "case": "no_logs",
            "severity": "Early Signal - Log more to confirm",
            "note": f"Not enough symptom logs to analyse '{target}' yet.",
            "cached": False,
        }
        _endpoint_cache_set(endpoint_cache_key, payload)
        return FoodNoteResponse(**payload)

    # ── Resolve target_food → USDA (database first, then USDA API) ───────────
    target_usda_id, target_usda_desc = _resolve_food_name_to_usda(target, mongo_db)

    # ── Pre-filter only food logs matching the target substring (fast) ──────
    target_food_times: list[datetime] = []
    target_count: int = 0
    for fl in req.food_logs:
        fn_low = fl.food_name.lower()
        if target_low in fn_low or fn_low in target_low:
            target_count += 1
            ft = fl.logged_at
            if ft.tzinfo is None:
                ft = ft.replace(tzinfo=timezone.utc)
            target_food_times.append(ft)

    # ── Date range from first to last food log entry ──────────────────────────
    timestamps  = sorted(fl.logged_at for fl in req.food_logs)
    date_start  = timestamps[0]
    date_end    = timestamps[-1]
    delta_days  = max(1, (date_end - date_start).days)
    days_label  = f"{delta_days} day{'s' if delta_days != 1 else ''}"

    # ── CASE 1: food_logs + symptom_logs present ──────────────────────────────

    # Temporal window: which symptom events had target_food eaten before them?
    # Track per-symptom: trigger count AND the actual delta minutes for avg time.
    from app.services.culprit_food_finder import _DIGESTION_WINDOW, _DEFAULT_WINDOW

    trigger_count:    int              = 0
    matched_symptoms: dict[str, int]  = {}
    delta_minutes_list: list[float]   = []   # collect deltas to compute avg time

    for sl in req.symptom_logs:
        symptom  = sl.symptom.strip()
        sym_time = sl.logged_at
        if sym_time.tzinfo is None:
            sym_time = sym_time.replace(tzinfo=timezone.utc)
        win_min, win_max = _DIGESTION_WINDOW.get(symptom, _DEFAULT_WINDOW)

        for food_time in target_food_times:
            delta_min = (sym_time - food_time).total_seconds() / 60.0
            if win_min <= delta_min <= win_max:
                trigger_count += 1
                matched_symptoms[symptom] = matched_symptoms.get(symptom, 0) + 1
                delta_minutes_list.append(delta_min)
                break  # count once per symptom event

    # Top triggered symptom
    top_sym = (
        max(matched_symptoms, key=lambda k: matched_symptoms[k])
        if matched_symptoms else req.symptom_logs[0].symptom
    )

    # X = trigger_count, Y = target_count (total times target food appears in logs)
    x = trigger_count
    y = target_count
    pct = round((x / y * 100) if y > 0 else 0.0, 1)

    # Average time from eating target food to symptom
    if delta_minutes_list:
        avg_min = sum(delta_minutes_list) / len(delta_minutes_list)
        if avg_min >= 60:
            avg_time_str = f"{round(avg_min / 60, 1)} hour{'s' if round(avg_min/60,1) != 1.0 else ''}"
        else:
            avg_time_str = f"{round(avg_min)} minutes"
    else:
        avg_time_str = None

    # Build cache key
    days_bucket   = delta_days // 7
    sym_sig       = "|".join(sorted(matched_symptoms.keys()))
    note_key_raw  = f"with_symptoms|{target_usda_id or target_low}|{sym_sig}|{x}|{y}|d={days_bucket}"
    note_cache_key = hashlib.sha256(note_key_raw.encode()).hexdigest()

    if mongo_db is not None:
        try:
            cached_note = mongo_db.get_food_note(note_cache_key)
            if cached_note:
                payload = {
                    "target_food": target,
                    "case": "with_symptoms",
                    "severity": _compute_food_note_severity(top_sym, x, pct),
                    "note": cached_note,
                    "cached": True,
                }
                _endpoint_cache_set(endpoint_cache_key, payload)
                return FoodNoteResponse(**payload)
        except Exception as exc:
            log.warning(f"food_note cache read failed (case1): {exc}")

    # Build deterministic note — zero Claude
    if x == 0:
        note = (
            f"'{target}' was not linked to any symptoms in {days_label}."
        )
    elif x < 4:
        note = (
            f"Early signal: '{target}' appeared before {top_sym} {x} out of {y} times "
            f"({pct}%). Log more meals and symptoms to confirm this pattern."
        )
    else:
        time_part = f", within {avg_time_str}" if avg_time_str else ""
        note = (
            f"'{target}' was associated with {top_sym} {x} out of {y} times "
            f"({pct}%){time_part} in the last {days_label}."
        )

    if mongo_db is not None:
        try:
            mongo_db.set_food_note(note_cache_key, note)
        except Exception as exc:
            log.warning(f"food_note cache write failed (case1): {exc}")

    payload = {
        "target_food": target,
        "case": "with_symptoms",
        "severity": _compute_food_note_severity(top_sym, x, pct),
        "note": note,
        "cached": False,
    }
    _endpoint_cache_set(endpoint_cache_key, payload)
    return FoodNoteResponse(**payload)

