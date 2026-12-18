from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field

from app.core.state import _state, log
from app.core.text_context_parser import utc_now_iso


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _grade(score: int) -> str:
    if   score >= 85: return "Excellent"
    elif score >= 70: return "Good"
    elif score >= 50: return "Fair"
    elif score >= 30: return "Poor"
    else:             return "Critical"

def _grade_summary(score: int) -> str:
    if   score >= 85: return "Gut health is in great shape."
    elif score >= 70: return "Minor improvements could help further."
    elif score >= 50: return "Several areas need attention."
    elif score >= 30: return "Significant digestive stress detected."
    else:             return "Please consult a healthcare professional."




_VALID_MEAL_TYPES = {"Breakfast", "Lunch", "Dinner", "Snack"}
_SCORE_FLOOR      = 0
_SCORE_CEIL       = 100
_SCORE_BLEND_ALPHA = 0.70


def _blend_with_meal_quality(current_score: int, meal_quality: int) -> int:
    blended = round(
        _SCORE_BLEND_ALPHA * current_score + (1.0 - _SCORE_BLEND_ALPHA) * meal_quality
    )
    return max(_SCORE_FLOOR, min(_SCORE_CEIL, blended))


def _light_normalise_text(text: str) -> str:
    norm = text.lower().strip()
    norm = re.sub(r"[^\w\s]", " ", norm)
    norm = re.sub(r"\b(had\s+eaten|had\s+eat|ate)\b", "eat", norm)
    norm = re.sub(r"\bfried\b", "fry", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 6 — GET /food/lookup/{usda_id}
# ─────────────────────────────────────────────────────────────────────────────

def _sf(v) -> Optional[float]:
    """Safe-float: coerce to float or return None."""
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 8 — POST /predict/food-symptom
# ─────────────────────────────────────────────────────────────────────────────

class FoodLogInput(BaseModel):
    usda_id:   int
    weight_g:  float = Field(..., gt=0)
    logged_at: datetime
 
 
class SymptomLogInput(BaseModel):
    symptom:   str
    intensity: str   # Mild | Moderate | Severe  (normalised before use)
    logged_at: datetime
 
 
# ── Shared helper: usda_id → short display name ───────────────────────────────
 
def _usda_id_to_short_name(usda_id: int) -> str:
    """
    Memory cache → MongoDB → USDA API (in that order).
    Returns first comma-segment of the USDA description, e.g.:
        "Chicken, broiler, breast, cooked" → "Chicken"
    """
    if _state.usda_client is None:
        return f"Food #{usda_id}"
    full = _state.usda_client.get_description(usda_id)
    return full.split(",")[0].strip()
 
 
# ── Shared helper: build food_logs_named list from request ────────────────────
 
def _resolve_food_logs(food_logs: list[FoodLogInput]) -> list[dict]:
    """
    Convert a list of FoodLogInput (with usda_id) to the named format
    expected by predict_causation_by_time and recommend_safe_from_logs.
    Builds a usda_id name-cache to avoid duplicate lookups.
    """
    name_cache: dict[int, str] = {}
    for fl in food_logs:
        if fl.usda_id not in name_cache:
            name_cache[fl.usda_id] = _usda_id_to_short_name(fl.usda_id)
 
    return [
        {
            "food_name": name_cache[fl.usda_id],
            "usda_id":   fl.usda_id,          # required by nutrient danger scoring
            "weight_g":  fl.weight_g,
            "logged_at": fl.logged_at,
        }
        for fl in food_logs
    ]


class FoodNameLogInput(BaseModel):
    food_name: str = Field(..., min_length=1, max_length=300)
    weight_g: float = Field(..., gt=0)
    logged_at: datetime


def _clean_food_label(name: str) -> str:
    base = " ".join(name.strip().split())
    if not base:
        return "Unknown food"
    return base[0].upper() + base[1:]


def _natural_join(items: list[str]) -> str:
    parts = [p for p in items if p]
    if not parts:
        return "No food"
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return f"{', '.join(parts[:-1])}, and {parts[-1]}"


_FAST_ENDPOINT_CACHE_TTL_SEC = 300
_FAST_ENDPOINT_CACHE: dict[str, tuple[float, dict]] = {}


def _endpoint_cache_get(key: str) -> Optional[dict]:
    hit = _FAST_ENDPOINT_CACHE.get(key)
    if not hit:
        return None
    expires_at, payload = hit
    if time.time() > expires_at:
        _FAST_ENDPOINT_CACHE.pop(key, None)
        return None
    return payload


def _endpoint_cache_set(key: str, payload: dict) -> None:
    _FAST_ENDPOINT_CACHE[key] = (time.time() + _FAST_ENDPOINT_CACHE_TTL_SEC, payload)


def _request_cache_key(
    endpoint: str,
    food_logs: list,
    symptom_logs: list,
    n: Optional[int] = None,
) -> str:
    compact = {
        "endpoint": endpoint,
        "n": n,
        "food_logs": [
            {
                "food_name": _light_normalise_text(getattr(f, "food_name", "")),
                "weight_g": round(float(getattr(f, "weight_g", 0)), 2),
                "logged_at": getattr(f, "logged_at").isoformat(),
            }
            for f in food_logs
        ],
        "symptom_logs": [
            {
                "symptom": getattr(s, "symptom", ""),
                "intensity": _normalise_intensity(getattr(s, "intensity", "")),
                "logged_at": getattr(s, "logged_at").isoformat(),
            }
            for s in symptom_logs
        ],
    }
    blob = json.dumps(compact, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _looks_like_sentence_meal_text(name: str) -> bool:
    txt = _light_normalise_text(name)
    words = txt.split()
    if len(words) < 5:
        return False
    markers = {"had", "eat", "with", "and", "for", "breakfast", "lunch", "dinner", "snack"}
    return any(m in words for m in markers)


def _expand_food_name_log(fl: FoodNameLogInput, mongo_db) -> list[dict]:
    """
    Accept either plain food names or sentence-style meal text.
    Expands sentence input via existing parser and resolves each food to USDA ids.
    """
    if _state.usda_ready and _state.text_to_usda is not None and _looks_like_sentence_meal_text(fl.food_name):
        try:
            parsed = _state.text_to_usda(fl.food_name)
            if parsed:
                per_weight = fl.weight_g / max(1, len(parsed))
                expanded: list[dict] = []
                for item in parsed:
                    clean = _clean_food_label(item.get("raw_food") or item.get("normalised_name") or fl.food_name)
                    expanded.append({
                        "food_name": clean,
                        "usda_id": int(item.get("usda_id", 0)),
                        "weight_g": per_weight,
                        "logged_at": fl.logged_at,
                        "display_name": clean,
                    })
                return expanded
        except Exception as exc:
            log.warning(f"food_name sentence parse fallback for '{fl.food_name}': {exc}")

    from app.routers.recommend_analysis_routes import _resolve_food_name_to_usda

    usda_id, _ = _resolve_food_name_to_usda(fl.food_name, mongo_db)
    clean = _clean_food_label(fl.food_name)
    return [{
        "food_name": clean,
        "usda_id": usda_id or 0,
        "weight_g": fl.weight_g,
        "logged_at": fl.logged_at,
        "display_name": clean,
    }]


def _expand_food_name_logs_batch(food_logs: list[FoodNameLogInput], mongo_db) -> list[dict]:
    """
    Fast path:
    - Resolve unique simple food names once (in parallel).
    - Parse sentence-style logs only when needed.
    """
    if not food_logs:
        return []

    simple_keys: dict[str, str] = {}
    sentence_logs: list[FoodNameLogInput] = []
    for fl in food_logs:
        raw = " ".join(fl.food_name.split())
        if _looks_like_sentence_meal_text(raw):
            sentence_logs.append(fl)
        else:
            key = _light_normalise_text(raw)
            if key and key not in simple_keys:
                simple_keys[key] = raw

    resolved_simple: dict[str, tuple[int, str]] = {}
    if simple_keys:
        def _resolve_one(item: tuple[str, str]) -> tuple[str, tuple[int, str]]:
            from app.routers.recommend_analysis_routes import _resolve_food_name_to_usda

            key, raw = item
            usda_id, _ = _resolve_food_name_to_usda(raw, mongo_db)
            clean = _clean_food_label(raw)
            return key, (usda_id or 0, clean)

        with ThreadPoolExecutor(max_workers=min(8, max(2, len(simple_keys)))) as ex:
            for key, value in ex.map(_resolve_one, simple_keys.items()):
                resolved_simple[key] = value

    expanded: list[dict] = []
    for fl in food_logs:
        key = _light_normalise_text(fl.food_name)
        if _looks_like_sentence_meal_text(fl.food_name):
            expanded.extend(_expand_food_name_log(fl, mongo_db))
            continue
        usda_id, clean = resolved_simple.get(key, (0, _clean_food_label(fl.food_name)))
        expanded.append({
            "food_name": clean,
            "usda_id": usda_id,
            "weight_g": fl.weight_g,
            "logged_at": fl.logged_at,
            "display_name": clean,
        })
    return expanded
 
 
# ── Shared helper: normalise intensity case ───────────────────────────────────
 
_INTENSITY_NORMALISE = {v.lower(): v for v in ("Mild", "Moderate", "Severe")}
 
def _normalise_intensity(raw: str) -> str:
    """'mild' → 'Mild', 'MODERATE' → 'Moderate', 'high' → kept as-is."""
    return _INTENSITY_NORMALISE.get(raw.lower(), raw)
 
