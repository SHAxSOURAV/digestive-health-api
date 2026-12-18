from __future__ import annotations

from datetime import datetime, timezone

from app.core.text_context_parser import utc_now_iso
from app.scoring.scorer import Concern, DigestiveResult, Recommendation, ScoreBreakdown


# ─────────────────────────────────────────────────────────────────────────────
# MOCK MODE — one fake-data function per endpoint (activated by MOCK_MODE=true)
# ─────────────────────────────────────────────────────────────────────────────

def _mk_mock_score():
    from app.scoring.scorer import ScoreBreakdown, Concern, Recommendation, DigestiveResult
    return DigestiveResult(
        score=72, grade="Good",
        tagline="[MOCK] Minor improvements in diet or lifestyle could make a real difference.",
        breakdown=ScoreBreakdown(base_score=100, age_penalty=4, sleep_penalty=6,
                                  weight_penalty=0, gender_penalty=3, food_penalty=5,
                                  symptom_penalty=6, compound_penalty=4, final_score=72),
        concerns=[Concern(category="lifestyle",
                           description="[MOCK] Sample gut-health concern for demo purposes.")],
        recommendations=[Recommendation(priority=1,
                                         advice="[MOCK] Stay hydrated: 2–2.5 L water per day.")],
    )


def _mk_mock_log_food(req):
    from app.main import FoodLogResponse, FoodLogItem  # forward-ref; use local names below
    return {
        "updated_score":    max(40, min(99, req.current_score + 3)),
        "food_score":       85,  # 85/100 (good)
        "food_detected":    2,
        "logged_at":        utc_now_iso(),
        "normalised_names": ["Chicken", "Rice"],
        "results": [
            {"normalised_name": "Chicken", "usda_id": 171477, "weight_g": 150.0},
            {"normalised_name": "Rice",    "usda_id": 169704, "weight_g": 200.0},
        ],
        "meal_type": req.meal_type,
    }


def _mk_mock_log_symptom(req):
    deduped = list(dict.fromkeys(req.symptoms))
    return {
        "updated_score":     max(0, min(100, req.current_score - 8)),
        "detected_symptoms": deduped,
        "logged_at":         utc_now_iso(),
    }


def _mk_mock_food_parse(req):
    return {
        "Food_detected":    2,
        "Logged_at":        utc_now_iso(),
        "normalised_names": ["Chicken", "Broccoli"],
        "results": [
            {"normalised_name": "Chicken",  "usda_id": 171477, "weight_g": 150.0},
            {"normalised_name": "Broccoli", "usda_id": 169967, "weight_g": 100.0},
        ],
        "meal_type":    "Lunch",
        "food_score":   88,  # 88/100 (good)
        "score_impact": 3  if req.current_score is not None else None,
        "updated_score": max(40, min(99, (req.current_score or 70) + 3))
                         if req.current_score is not None else None,
    }


def _mk_mock_food_lookup(req):
    items = []
    for item in req.usda_ids:
        items.append({
            "usda_id":         item.usda_id,
            "normalised_name": f"MOCK Food #{item.usda_id}",
            "weight_g":        item.weight_g,
            "calories":        round(item.weight_g * 1.5, 2),
            "carbohydrate":    round(item.weight_g * 0.3, 2),
            "protein":         round(item.weight_g * 0.2, 2),
            "fat":             round(item.weight_g * 0.1, 2),
        })
    total_w = round(sum(i["weight_g"] for i in items), 1)
    return {
        "food_detected":         len(items),
        "foods_macros":          items,
        "total_calories":        round(sum(i["calories"]     or 0 for i in items), 4),
        "total_carb":            round(sum(i["carbohydrate"] or 0 for i in items), 4),
        "total_protein":         round(sum(i["protein"]      or 0 for i in items), 4),
        "total_fat":             round(sum(i["fat"]          or 0 for i in items), 4),
        "total_normalised_name": " + ".join(f"MOCK Food #{i['usda_id']}" for i in items)
                                  + f" — {total_w} g",
        "total_weight_g":        total_w,
    }


def _mk_mock_food_tags(req):
    return {
        "foods_analysed":    len(req.usda_ids),
        "categorised_count": len(req.usda_ids),
        "top_categories": [
            {"category": "Poultry Products",     "food_count": 3,
             "insight": "[MOCK] Lean protein, generally gut-friendly", "severity": "Low"},
            {"category": "Cereal Grains",        "food_count": 2,
             "insight": "[MOCK] Moderate fibre, watch portion size",   "severity": "Low"},
            {"category": "Vegetables and Products","food_count": 2,
             "insight": "[MOCK] High fibre supports gut microbiome",   "severity": "Low"},
        ],
    }


def _mk_mock_risky_food(req):
    return {
        "predictions":              {"Bloating": ["MOCK Food A"], "Heartburn": ["MOCK Food B"]},
        "food_logs_processed":      len(req.food_logs),
        "symptom_logs_processed":   len(req.symptom_logs),
        "composite_meals_detected": 1,
        "evaluated_at":             datetime.now(timezone.utc).isoformat(),
    }


def _mk_mock_safe_food(req):
    return {
        "safe_foods": [
            "[MOCK] Plain steamed rice",
            "[MOCK] Boiled chicken breast",
            "[MOCK] Banana",
            "[MOCK] Plain oatmeal",
            "[MOCK] Boiled sweet potato",
        ][:req.n],
        "foods_analysed":           len(req.food_logs),
        "composite_meals_detected": 0,
        "symptoms_considered":      len(req.symptom_logs),
        "source_note": "[MOCK] Fake recommendations — enable real mode by removing MOCK_MODE=true.",
    }


def _mk_mock_triggers_food(req):
    return {
        "symptom_name":  req.symptom_name,
        "trigger_foods": req.food_name,
        "insight":       f"[MOCK] {', '.join(req.food_name[:2])} commonly aggravate {req.symptom_name} in sensitive individuals.",
    }


def _mk_mock_feedback(req):
    return {
        "user_id":                req.user_id,
        "usda_id":                req.usda_id,
        "symptom":                req.symptom,
        "confirmed":              req.confirmed,
        "updated_prior":          0.70 if req.confirmed else 0.30,
        "prior_observations":     5,
        "prior_confirmations":    3 if req.confirmed else 1,
        "prior_confidence":       0.55,
        "personalisation_weight": 0.40,
        "message":                "[MOCK] Feedback recorded successfully.",
    }


def _mk_mock_forecast(req):
    return {
        "user_id":              req.user_id,
        "proposed_foods_count": len(req.proposed_foods),
        "food_logs_used":       10,
        "symptom_logs_used":    5,
        "personalised":         False,
        "personalisation_weight": 0.20,
        "high_risk_symptoms":   ["Bloating"],
        "medium_risk_symptoms": ["Gas"],
        "forecasts": [
            {
                "symptom": "Bloating", "risk_score": 0.62, "risk_level": "High",
                "risk_pct": "62%", "top_trigger_food": "MOCK Food",
                "top_trigger_usda_id": req.proposed_foods[0].usda_id,
                "top_trigger_score": 0.62, "top_risk_nutrients": ["sodium", "fat"],
                "per_food_scores": [], "personalised": False,
                "explanation": "[MOCK] HIGH risk of Bloating (62%).",
            },
            {
                "symptom": "Gas", "risk_score": 0.42, "risk_level": "Medium",
                "risk_pct": "42%", "top_trigger_food": "MOCK Food",
                "top_trigger_usda_id": req.proposed_foods[0].usda_id,
                "top_trigger_score": 0.42, "top_risk_nutrients": ["fiber"],
                "per_food_scores": [], "personalised": False,
                "explanation": "[MOCK] MODERATE risk of Gas (42%).",
            },
        ],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


def _mk_mock_culprit(req):
    return {
        "total_foods":    len(req.food_logs),
        "total_symptoms": len(req.symptom_logs),
        "culprit_foods": [
            {
                "usda_id": req.food_logs[0].usda_id if req.food_logs else 0,
                "food_name": "[MOCK] Food A", "score": 0.75,
                "confidence": "High", "occurrence_count": 3,
                "linked_symptoms": ["Bloating", "Gas"], "top_symptom": "Bloating",
            },
        ],
        "summary": "[MOCK] 1 culprit food identified in demo mode.",
    }


def _mk_mock_learning_summary(user_id):
    return {
        "user_id": user_id, "total_food_logs": 42, "total_symptom_logs": 12,
        "total_log_entries": 54, "personalisation_weight": 0.45, "model_weight": 0.55,
        "personalisation_stage": "[MOCK] Learning — personal patterns emerging",
        "learned_pairs": 3,
        "top_sensitivities": [
            {
                "food_symptom_pair": "Dairy → Bloating",
                "causation_probability": 0.78, "observations": 8,
                "confirmations": 6, "confidence": 0.70,
                "last_updated": utc_now_iso(),
            },
        ],
        "learning_message": "[MOCK] 3 food→symptom patterns identified.",
    }


def _mk_mock_dashboard(user_id):
    return {
        "user_id": user_id, "name": "Demo User", "current_score": 72, "grade": "Good",
        "food_logs_this_week": 14, "symptom_logs_this_week": 3,
        "unique_foods_eaten": ["Chicken", "Rice", "Broccoli", "Banana"],
        "symptom_frequency": {"Bloating": 2, "Gas": 1},
        "score_history": [
            {"date": "2026-04-07", "score": 68, "event": "food"},
            {"date": "2026-04-10", "score": 72, "event": "food"},
        ],
        "personalisation_weight": 0.45,
        "personalisation_stage": "[MOCK] Learning — personal patterns emerging",
        "top_sensitivities": [
            {"pair": "Dairy → Bloating", "probability": 0.78, "observations": 8},
        ],
    }


def _mk_mock_db_health():
    return {
        "status":   "mock",
        "note":     "MOCK_MODE=true — no real database connection. Remove MOCK_MODE to connect.",
        "database": "gut_health_mock",
        "collections": {
            "users": 3, "food_logs": 84, "symptom_logs": 36,
            "user_memories": 3, "score_history": 12, "usda_cache": 150,
        },
        "users": [
            {"user_id": "user_anika",  "name": "Anika Rahman",   "score": 74, "grade": "Good"},
            {"user_id": "user_rafiul", "name": "Rafiul Islam",    "score": 61, "grade": "Fair"},
            {"user_id": "user_sadia",  "name": "Sadia Hossain",   "score": 55, "grade": "Fair"},
        ],
    }


def _mk_mock_barcode(req):
    return {
        "barcode": req.code.strip(),
        "product_name": f"[MOCK] Product for barcode {req.code.strip()}",
        "quantity": "250g",
    }



__all__ = ['_mk_mock_score', '_mk_mock_log_food', '_mk_mock_log_symptom', '_mk_mock_food_parse', '_mk_mock_food_lookup', '_mk_mock_food_tags', '_mk_mock_risky_food', '_mk_mock_safe_food', '_mk_mock_triggers_food', '_mk_mock_feedback', '_mk_mock_forecast', '_mk_mock_culprit', '_mk_mock_learning_summary', '_mk_mock_dashboard', '_mk_mock_db_health', '_mk_mock_barcode']
