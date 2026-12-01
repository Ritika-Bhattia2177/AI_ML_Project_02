"""Independent UCI credit-default inference, scoring, and local sensitivity."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sqlalchemy.orm import Session

from ..config import BACKEND_DIR
from ..models import CreditRiskPrediction

MODEL_DIR = BACKEND_DIR / "ml/models/credit_risk_uci_20261126"
RISK_CONFIG = BACKEND_DIR / "ml/reports/credit_risk/risk_thresholds.json"
DEFAULT_THRESHOLDS = {"low_max": 0.10, "medium_max": 0.25, "high_max": 0.50}
PAY = [f"PAY_{i}" for i in (0, 2, 3, 4, 5, 6)]


def load_credit_bundle() -> dict[str, Any]:
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    pipeline = joblib.load(MODEL_DIR / "selected_pipeline.joblib")
    config = json.loads(RISK_CONFIG.read_text()) if RISK_CONFIG.exists() else {"thresholds": DEFAULT_THRESHOLDS}
    return {"metadata": metadata, "pipeline": pipeline, "thresholds": config["thresholds"]}


def risk_category(probability: float, thresholds: dict[str, float]) -> str:
    if probability <= thresholds["low_max"]:
        return "Low Risk"
    if probability <= thresholds["medium_max"]:
        return "Moderate Risk"
    if probability <= thresholds["high_max"]:
        return "High Risk"
    return "Very High Risk"


def _feature_frame(profile: dict[str, Any]) -> pd.DataFrame:
    data = {k: v for k, v in profile.items() if k != "ID"}
    data["EDUCATION"] = 4 if data["EDUCATION"] in (0, 5, 6) else data["EDUCATION"]
    data["MARRIAGE"] = 3 if data["MARRIAGE"] == 0 else data["MARRIAGE"]
    bills = [f"BILL_AMT{i}" for i in range(1, 7)]
    payments = [f"PAY_AMT{i}" for i in range(1, 7)]
    data["mean_bill_6m"] = sum(data[k] for k in bills) / 6
    data["mean_payment_6m"] = sum(data[k] for k in payments) / 6
    data["max_recent_delay"] = max(max(0, data[k]) for k in PAY)
    data["any_recent_delay"] = int(any(data[k] > 0 for k in PAY))
    for c in ("SEX", "EDUCATION", "MARRIAGE"):
        data[c] = str(data[c])
    return pd.DataFrame([data])


def predict_credit(profile: dict[str, Any], bundle: dict[str, Any], session: Session | None = None) -> dict[str, Any]:
    frame = _feature_frame(profile)
    model = bundle["pipeline"]
    probability = float(model.predict_proba(frame)[0, 1])
    category = risk_category(probability, bundle["thresholds"])
    # For each input, replace only that feature with a training reference value
    # and report the probability change. This is local sensitivity, not causation.
    reference = json.loads((MODEL_DIR / "reference_profile.json").read_text())
    base = frame.iloc[0].to_dict()
    effects = []
    for feature in bundle["metadata"]["feature_columns"]:
        altered = dict(base)
        altered[feature] = reference[feature]
        changed = float(model.predict_proba(pd.DataFrame([altered]))[0, 1])
        effects.append({"feature": feature, "value": str(profile.get(feature, "engineered")),
                        "probability_sensitivity": probability - changed})
    effects.sort(key=lambda item: abs(item["probability_sensitivity"]), reverse=True)
    result = {"default_probability": probability, "predicted_default": probability >= 0.5,
              "applicant_id": str(profile["ID"]) if profile.get("ID") not in (None, "") else None,
              "risk_category": category, "risk_thresholds": bundle["thresholds"],
              "key_risk_drivers": effects[:5], "explanation_note":
              "Drivers show local model sensitivity when one input is replaced by a training reference; they are not causal explanations.",
              "model_run_id": "credit_risk_uci_20261126"}
    if session is not None:
        record = CreditRiskPrediction(default_probability=probability, predicted_default=result["predicted_default"],
                                      risk_category=category, model_run_id=result["model_run_id"],
                                      explanation_json=json.dumps(result["key_risk_drivers"]))
        session.add(record)
        session.commit()
        session.refresh(record)
        result["prediction_id"] = record.id
    return result


def model_info(bundle: dict[str, Any]) -> dict[str, Any]:
    return {"selected_model": bundle["metadata"]["selected_model"],
            "model_run_id": "credit_risk_uci_20261126", "dataset": bundle["metadata"]["dataset"],
            "target": bundle["metadata"]["target"], "metrics": bundle["metadata"]["selected_test_metrics"],
            "models_compared": json.loads((MODEL_DIR / "model_comparison.json").read_text()),
            "disclaimer": "Educational benchmark trained on historical data; not a lending policy."}
