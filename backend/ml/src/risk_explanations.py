"""Reusable churn risk scores and Logistic Regression explanations.

The local explanation decomposes the selected fitted Logistic Regression
pipeline's log-odds into its actual transformed-feature contributions. These
are model associations, not causal effects.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import pandas as pd


SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from feature_engineering import REQUIRED_INPUTS, generate_features  # noqa: E402


DEFAULT_RISK_THRESHOLDS = {
    "low_max": 0.30,
    "medium_max": 0.60,
    "high_max": 0.80,
}


def _validated_thresholds(thresholds: Mapping[str, float] | None) -> dict[str, float]:
    values = dict(DEFAULT_RISK_THRESHOLDS if thresholds is None else thresholds)
    required = set(DEFAULT_RISK_THRESHOLDS)
    if set(values) != required:
        raise ValueError(f"Risk thresholds must contain exactly {sorted(required)}.")
    values = {key: float(value) for key, value in values.items()}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Risk thresholds must be finite.")
    if not (0 <= values["low_max"] <= values["medium_max"] <= values["high_max"] <= 1):
        raise ValueError("Risk thresholds must be ordered between 0 and 1.")
    return values


def score_risk(probability: float, thresholds: Mapping[str, float] | None = None) -> str:
    """Convert a churn probability into Low, Medium, High, or Critical risk."""
    probability = float(probability)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Probability must be a finite value between 0 and 1.")
    config = _validated_thresholds(thresholds)
    if probability <= config["low_max"]:
        return "Low Risk"
    if probability <= config["medium_max"]:
        return "Medium Risk"
    if probability <= config["high_max"]:
        return "High Risk"
    return "Critical Risk"


def _as_one_record(record: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    if isinstance(record, pd.DataFrame):
        if len(record) != 1:
            raise ValueError("Explanation accepts exactly one customer record.")
        return record.copy(deep=True).reset_index(drop=True)
    return pd.DataFrame([dict(record)])


def _model_input(record: pd.DataFrame, model_pipeline) -> tuple[pd.DataFrame, pd.DataFrame]:
    preprocessor = model_pipeline.named_steps["preprocessor"]
    feature_order = list(preprocessor.feature_names_in_)
    if set(REQUIRED_INPUTS).issubset(record.columns):
        engineered = generate_features(record)
    else:
        engineered = record.copy(deep=True)
    absent = sorted(set(feature_order) - set(engineered.columns))
    if absent:
        raise ValueError(f"Customer record lacks model input features: {absent}")
    X = engineered.loc[:, feature_order].copy()
    if X.isna().all(axis=1).iloc[0]:
        raise ValueError("Customer record has no usable model input values.")
    return engineered, X


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value.item() if hasattr(value, "item") else value


def _feature_for_transformed_name(name: str, input_features: list[str]) -> tuple[str, str | None]:
    if name.startswith("numerical__"):
        return name.removeprefix("numerical__"), None
    if name.startswith("categorical__"):
        remainder = name.removeprefix("categorical__")
        for feature in sorted(input_features, key=len, reverse=True):
            prefix = f"{feature}_"
            if remainder.startswith(prefix):
                return feature, remainder[len(prefix):]
    raise ValueError(f"Unable to map transformed model feature back to input: {name}")


def explain_customer(
    record: pd.DataFrame | Mapping[str, Any],
    model_pipeline,
    thresholds: Mapping[str, float] | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Return score and customer-specific contributions from the fitted model.

    A source-shaped record is enriched using the Phase 5 ``generate_features``
    function. An already-engineered model-input row can also be supplied. The
    target and customerID are never passed as model inputs.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    one_record = _as_one_record(record)
    if "Churn" in one_record.columns:
        one_record = one_record.drop(columns=["Churn"])
    engineered, X = _model_input(one_record, model_pipeline)
    if "customerID" in X.columns or "Churn" in X.columns:
        raise AssertionError("customerID or Churn leaked into model inputs.")

    classifier = model_pipeline.named_steps["classifier"]
    if not hasattr(classifier, "coef_") or classifier.coef_.shape[0] != 1:
        raise TypeError("Local coefficient explanations currently require a binary Logistic Regression model.")
    preprocessing = model_pipeline.named_steps["preprocessor"]
    transformed = preprocessing.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed_row = np.asarray(transformed, dtype="float64")[0]
    coefficients = np.asarray(classifier.coef_[0], dtype="float64")
    transformed_names = list(preprocessing.get_feature_names_out())
    if len(transformed_row) != len(coefficients) or len(coefficients) != len(transformed_names):
        raise AssertionError("Fitted preprocessing output and Logistic Regression coefficients are misaligned.")

    contributions = []
    for transformed_name, value, coefficient in zip(transformed_names, transformed_row, coefficients):
        feature, category = _feature_for_transformed_name(transformed_name, list(X.columns))
        input_value = _clean_value(X.iloc[0][feature])
        log_odds_contribution = float(value * coefficient)
        contributions.append({
            "feature": feature,
            "value": input_value,
            "category_level": category,
            "transformed_feature": transformed_name,
            "log_odds_contribution": log_odds_contribution,
            "direction": "increases" if log_odds_contribution > 0 else "decreases" if log_odds_contribution < 0 else "neutral",
        })

    contributions.sort(key=lambda item: abs(item["log_odds_contribution"]), reverse=True)
    intercept = float(classifier.intercept_[0])
    reconstructed_logit = intercept + sum(item["log_odds_contribution"] for item in contributions)
    predicted_probability = float(model_pipeline.predict_proba(X)[0, 1])
    stable_logistic = 1.0 / (1.0 + np.exp(-np.clip(reconstructed_logit, -709, 709)))
    if not np.isclose(stable_logistic, predicted_probability, rtol=1e-8, atol=1e-10):
        raise AssertionError("Feature contribution decomposition does not reconstruct the model probability.")
    predicted_class = int(model_pipeline.predict(X)[0])
    risk_level = score_risk(predicted_probability, thresholds)
    increasing = [item for item in contributions if item["log_odds_contribution"] > 0][:top_n]
    decreasing = [item for item in contributions if item["log_odds_contribution"] < 0]
    decreasing.sort(key=lambda item: item["log_odds_contribution"])
    decreasing = decreasing[:top_n]

    return {
        "churn_probability": predicted_probability,
        "predicted_class": predicted_class,
        "predicted_label": "Churn" if predicted_class == 1 else "No Churn",
        "risk_level": risk_level,
        "decision_threshold": 0.5,
        "top_factors_increasing_risk": increasing,
        "top_factors_decreasing_risk": decreasing,
        "all_feature_contributions": contributions,
        "explanation_scale": "Signed contributions to this fitted model's log-odds; associations, not causal effects.",
    }
