"""Saved model loading and individual/batch churn prediction service."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError
from sqlalchemy.orm import Session

from ..config import Settings
from ..models import CustomerPrediction
from ..schemas import (
    BatchPredictionResponse,
    BatchRowResult,
    CustomerProfile,
    PredictionResponse,
    ValidationIssue,
)
from .explanation_service import ExplanationService


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelBundle:
    pipeline: Any
    preprocessor: Any
    metadata: dict
    feature_config: dict
    risk_thresholds: dict[str, float]
    model_dir: Path


def _latest_model_dir(settings: Settings) -> Path:
    model_root = settings.backend_dir / "ml" / "models"
    candidates: list[tuple[str, Path]] = []
    for metadata_path in model_root.glob("telco_churn_*/model_metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("selected_model") == "Logistic Regression":
                candidates.append((metadata.get("created_utc", ""), metadata_path.parent))
        except (OSError, json.JSONDecodeError):
            logger.warning("Ignoring unreadable model metadata during artifact discovery.")
    if not candidates:
        raise FileNotFoundError("No compatible selected churn model metadata was found.")
    return max(candidates, key=lambda item: item[0])[1]


def _risk_config_path(settings: Settings, model_run_id: str) -> Path:
    if settings.risk_config_path is not None:
        return settings.risk_config_path
    reports_root = settings.backend_dir / "ml" / "reports" / "model_evaluation"
    candidates = list(reports_root.glob(f"phase7_{model_run_id}*/risk_scoring_config.json"))
    if not candidates:
        raise FileNotFoundError("No saved risk scoring configuration was found for the selected model.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_model_bundle(settings: Settings) -> ModelBundle:
    """Load the selected model, fitted preprocessing, feature logic, and risk config once."""
    try:
        model_dir = settings.model_run_dir or _latest_model_dir(settings)
        required = [
            model_dir / "selected_pipeline.joblib",
            model_dir / "preprocessing_pipeline.joblib",
            model_dir / "selected_estimator.joblib",
            model_dir / "feature_config.json",
            model_dir / "model_metadata.json",
        ]
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Required model artifacts are missing: {', '.join(missing)}")

        metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
        feature_config = json.loads((model_dir / "feature_config.json").read_text(encoding="utf-8"))
        if metadata.get("selected_model") != "Logistic Regression":
            raise ValueError("Saved selected model is not the supported churn classifier.")
        if feature_config.get("target") != "Churn" or feature_config.get("positive_class") != 1:
            raise ValueError("Saved model feature configuration has an unexpected target.")
        if feature_config.get("identifier_excluded_from_features") != "customerID":
            raise ValueError("Saved model feature configuration does not exclude customerID.")

        pipeline = joblib.load(model_dir / "selected_pipeline.joblib")
        preprocessor = joblib.load(model_dir / "preprocessing_pipeline.joblib")
        estimator = joblib.load(model_dir / "selected_estimator.joblib")
        feature_order = list(feature_config["model_input_feature_order"])
        if "Churn" in feature_order or "customerID" in feature_order:
            raise ValueError("Target or customer identifier is present in model input features.")
        if list(pipeline.named_steps["preprocessor"].feature_names_in_) != feature_order:
            raise ValueError("Fitted pipeline feature order does not match its saved feature configuration.")
        if list(preprocessor.get_feature_names_out()) != list(
            pipeline.named_steps["preprocessor"].get_feature_names_out()
        ):
            raise ValueError("Separate preprocessing artifact does not match the selected model pipeline.")
        if estimator.__class__.__name__ != pipeline.named_steps["classifier"].__class__.__name__:
            raise ValueError("Separate estimator artifact does not match the selected model pipeline.")

        risk_path = _risk_config_path(settings, metadata["run_id"])
        risk_document = json.loads(risk_path.read_text(encoding="utf-8"))
        thresholds = risk_document.get("thresholds")
        if not isinstance(thresholds, dict):
            raise ValueError("Saved risk scoring configuration has no thresholds object.")

        # Import the reusable Phase 5/7 ML modules by an absolute, code-relative path.
        ml_src = settings.backend_dir / "ml" / "src"
        if str(ml_src) not in sys.path:
            sys.path.insert(0, str(ml_src))
        from feature_engineering import generate_features  # noqa: PLC0415
        from risk_explanations import explain_customer, score_risk  # noqa: PLC0415

        if not callable(generate_features) or not callable(explain_customer) or not callable(score_risk):
            raise ValueError("Feature generation or explanation implementation is unavailable.")
        score_risk(0.5, thresholds)  # Validates configured risk band ordering.
        return ModelBundle(
            pipeline=pipeline,
            preprocessor=preprocessor,
            metadata=metadata,
            feature_config=feature_config,
            risk_thresholds={key: float(value) for key, value in thresholds.items()},
            model_dir=model_dir,
        )
    except Exception as exc:
        logger.exception("Unable to load required churn prediction artifacts.")
        raise RuntimeError("Required churn model artifacts are missing or invalid.") from exc


class PredictionService:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        ml_src = bundle.model_dir.parents[1] / "src"
        if str(ml_src) not in sys.path:
            sys.path.insert(0, str(ml_src))
        from feature_engineering import generate_features

        self.generate_features = generate_features
        self.explanations = ExplanationService(bundle)

    @staticmethod
    def _profile_values(profile: CustomerProfile) -> dict[str, Any]:
        return profile.model_dump(exclude={"customer_id"}, by_alias=False)

    def predict_one(self, profile: CustomerProfile, session: Session) -> PredictionResponse:
        source_values = self._profile_values(profile)
        engineered = self.generate_features(pd.DataFrame([source_values]))
        feature_order = self.bundle.feature_config["model_input_feature_order"]
        model_inputs = engineered.loc[:, feature_order]
        probability = float(self.bundle.pipeline.predict_proba(model_inputs)[0, 1])
        predicted_churn = bool(self.bundle.pipeline.predict(model_inputs)[0] == 1)
        explanation = self.explanations.explain(source_values)
        if not np.isclose(probability, explanation["churn_probability"], rtol=1e-10, atol=1e-12):
            raise RuntimeError("Prediction and explanation score did not agree.")
        risk_level = explanation["risk_level"]
        saved_explanation = {
            "top_factors_increasing_risk": explanation["top_factors_increasing_risk"],
            "top_factors_decreasing_risk": explanation["top_factors_decreasing_risk"],
            "explanation_scale": explanation["explanation_scale"],
        }
        row = CustomerPrediction(
            customer_id=profile.customer_id,
            predicted_churn=predicted_churn,
            churn_probability=probability,
            stay_probability=1.0 - probability,
            risk_level=risk_level,
            explanation_json=json.dumps(saved_explanation, ensure_ascii=False),
            model_run_id=self.bundle.metadata["run_id"],
        )
        try:
            session.add(row)
            session.commit()
            session.refresh(row)
        except Exception:
            session.rollback()
            logger.exception("Could not persist customer churn prediction.")
            raise RuntimeError("Prediction could not be persisted.")

        return PredictionResponse(
            prediction_id=row.id,
            customer_id=row.customer_id,
            predicted_churn=row.predicted_churn,
            churn_probability=row.churn_probability,
            stay_probability=row.stay_probability,
            risk_level=row.risk_level,
            prediction_timestamp=row.prediction_timestamp,
            model_run_id=row.model_run_id,
            top_factors_increasing_risk=saved_explanation["top_factors_increasing_risk"],
            top_factors_decreasing_risk=saved_explanation["top_factors_decreasing_risk"],
            explanation_scale=saved_explanation["explanation_scale"],
        )

    def predict_many(
        self,
        rows: list[tuple[int, dict[str, Any]]],
        session: Session,
    ) -> BatchPredictionResponse:
        results: list[BatchRowResult] = []
        for row_number, values in rows:
            try:
                profile = CustomerProfile.model_validate(values)
            except ValidationError as exc:
                issues = [
                    ValidationIssue(
                        field=".".join(str(part) for part in error["loc"]) or "customer",
                        message=error["msg"],
                        error_type=error["type"],
                    )
                    for error in exc.errors(
                        include_url=False, include_context=False, include_input=False
                    )
                ]
                results.append(BatchRowResult(row_number=row_number, errors=issues))
                continue
            results.append(
                BatchRowResult(row_number=row_number, prediction=self.predict_one(profile, session))
            )
        successful = sum(result.prediction is not None for result in results)
        return BatchPredictionResponse(
            total_rows=len(results),
            successful_rows=successful,
            failed_rows=len(results) - successful,
            results=results,
        )
