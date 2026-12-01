"""Adapter from API customer profiles to the Phase 7 local explanation logic."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .prediction_service import ModelBundle


class ExplanationService:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        ml_src = bundle.model_dir.parents[1] / "src"
        if str(ml_src) not in sys.path:
            sys.path.insert(0, str(ml_src))
        from risk_explanations import explain_customer

        self._explain_customer = explain_customer

    def explain(self, source_features: dict[str, Any]) -> dict[str, Any]:
        return self._explain_customer(
            source_features,
            self.bundle.pipeline,
            thresholds=self.bundle.risk_thresholds,
            top_n=5,
        )
