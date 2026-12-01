"""Persistent prediction history. Customer feature rows are not stored."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class CustomerPrediction(Base):
    __tablename__ = "customer_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    customer_id: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    predicted_churn: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    churn_probability: Mapped[float] = mapped_column(Float, nullable=False)
    stay_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    prediction_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), index=True
    )
    explanation_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    model_run_id: Mapped[str] = mapped_column(String(80), nullable=False)


class CreditRiskPrediction(Base):
    __tablename__ = "credit_risk_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    predicted_default: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    default_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    prediction_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), index=True
    )
    explanation_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    model_run_id: Mapped[str] = mapped_column(String(80), nullable=False)
