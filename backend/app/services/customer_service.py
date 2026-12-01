"""Customer prediction history retrieval."""

import json

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import CustomerPrediction
from ..schemas import CustomerListResponse, CustomerPredictionRecord


def _as_record(row: CustomerPrediction) -> CustomerPredictionRecord:
    try:
        explanation = json.loads(row.explanation_json or "{}")
    except json.JSONDecodeError:
        explanation = {}
    return CustomerPredictionRecord(
        id=row.id,
        customer_id=row.customer_id,
        predicted_churn=row.predicted_churn,
        churn_probability=row.churn_probability,
        stay_probability=row.stay_probability,
        risk_level=row.risk_level,
        prediction_timestamp=row.prediction_timestamp,
        model_run_id=row.model_run_id,
        explanation=explanation,
    )


def list_predictions(session: Session, limit: int = 50, offset: int = 0) -> CustomerListResponse:
    total = int(session.scalar(select(func.count(CustomerPrediction.id))) or 0)
    rows = session.scalars(
        select(CustomerPrediction)
        .order_by(CustomerPrediction.prediction_timestamp.desc(), CustomerPrediction.id.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return CustomerListResponse(
        total=total, limit=limit, offset=offset, items=[_as_record(row) for row in rows]
    )


def get_prediction(session: Session, prediction_id: int) -> CustomerPredictionRecord:
    row = session.get(CustomerPrediction, prediction_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Customer prediction was not found.")
    return _as_record(row)
