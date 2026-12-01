"""Prediction-history endpoints."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ..database import get_db
from ..schemas import CustomerListResponse, CustomerPredictionRecord
from ..services.customer_service import get_prediction, list_predictions


router = APIRouter(prefix="/customers", tags=["customers"])


@router.get("", response_model=CustomerListResponse)
def get_customers(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db),
) -> CustomerListResponse:
    return list_predictions(session, limit=limit, offset=offset)


@router.get("/{prediction_id}", response_model=CustomerPredictionRecord)
def get_customer_prediction(
    prediction_id: int,
    session: Session = Depends(get_db),
) -> CustomerPredictionRecord:
    return get_prediction(session, prediction_id)
