"""Stored prediction analytics endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..database import get_db
from ..schemas import AnalyticsSummary
from ..services.analytics_service import get_prediction_summary


router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/summary", response_model=AnalyticsSummary)
def analytics_summary(session: Session = Depends(get_db)) -> AnalyticsSummary:
    return get_prediction_summary(session)
