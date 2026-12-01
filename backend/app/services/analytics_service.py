"""Aggregates stored model predictions without presenting them as outcomes."""

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from ..models import CustomerPrediction
from ..schemas import AnalyticsSummary


RISK_LEVELS = ("Low Risk", "Medium Risk", "High Risk", "Critical Risk")


def get_prediction_summary(session: Session) -> AnalyticsSummary:
    risk_counts = dict(
        session.execute(
            select(CustomerPrediction.risk_level, func.count(CustomerPrediction.id))
            .group_by(CustomerPrediction.risk_level)
        ).all()
    )
    values = session.execute(
        select(
            func.count(CustomerPrediction.id),
            func.avg(CustomerPrediction.churn_probability),
            func.sum(case((CustomerPrediction.predicted_churn.is_(True), 1), else_=0)),
            func.sum(case((CustomerPrediction.predicted_churn.is_(False), 1), else_=0)),
        )
    ).one()
    total, average, churn_count, retention_count = values
    return AnalyticsSummary(
        total_predictions=int(total or 0),
        low_risk_customers=int(risk_counts.get("Low Risk", 0)),
        medium_risk_customers=int(risk_counts.get("Medium Risk", 0)),
        high_risk_customers=int(risk_counts.get("High Risk", 0)),
        critical_risk_customers=int(risk_counts.get("Critical Risk", 0)),
        average_predicted_churn_probability=float(average) if average is not None else None,
        predicted_churn_count=int(churn_count or 0),
        predicted_retention_count=int(retention_count or 0),
        actual_outcomes_available=False,
    )
