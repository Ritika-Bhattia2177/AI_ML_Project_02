"""Validated API request/response contracts for churn predictions."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CustomerProfile(BaseModel):
    """Source-shaped feature data. Churn is deliberately not an accepted field."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    customer_id: str | None = Field(default=None, alias="customerID", max_length=120)
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=72)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(default=None, ge=0)

    @field_validator("*", mode="before")
    @classmethod
    def trim_text_values(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class RiskFactor(BaseModel):
    feature: str
    value: Any = None
    category_level: str | None = None
    transformed_feature: str
    log_odds_contribution: float
    direction: Literal["increases", "decreases", "neutral"]


class PredictionResponse(BaseModel):
    prediction_id: int
    customer_id: str | None
    predicted_churn: bool
    churn_probability: float = Field(ge=0, le=1)
    stay_probability: float = Field(ge=0, le=1)
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
    prediction_timestamp: datetime
    model_run_id: str
    top_factors_increasing_risk: list[RiskFactor]
    top_factors_decreasing_risk: list[RiskFactor]
    explanation_scale: str


class ValidationIssue(BaseModel):
    field: str
    message: str
    error_type: str


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[dict[str, Any]] = Field(min_length=1)


class BatchRowResult(BaseModel):
    row_number: int
    prediction: PredictionResponse | None = None
    errors: list[ValidationIssue] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    total_rows: int
    successful_rows: int
    failed_rows: int
    results: list[BatchRowResult]


class CustomerPredictionRecord(BaseModel):
    id: int
    customer_id: str | None
    predicted_churn: bool
    churn_probability: float
    stay_probability: float
    risk_level: str
    prediction_timestamp: datetime
    model_run_id: str
    explanation: dict[str, Any]


class CustomerListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[CustomerPredictionRecord]


class AnalyticsSummary(BaseModel):
    total_predictions: int
    low_risk_customers: int
    medium_risk_customers: int
    high_risk_customers: int
    critical_risk_customers: int
    average_predicted_churn_probability: float | None
    predicted_churn_count: int
    predicted_retention_count: int
    actual_outcomes_available: Literal[False] = False
    note: str = "These are model predictions; actual churn outcomes are not stored."


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api: Literal["available"] = "available"
    database: Literal["available", "unavailable"]
    model: Literal["available", "unavailable"]


class ModelInfoResponse(BaseModel):
    selected_model: str
    model_run_id: str
    feature_count: int
    positive_class: int
    negative_class: int
    evaluation_metrics: dict[str, float]


class CreditRiskProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Optional source-row identifier (UCI workbook's ID); never a model feature.
    ID: str | int | None = None
    LIMIT_BAL: float = Field(gt=0, le=100_000_000)
    SEX: Literal[1, 2]
    EDUCATION: Literal[0, 1, 2, 3, 4, 5, 6]
    MARRIAGE: Literal[0, 1, 2, 3]
    AGE: int = Field(ge=18, le=120)
    PAY_0: int = Field(ge=-2, le=9)
    PAY_2: int = Field(ge=-2, le=9)
    PAY_3: int = Field(ge=-2, le=9)
    PAY_4: int = Field(ge=-2, le=9)
    PAY_5: int = Field(ge=-2, le=9)
    PAY_6: int = Field(ge=-2, le=9)
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(ge=0)
    PAY_AMT2: float = Field(ge=0)
    PAY_AMT3: float = Field(ge=0)
    PAY_AMT4: float = Field(ge=0)
    PAY_AMT5: float = Field(ge=0)
    PAY_AMT6: float = Field(ge=0)


class CreditRiskBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    applicants: list[CreditRiskProfile] = Field(min_length=1, max_length=250)


class CreditRiskPredictionResponse(BaseModel):
    prediction_id: int | None = None
    applicant_id: str | None = None
    default_probability: float = Field(ge=0, le=1)
    predicted_default: bool
    risk_category: Literal["Low Risk", "Moderate Risk", "High Risk", "Very High Risk"]
    risk_thresholds: dict[str, float]
    key_risk_drivers: list[dict[str, Any]]
    explanation_note: str
    model_run_id: str


class CreditRiskBatchResponse(BaseModel):
    total: int
    predictions: list[CreditRiskPredictionResponse]


class CreditRiskCsvRowResult(BaseModel):
    row_number: int
    applicant_id: str | None = None
    prediction: CreditRiskPredictionResponse | None = None
    errors: list[ValidationIssue] = Field(default_factory=list)


class CreditRiskCsvResponse(BaseModel):
    total_rows: int
    successful_rows: int
    failed_rows: int
    results: list[CreditRiskCsvRowResult]
