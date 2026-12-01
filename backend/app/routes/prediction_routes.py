"""Single, JSON batch, and CSV batch prediction endpoints."""

from __future__ import annotations

import csv
import io
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session

from ..database import get_db
from ..schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerProfile,
    PredictionResponse,
    ValidationIssue,
)


router = APIRouter(tags=["predictions"])
CSV_CONTENT_TYPES = {"text/csv", "application/csv", "application/vnd.ms-excel", "application/octet-stream"}


def _required_csv_columns() -> set[str]:
    return {
        field.alias or name
        for name, field in CustomerProfile.model_fields.items()
        if field.is_required()
    }


def _allowed_csv_columns() -> set[str]:
    columns: set[str] = set()
    for name, field in CustomerProfile.model_fields.items():
        columns.add(name)
        if field.alias:
            columns.add(field.alias)
    return columns


@router.post("/predict", response_model=PredictionResponse)
def predict_one(
    profile: CustomerProfile,
    request: Request,
    session: Session = Depends(get_db),
) -> PredictionResponse:
    return request.app.state.prediction_service.predict_one(profile, session)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
    session: Session = Depends(get_db),
) -> BatchPredictionResponse:
    if len(payload.customers) > request.app.state.settings.max_batch_records:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Batch size exceeds the configured limit of {request.app.state.settings.max_batch_records} records.",
        )
    rows = [(index, customer) for index, customer in enumerate(payload.customers, start=1)]
    return request.app.state.prediction_service.predict_many(rows, session)


@router.post("/upload-csv", response_model=BatchPredictionResponse)
async def predict_csv(
    request: Request,
    file: UploadFile = File(...),
    session: Session = Depends(get_db),
) -> BatchPredictionResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Upload a CSV file with a .csv filename.")
    content_type = (file.content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if content_type not in CSV_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported upload content type.")

    content = await file.read(request.app.state.settings.max_upload_bytes + 1)
    await file.close()
    if len(content) > request.app.state.settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="CSV exceeds the configured upload size limit.")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must use UTF-8 encoding.") from exc

    try:
        reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
        header = next(reader, None)
        if not header:
            raise HTTPException(status_code=422, detail="CSV is empty or has no header row.")
        header = [name.strip() for name in header]
        if any(not name for name in header) or len(set(header)) != len(header):
            raise HTTPException(status_code=422, detail="CSV headers must be non-empty and unique.")
        if any(name.casefold() == "churn" for name in header):
            raise HTTPException(status_code=422, detail="CSV prediction input must not include the target column Churn.")
        unknown = sorted(set(header) - _allowed_csv_columns())
        if unknown:
            raise HTTPException(
                status_code=422,
                detail={"message": "CSV contains columns not accepted by the saved customer profile schema.", "unexpected_columns": unknown},
            )
        identity_headers = {"customerID", "customer_id"} & set(header)
        if len(identity_headers) > 1:
            raise HTTPException(
                status_code=422,
                detail="Use only one customer identifier column: customerID or customer_id.",
            )
        missing = sorted(_required_csv_columns() - set(header))
        if missing:
            raise HTTPException(
                status_code=422,
                detail={"message": "CSV is missing required customer feature columns.", "missing_columns": missing},
            )

        rows: list[tuple[int, dict[str, Any]]] = []
        external_errors: dict[int, ValidationIssue] = {}
        for line_number, values in enumerate(reader, start=2):
            if len(rows) >= request.app.state.settings.max_batch_records:
                raise HTTPException(status_code=413, detail="CSV has more rows than the configured batch limit.")
            if not values or (len(values) == 1 and not values[0].strip()):
                rows.append((line_number, {}))
                external_errors[line_number] = ValidationIssue(
                    field="row",
                    message="CSV row is blank; provide one customer record per row.",
                    error_type="blank_csv_row",
                )
                continue
            if len(values) != len(header):
                rows.append((line_number, {"__csv_column_count_error__": len(values)}))
                external_errors[line_number] = ValidationIssue(
                    field="row",
                    message="CSV row has a different number of values than the header.",
                    error_type="csv_column_count",
                )
                continue
            row = dict(zip(header, values))
            for id_column in identity_headers:
                if not row[id_column].strip():
                    row[id_column] = None
            if "TotalCharges" in row and not row["TotalCharges"].strip():
                row["TotalCharges"] = None
            rows.append((line_number, row))
    except csv.Error as exc:
        raise HTTPException(status_code=400, detail="CSV contains malformed quoting or records.") from exc
    except StopIteration as exc:
        raise HTTPException(status_code=422, detail="CSV is empty.") from exc

    if not rows:
        raise HTTPException(status_code=422, detail="CSV contains no customer rows.")

    # Preflight all IDs so duplicate rows are never scored or persisted.
    id_rows: dict[str, list[int]] = {}
    for row_number, row in rows:
        if row_number in external_errors:
            continue
        customer_id = row.get("customerID", row.get("customer_id"))
        if customer_id is None or not str(customer_id).strip():
            continue
        id_rows.setdefault(str(customer_id).strip(), []).append(row_number)
    for row_numbers in id_rows.values():
        if len(row_numbers) > 1:
            for row_number in row_numbers:
                external_errors[row_number] = ValidationIssue(
                    field="customerID",
                    message="Customer ID appears more than once in this upload; duplicate rows were not scored or saved.",
                    error_type="duplicate_customer_id",
                )

    # Invalid rows remain in the response with their original row numbers.
    sanitized_rows: list[tuple[int, dict[str, Any]]] = []
    for row_number, row in rows:
        if row_number in external_errors:
            sanitized_rows.append((row_number, {}))
        else:
            sanitized_rows.append((row_number, row))
    result = request.app.state.prediction_service.predict_many(sanitized_rows, session)
    for item in result.results:
        if item.row_number in external_errors:
            item.prediction = None
            item.errors = [external_errors[item.row_number]]
    return result
