"""Credit-risk endpoints kept independent from churn routes and history."""
import csv
import io
from typing import Literal, get_args, get_origin

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import ValidationError
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import CreditRiskPrediction
from ..schemas import (CreditRiskBatchRequest, CreditRiskBatchResponse,
                       CreditRiskCsvResponse, CreditRiskCsvRowResult,
                       CreditRiskPredictionResponse, CreditRiskProfile, ValidationIssue)
from ..services.credit_risk_service import model_info, predict_credit

router = APIRouter(prefix="/credit-risk", tags=["credit-risk"])
CSV_CONTENT_TYPES = {"text/csv", "application/csv", "application/vnd.ms-excel", "application/octet-stream"}


def bundle(request: Request):
    value = getattr(request.app.state, "credit_risk_bundle", None)
    if value is None:
        raise HTTPException(status_code=503, detail="Credit-risk model is unavailable.")
    return value


@router.post("/predict", response_model=CreditRiskPredictionResponse)
def predict_one(profile: CreditRiskProfile, request: Request,
                session: Session = Depends(get_db)):
    try:
        return predict_credit(profile.model_dump(), bundle(request), session)
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=503, detail="Credit-risk prediction is temporarily unavailable.") from exc


@router.post("/predict/batch", response_model=CreditRiskBatchResponse)
def predict_batch(payload: CreditRiskBatchRequest, request: Request,
                  session: Session = Depends(get_db)):
    try:
        rows = [predict_credit(item.model_dump(), bundle(request), session) for item in payload.applicants]
        return {"total": len(rows), "predictions": rows}
    except (OSError, ValueError, KeyError) as exc:
        session.rollback()
        raise HTTPException(status_code=503, detail="Credit-risk batch prediction is temporarily unavailable.") from exc


@router.post("/upload-csv", response_model=CreditRiskCsvResponse)
async def predict_csv(request: Request, file: UploadFile = File(...),
                      session: Session = Depends(get_db)) -> CreditRiskCsvResponse:
    settings = request.app.state.settings
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Upload a CSV file with a .csv filename.")
    content_type = (file.content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if content_type not in CSV_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported upload content type.")
    content = await file.read(settings.max_upload_bytes + 1)
    await file.close()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="CSV exceeds the configured upload size limit.")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must use UTF-8 encoding.") from exc

    allowed = set(CreditRiskProfile.model_fields) | {"default payment next month"}
    required = {name for name, field_info in CreditRiskProfile.model_fields.items()
                if field_info.is_required()}
    try:
        reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
        header = next(reader, None)
        if not header:
            raise HTTPException(status_code=422, detail="CSV is empty or has no header row.")
        header = [name.strip() for name in header]
        if any(not name for name in header) or len(set(header)) != len(header):
            raise HTTPException(status_code=422, detail="CSV headers must be non-empty and unique.")
        target_names = {name.casefold() for name in allowed if name == "default payment next month"}
        if any(name.casefold() in target_names for name in header):
            raise HTTPException(status_code=422, detail="CSV prediction input must not include the default target.")
        unknown = sorted(set(header) - allowed)
        if unknown:
            raise HTTPException(status_code=422, detail={
                "message": "CSV contains columns not accepted by the credit-risk schema.",
                "unexpected_columns": unknown})
        missing = sorted(required - set(header))
        if missing:
            raise HTTPException(status_code=422, detail={
                "message": "CSV is missing required credit-risk feature columns.",
                "missing_columns": missing})
        raw_rows = []
        for row_number, values in enumerate(reader, start=2):
            if len(raw_rows) >= settings.max_batch_records:
                raise HTTPException(status_code=413, detail="CSV has more rows than the configured batch limit.")
            if not values or (len(values) == 1 and not values[0].strip()):
                raw_rows.append((row_number, None, "blank"))
            elif len(values) != len(header):
                raw_rows.append((row_number, None, "column_count"))
            else:
                data = dict(zip(header, values))
                if "ID" in data:
                    data["ID"] = data["ID"].strip() or None
                raw_rows.append((row_number, data, None))
    except csv.Error as exc:
        raise HTTPException(status_code=400, detail="CSV contains malformed quoting or records.") from exc

    if not raw_rows:
        raise HTTPException(status_code=422, detail="CSV contains no applicant rows.")

    # Treat repeated source IDs as invalid across every occurrence.
    id_rows: dict[str, list[int]] = {}
    for row_number, data, structural_error in raw_rows:
        if data and not structural_error and data.get("ID") not in (None, ""):
            id_rows.setdefault(str(data["ID"]).strip(), []).append(row_number)
    duplicated_lines = {line for line_numbers in id_rows.values() if len(line_numbers) > 1
                        for line in line_numbers}

    results: list[CreditRiskCsvRowResult] = []
    success_count = 0
    for row_number, data, structural_error in raw_rows:
        applicant_id = str(data["ID"]).strip() if data and data.get("ID") not in (None, "") else None
        if structural_error == "blank":
            results.append(CreditRiskCsvRowResult(row_number=row_number, errors=[ValidationIssue(
                field="row", message="CSV row is blank; provide one applicant per row.",
                error_type="blank_csv_row")]))
            continue
        if structural_error == "column_count":
            results.append(CreditRiskCsvRowResult(row_number=row_number, applicant_id=applicant_id,
                errors=[ValidationIssue(field="row", message="CSV row has a different number of values than the header.",
                                        error_type="csv_column_count")]))
            continue
        if row_number in duplicated_lines:
            results.append(CreditRiskCsvRowResult(row_number=row_number, applicant_id=applicant_id,
                errors=[ValidationIssue(field="ID", message="Applicant ID is duplicated in this upload.",
                                        error_type="duplicate_applicant_id")]))
            continue
        try:
            normalized = dict(data)
            for name, field_info in CreditRiskProfile.model_fields.items():
                value = normalized.get(name)
                if value is None or value == "":
                    normalized[name] = None if not field_info.is_required() else value
                    continue
                annotation = field_info.annotation
                if get_origin(annotation) is Literal and all(isinstance(item, int) for item in get_args(annotation)):
                    try:
                        normalized[name] = int(value)
                    except (TypeError, ValueError):
                        pass
                elif annotation is int:
                    try:
                        normalized[name] = int(value)
                    except (TypeError, ValueError):
                        pass
                elif annotation is float:
                    try:
                        normalized[name] = float(value)
                    except (TypeError, ValueError):
                        pass
            profile = CreditRiskProfile.model_validate(normalized)
        except ValidationError as exc:
            errors = [ValidationIssue(field=".".join(str(part) for part in issue["loc"]),
                                      message=issue["msg"], error_type=issue["type"])
                      for issue in exc.errors()]
            results.append(CreditRiskCsvRowResult(row_number=row_number, applicant_id=applicant_id, errors=errors))
            continue
        try:
            prediction = predict_credit(profile.model_dump(), bundle(request), session)
        except (OSError, ValueError, KeyError) as exc:
            session.rollback()
            raise HTTPException(status_code=503, detail="Credit-risk prediction is temporarily unavailable.") from exc
        results.append(CreditRiskCsvRowResult(row_number=row_number, applicant_id=applicant_id,
                                              prediction=CreditRiskPredictionResponse(**prediction)))
        success_count += 1
    return CreditRiskCsvResponse(total_rows=len(results), successful_rows=success_count,
                                 failed_rows=len(results) - success_count, results=results)


@router.get("/model/info")
def info(request: Request):
    return model_info(bundle(request))


@router.get("/analytics/summary")
def summary(session: Session = Depends(get_db)):
    total, defaults, average = session.query(
        func.count(CreditRiskPrediction.id),
        func.coalesce(func.sum(CreditRiskPrediction.predicted_default), 0),
        func.avg(CreditRiskPrediction.default_probability),
    ).one()
    return {"total_predictions": total, "predicted_defaults": int(defaults or 0),
            "predicted_non_defaults": total - int(defaults or 0),
            "average_default_probability": float(average) if average is not None else None,
            "actual_outcomes_available": False}
