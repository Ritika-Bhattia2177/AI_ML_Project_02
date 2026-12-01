from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app


def test_root_and_health(client: TestClient):
    root = client.get("/")
    assert root.status_code == 200
    assert root.json() == {
        "service": "FinGuard AI churn prediction API",
        "status": "available",
    }
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok", "api": "available", "database": "available", "model": "available"
    }


def test_frontend_origin_is_allowed_by_cors(client: TestClient):
    response = client.options(
        "/upload-csv",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-credentials" not in response.headers


def test_model_loading_and_info(client: TestClient):
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["selected_model"] == "Logistic Regression"
    assert body["feature_count"] == 14
    assert body["positive_class"] == 1
    assert 0 <= body["evaluation_metrics"]["roc_auc"] <= 1


def test_valid_individual_prediction_uses_actual_model(client: TestClient, customer_record: dict):
    response = client.post("/predict", json=customer_record)
    assert response.status_code == 200, response.text
    result = response.json()
    assert 0 <= result["churn_probability"] <= 1
    assert result["stay_probability"] == pytest.approx(1 - result["churn_probability"])
    assert result["risk_level"] in {"Low Risk", "Medium Risk", "High Risk", "Critical Risk"}
    assert result["top_factors_increasing_risk"] or result["top_factors_decreasing_risk"]
    assert result["customer_id"] == customer_record["customerID"]


def test_invalid_or_incomplete_profile_is_rejected(client: TestClient, customer_record: dict):
    invalid = {**customer_record, "gender": "Unknown"}
    assert client.post("/predict", json=invalid).status_code == 422
    missing = dict(customer_record)
    missing.pop("gender")
    assert client.post("/predict", json=missing).status_code == 422
    with_target = {**customer_record, "Churn": 1}
    assert client.post("/predict", json=with_target).status_code == 422

    private_value = {**customer_record, "MonthlyCharges": "private-customer-input"}
    invalid_response = client.post("/predict", json=private_value)
    assert invalid_response.status_code == 422
    assert "private-customer-input" not in invalid_response.text


def test_batch_prediction_returns_row_level_validation(client: TestClient, customer_record: dict):
    invalid = {**customer_record, "OnlineSecurity": "Unknown"}
    response = client.post("/predict/batch", json={"customers": [customer_record, invalid]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["total_rows"], body["successful_rows"], body["failed_rows"]) == (2, 1, 1)
    assert body["results"][0]["prediction"] is not None
    assert body["results"][1]["prediction"] is None
    assert body["results"][1]["errors"]


def test_json_batch_rejects_empty_and_over_limit_requests(client: TestClient, customer_record: dict):
    empty = client.post("/predict/batch", json={"customers": []})
    assert empty.status_code == 422

    too_many = client.post(
        "/predict/batch",
        json={"customers": [customer_record] * 51},
    )
    assert too_many.status_code == 413


def test_json_batch_predictions_are_persisted_and_summarized(client: TestClient, customer_record: dict):
    second = {**customer_record, "customerID": "batch-customer-2", "Contract": "Two year"}
    response = client.post("/predict/batch", json={"customers": [customer_record, second]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["total_rows"], body["successful_rows"], body["failed_rows"]) == (2, 2, 0)

    predictions = [item["prediction"] for item in body["results"]]
    assert all(0 <= item["churn_probability"] <= 1 for item in predictions)
    assert all(item["stay_probability"] == pytest.approx(1 - item["churn_probability"]) for item in predictions)
    history = client.get("/customers", params={"limit": 1, "offset": 1})
    assert history.status_code == 200
    assert history.json()["total"] == 2
    assert len(history.json()["items"]) == 1

    summary = client.get("/analytics/summary")
    assert summary.status_code == 200
    analytics = summary.json()
    assert analytics["total_predictions"] == 2
    assert analytics["predicted_churn_count"] + analytics["predicted_retention_count"] == 2
    assert analytics["average_predicted_churn_probability"] == pytest.approx(
        sum(item["churn_probability"] for item in predictions) / 2
    )


def _csv_bytes(records: list[dict]) -> bytes:
    buffer = io.StringIO()
    columns = list(records[0])
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue().encode("utf-8")


def test_api_demonstration_journey_individual_history_analytics_and_csv(
    client: TestClient, customer_record: dict
):
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/model/info").json()["selected_model"] == "Logistic Regression"

    individual_response = client.post("/predict", json=customer_record)
    assert individual_response.status_code == 200
    individual = individual_response.json()
    assert 0 <= individual["churn_probability"] <= 1
    assert individual["stay_probability"] == pytest.approx(1 - individual["churn_probability"])

    history = client.get("/customers")
    assert history.status_code == 200
    assert history.json()["total"] == 1
    details = client.get(f"/customers/{individual['prediction_id']}")
    assert details.status_code == 200
    assert details.json()["explanation"]["top_factors_increasing_risk"] == individual[
        "top_factors_increasing_risk"
    ]
    assert client.get("/analytics/summary").json()["total_predictions"] == 1

    valid_batch_row = {**customer_record, "customerID": "demo-batch-valid"}
    invalid_batch_row = {
        **customer_record,
        "customerID": "demo-batch-invalid",
        "MonthlyCharges": "not-numeric",
    }
    batch_response = client.post(
        "/upload-csv",
        files={"file": ("demo.csv", _csv_bytes([valid_batch_row, invalid_batch_row]), "text/csv")},
    )
    assert batch_response.status_code == 200
    batch = batch_response.json()
    assert (batch["total_rows"], batch["successful_rows"], batch["failed_rows"]) == (2, 1, 1)
    batch_prediction = batch["results"][0]["prediction"]
    assert batch_prediction["churn_probability"] == pytest.approx(
        client.post("/predict", json=valid_batch_row).json()["churn_probability"]
    )
    assert batch["results"][1]["errors"]
    assert client.get("/customers").json()["total"] == 3
    assert client.get("/analytics/summary").json()["total_predictions"] == 3


def test_csv_upload_predictions_and_row_errors(client: TestClient, customer_record: dict):
    invalid = {**customer_record, "customerID": "invalid-contract-row", "Contract": "Monthly"}
    response = client.post(
        "/upload-csv",
        files={"file": ("customers.csv", _csv_bytes([customer_record, invalid]), "text/csv")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total_rows"] == 2
    assert body["successful_rows"] == 1
    assert body["failed_rows"] == 1
    assert body["results"][1]["errors"]
    saved = client.get("/customers").json()
    assert saved["total"] == 1
    assert saved["items"][0]["customer_id"] == customer_record["customerID"]


def test_csv_empty_and_header_only_are_rejected(client: TestClient, customer_record: dict):
    empty = client.post("/upload-csv", files={"file": ("empty.csv", b"", "text/csv")})
    assert empty.status_code == 422
    header_only = _csv_bytes([customer_record]).splitlines()[0] + b"\n"
    header_only = client.post(
        "/upload-csv",
        files={"file": ("header-only.csv", header_only, "text/csv")},
    )
    assert header_only.status_code == 422


def test_csv_rejects_unknown_columns_and_target(client: TestClient, customer_record: dict):
    unknown = {**customer_record, "unknownFeature": "value"}
    response = client.post(
        "/upload-csv", files={"file": ("unknown.csv", _csv_bytes([unknown]), "text/csv")}
    )
    assert response.status_code == 422
    assert "unexpected_columns" in response.json()["detail"]

    with_target = {**customer_record, "Churn": 0}
    response = client.post(
        "/upload-csv", files={"file": ("target.csv", _csv_bytes([with_target]), "text/csv")}
    )
    assert response.status_code == 422
    assert "target column" in response.json()["detail"]


def test_csv_row_errors_cover_numeric_and_unknown_category(
    client: TestClient, customer_record: dict
):
    invalid_number = {**customer_record, "customerID": "invalid-number", "MonthlyCharges": "not-a-number"}
    unknown_category = {**customer_record, "customerID": "unknown-category", "PaymentMethod": "Crypto"}
    response = client.post(
        "/upload-csv",
        files={"file": ("invalid-values.csv", _csv_bytes([customer_record, invalid_number, unknown_category]), "text/csv")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["total_rows"], body["successful_rows"], body["failed_rows"]) == (3, 1, 2)
    assert body["results"][1]["errors"][0]["field"] == "MonthlyCharges"
    assert body["results"][2]["errors"][0]["field"] == "PaymentMethod"


def test_csv_duplicate_customer_ids_are_all_blocked_and_not_persisted(
    client: TestClient, customer_record: dict
):
    duplicated = [dict(customer_record), dict(customer_record)]
    response = client.post(
        "/upload-csv", files={"file": ("duplicates.csv", _csv_bytes(duplicated), "text/csv")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["total_rows"], body["successful_rows"], body["failed_rows"]) == (2, 0, 2)
    assert all(item["errors"][0]["error_type"] == "duplicate_customer_id" for item in body["results"])
    assert client.get("/customers").json()["total"] == 0


def test_csv_malformed_records_and_blank_rows_are_reported(
    client: TestClient, customer_record: dict
):
    columns = list(customer_record)
    header = ",".join(columns)
    values = [str(customer_record[column]) for column in columns]
    values[columns.index("gender")] = '"Female'
    malformed = client.post(
        "/upload-csv",
        files={"file": ("malformed.csv", f"{header}\n{','.join(values)}".encode(), "text/csv")},
    )
    assert malformed.status_code == 400

    with_blank = _csv_bytes([customer_record]) + b"\n"
    blank_result = client.post(
        "/upload-csv", files={"file": ("blank-row.csv", with_blank, "text/csv")}
    )
    assert blank_result.status_code == 200, blank_result.text
    assert blank_result.json()["total_rows"] == 2
    assert blank_result.json()["successful_rows"] == 1
    assert blank_result.json()["results"][1]["errors"][0]["error_type"] == "blank_csv_row"


def test_csv_rejects_non_csv_content_type_and_large_files(client: TestClient):
    unsupported = client.post(
        "/upload-csv", files={"file": ("payload.csv", b"a,b\n1,2\n", "application/json")}
    )
    assert unsupported.status_code == 415
    too_large = client.post(
        "/upload-csv", files={"file": ("large.csv", b"x" * (1024 * 1024 + 1), "text/csv")}
    )
    assert too_large.status_code == 413

    oversized_multipart = client.post(
        "/upload-csv",
        files={"file": ("very-large.csv", b"x" * (2 * 1024 * 1024), "text/csv")},
        headers={"Origin": "http://localhost:5173"},
    )
    assert oversized_multipart.status_code == 413
    assert oversized_multipart.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_csv_rejects_more_than_configured_row_limit(client: TestClient, customer_record: dict):
    repeated = [dict(customer_record, customerID=f"row-{index}") for index in range(51)]
    response = client.post(
        "/upload-csv", files={"file": ("too-many.csv", _csv_bytes(repeated), "text/csv")}
    )
    assert response.status_code == 413


def test_csv_predictions_match_individual_and_use_configured_risk_band(
    client: TestClient, customer_record: dict
):
    individual = client.post("/predict", json=customer_record).json()
    uploaded = client.post(
        "/upload-csv",
        files={"file": ("same-customer.csv", _csv_bytes([customer_record]), "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    batch_prediction = uploaded.json()["results"][0]["prediction"]
    assert batch_prediction["churn_probability"] == pytest.approx(individual["churn_probability"])
    assert batch_prediction["stay_probability"] == pytest.approx(individual["stay_probability"])
    assert 0 <= batch_prediction["churn_probability"] <= 1
    assert batch_prediction["risk_level"] == individual["risk_level"]

    config_path = Path("backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/risk_scoring_config.json")
    thresholds = json.loads(config_path.read_text())["thresholds"]
    probability = batch_prediction["churn_probability"]
    expected = (
        "Low Risk" if probability <= thresholds["low_max"] else
        "Medium Risk" if probability <= thresholds["medium_max"] else
        "High Risk" if probability <= thresholds["high_max"] else "Critical Risk"
    )
    assert batch_prediction["risk_level"] == expected


def test_csv_rejects_target_column(client: TestClient, customer_record: dict):
    with_target = {**customer_record, "Churn": 0}
    response = client.post(
        "/upload-csv",
        files={"file": ("customers.csv", _csv_bytes([with_target]), "text/csv")},
    )
    assert response.status_code == 422
    assert "target column" in response.json()["detail"]


def test_csv_rejects_bad_extension_and_missing_headers(client: TestClient, customer_record: dict):
    bad_extension = client.post(
        "/upload-csv", files={"file": ("customers.txt", b"a,b\n1,2\n", "text/csv")}
    )
    assert bad_extension.status_code == 415
    missing_headers = client.post(
        "/upload-csv", files={"file": ("customers.csv", b"gender,Contract\nFemale,One year\n", "text/csv")}
    )
    assert missing_headers.status_code == 422
    assert "missing_columns" in missing_headers.json()["detail"]


def test_database_persistence_customer_retrieval_and_analytics(
    client: TestClient, customer_record: dict
):
    prediction = client.post("/predict", json=customer_record).json()
    prediction_id = prediction["prediction_id"]

    listed = client.get("/customers")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["id"] == prediction_id

    fetched = client.get(f"/customers/{prediction_id}")
    assert fetched.status_code == 200
    assert fetched.json()["customer_id"] == customer_record["customerID"]
    assert fetched.json()["explanation"]["top_factors_increasing_risk"] == prediction["top_factors_increasing_risk"]
    assert client.get("/customers/999999").status_code == 404

    summary = client.get("/analytics/summary")
    assert summary.status_code == 200
    data = summary.json()
    assert data["total_predictions"] == 1
    assert data["predicted_churn_count"] + data["predicted_retention_count"] == 1
    assert data["actual_outcomes_available"] is False
    assert sum(data[key] for key in (
        "low_risk_customers", "medium_risk_customers", "high_risk_customers", "critical_risk_customers"
    )) == 1


def test_missing_model_artifact_fails_startup_clearly(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'missing-model-test.sqlite3').as_posix()}",
        model_run_dir=tmp_path / "missing-model-artifacts",
        cors_origins=("http://localhost:5173",),
        max_upload_bytes=1024,
        max_batch_records=10,
    )
    application = create_app(settings=settings)
    with pytest.raises(RuntimeError, match="Required churn model artifacts are missing or invalid"):
        with TestClient(application):
            pass
