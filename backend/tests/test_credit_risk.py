from __future__ import annotations

import csv
import io


def credit_csv(rows, *, include_id=True):
    fields = list(rows[0]) if rows else list(profile())
    if not include_id:
        fields = [field for field in fields if field != "ID"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def profile():
    return {
        "LIMIT_BAL": 200000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
        "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 50000, "BILL_AMT2": 48000, "BILL_AMT3": 45000,
        "BILL_AMT4": 40000, "BILL_AMT5": 38000, "BILL_AMT6": 35000,
        "PAY_AMT1": 5000, "PAY_AMT2": 5000, "PAY_AMT3": 5000,
        "PAY_AMT4": 5000, "PAY_AMT5": 5000, "PAY_AMT6": 5000,
    }


def test_credit_risk_info_and_model_loading(client):
    info = client.get("/credit-risk/model/info")
    assert info.status_code == 200
    assert info.json()["selected_model"] == "Decision Tree"
    assert len(info.json()["models_compared"]) == 3
    assert info.json()["metrics"]["confusion_matrix"]


def test_credit_risk_individual_prediction_probability_category_and_persistence(client):
    response = client.post("/credit-risk/predict", json=profile())
    assert response.status_code == 200, response.text
    result = response.json()
    assert 0 <= result["default_probability"] <= 1
    assert result["risk_category"] in {"Low Risk", "Moderate Risk", "High Risk", "Very High Risk"}
    assert result["prediction_id"]
    assert result["key_risk_drivers"]
    assert client.get("/credit-risk/analytics/summary").json()["total_predictions"] == 1


def test_credit_risk_invalid_and_batch(client):
    invalid = {**profile(), "AGE": 12}
    assert client.post("/credit-risk/predict", json=invalid).status_code == 422
    batch = client.post("/credit-risk/predict/batch", json={"applicants": [profile(), profile()]})
    assert batch.status_code == 200, batch.text
    assert batch.json()["total"] == 2
    assert all(0 <= row["default_probability"] <= 1 for row in batch.json()["predictions"])


def test_credit_risk_does_not_change_churn_api(client, customer_record):
    assert client.get("/model/info").status_code == 200
    assert client.post("/predict", json=customer_record).status_code == 200


def test_credit_risk_csv_template_schema_and_mixed_valid_invalid_rows(client):
    good = {"ID": "uci-100", **profile()}
    bad = {"ID": "uci-101", **profile(), "AGE": 15}
    response = client.post("/credit-risk/upload-csv", files={
        "file": ("applicants.csv", credit_csv([good, bad]), "text/csv")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["total_rows"], body["successful_rows"], body["failed_rows"]) == (2, 1, 1)
    assert body["results"][0]["applicant_id"] == "uci-100"
    assert body["results"][0]["prediction"]["applicant_id"] == "uci-100"
    assert body["results"][0]["prediction"]["prediction_id"]
    assert body["results"][1]["prediction"] is None
    assert body["results"][1]["errors"]
    analytics = client.get("/credit-risk/analytics/summary").json()
    assert analytics["total_predictions"] == 1


def test_credit_risk_csv_rejects_missing_unknown_and_target_columns(client):
    missing_fields = {key: str(value) for key, value in profile().items() if key != "PAY_AMT6"}
    missing = client.post("/credit-risk/upload-csv", files={
        "file": ("missing.csv", credit_csv([missing_fields], include_id=False), "text/csv")})
    assert missing.status_code == 422
    assert "PAY_AMT6" in missing.json()["detail"]["missing_columns"]

    unknown_row = {"ID": "x", **profile(), "invented": 1}
    unknown = client.post("/credit-risk/upload-csv", files={
        "file": ("unknown.csv", credit_csv([unknown_row]), "text/csv")})
    assert unknown.status_code == 422
    assert "invented" in unknown.json()["detail"]["unexpected_columns"]

    target_row = {"ID": "x", **profile(), "default payment next month": 1}
    target = client.post("/credit-risk/upload-csv", files={
        "file": ("target.csv", credit_csv([target_row]), "text/csv")})
    assert target.status_code == 422
    assert "target" in target.json()["detail"].lower()


def test_credit_risk_csv_duplicate_ids_invalid_rows_and_content_type(client):
    duplicate = [{"ID": "same", **profile()}, {"ID": "same", **profile()}]
    response = client.post("/credit-risk/upload-csv", files={
        "file": ("duplicates.csv", credit_csv(duplicate), "text/csv")})
    assert response.status_code == 200
    assert response.json()["successful_rows"] == 0
    assert all(row["errors"][0]["error_type"] == "duplicate_applicant_id" for row in response.json()["results"])
    assert client.get("/credit-risk/analytics/summary").json()["total_predictions"] == 0

    bad_type = client.post("/credit-risk/upload-csv", files={
        "file": ("profile.txt", credit_csv([{**profile()}], include_id=False), "text/plain")})
    assert bad_type.status_code == 415


def test_credit_risk_csv_upload_and_row_limits(client):
    oversized = client.post("/credit-risk/upload-csv", files={
        "file": ("large.csv", b"x" * (1024 * 1024 + 1), "text/csv")})
    assert oversized.status_code == 413

    repeated = [{"ID": str(index), **profile()} for index in range(51)]
    too_many = client.post("/credit-risk/upload-csv", files={
        "file": ("many.csv", credit_csv(repeated), "text/csv")})
    assert too_many.status_code == 413
