# FinGuard AI Churn Prediction API

FastAPI service for churn and credit-risk predictions using separate saved model pipelines. Startup loads artifacts once; it never trains or tunes a model.

## Requirements and installation

Use Python 3.12 or newer. The scikit-learn version is pinned because the saved Joblib model was serialized with that version.

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
```

The API uses the saved artifacts in `backend/ml/`. No dataset download or model training is part of API startup.

## Configuration

Copy `backend/.env.example` to `backend/.env` and export the values in your shell, or set environment variables directly. The application does not load `.env` automatically. Relative model and database paths are anchored to `backend/`; the default SQLite file is `backend/data/finguard.sqlite3`. The database is created on first startup.

With no model override, the app discovers the newest saved run whose metadata identifies the supported Logistic Regression model. To select a specific run, set `FINGUARD_MODEL_RUN_DIR`. Risk configuration is discovered from the corresponding Phase 7 report unless `FINGUARD_RISK_CONFIG` is set. Missing or incompatible artifacts stop startup with a generic error while detailed diagnostics are written to the server log.

Available settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FINGUARD_DATABASE_URL` | `sqlite:///data/finguard.sqlite3` | SQLAlchemy database URL |
| `FINGUARD_MODEL_RUN_DIR` | newest compatible run | Saved model artifact directory |
| `FINGUARD_RISK_CONFIG` | matching Phase 7 config | Risk band JSON file |
| `FINGUARD_CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed origins |
| `FINGUARD_MAX_UPLOAD_BYTES` | `5242880` | Maximum CSV upload size |
| `FINGUARD_MAX_BATCH_RECORDS` | `250` | Maximum rows per batch request |

## Start the API

Run from the repository root so the `backend` package is importable:

```bash
uvicorn backend.app.main:app --reload
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /` | Service status |
| `GET /health` | API, database, and loaded-model availability |
| `GET /model/info` | Saved model name, run ID, input count, class mapping, and saved test metrics |
| `POST /predict` | Predict one source-shaped Telco customer |
| `POST /predict/batch` | Predict a JSON list; invalid rows return row-level errors |
| `POST /upload-csv` | Validate and score a CSV; mixed-validity files return row-level results |
| `GET /customers` | Paginated prediction history (`limit`, `offset`) |
| `GET /customers/{id}` | Retrieve one prediction history record by prediction ID |
| `GET /analytics/summary` | Aggregated stored predictions and configured risk bands |
| `POST /credit-risk/predict` | Predict one credit-card applicant |
| `POST /credit-risk/predict/batch` | Predict JSON applicant rows |
| `POST /credit-risk/upload-csv` | Validate and score a credit-risk CSV with row-level results |
| `GET /credit-risk/model/info` | Credit model and test comparison metrics |
| `GET /credit-risk/analytics/summary` | Aggregated credit predictions only |

Prediction inputs use the original customer attributes required by the saved feature generator. `customerID` is optional and is retained only as a customer reference; it is never a model feature. `TotalCharges` may be null or blank in CSV because the fitted numeric imputer handles it. Do not send the target field `Churn`; the API rejects it.

## Example requests

`POST /predict` (example feature values only; returned probabilities are computed by the saved model):

```json
{
  "customerID": "optional-reference",
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 89.9,
  "TotalCharges": 1078.8
}
```

The response contains `predicted_churn`, churn/stay probabilities, risk band, model run ID, timestamp, and customer-specific positive/negative log-odds contributors. Contributions explain the fitted model and do not establish causation.

For `POST /predict/batch`, send `{"customers": [<profile>, <profile>]}`. For `POST /upload-csv`, use multipart form data with the field name `file`; include all required source feature columns, omit `Churn`, and optionally include `customerID`. Invalid records are reported with their row numbers and are not silently discarded.

### CSV upload format and validation

Upload a UTF-8 CSV file (a UTF-8 BOM is accepted) with a `.csv` filename and a CSV content type. The default maximum is **5 MiB** and **250 data rows**; configure these with `FINGUARD_MAX_UPLOAD_BYTES` and `FINGUARD_MAX_BATCH_RECORDS`.

Required source columns are `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, and `MonthlyCharges`. `TotalCharges` is optional and may be blank; the saved preprocessing pipeline handles its missing value. `customerID` (or `customer_id`) is optional and is used only to associate the prediction with a customer. These are the original source fields expected by the API feature generator; the engineered model features are derived on the server.

The endpoint rejects non-CSV uploads, empty files or header-only files, malformed quoting, duplicate/blank headers, missing required headers, unknown columns, and any case variant of the target column `Churn`. An ASGI request guard caps the multipart body before file parsing, with a small allowance for multipart boundaries; the route then enforces the exact configured file-byte limit. Rows with missing required fields, invalid numeric values, out-of-range numbers, unsupported categories, or mismatched column counts are returned as row-level errors. Blank data lines are also reported. Validation messages omit submitted values. Valid rows in a mixed file are still scored and saved. If a nonblank customer ID occurs more than once in one uploaded file (after trimming whitespace), **all rows with that ID are rejected** and no duplicate prediction is inserted for those rows. Invalid rows are never saved; a later upload is a new prediction event and does not overwrite previous history.

Example:

```bash
curl -X POST http://127.0.0.1:8000/upload-csv \
  -F "file=@customers.csv"
```

The response includes `total_rows`, `successful_rows`, `failed_rows`, and an ordered `results` entry for each parsed data row. Each successful entry contains the standard prediction response and its local risk drivers; each invalid entry contains validation issues. Successful predictions are stored in SQLite with their optional customer ID and prediction explanation. Uploaded feature rows and CSV contents are not stored. The frontend can export successful results as a CSV without the target label.

## Persistence and privacy

SQLite stores prediction history: optional customer reference, predicted class, probabilities, risk band, timestamp, explanation summary, and model run ID. Raw customer feature rows and uploaded CSV contents are not persisted. Analytics describe predictions only; the API does not record observed churn outcomes.

CORS allows only the configured origins and does not enable credential sharing because this frontend uses no cookie-based authentication. The API currently has no authentication or authorization; keep it on a trusted development network.

## Tests

Install the requirements above, then from the repository root run:

```bash
python -m pytest backend/tests -q
```

Tests use an isolated temporary SQLite database and the existing saved model artifacts; they do not modify project datasets or model files.

### Credit-risk CSV upload

`POST /credit-risk/upload-csv` uses multipart field `file` and the UCI source feature names: `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`, `BILL_AMT1`–`BILL_AMT6`, and `PAY_AMT1`–`PAY_AMT6`. Optional source `ID` is echoed in results, excluded from model features, and not persisted. Unknown columns and target `default payment next month` are rejected. Invalid rows receive row-level issues while valid rows are scored and stored in the independent `credit_risk_predictions` table. The same configured byte and row limits apply.
