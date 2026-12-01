# FinGuard AI — Customer Churn and Credit Risk Prediction

FinGuard AI is a full-stack educational application with separate customer churn and credit-card default prediction modules. It combines a React interface, FastAPI services, separate scikit-learn pipelines, and SQLite prediction history.

## Problem and objectives

Customer churn is the event that a customer ends service. This project demonstrates how historical customer and service attributes can estimate churn probability, present a model-based risk band, and explain the fitted classifier's contributions. Its objective is a reproducible supervised learning workflow connected to individual and CSV batch prediction flows. A prediction is an estimate; it does not confirm that a customer will leave.

## Features

- Individual churn predictions with churn/stay probabilities, configurable risk bands, and customer-specific model explanations.
- Separate credit-risk prediction using the UCI Default of Credit Card Clients dataset, with default probability, educational risk bands, and local model sensitivity factors.
- Credit-risk CSV batch prediction with schema validation, row errors, progress, search/filtering, and successful-row export.
- JSON and CSV batch predictions with row-level validation errors, duplicate-ID checks, and CSV export.
- Searchable prediction history, customer details, analytics, and saved model information.
- Reproducible preprocessing, feature generation, stratified split, model evaluation, and saved model artifacts.
- SQLite stores prediction summaries and explanations. Customer feature rows and uploaded CSV files are not persisted.

## Technology

- Frontend: React, Vite, Tailwind CSS, Axios, Recharts, Lucide React.
- Backend: Python, FastAPI, Pydantic, SQLAlchemy, SQLite.
- Machine learning: Pandas, NumPy, scikit-learn, Joblib, Matplotlib, Seaborn.

## Project structure

```text
.
├── backend/
│   ├── app/                 # FastAPI routes, schemas, services, SQLite model
│   ├── ml/
│   │   ├── data/raw/        # Immutable source dataset
│   │   ├── data/processed/  # Cleaned, engineered data and fixed split
│   │   ├── models/          # Versioned model and preprocessing artifacts
│   │   ├── reports/         # Data, EDA, evaluation and risk reports/charts
│   │   └── src/             # Reproducible ML workflow and feature logic
│   ├── tests/               # API tests using temporary SQLite databases
│   └── README.md
├── frontend/
│   ├── src/components/      # Shared layout and interface components
│   ├── src/pages/           # Dashboard, predictions, history, analytics, settings
│   ├── src/services/        # API client and batch CSV export
│   └── README.md
├── PROJECT_PLAN.md
└── README.md
```

## Architecture overview

```mermaid
flowchart LR
  Analyst[Analyst] --> React[React + Vite]
  React -->|JSON profile or multipart CSV| API[FastAPI + Pydantic]
  API --> Churn[Churn features + saved pipeline]
  API --> Credit[Credit features + saved pipeline]
  Churn --> SQLite[(Separate prediction history tables)]
  Credit --> SQLite
  React -->|History, health, analytics| API
  API --> SQLite
```

For each prediction, the backend validates the original customer fields, derives the same engineered features used during training, selects the saved 14-feature order, and applies the already-fitted preprocessing/model pipeline. It returns churn probability, predicted class, stay probability, risk band, and model-derived drivers. The frontend presents the result; it does not calculate predictions.

## Installation and configuration

Use Python 3.12 or newer and Node.js/npm compatible with the Vite version in `frontend/package-lock.json`. The backend pins scikit-learn to the version used to serialize the saved Joblib model.

From the repository root, create a Python environment and install the backend development requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
```

Configure backend environment variables by copying `backend/.env.example` to `backend/.env` and exporting the values in your shell. The application does not automatically load `.env` files. For example:

```bash
export FINGUARD_DATABASE_URL='sqlite:///data/finguard.sqlite3'
export FINGUARD_CORS_ORIGINS='http://localhost:5173'
export FINGUARD_MAX_UPLOAD_BYTES='5242880'
export FINGUARD_MAX_BATCH_RECORDS='250'
```

Relative SQLite and model paths are resolved from `backend/`. On first API startup, SQLite creates `backend/data/finguard.sqlite3`. To select a particular saved model run or risk configuration, set `FINGUARD_MODEL_RUN_DIR` and `FINGUARD_RISK_CONFIG` as shown in `backend/.env.example`.

For the frontend, create its local environment file and set the API origin if needed:

```bash
cd frontend
npm install
cp .env.example .env
```

`VITE_API_BASE_URL` defaults to `http://127.0.0.1:8000`. The backend CORS allowlist must contain the browser's frontend origin (default `http://localhost:5173`).

## Start the application

Run these in separate terminals from the repository root:

```bash
# Terminal 1: activate .venv first
uvicorn backend.app.main:app --reload
```

```bash
# Terminal 2
cd frontend
npm run dev
```

Open the Vite URL, normally `http://localhost:5173`. FastAPI interactive documentation is at `http://127.0.0.1:8000/docs`.

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Service status |
| GET | `/health` | Database and model health |
| GET | `/model/info` | Active saved model and test metrics |
| POST | `/predict` | One customer prediction |
| POST | `/predict/batch` | JSON batch with row-level results |
| POST | `/upload-csv` | Validated CSV batch prediction |
| GET | `/customers` | Paginated prediction history |
| GET | `/customers/{id}` | One saved prediction and explanation |
| GET | `/analytics/summary` | Summary of stored predictions |
| POST | `/credit-risk/predict` | One credit-risk prediction |
| POST | `/credit-risk/predict/batch` | JSON batch of credit applicants |
| POST | `/credit-risk/upload-csv` | Validated credit-risk CSV batch prediction |
| GET | `/credit-risk/model/info` | Credit model and comparison metrics |
| GET | `/credit-risk/analytics/summary` | Separate credit prediction summary |

CSV requests use multipart form data with the field name `file`. Required input columns, value rules, row/file limits, and an example command are documented in [backend/README.md](backend/README.md). The `/batch-prediction` frontend route includes a downloadable header template and export.

Frontend routes are `/dashboard` (portfolio summary), `/predict` (churn form), `/batch-prediction` (churn CSV workflow), `/credit-risk` (credit form), `/credit-risk/batch-prediction` (credit CSV workflow), `/customers` and `/customers/:id` (churn history and details), `/analytics`, `/model-info`, and `/settings`.

## Machine learning pipeline

The ML scripts in `backend/ml/src/` inspect the source data, clean and validate it, preserve the Phase 3 stratified 80/20 split, derive prediction-time features, and train/evaluate Logistic Regression, Decision Tree, and Gradient Boosting models. `TotalCharges` is converted to numeric; its 11 blank values occur at zero tenure and remain available for imputation. Numeric features use median imputation and standard scaling; categorical features use most-frequent imputation and one-hot encoding. The split is stratified with `random_state=42`, and fitted preprocessing is learned on training data only.

Feature engineering derives `TenureGroup`, `TotalServices`, `IsLongTermContract`, `HasOnlineSecurity`, `HasTechSupport`, `HasAutomaticPayment`, and `AverageMonthlySpend`. The selected model uses 14 inputs: SeniorCitizen, MonthlyCharges, TotalServices, AverageMonthlySpend, gender, Partner, Dependents, TenureGroup, InternetService, OnlineSecurity, TechSupport, Contract, PaperlessBilling, and PaymentMethod. `customerID` is retained only as an optional record reference and `Churn` is the target, never an input.

The saved Logistic Regression pipeline and feature-generation logic load at API startup; inference does not train or tune a model. Individual and batch requests use this same inference path. The explanation service computes signed contributions from fitted coefficients and transformed customer values, then checks that the contributions reconstruct the model probability.

## Model evaluation and risk scoring

The selected model's existing held-out evaluation results are precision **0.504**, recall **0.789**, F1-score **0.615**, and ROC-AUC **0.833** (Churn=1 is the positive class). Evaluation used the fixed 1,409-row test split; these historical sample metrics do not guarantee future or real-world performance.

The predicted probability maps to configurable business-rule bands: **Low Risk** from 0% through 30%, **Medium Risk** above 30% through 60%, **High Risk** above 60% through 80%, and **Critical Risk** above 80% through 100%. Risk level is separate from the classifier's 0.50 class threshold. These bands have not been validated against business outcomes.

The current model is an experimental churn classifier trained on the supplied IBM Telco sample. Reported test metrics are historical evaluation results, not guarantees of future performance. Risk bands categorize model probability; local explanations describe fitted model associations and do not establish causation.

## Dataset source and limitations

The raw file is the IBM Telco Customer Churn sample from [IBM's GitHub repository](https://github.com/IBM/telco-customer-churn-on-icp4d), downloaded from its `data/Telco-Customer-Churn.csv` path and stored at `backend/ml/data/raw/telco_customer_churn.csv`. The repository contains an Apache License 2.0 file; as recorded in the [dataset inspection report](backend/ml/reports/dataset_inspection_report.txt), verify the license's applicability to the dataset itself before redistribution.

## Credit-risk module

The credit-risk workflow uses the UCI [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) dataset (DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H)), licensed CC BY 4.0. The source workbook is stored separately at `backend/ml/data/raw/default of credit card clients.xls`; the original churn files are untouched. The outcome is whether the client defaulted on the following month's payment. Features include credit limit, demographic codes, age, six repayment status values, six statement balances, and six payment amounts. `ID` is excluded. Source undocumented education codes 0/5/6 and marriage code 0 are mapped to documented Other categories. The cleaned and engineered data is saved under `backend/ml/data/processed/credit_risk_cleaned.csv`.

Feature engineering summarizes six-month mean statement balance and payment, the maximum positive repayment delay, and an any-positive-delay flag. Numeric data is median-imputed and standardized; categorical codes are most-frequent imputed and one-hot encoded. A stratified 80/20 split with random seed 42 is used. Logistic Regression and Decision Tree use balanced class weights. Gradient Boosting is trained without synthetic resampling. Grid selection uses five-fold stratified training-only F1; the test partition is reserved for final reporting. All three algorithms are compared in `backend/ml/reports/credit_risk/evaluation_report.md`. The selected Decision Tree maximizes training CV F1; evaluation metrics and confusion matrices are in the same report. The pipeline and preprocessing artifacts live separately under `backend/ml/models/credit_risk_uci_20261126/`.

Credit default risk bands (Low <=10%, Moderate <=25%, High <=50%, Very High >50%) are configurable in `backend/ml/reports/credit_risk/risk_thresholds.json`. They are educational communication bands, not validated lending rules. The local explanation replaces one input at a time with a training reference value and reports the probability difference; these are model sensitivities, not causal explanations. This historical dataset/model is unsuitable for real approvals or denials.

Credit-risk API endpoints: `POST /credit-risk/predict`, `POST /credit-risk/predict/batch`, `POST /credit-risk/upload-csv`, `GET /credit-risk/model/info`, and `GET /credit-risk/analytics/summary`. CSV requires the 23 dataset predictors; optional source `ID` is returned with each result, excluded from model features, and not stored. The target `default payment next month` is rejected. Valid rows are predicted and persisted separately; invalid rows return validation errors without persistence. Use **Credit risk batch prediction** in the sidebar to download the template, select/drop a CSV, review row status, search/filter, and export successful predictions only.

To reproduce credit-risk preprocessing and evaluation after installing backend dependencies, run `.venv/bin/python backend/ml/src/train_credit_risk.py` from the project root. It reads the committed UCI workbook and regenerates separate model artifacts and reports.

The sample has 7,043 customer rows and a `Churn` label, including 11 blank `TotalCharges` values associated with zero-tenure records. It is a historical sample rather than a live or representative population guarantee. The model has no temporal validation or observed outcomes from application users; application analytics summarize predictions only.

## Testing and quality checks

From the repository root, with the backend environment active:

```bash
PYTHONPATH=. python -m pytest backend/tests -q
```

The backend API tests use a temporary SQLite database. For frontend checks:

```bash
cd frontend
npm test
npm run lint
npm run build
```

ML workflow scripts and their inputs/outputs are described in `PROJECT_PLAN.md` and the phase reports under `backend/ml/reports/`. Do not run preprocessing or training scripts when only starting the application; startup uses saved artifacts.

## Current limitations

- There is no authentication, authorization, or role-based access control. Do not expose the development service to an untrusted network.
- SQLite history contains optional customer IDs, probabilities, risk bands, timestamps, and explanations; configure access and retention appropriately for your environment.
- No customer feature rows, actual outcome labels, or uploaded CSV contents are stored, so analytics cannot measure realized churn.
- Both models and thresholds are historical educational artifacts and are not validated for real-world business or lending decisions.
- Credit-risk category thresholds are communication rules, not lending policy. Local sensitivity factors do not prove causation.
- Browser interactions were not automated or claimed as passed.
- Neither module stores actual outcome labels, so analytics summarize predictions only.

## Manual demonstration checklist

Browser automation was not available during final review. After starting the app, use this checklist in a browser and repeat key pages at a narrow/mobile viewport:

1. Open `/dashboard`, check the loading/empty or analytics states, and navigate between pages.
2. Submit a profile at `/predict`; inspect churn and stay probabilities, risk band, and customer-specific factors.
3. Open `/customers`, search/filter history, open the saved record, and inspect its details and explanation.
4. Open `/analytics` and `/model-info`; review the charts, model name, and saved metrics.
5. Open `/batch-prediction`; download the template, upload a multi-row CSV with the file picker, and repeat with drag-and-drop.
6. Include an invalid row in a test CSV; check its row-level errors and the valid/invalid summary.
7. Search and filter the batch results, export valid rows, and confirm the output has no `Churn` target column.
8. Check keyboard focus, form labels, mobile navigation, tables at narrow widths, and visible loading/error/empty states.
9. Choose **Credit risk** in the sidebar; submit the default sample profile and inspect probability, category, sensitivity factors, and model metrics.
10. Try invalid credit inputs (such as age below 18 or a missing repayment month); confirm validation appears.
11. Call `POST /credit-risk/predict/batch` with two valid profiles and verify results and separate `/credit-risk/analytics/summary` counts.
12. Open `/credit-risk/batch-prediction`; download the template and confirm the actual source predictors, optional `ID`, and absence of the target.
13. Test file selection and drag/drop with mixed valid and invalid rows; inspect upload progress, row errors, and success/failure counts.
14. Search and filter the results, export successful predictions, and confirm the target does not appear in the export.
15. Return to churn pages and verify credit predictions do not appear in churn history or analytics.

## Starting the complete application

From the repository root, use two terminals:

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --reload
```

```bash
cd frontend
npm run dev
```

The frontend runs at the Vite URL (normally `http://localhost:5173`) and the API at `http://127.0.0.1:8000`. To reproduce credit-risk training and reports, run `.venv/bin/python backend/ml/src/train_credit_risk.py` from the repository root. Model training is not needed for application startup.
