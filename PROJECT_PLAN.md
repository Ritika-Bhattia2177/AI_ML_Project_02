# FinGuard AI — Project Plan and Implemented Architecture

## Scope and status

FinGuard AI predicts customer churn from the IBM Telco Customer Churn sample and credit-card default from the UCI Default of Credit Card Clients sample. Modules have separate datasets, pipelines, risk scoring, endpoints, and prediction history tables.

## Architecture

```mermaid
flowchart LR
  Analyst[Analyst] --> UI[React + Vite frontend]
  UI -->|JSON / multipart CSV| API[FastAPI + Pydantic]
  API --> Churn[Churn feature generation + saved pipeline]
  API --> Credit[Credit profile features + saved pipeline]
  Churn --> DB[(Separate SQLite prediction tables)]
  Credit --> DB
  UI -->|history and summary requests| API
  API --> DB
```

The frontend handles churn individual and CSV input plus credit-risk individual input and result display. FastAPI validates input, loads separate saved artifacts at startup, applies module-specific feature logic and fitted pipelines, computes explanations and risk bands, and persists prediction summaries in separate tables. SQLite does not store raw feature rows or uploaded files.

## Implemented repository structure

```text
.
├── PROJECT_PLAN.md
├── README.md
├── backend/
│   ├── app/                 # FastAPI routes, schemas, services, SQLite model
│   ├── ml/
│   │   ├── data/raw/        # IBM Telco source CSV (kept unchanged)
│   │   ├── data/processed/  # Cleaned/engineered CSVs and fixed split indices
│   │   ├── models/          # Versioned model, preprocessing and metadata artifacts
│   │   ├── reports/         # Data, EDA, model and risk reports/charts
│   │   └── src/             # Inspection, preprocessing, EDA, training, inference logic
│   ├── tests/               # API and workflow tests; temporary SQLite databases
│   ├── requirements.txt
│   └── README.md
└── frontend/
    ├── src/components/      # Shared layout, navigation and UI components
    ├── src/context/         # Theme preferences
    ├── src/hooks/           # Shared API data loading
    ├── src/pages/           # Churn and credit individual/batch workflows
    ├── src/services/        # API client and batch CSV export
    ├── package.json
    └── README.md
```

## Dataset and preprocessing

The source is the IBM Telco Customer Churn sample documented in `backend/ml/reports/dataset_inspection_report.txt`. It contains 7,043 rows and 21 columns. The target `Churn` is encoded as 0 for No and 1 for Yes. There are 11 blank `TotalCharges` values; those records have zero tenure and are retained. The raw CSV is not modified.

The preprocessing script trims whitespace, converts `TotalCharges` to numeric, validates the known columns, ranges, and categories, checks duplicate records and IDs, and creates a stratified 80/20 split with `random_state=42`. The saved split indices keep training and testing membership stable. Numeric inputs use median imputation and standard scaling; categories use most-frequent imputation and one-hot encoding with unknown-category tolerance. Fitted transformations are trained on training data only.

## Feature engineering and model training

The reusable feature function derives `TenureGroup`, `TotalServices`, contract/service flags, and `AverageMonthlySpend`. The selected model uses 14 features: four numeric and ten categorical inputs. `customerID` is kept only for record tracking; `Churn` is the label. Neither is a predictor.

Phase 6 compared Logistic Regression, Decision Tree, and Gradient Boosting using stratified cross-validation on the training split. Class imbalance was handled with balanced class weights for Logistic Regression and Decision Tree, and fold-specific balanced sample weights for Gradient Boosting. No SMOTE was applied. The saved Logistic Regression model was selected using the predefined training cross-validation F1 rule and interpretability; the test set was held for evaluation.

## Prediction and risk scoring

At runtime, API profiles and valid CSV rows use the same feature-generation function and saved preprocessing/model pipeline. The model returns churn probability and class (class threshold 0.50); stay probability is one minus churn probability. The separately configured risk bands are:

- Low Risk: 0–30% inclusive
- Medium Risk: above 30% through 60%
- High Risk: above 60% through 80%
- Critical Risk: above 80% through 100%

The risk bands are configurable business rules, not validated business outcomes. Customer explanations decompose the fitted Logistic Regression prediction into signed log-odds contributions using the actual input values. They describe model associations, not causation.

## Credit-risk workflow

The separate credit workflow uses UCI's Default of Credit Card Clients workbook (30,000 rows, 23 predictors plus ID and target), target `default payment next month` (1 = default). Provenance and CC BY 4.0 source license are recorded in the root README and training metadata. The cleaner excludes `ID`, normalizes undocumented education/marriage codes, and engineers six-month mean bill/payment, largest positive repayment delay, and any-delay flag. Median imputation and standard scaling apply to numeric features; mode imputation and one-hot encoding apply to categorical codes. A stratified 80/20 split and five-fold CV use the training split only. Logistic Regression and Decision Tree use `class_weight=balanced`; Gradient Boosting uses original stratified observations without resampling. Held-out comparison and confusion matrices are in `backend/ml/reports/credit_risk/evaluation_report.md`; Decision Tree was selected by training CV F1. Thresholds in `backend/ml/reports/credit_risk/risk_thresholds.json` are configurable educational categories, not lending policy. Local drivers are single-feature reference perturbations and do not claim causation.

## API and persistence

The current API routes are `GET /`, `GET /health`, `GET /model/info`, `POST /predict`, `POST /predict/batch`, `POST /upload-csv`, `GET /customers`, `GET /customers/{id}`, and `GET /analytics/summary`. CSV uploads are bounded by configured byte and row limits and return row-level validation issues. Valid rows can be scored when other rows are invalid. Duplicate nonblank customer IDs within one CSV are rejected for every occurrence.

Credit risk adds `POST /credit-risk/predict`, `POST /credit-risk/predict/batch`, `POST /credit-risk/upload-csv`, `GET /credit-risk/model/info`, and `GET /credit-risk/analytics/summary`. Credit predictions persist separately in `credit_risk_predictions`. CSV requires the dataset feature columns, accepts optional source ID for response display, rejects target/unknown columns, and reports per-row errors. The frontend supports selection/drop, template, progress, counts, table filtering/search, and successful-result export.

SQLite stores prediction class, probabilities, risk band, optional customer reference, timestamp, model run ID, and explanation. It does not store raw customer feature rows, uploaded CSV files, or actual churn outcomes. Analytics therefore summarize model predictions, not observed retention or churn.

## Frontend pages

- `/dashboard`: saved prediction totals, risk and class charts.
- `/predict`: individual customer form and local explanation.
- `/credit-risk`: credit-card default probability, category, local sensitivity factors, and model evaluation metrics.
- `/credit-risk/batch-prediction`: credit CSV template/upload, validation, row results, search, filters, and export.
- `/batch-prediction`: CSV upload/template, validation results, search and filters, risk distribution, export.
- `/customers` and `/customers/:id`: searchable/paginated prediction history and details.
- `/analytics`: aggregate model prediction charts.
- `/model-info`: saved classifier, feature count and held-out metrics.
- `/settings`: browser theme/page-size preferences and API health.

## Demonstration readiness and limitations

Backend tests use temporary databases. Frontend lint and production build run through npm scripts. Browser-level interaction testing is outstanding; use the manual checklist in the README. The project has no authentication or authorization; keep the API on a trusted development network. Metrics come from historical held-out samples and do not guarantee real-world performance. Neither module establishes actual future outcomes, and credit default scores are unsuitable for lending decisions.

Installation, environment variables, commands, dataset provenance, endpoint details, current metrics, and a manual demonstration checklist are maintained in the root `README.md`.
