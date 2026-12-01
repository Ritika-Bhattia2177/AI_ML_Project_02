# FinGuard AI assignment compliance audit — Phase 14

Audit reflects repository code, saved artifacts, reports, and tests after Phase 14. Both saved models and the original datasets were preserved. Confusion matrices use `[[TN, FP], [FN, TP]]` for positive class 1.

## Requirement audit

| Requirement | Existing implementation | Evidence | Status | Action required |
|---|---|---|---|---|
| Feature engineering | Churn tenure/service/contract/payment features; credit rolling six-month summaries and repayment-delay flags | `backend/ml/src/feature_engineering.py`; `backend/ml/src/train_credit_risk.py::clean_and_engineer`; `backend/ml/reports/feature_engineering_report.md` | COMPLETE | None for assignment scope |
| Imbalanced classification | Churn uses balanced class weights and fold-specific balanced sample weights. Credit LR/tree use balanced class weights; Gradient Boosting uses unresampled stratified training data | `backend/ml/src/train_models.py`; `backend/ml/src/train_credit_risk.py`; model metadata/reports | COMPLETE | Report the distinct per-model approach when reproducing |
| Risk scoring | Separate probability bands, distinct from the 0.50 class threshold | `backend/ml/src/risk_explanations.py`; `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/risk_scoring_config.json`; `backend/ml/reports/credit_risk/risk_thresholds.json` | COMPLETE | Thresholds remain educational/business rules |
| Data cleaning | Churn validation/cleanup and credit code normalization, type conversion, and target validation | `backend/ml/src/preprocess_dataset.py`; `backend/ml/src/train_credit_risk.py`; respective preprocessing/inspection reports | COMPLETE | None |
| Missing-value handling | Churn blank TotalCharges handling plus train-fitted imputation; credit train-fitted median/mode imputation | `backend/ml/src/preprocess_dataset.py`; `backend/ml/src/train_models.py`; credit pipeline artifact | COMPLETE | None |
| Categorical encoding | One-hot encoding with unknown-category handling for both modules | Saved preprocessing pipelines; `backend/ml/src/train_models.py`; `backend/ml/src/train_credit_risk.py` | COMPLETE | None |
| Feature scaling | StandardScaler applied to numeric features in both modules | Saved preprocessing pipelines | COMPLETE | None |
| Logistic Regression | Trained, compared, and evaluated on the untouched test split for both tasks | Churn `backend/ml/models/telco_churn_20261125T162655Z/model_comparison.csv`; credit `backend/ml/reports/credit_risk/evaluation_report.md` | COMPLETE | None |
| Decision Tree | Trained, compared, and evaluated on the untouched test split for both tasks | Same churn comparison artifact; credit evaluation report | COMPLETE | None |
| Gradient Boosting | Trained, compared, and evaluated on the untouched test split for both tasks | Same churn comparison artifact; credit evaluation report | COMPLETE | None |
| Churn probability / loan default risk prediction | Churn returns churn and stay probabilities; credit returns next-month default probability | `backend/app/services/prediction_service.py`; `backend/app/services/credit_risk_service.py`; API routes | COMPLETE | None |
| Key risk drivers | Churn signed coefficient contributions; credit one-feature reference perturbation sensitivity | `backend/ml/src/risk_explanations.py`; `backend/app/services/credit_risk_service.py::predict_credit` | COMPLETE | Explanations are associations/sensitivity, not causation |
| Precision, Recall, F1, ROC-AUC, Confusion Matrix | All three estimators report all requested metrics for both datasets | Churn comparison CSV, test JSON, and confusion matrix PNGs; credit evaluation report/JSON | COMPLETE | See model result tables below |
| Credit-risk prediction service | Individual, JSON batch, and CSV endpoints; validation, categories, explanations, separate persistence and analytics | `backend/app/routes/credit_risk_routes.py`; `backend/app/services/credit_risk_service.py`; `backend/app/models.py` | COMPLETE | None |
| Credit-risk CSV schema and row validation | Required schema fields, optional source ID, target/unknown/duplicate checks, input validation, per-row errors, size/row limits | `/credit-risk/upload-csv`; `CreditRiskProfile`; `backend/app/middleware.py` | COMPLETE | None |
| FastAPI module separation | Credit routes and schema are separate; existing churn paths and response schemas remain | `backend/app/routes/credit_risk_routes.py`; `backend/app/schemas.py`; `backend/tests/test_credit_risk.py` | COMPLETE | None |
| Credit-risk CSV frontend | File selection/drop, downloadable exact-schema template, upload progress, row counts/errors, search/filter, results table, successful-only export | `frontend/src/pages/CreditRiskBatch.jsx`; `frontend/src/services/creditRiskCsv.js`; API client | COMPLETE | Browser interaction itself not exercised |
| Frontend module navigation | Clear churn prediction/batch and credit prediction/batch destinations plus analytics and model information | `frontend/src/components/Sidebar.jsx`; `frontend/src/App.jsx` | COMPLETE | None |
| Automated tests | CSV schema rejection, invalid-row reporting, valid batch predictions, database persistence, limits, churn continuity, and export formatting | `backend/tests/test_credit_risk.py`; `backend/tests/test_api.py`; `frontend/src/services/creditRiskCsv.test.js` | COMPLETE | 30 backend tests and 2 frontend unit tests pass |
| Frontend lint and production build | Both commands pass | `frontend/package.json` scripts | COMPLETE | Browser interaction itself not exercised |
| Browser automation | No browser automation was run in this environment | Manual workflow checklist in root README | PARTIAL | Run checklist in a browser before claiming UI interaction validation |
| Documentation | Root README, plan, and this requirement-by-requirement audit cover provenance, methods, endpoints, metrics, risk scoring, and limitations | `README.md`; `PROJECT_PLAN.md`; this file | COMPLETE | None |

## Dataset provenance and credit model results

Credit-risk data is UCI's [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its binary target is next-month default. The downloaded original workbook is in `backend/ml/data/raw/default of credit card clients.xls`; the original churn dataset was not changed.

The credit split is stratified 80/20 (24,000 training, 6,000 test; seed 42). Five-fold stratified CV on training alone chose hyperparameters and selected the winner by F1. Test partition was reserved for final evaluation. Training-only preprocessing prevents leakage. The credit test class counts are 4,673 non-default and 1,327 default. Model values below are generated from the held-out test partition; no synthetic values are used.

| Credit model | Precision | Recall | F1 | ROC-AUC | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Logistic Regression | 0.4257 | 0.6194 | 0.5046 | 0.7360 | `[[3564, 1109], [505, 822]]` |
| Decision Tree (selected) | 0.4416 | 0.6330 | 0.5203 | 0.7607 | `[[3611, 1062], [487, 840]]` |
| Gradient Boosting | 0.6825 | 0.3466 | 0.4598 | 0.7751 | `[[4459, 214], [867, 460]]` |

Decision Tree was selected because its training CV F1 (0.5302) was highest; selection did not use test results. Its held-out accuracy is 0.7418, reported for reference but not used as the selection criterion.

## Churn model results

These values come from the existing committed run `telco_churn_20261125T162655Z`. Its split is stratified 80/20 (5,634 training, 1,409 test; seed 42); hyperparameter/model selection used training-fold CV, leaving test metrics for reporting.

| Churn model | Precision | Recall | F1 | ROC-AUC | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Logistic Regression (selected production model) | 0.5043 | 0.7888 | 0.6152 | 0.8335 | `[[745, 290], [79, 295]]` |
| Decision Tree | 0.5222 | 0.7246 | 0.6069 | 0.8228 | `[[787, 248], [103, 271]]` |
| Gradient Boosting | 0.5166 | 0.7888 | 0.6243 | 0.8325 | `[[759, 276], [79, 295]]` |

The saved churn production model remains Logistic Regression, selected by the existing training-CV F1 rule and interpretability considerations. The test F1 values are reported after selection and do not change that choice.

## Test and demonstration status

- Backend: `PYTHONPATH=. .venv/bin/pytest -q backend/tests` — **30 passed**, one upstream Starlette/httpx deprecation warning.
- Frontend unit tests: `npm test` — **2 passed** (CSV template schema and successful-only export/escaping).
- Frontend: `npm run lint` — passed; `npm run build` — passed.
- Browser: **not run**. Use the manual browser checklist in README for churn and credit forms, both batch uploads, row validation, filters/export, mobile navigation, and confirming churn workflows still work.

Missing assignment features: none identified. Remaining limitations: both datasets are historical educational benchmarks. The credit model is not suitable for real lending decisions. Risk bands are not validated policy. Sensitivity explanations are not causal. Authentication and authorization are not implemented.
