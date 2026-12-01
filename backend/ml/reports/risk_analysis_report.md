# FinGuard AI — Risk Analysis and Explainability

Selected model: **Logistic Regression** from run `20261125T162655Z`.
Evaluation used the untouched Phase 3 test set: **1,409 rows**. No model was fit, tuned, or altered in this phase.

## Test-set evaluation

The saved model was reevaluated against the exact test rows. Metrics were checked against Phase 6's saved evaluation.

| Metric | Value |
| --- | ---: |
| Precision (Churn=1) | 0.5043 |
| Recall (Churn=1) | 0.7888 |
| F1 (Churn=1) | 0.6152 |
| ROC-AUC | 0.8335 |
| Average precision | 0.6038 |

Confusion matrix, rows=actual [No, Yes], columns=predicted [No, Yes]:

`[[745, 290], [79, 295]]`

Classification report:

```text
              precision    recall  f1-score   support

No churn (0)     0.9041    0.7198    0.8015      1035
   Churn (1)     0.5043    0.7888    0.6152       374

    accuracy                         0.7381      1409
   macro avg     0.7042    0.7543    0.7084      1409
weighted avg     0.7980    0.7381    0.7521      1409
```

## Global feature influence

Permutation importance shuffled each raw model input on the held-out test data and measured the decrease in ROC-AUC (20 repeats, random_state=42). It is a model reliance measure on this sample, not causation; correlated inputs can share or mask importance.

| feature | importance_mean | importance_std |
| --- | --- | --- |
| Contract | 0.0579 | 0.0092 |
| TenureGroup | 0.0555 | 0.0070 |
| InternetService | 0.0264 | 0.0047 |
| TotalServices | 0.0092 | 0.0034 |
| MonthlyCharges | 0.0077 | 0.0022 |
| OnlineSecurity | 0.0076 | 0.0030 |
| TechSupport | 0.0064 | 0.0027 |

Logistic Regression coefficients provide direction in the fitted model's transformed log-odds. Numeric coefficients correspond to a one-standard-deviation increase. One-hot coefficients correspond to the active category term in the model's encoding; because all levels are encoded and regularization is used, interpret them as this model's parameterization rather than a standalone category-versus-reference causal effect.

### Largest positive coefficient terms

| display_label | coefficient_log_odds | odds_ratio_for_one_transformed_unit |
| --- | --- | --- |
| TenureGroup = New | 0.8891 | 2.4330 |
| Contract = Month-to-month | 0.7744 | 2.1692 |
| InternetService = Fiber optic | 0.5324 | 1.7031 |
| TotalServices (per standardized unit) | 0.3929 | 1.4813 |
| OnlineSecurity = No | 0.3045 | 1.3560 |
| PaymentMethod = Electronic check | 0.2613 | 1.2986 |

### Largest negative coefficient terms

| display_label | coefficient_log_odds | odds_ratio_for_one_transformed_unit |
| --- | --- | --- |
| Contract = Two year | -0.9459 | 0.3883 |
| TenureGroup = Very Long | -0.7067 | 0.4933 |
| InternetService = DSL | -0.4823 | 0.6174 |
| PaperlessBilling = No | -0.3138 | 0.7307 |
| TenureGroup = Long | -0.3078 | 0.7350 |
| OnlineSecurity = No internet service | -0.3065 | 0.7360 |

A positive term raises the fitted model log-odds when active; a negative term lowers it. Global permutation importance ranks overall test-set influence but does not provide direction.

## Customer-level explanation method

`explain_customer(record, model_pipeline, thresholds, top_n)` reuses Phase 5 `generate_features()` for source-shaped records, selects the saved model input columns, and applies the saved preprocessing and Logistic Regression pipeline. It computes each transformed input's coefficient × transformed value contribution, maps one-hot terms back to their source feature and observed level, and verifies that the contributions plus model intercept reconstruct the model probability. Top positive and negative log-odds contributions are returned with that customer's actual feature values. These are model associations, not reasons or causes for an individual customer's behavior.

## Risk scoring

Risk bands are configurable in `risk_scoring_config.json`: Low 0–30% inclusive, Medium >30–60% inclusive, High >60–80% inclusive, Critical >80–100%. The classifier's predicted class remains based on its 0.50 threshold; the risk bands are a separate communication scale.

Boundary validation:

| probability | risk_level |
| --- | --- |
| 0.30 | Low Risk |
| 0.300001 | Medium Risk |
| 0.60 | Medium Risk |
| 0.600001 | High Risk |
| 0.80 | High Risk |
| 0.800001 | Critical Risk |

## Individual customer validation examples

These are actual customer rows selected from the untouched test partition by predicted probability. The explanation function received only customer features (no customerID or Churn). Probabilities, risk assignments, feature references, and repeatability checks passed.

| Test row | Churn probability | Predicted class | Risk | Factors increasing risk (log-odds) | Factors decreasing risk (log-odds) |
| ---: | ---: | --- | --- | --- | --- |
| Test row 2034 | 0.1498 | No Churn (0) | Low Risk | TechSupport=No (+0.243 log-odds); TotalServices=5 (+0.141 log-odds); PaperlessBilling=Yes (+0.057 log-odds) | InternetService=DSL (-0.482 log-odds); TenureGroup=Long (-0.308 log-odds); OnlineSecurity=Yes (-0.254 log-odds) |
| Test row 6292 | 0.4486 | No Churn (0) | Medium Risk | InternetService=Fiber optic (+0.532 log-odds); TotalServices=6 (+0.310 log-odds); OnlineSecurity=No (+0.305 log-odds) | PaperlessBilling=No (-0.314 log-odds); TenureGroup=Long (-0.308 log-odds); MonthlyCharges=100.0 (-0.284 log-odds) |
| Test row 3550 | 0.7000 | Churn (1) | High Risk | Contract=Month-to-month (+0.774 log-odds); InternetService=Fiber optic (+0.532 log-odds); OnlineSecurity=No (+0.305 log-odds) | MonthlyCharges=96.2 (-0.253 log-odds); TechSupport=Yes (-0.193 log-odds); TenureGroup=Medium (-0.131 log-odds) |

## Visualizations

- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/global_feature_importance.png`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/top_churn_risk_drivers.png`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/roc_curve.png`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/precision_recall_curve.png`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/confusion_matrix.png`

## Saved results and validation

- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/evaluation_metrics.json`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/permutation_importance.csv`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/logistic_regression_coefficients.csv`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/coefficient_importance_by_input_feature.csv`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/risk_scoring_config.json`
- `backend/ml/reports/model_evaluation/phase7_20261125T162655Z_2/individual_customer_validation.json`
- Reusable implementation: `backend/ml/src/risk_explanations.py`.
- Target and identifier leakage checks passed; neither is in model input features.
- Test probabilities are finite and within [0, 1]; probability/risk boundaries passed.
- Repeated explanation calls for the same input returned identical probability and factors.
- Phase 3 test indices, engineered data, selected model, and preprocessing artifacts were only read; no existing model or dataset artifact was overwritten.
- No SHAP dependency was added; exact linear-model contributions were available from the saved Logistic Regression coefficients.

Feature importance and local contributions describe fitted model behavior. They do not prove causation or establish an operational retention policy.
