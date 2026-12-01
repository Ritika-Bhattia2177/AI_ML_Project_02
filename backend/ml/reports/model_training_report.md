# FinGuard AI — Model Training and Comparison

Run ID: `20261125T162655Z`

## Dataset and fixed split

- Engineered dataset: `backend/ml/data/processed/engineered_customer_churn.csv` — 7,043 records.
- Phase 3 split: 5,634 training records and 1,409 test records; membership loaded from `backend/ml/data/processed/train_test_split_indices.csv` and verified against `test_size=0.20`, `random_state=42`, stratified on Churn.
- Training class counts: No=4,139, Yes=1,495 (26.54% positive).
- Test class counts: No=1,035, Yes=374 (26.54% positive).
- `customerID` was retained only for split alignment and record tracking. It was excluded from `X`; `Churn` was separated as `y` and excluded from all predictors.

## Model feature set

- Numeric inputs: SeniorCitizen, MonthlyCharges, TotalServices, AverageMonthlySpend.
- Categorical inputs: gender, Partner, Dependents, TenureGroup, InternetService, OnlineSecurity, TechSupport, Contract, PaperlessBilling, PaymentMethod.
- `TenureGroup` replaces continuous tenure, `AverageMonthlySpend` replaces the pair `tenure`/`TotalCharges`, and `TotalServices` summarizes several individual service columns. Original `Contract`, `InternetService`, `OnlineSecurity`, `TechSupport`, and `PaymentMethod` remain for their Phase 4 associations.
- Deterministic summary flags (`IsLongTermContract`, `HasOnlineSecurity`, `HasTechSupport`, `HasAutomaticPayment`) and source fields they duplicate were not added alongside each other.

## Preprocessing and leakage controls

- Reused `build_preprocessor()` from Phase 3 with the Phase 6 feature list: median imputation then StandardScaler for numeric inputs; most-frequent imputation then OneHotEncoder(handle_unknown='ignore') for categories.
- Preprocessing was inside each cross-validation fold. Each fold fitted imputation, scaling, and encoding only on that fold's training rows, then transformed its validation fold. Final pipelines were fitted only on the complete Phase 3 training split.
- Test rows were not used to fit preprocessing, tune parameters, set thresholds, or select a model. They were evaluated only after model selection was complete.
- The raw dataset, cleaned dataset, engineered dataset, and Phase 3 split index file were read-only during training; their input SHA-256 values are recorded in model metadata.

## Imbalance handling

Churn classes are imbalanced (about 73.46% No / 26.54% Yes). Logistic Regression and Decision Tree use `class_weight='balanced'`. Gradient Boosting has no class_weight parameter, so balanced sample weights are computed separately from each CV training fold's labels and from the full training labels for final refitting. No SMOTE/resampling was applied.

## Hyperparameter tuning and cross-validation

- Stratified 5-fold CV on the training split, shuffled with random_state=42.
- Candidate selection/tuning metric: mean F1 for positive class Churn=1 at threshold 0.50. Ties break by mean recall, then mean ROC-AUC; final model ties favor simplicity.
- Scored each candidate with accuracy, precision, recall, F1, and ROC-AUC. No training score was used for selection.

### Best CV candidate per model

| Model | Selected parameters | CV precision | CV recall | CV F1 | CV ROC-AUC | CV accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `{"C": 1.0}` | 0.5125 ± 0.0174 | 0.8000 ± 0.0141 | 0.6247 ± 0.0168 | 0.8419 ± 0.0090 | 0.7448 ± 0.0143 |
| Decision Tree | `{"max_depth": 4, "min_samples_leaf": 10}` | 0.5051 ± 0.0271 | 0.7666 ± 0.0170 | 0.6084 ± 0.0176 | 0.8238 ± 0.0098 | 0.7377 ± 0.0207 |
| Gradient Boosting | `{"learning_rate": 0.1, "max_depth": 2, "n_estimators": 100}` | 0.5111 ± 0.0144 | 0.7953 ± 0.0126 | 0.6223 ± 0.0142 | 0.8424 ± 0.0089 | 0.7437 ± 0.0118 |

All grid candidates and fold-summary metrics are saved in `backend/ml/models/telco_churn_20261125T162655Z/cross_validation_search_results.csv`.

## Held-out test evaluation

These metrics are for final reporting only. The positive class is churn (1); threshold is 0.50 for the class metrics.

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | Confusion matrix [[TN, FP], [FN, TP]] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 0.7381 | 0.5043 | 0.7888 | 0.6152 | 0.8335 | `[[745, 290], [79, 295]]` |
| Decision Tree | 0.7509 | 0.5222 | 0.7246 | 0.6069 | 0.8228 | `[[787, 248], [103, 271]]` |
| Gradient Boosting | 0.7480 | 0.5166 | 0.7888 | 0.6243 | 0.8325 | `[[759, 276], [79, 295]]` |

### Logistic Regression classification report

```text
              precision    recall  f1-score   support

No churn (0)     0.9041    0.7198    0.8015      1035
   Churn (1)     0.5043    0.7888    0.6152       374

    accuracy                         0.7381      1409
   macro avg     0.7042    0.7543    0.7084      1409
weighted avg     0.7980    0.7381    0.7521      1409
```

### Decision Tree classification report

```text
              precision    recall  f1-score   support

No churn (0)     0.8843    0.7604    0.8177      1035
   Churn (1)     0.5222    0.7246    0.6069       374

    accuracy                         0.7509      1409
   macro avg     0.7032    0.7425    0.7123      1409
weighted avg     0.7882    0.7509    0.7617      1409
```

### Gradient Boosting classification report

```text
              precision    recall  f1-score   support

No churn (0)     0.9057    0.7333    0.8105      1035
   Churn (1)     0.5166    0.7888    0.6243       374

    accuracy                         0.7480      1409
   macro avg     0.7112    0.7611    0.7174      1409
weighted avg     0.8024    0.7480    0.7611      1409
```

## Model selection

**Selected model: Logistic Regression.** It ranked first by the predeclared training-CV rule: mean F1 for churn (1), with recall and ROC-AUC as tie-breakers. The held-out test metrics were not used to select the model. Logistic Regression is the most interpretable baseline; Decision Tree offers rule-based structure; Gradient Boosting is the most complex. See CV and test evidence above before deployment decisions.

## Confusion matrices and curves

- `backend/ml/reports/model_evaluation/telco_churn_20261125T162655Z/model_comparison_test_metrics.png`
- `backend/ml/reports/model_evaluation/telco_churn_20261125T162655Z/logistic_regression_confusion_matrix.png`
- `backend/ml/reports/model_evaluation/telco_churn_20261125T162655Z/decision_tree_confusion_matrix.png`
- `backend/ml/reports/model_evaluation/telco_churn_20261125T162655Z/gradient_boosting_confusion_matrix.png`
- `backend/ml/reports/model_evaluation/telco_churn_20261125T162655Z/roc_curves_test.png`
- `backend/ml/reports/model_evaluation/telco_churn_20261125T162655Z/precision_recall_curves_test.png`

## Saved artifacts

- `backend/ml/models/telco_churn_20261125T162655Z/selected_pipeline.joblib`
- `backend/ml/models/telco_churn_20261125T162655Z/preprocessing_pipeline.joblib`
- `backend/ml/models/telco_churn_20261125T162655Z/selected_estimator.joblib`
- `backend/ml/models/telco_churn_20261125T162655Z/feature_config.json`
- `backend/ml/models/telco_churn_20261125T162655Z/model_metadata.json`
- `backend/ml/models/telco_churn_20261125T162655Z/model_comparison.csv`
- `backend/ml/models/telco_churn_20261125T162655Z/cross_validation_search_results.csv`
- `backend/ml/models/telco_churn_20261125T162655Z/test_evaluation_results.json`
- Evaluation directory: `backend/ml/reports/model_evaluation/telco_churn_20261125T162655Z`.
- `selected_pipeline.joblib` includes both the fitted preprocessing pipeline and selected estimator and accepts model-input DataFrames in the order listed in `feature_config.json`.

## Limitations and recommendations

- The dataset is a static sample with no clear event-time split; random stratified evaluation may not represent future temporal drift.
- Reported threshold is 0.50. Select an operational threshold using business costs and validation data; inspect probability calibration before using probabilities operationally.
- Logistic Regression and Gradient Boosting had similar CV F1 and ROC-AUC, with overlapping fold-to-fold standard deviations. The selected Logistic Regression result is the top observed mean CV F1 in this search, but further validation and stability checks are appropriate.
- These models are exploratory and not production retention decisions. Assess fairness, stability, leakage under real prediction timing, and performance on later periods before deployment.
- Continue to keep `customerID` out of predictors, preserve the current test membership, and use the same feature-generation function for individual/batch inference.

No credit-risk model, API, frontend, SMOTE, or additional resampling was implemented.
