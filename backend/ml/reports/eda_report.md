# FinGuard AI — Exploratory Data Analysis

## Dataset overview

- Source file: `backend/ml/data/processed/cleaned_customer_churn.csv`
- Shape: **7,043 rows × 21 columns**.
- Target: `Churn` encoded as 0 = retained, 1 = churned; overall churn is **26.54%** (1,869 of 7,043).
- Missing values: `11` in `TotalCharges`; other analyzed fields have 0 missing values.
- This is descriptive EDA on the cleaned dataset. No source/processed data were written, no model was trained, no resampling was applied, and no preprocessing object was fitted.

### Target distribution

| status | customers | share |
| --- | --- | --- |
| Retained (0) | 5174 | 73.46% |
| Churned (1) | 1869 | 26.54% |

## Univariate analysis

- Median tenure: **29.0 months** (IQR 9.0–55.0).
- Monthly charges: median **$70.35**, IQR $35.50–$89.85.
- Total charges: median **$1397.47** among 7,032 non-missing records; 11 missing values remain.
- Senior citizens: 1,142 (16.21%); non-senior customers: 5,901 (83.79%).
- Contract, PaymentMethod, and InternetService distributions are visualized in the univariate chart; exact group counts and percentages are derived from the source rows in the generated charts.

## Bivariate analysis

### Categorical churn rates

#### Contract

| Contract | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| Month-to-month | 3875 | 1655 | 2220 | 42.71% |
| One year | 1473 | 166 | 1307 | 11.27% |
| Two year | 1695 | 48 | 1647 | 2.83% |

#### PaymentMethod

| PaymentMethod | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| Bank transfer (automatic) | 1544 | 258 | 1286 | 16.71% |
| Credit card (automatic) | 1522 | 232 | 1290 | 15.24% |
| Electronic check | 2365 | 1071 | 1294 | 45.29% |
| Mailed check | 1612 | 308 | 1304 | 19.11% |

#### InternetService

| InternetService | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| DSL | 2421 | 459 | 1962 | 18.96% |
| Fiber optic | 3096 | 1297 | 1799 | 41.89% |
| No | 1526 | 113 | 1413 | 7.40% |

#### OnlineSecurity

| OnlineSecurity | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| No | 3498 | 1461 | 2037 | 41.77% |
| No internet service | 1526 | 113 | 1413 | 7.40% |
| Yes | 2019 | 295 | 1724 | 14.61% |

#### TechSupport

| TechSupport | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| No | 3473 | 1446 | 2027 | 41.64% |
| No internet service | 1526 | 113 | 1413 | 7.40% |
| Yes | 2044 | 310 | 1734 | 15.17% |

#### PaperlessBilling

| PaperlessBilling | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| No | 2872 | 469 | 2403 | 16.33% |
| Yes | 4171 | 1400 | 2771 | 33.57% |

#### SeniorCitizen

| SeniorCitizen | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| No | 5901 | 1393 | 4508 | 23.61% |
| Yes | 1142 | 476 | 666 | 41.68% |

### Numeric profiles by churn status

| Churn | count_tenure | mean_tenure | median_tenure | count_MonthlyCharges | mean_MonthlyCharges | median_MonthlyCharges | count_TotalCharges | mean_TotalCharges | median_TotalCharges |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Retained (0) | 5174 | 37.570 | 38.000 | 5174 | 61.265 | 64.425 | 5163 | 2,555.344 | 1,683.600 |
| Churned (1) | 1869 | 17.979 | 10.000 | 1869 | 74.441 | 79.650 | 1869 | 1,531.796 | 703.550 |

Churned customers have lower average tenure and higher average monthly charges in this dataset. TotalCharges also reflects accumulated tenure, so its group comparison should be interpreted alongside tenure and its 11 missing values.

### Churn by tenure groups

| tenure_group | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| 0–12 months | 2186 | 1037 | 1149 | 47.44% |
| 13–24 months | 1024 | 294 | 730 | 28.71% |
| 25–48 months | 1594 | 325 | 1269 | 20.39% |
| 49–60 months | 832 | 120 | 712 | 14.42% |
| 61–72 months | 1407 | 93 | 1314 | 6.61% |

### Churn by monthly charge quartile

| monthly_charge_group | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| (18.249, 35.5] | 1762 | 198 | 1564 | 11.24% |
| (35.5, 70.35] | 1766 | 434 | 1332 | 24.58% |
| (70.35, 89.85] | 1757 | 659 | 1098 | 37.51% |
| (89.85, 118.75] | 1758 | 578 | 1180 | 32.88% |

## Advanced analysis and important patterns

- Among the categorical fields analyzed, **Contract** has the largest max-to-min group churn-rate range: **39.88 percentage points**. Its highest-rate group is `Month-to-month`.
- The numerical feature with the largest absolute Pearson correlation with binary Churn is **tenure** (r = -0.352). Correlation is descriptive and does not imply causation.
- Contract churn rates, from highest to lowest, are: Month-to-month: 42.71% (n=3,875); One year: 11.27% (n=1,473); Two year: 2.83% (n=1,695).
- The rate tables show group churn proportions; group size is included to keep small-category rates in context.

### Numerical correlation matrix

| feature | SeniorCitizen | tenure | MonthlyCharges | TotalCharges | Churn |
| --- | --- | --- | --- | --- | --- |
| SeniorCitizen | 1.000 | 0.017 | 0.220 | 0.102 | 0.151 |
| tenure | 0.017 | 1.000 | 0.248 | 0.826 | -0.352 |
| MonthlyCharges | 0.220 | 0.248 | 1.000 | 0.651 | 0.193 |
| TotalCharges | 0.102 | 0.826 | 0.651 | 1.000 | -0.199 |
| Churn | 0.151 | -0.352 | 0.193 | -0.199 | 1.000 |

### Strongest numerical feature pairs (by absolute Pearson r)

| feature_pair | pearson_r |
| --- | --- |
| tenure × TotalCharges | 0.826 |
| MonthlyCharges × TotalCharges | 0.651 |
| tenure × MonthlyCharges | 0.248 |
| SeniorCitizen × MonthlyCharges | 0.220 |
| SeniorCitizen × TotalCharges | 0.102 |
| SeniorCitizen × tenure | 0.017 |

The heatmap includes the four numeric inputs and the binary target. High correlation between `tenure` and `TotalCharges` is expected because total charges accumulate over customer tenure; consider whether both add distinct value and compare regularized models/feature ablations during training. `MonthlyCharges` and `TotalCharges` may also share billing-level information.

## Potentially useful predictive features and feature engineering

Prioritize investigation of contract type, tenure, internet service, OnlineSecurity, TechSupport, PaymentMethod, MonthlyCharges, and PaperlessBilling. These show visible group-rate differences or numeric separation in the descriptive analysis; their usefulness must be tested on training data and confirmed on the untouched test set later.

Ideas to evaluate in a later feature-engineering phase:
- Nonlinear tenure bands and tenure × contract interactions.
- Service adoption counts or grouped service categories, preserving the distinction between 'No' and 'No internet service'.
- Monthly charge bands or a charge-per-tenure proxy, with explicit handling for zero tenure and missing TotalCharges.
- Compare `tenure`, `TotalCharges`, and combinations through validation/ablation because they are correlated.
- Keep `customerID` out of model features; do not infer causation from these associations.

## Generated charts

- `backend/ml/reports/eda/phase4_univariate_distributions.png`
- `backend/ml/reports/eda/phase4_payment_method_distribution.png`
- `backend/ml/reports/eda/phase4_numerical_features_by_churn.png`
- `backend/ml/reports/eda/phase4_churn_rates_primary_categories.png`
- `backend/ml/reports/eda/phase4_churn_rates_additional_categories.png`
- `backend/ml/reports/eda/phase4_churn_by_tenure_group.png`
- `backend/ml/reports/eda/phase4_churn_by_monthly_charge_group.png`
- `backend/ml/reports/eda/phase4_contract_segmentation.png`
- `backend/ml/reports/eda/phase4_numerical_correlation_heatmap.png`
- `backend/ml/reports/eda/phase4_customer_profile_comparison.png`

All figures were generated from the processed dataset values. EDA-derived group columns exist only in memory and were not saved back to the cleaned dataset.
