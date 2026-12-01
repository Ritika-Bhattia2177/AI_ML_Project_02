# FinGuard AI — Feature Engineering Report

Input: `backend/ml/data/processed/cleaned_customer_churn.csv` (7,043 rows × 21 original columns).
Output: `backend/ml/data/processed/engineered_customer_churn.csv` (7,043 rows × 28 columns).
Target distribution is unchanged: 5,174 retained (0), 1,869 churned (1).

## Original features

Original customer attributes are preserved in the engineered output: `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, `Churn`. No original rows or columns were removed or overwritten.

## Newly engineered features

- `TenureGroup` — derived from tenure in months: 0–12 New, 13–36 Medium, 37–60 Long, 61–72 Very Long. It exposes nonlinear lifecycle differences observed in Phase 4; it is a binned form of `tenure` and therefore redundant if both are treated as independent inputs.
- `TotalServices` — count of subscribed components: phone, multiple lines, an internet connection, and six optional internet services. Only explicit `Yes` counts for binary services; DSL/Fiber optic count as an internet connection, while 'No internet service'/'No phone service' count as not subscribed, not as missing. This compact measure may represent engagement/bundle breadth, but overlaps with its component columns.
- `IsLongTermContract` — 1 for one-year or two-year contracts, otherwise 0. It summarizes commitment and may capture retention differences; it collapses the three original contract levels and is deterministic from `Contract`.
- `HasOnlineSecurity` — 1 only for `OnlineSecurity == Yes`. It preserves the service adoption signal while treating `No internet service` as a valid false state; it duplicates information in the original categorical field.
- `HasTechSupport` — 1 only for `TechSupport == Yes`. This may capture support-service adoption; it duplicates information in the original categorical field.
- `HasAutomaticPayment` — 1 for bank transfer (automatic) or credit card (automatic), otherwise 0. Payment mode had a visible Phase 4 churn-rate spread; this summarizes automatic payment but loses distinctions among payment methods and is deterministic from `PaymentMethod`.
- `AverageMonthlySpend` — `TotalCharges / tenure` for tenure greater than zero and non-missing TotalCharges. It estimates realized monthly spend; at zero tenure the average is undefined, so it remains NaN for those 11 records instead of dividing by zero or substituting current `MonthlyCharges`.

## Churn relationships from the observed records

The following group rates are descriptive only; they use the actual target labels for reporting and do not feed the feature-generation function.

### TenureGroup

| TenureGroup | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| New | 2186 | 1037 | 1149 | 47.44% |
| Medium | 1856 | 474 | 1382 | 25.54% |
| Long | 1594 | 265 | 1329 | 16.62% |
| Very Long | 1407 | 93 | 1314 | 6.61% |

### TotalServices

| TotalServices | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| 1 | 1264 | 138 | 1126 | 10.92% |
| 2 | 859 | 266 | 593 | 30.97% |
| 3 | 846 | 380 | 466 | 44.92% |
| 4 | 965 | 352 | 613 | 36.48% |
| 5 | 922 | 289 | 633 | 31.34% |
| 6 | 908 | 232 | 676 | 25.55% |
| 7 | 676 | 152 | 524 | 22.49% |
| 8 | 395 | 49 | 346 | 12.41% |
| 9 | 208 | 11 | 197 | 5.29% |

### Binary contract/service/payment indicators

`IsLongTermContract`:

| IsLongTermContract | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| 0 | 3875 | 1655 | 2220 | 42.71% |
| 1 | 3168 | 214 | 2954 | 6.76% |

`HasOnlineSecurity`:

| HasOnlineSecurity | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| 0 | 5024 | 1574 | 3450 | 31.33% |
| 1 | 2019 | 295 | 1724 | 14.61% |

`HasTechSupport`:

| HasTechSupport | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| 0 | 4999 | 1559 | 3440 | 31.19% |
| 1 | 2044 | 310 | 1734 | 15.17% |

`HasAutomaticPayment`:

| HasAutomaticPayment | customers | churned | retained | churn_rate |
| --- | --- | --- | --- | --- |
| 0 | 3977 | 1379 | 2598 | 34.67% |
| 1 | 3066 | 490 | 2576 | 15.98% |

### AverageMonthlySpend

| Customer status | count | mean | median |
| --- | --- | --- | --- |
| Retained (0) | 5163 | 61.312 | 64.040 |
| Churned (1) | 1869 | 74.433 | 79.312 |
Pearson correlation with binary Churn: 0.192 (computed on non-missing ratios only).

## Redundancy and multicollinearity

- `TenureGroup` is a binned version of `tenure`; compare it against the continuous feature and consider using both only if validation supports the extra representation.
- `TotalServices` aggregates the component service flags and will overlap with the individual service columns.
- `IsLongTermContract`, `HasOnlineSecurity`, `HasTechSupport`, and `HasAutomaticPayment` are deterministic summaries of `Contract`, `OnlineSecurity`, `TechSupport`, and `PaymentMethod`. They should not automatically be included alongside full one-hot versions of those original fields.
- `AverageMonthlySpend` is derived from `TotalCharges` and `tenure`. Phase 4 measured Pearson r = 0.826 between `tenure` and `TotalCharges`; treat this new ratio as an alternate billing signal and evaluate ablations to avoid redundant inputs.
- No feature is removed from the exported dataset; feature selection belongs in a later train/validation workflow.

## Excluded from predictive features

- `customerID` is retained only for row/customer identification and excluded from model features because it is a unique identifier.
- `Churn` is retained as the supervised label but is never read by `generate_features()` and never used to create predictors.
- No feature was created from a future outcome. `Churn` is used only after generation to describe observed group rates in this report.
- 'No internet service' and 'No phone service' remain meaningful non-subscription values; they are not converted to missing values.

## Recommended feature candidates for later model comparison

**Reference feature list (all original predictors, excluding `customerID` and `Churn`):** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`.

**Engineered candidates to compare through train/validation ablation:** `TenureGroup` as an alternative representation of `tenure`; `TotalServices` as a compact alternative to some individual service indicators; and `AverageMonthlySpend` as an alternative to the combination of `TotalCharges` and `tenure`.

Do not automatically add `IsLongTermContract`, `HasOnlineSecurity`, `HasTechSupport`, or `HasAutomaticPayment` alongside their source categories because each is a deterministic summary. Keep the original categorical inputs as the reference baseline. Final inclusion must be decided using training/validation data and the untouched Phase 3 test membership.

## Validation and leakage checks

- No unexpected missing values: passed. `TotalCharges` retains 11 source missing values; `AverageMonthlySpend` has 11 expected undefined values (zero tenure and/or missing TotalCharges; zero-tenure rows: 11). Other features are complete.
- No infinite numerical feature values: passed.
- Duplicate complete records and duplicate customerID values: none.
- customerID and Churn are absent from the engineered predictor list.
- Original input columns and values are unchanged in memory; input file SHA-256 is unchanged after execution.
- Original raw CSV checksum is unchanged after execution.
- Phase 3 split membership remains reproducible with test_size=0.20, random_state=42, stratify=Churn: 5,634 train / 1,409 test; this script does not write or modify the split artifact.
- Single-record generation without a Churn field matches batch feature generation for the same customer.
- No scaler/encoder was fitted, no model was trained, and no resampling was applied.

## Reproducibility

`generate_features(records)` in `backend/ml/src/feature_engineering.py` is the reusable implementation for both batch and single-customer inputs. It copies input records, appends engineered fields, and leaves input data untouched.
