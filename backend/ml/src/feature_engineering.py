"""Reusable, deterministic feature generation for IBM Telco churn records.

Run from the repository root:
    python backend/ml/src/feature_engineering.py

Feature generation uses only the supplied customer attributes. It does not fit
encoders/scalers, read Churn to create features, or mutate the input records.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = PROJECT_ROOT / "backend/ml/data/processed/cleaned_customer_churn.csv"
RAW_PATH = PROJECT_ROOT / "backend/ml/data/raw/telco_customer_churn.csv"
OUTPUT_PATH = PROJECT_ROOT / "backend/ml/data/processed/engineered_customer_churn.csv"
SPLIT_PATH = PROJECT_ROOT / "backend/ml/data/processed/train_test_split_indices.csv"
REPORT_PATH = PROJECT_ROOT / "backend/ml/reports/feature_engineering_report.md"

TARGET = "Churn"
IDENTIFIER = "customerID"
NEW_FEATURES = [
    "TenureGroup",
    "TotalServices",
    "IsLongTermContract",
    "HasOnlineSecurity",
    "HasTechSupport",
    "HasAutomaticPayment",
    "AverageMonthlySpend",
]

REQUIRED_INPUTS = [
    "tenure", "TotalCharges", "MonthlyCharges", "Contract", "OnlineSecurity",
    "TechSupport", "PaymentMethod", "PhoneService", "MultipleLines",
    "InternetService", "OnlineBackup", "DeviceProtection", "StreamingTV",
    "StreamingMovies",
]

SERVICE_COLUMNS = [
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies",
]


def generate_features(records: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with deterministic churn features appended.

    `records` may contain one customer or many. Churn and customerID are not
    required and are never read when calculating the engineered features.
    Original columns and values are preserved in the returned copy.
    """
    missing = sorted(set(REQUIRED_INPUTS) - set(records.columns))
    if missing:
        raise ValueError(f"Missing columns required for feature generation: {missing}")

    result = records.copy(deep=True)
    tenure = pd.to_numeric(result["tenure"], errors="coerce")
    total_charges = pd.to_numeric(result["TotalCharges"], errors="coerce")

    # Closed intervals match the requested dataset bands: 0–12, 13–36,
    # 37–60, and 61–72 months. Values outside the known dataset range are NaN
    # and should be handled by explicit input-domain validation upstream.
    result["TenureGroup"] = pd.cut(
        tenure,
        bins=[-1, 12, 36, 60, 72],
        labels=["New", "Medium", "Long", "Very Long"],
        ordered=True,
    )

    # Count distinct subscribed service components. A base internet connection
    # counts once; add-ons count only when explicitly Yes. "No ... service" is
    # a valid non-subscription state, never a missing value.
    service_flags = pd.DataFrame(index=result.index)
    service_flags["PhoneService"] = result["PhoneService"].eq("Yes").fillna(False)
    service_flags["MultipleLines"] = result["MultipleLines"].eq("Yes").fillna(False)
    service_flags["InternetService"] = result["InternetService"].isin(["DSL", "Fiber optic"])
    for column in [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies",
    ]:
        service_flags[column] = result[column].eq("Yes").fillna(False)
    result["TotalServices"] = service_flags.sum(axis=1).astype("int8")

    result["IsLongTermContract"] = result["Contract"].isin(["One year", "Two year"]).astype("int8")
    result["HasOnlineSecurity"] = result["OnlineSecurity"].eq("Yes").fillna(False).astype("int8")
    result["HasTechSupport"] = result["TechSupport"].eq("Yes").fillna(False).astype("int8")
    result["HasAutomaticPayment"] = result["PaymentMethod"].isin(
        ["Bank transfer (automatic)", "Credit card (automatic)"]
    ).astype("int8")

    # Average realized monthly charges. Zero tenure has no observed billing
    # period, so its average is undefined (NaN), not infinity or zero.
    spend = np.full(len(result), np.nan, dtype="float64")
    valid_tenure = tenure.to_numpy(dtype="float64", na_value=np.nan) > 0
    total_values = total_charges.to_numpy(dtype="float64", na_value=np.nan)
    tenure_values = tenure.to_numpy(dtype="float64", na_value=np.nan)
    valid = valid_tenure & np.isfinite(total_values) & np.isfinite(tenure_values)
    np.divide(total_values, tenure_values, out=spend, where=valid)
    result["AverageMonthlySpend"] = spend

    return result


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rate_table(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    return (
        df.groupby(feature, dropna=False, observed=True)[TARGET]
        .agg(customers="size", churned="sum", churn_rate="mean")
        .assign(retained=lambda table: table["customers"] - table["churned"])
        .reset_index()
    )


def _markdown_table(frame: pd.DataFrame, percent_columns: tuple[str, ...] = ()) -> str:
    headers = [str(item) for item in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for header, value in zip(headers, row):
            if pd.isna(value):
                rendered = "—"
            elif header in percent_columns:
                rendered = f"{float(value):.2%}"
            elif isinstance(value, (float, np.floating)):
                rendered = f"{float(value):,.3f}"
            else:
                rendered = str(value)
            cells.append(rendered.replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _validate_split(df: pd.DataFrame) -> tuple[int, int]:
    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(f"Phase 3 split artifact not found: {SPLIT_PATH}")
    from sklearn.model_selection import train_test_split

    saved = pd.read_csv(SPLIT_PATH)
    required_split_columns = {"source_row_index", IDENTIFIER, "split", TARGET}
    if not required_split_columns.issubset(saved.columns):
        raise ValueError("Phase 3 split index file has an unexpected schema.")
    if len(saved) != len(df) or saved["source_row_index"].duplicated().any():
        raise ValueError("Phase 3 split indices do not cover each source row exactly once.")
    if set(saved["split"].unique()) != {"train", "test"}:
        raise ValueError("Phase 3 split must contain train and test partitions.")

    expected_train, expected_test = train_test_split(
        np.arange(len(df)), test_size=0.20, random_state=42, stratify=df[TARGET]
    )
    saved_by_index = saved.set_index("source_row_index").sort_index()
    if not np.array_equal(saved_by_index.index.to_numpy(), np.arange(len(df))):
        raise AssertionError("Saved split indices do not match the cleaned dataset row positions.")
    if not np.array_equal(saved_by_index[IDENTIFIER].to_numpy(), df[IDENTIFIER].to_numpy()):
        raise AssertionError("Saved split customer IDs do not match the cleaned dataset rows.")
    if not np.array_equal(saved_by_index[TARGET].to_numpy(), df[TARGET].to_numpy()):
        raise AssertionError("Saved split labels do not match the cleaned dataset rows.")
    expected_labels = pd.Series(index=np.arange(len(df)), dtype="object")
    expected_labels.iloc[expected_train] = "train"
    expected_labels.iloc[expected_test] = "test"
    if not np.array_equal(saved_by_index["split"].to_numpy(), expected_labels.sort_index().to_numpy()):
        raise AssertionError("Saved Phase 3 train/test membership is not reproducible.")
    if set(saved_by_index.loc[saved_by_index["split"] == "train", IDENTIFIER]) & set(
        saved_by_index.loc[saved_by_index["split"] == "test", IDENTIFIER]
    ):
        raise AssertionError("Customer ID overlap exists in the saved train/test split.")
    return len(expected_train), len(expected_test)


def _feature_analysis(df: pd.DataFrame) -> tuple[list[str], dict[str, pd.DataFrame], pd.DataFrame]:
    tables = {
        "TenureGroup": _rate_table(df, "TenureGroup"),
        "TotalServices": _rate_table(df, "TotalServices"),
        "IsLongTermContract": _rate_table(df, "IsLongTermContract"),
        "HasOnlineSecurity": _rate_table(df, "HasOnlineSecurity"),
        "HasTechSupport": _rate_table(df, "HasTechSupport"),
        "HasAutomaticPayment": _rate_table(df, "HasAutomaticPayment"),
    }
    avg_spend = df.groupby(TARGET)["AverageMonthlySpend"].agg(["count", "mean", "median"])
    avg_spend.index = avg_spend.index.map({0: "Retained (0)", 1: "Churned (1)"})
    avg_spend.index.name = "Customer status"
    numeric_corr = df[["AverageMonthlySpend", TARGET]].corr(numeric_only=True).iloc[0, 1]
    avg_spend.attrs["pearson_r_with_churn"] = float(numeric_corr)

    explanations = [
        "`TenureGroup` — derived from tenure in months: 0–12 New, 13–36 Medium, 37–60 Long, 61–72 Very Long. It exposes nonlinear lifecycle differences observed in Phase 4; it is a binned form of `tenure` and therefore redundant if both are treated as independent inputs.",
        "`TotalServices` — count of subscribed components: phone, multiple lines, an internet connection, and six optional internet services. Only explicit `Yes` counts for binary services; DSL/Fiber optic count as an internet connection, while 'No internet service'/'No phone service' count as not subscribed, not as missing. This compact measure may represent engagement/bundle breadth, but overlaps with its component columns.",
        "`IsLongTermContract` — 1 for one-year or two-year contracts, otherwise 0. It summarizes commitment and may capture retention differences; it collapses the three original contract levels and is deterministic from `Contract`.",
        "`HasOnlineSecurity` — 1 only for `OnlineSecurity == Yes`. It preserves the service adoption signal while treating `No internet service` as a valid false state; it duplicates information in the original categorical field.",
        "`HasTechSupport` — 1 only for `TechSupport == Yes`. This may capture support-service adoption; it duplicates information in the original categorical field.",
        "`HasAutomaticPayment` — 1 for bank transfer (automatic) or credit card (automatic), otherwise 0. Payment mode had a visible Phase 4 churn-rate spread; this summarizes automatic payment but loses distinctions among payment methods and is deterministic from `PaymentMethod`.",
        "`AverageMonthlySpend` — `TotalCharges / tenure` for tenure greater than zero and non-missing TotalCharges. It estimates realized monthly spend; at zero tenure the average is undefined, so it remains NaN for those 11 records instead of dividing by zero or substituting current `MonthlyCharges`.",
    ]
    return explanations, tables, avg_spend


def run_feature_engineering() -> str:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {INPUT_PATH}")
    source_hash_before = _file_sha256(INPUT_PATH)
    raw_hash_before = _file_sha256(RAW_PATH) if RAW_PATH.is_file() else None
    original = pd.read_csv(INPUT_PATH)
    if TARGET not in original or IDENTIFIER not in original:
        raise ValueError("Cleaned input must include customerID and Churn.")
    if original[TARGET].isna().any() or not set(original[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Churn target must contain only non-missing 0/1 values.")
    if original[IDENTIFIER].duplicated().any():
        raise ValueError("Duplicate customerID values found in cleaned input.")

    original_copy = original.copy(deep=True)
    engineered = generate_features(original)
    pd.testing.assert_frame_equal(engineered[original.columns], original_copy, check_dtype=True)

    # Validation: expected TotalCharges/ratio missingness is retained explicitly;
    # no other engineered feature may be missing for this source dataset.
    expected_total_missing = int(original["TotalCharges"].isna().sum())
    zero_tenure_count = int(pd.to_numeric(original["tenure"], errors="coerce").eq(0).sum())
    missing_counts = engineered.isna().sum()
    expected_ratio_missing = int(
        (pd.to_numeric(original["TotalCharges"], errors="coerce").isna()
         | pd.to_numeric(original["tenure"], errors="coerce").eq(0)).sum()
    )
    unexpected_missing = {
        column: int(count)
        for column, count in missing_counts.items()
        if count and column not in {"TotalCharges", "AverageMonthlySpend"}
    }
    if unexpected_missing:
        raise AssertionError(f"Unexpected missing values: {unexpected_missing}")
    if int(missing_counts["TotalCharges"]) != expected_total_missing:
        raise AssertionError("TotalCharges missing-value count unexpectedly changed.")
    if int(missing_counts["AverageMonthlySpend"]) != expected_ratio_missing:
        raise AssertionError("AverageMonthlySpend missing-value count differs from its undefined cases.")

    numeric_new = ["TotalServices", "IsLongTermContract", "HasOnlineSecurity",
                   "HasTechSupport", "HasAutomaticPayment", "AverageMonthlySpend"]
    for column in numeric_new:
        values = pd.to_numeric(engineered[column], errors="coerce").dropna().to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise AssertionError(f"Infinite or invalid numerical values found in {column}.")
    if engineered["TotalServices"].min() < 0 or engineered["TotalServices"].max() > len(SERVICE_COLUMNS):
        raise AssertionError("TotalServices is outside the possible count range.")
    for column in ["IsLongTermContract", "HasOnlineSecurity", "HasTechSupport", "HasAutomaticPayment"]:
        if not set(engineered[column].unique()).issubset({0, 1}):
            raise AssertionError(f"{column} must be binary 0/1.")
    if engineered["TenureGroup"].isna().any():
        raise AssertionError("TenureGroup contains missing values for source rows.")
    if engineered.duplicated().any() or engineered[IDENTIFIER].duplicated().any():
        raise AssertionError("Duplicate customer records or customer IDs detected after generation.")
    if IDENTIFIER in NEW_FEATURES or TARGET in NEW_FEATURES:
        raise AssertionError("Identifier or target is present in generated feature list.")

    # A single-record prediction-shaped input (no target) must produce exactly
    # the same engineered values as the corresponding batch row.
    prediction_input = original.drop(columns=[TARGET]).iloc[[0]].copy()
    single_result = generate_features(prediction_input)
    pd.testing.assert_frame_equal(
        single_result[NEW_FEATURES].reset_index(drop=True),
        engineered[NEW_FEATURES].iloc[[0]].reset_index(drop=True),
        check_dtype=False,
    )

    train_count, test_count = _validate_split(original)
    if train_count + test_count != len(original):
        raise AssertionError("The reproducible train/test split does not cover all input rows.")
    if _file_sha256(INPUT_PATH) != source_hash_before:
        raise AssertionError("The cleaned input dataset changed during feature generation.")
    if raw_hash_before is not None and _file_sha256(RAW_PATH) != raw_hash_before:
        raise AssertionError("The original raw CSV changed during feature generation.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    engineered.to_csv(OUTPUT_PATH, index=False)

    explanations, tables, avg_spend = _feature_analysis(engineered)
    churn_counts = original[TARGET].value_counts().sort_index()
    total_rows = len(original)
    service_cols_for_count = SERVICE_COLUMNS
    tenure_summary = tables["TenureGroup"].copy()
    auto_table = tables["HasAutomaticPayment"].copy()
    service_summary = tables["TotalServices"].copy()
    long_contract = tables["IsLongTermContract"].copy()
    security = tables["HasOnlineSecurity"].copy()
    support = tables["HasTechSupport"].copy()
    average_corr = avg_spend.attrs["pearson_r_with_churn"]

    report_lines = [
        "# FinGuard AI — Feature Engineering Report",
        "",
        f"Input: `{INPUT_PATH.relative_to(PROJECT_ROOT)}` ({len(original):,} rows × {len(original.columns)} original columns).",
        f"Output: `{OUTPUT_PATH.relative_to(PROJECT_ROOT)}` ({len(engineered):,} rows × {len(engineered.columns)} columns).",
        f"Target distribution is unchanged: {int(churn_counts.loc[0]):,} retained (0), {int(churn_counts.loc[1]):,} churned (1).",
        "",
        "## Original features",
        "",
        "Original customer attributes are preserved in the engineered output: `" + "`, `".join(original.columns) + "`. No original rows or columns were removed or overwritten.",
        "",
        "## Newly engineered features",
        "",
        *[f"- {explanation}" for explanation in explanations],
        "",
        "## Churn relationships from the observed records",
        "",
        "The following group rates are descriptive only; they use the actual target labels for reporting and do not feed the feature-generation function.",
        "",
        "### TenureGroup",
        "",
        _markdown_table(tenure_summary[["TenureGroup", "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)),
        "",
        "### TotalServices",
        "",
        _markdown_table(service_summary[["TotalServices", "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)),
        "",
        "### Binary contract/service/payment indicators",
        "",
        "`IsLongTermContract`:",
        "",
        _markdown_table(long_contract[["IsLongTermContract", "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)),
        "",
        "`HasOnlineSecurity`:",
        "",
        _markdown_table(security[["HasOnlineSecurity", "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)),
        "",
        "`HasTechSupport`:",
        "",
        _markdown_table(support[["HasTechSupport", "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)),
        "",
        "`HasAutomaticPayment`:",
        "",
        _markdown_table(auto_table[["HasAutomaticPayment", "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)),
        "",
        "### AverageMonthlySpend",
        "",
        _markdown_table(avg_spend.reset_index()),
        f"Pearson correlation with binary Churn: {average_corr:.3f} (computed on non-missing ratios only).",
        "",
        "## Redundancy and multicollinearity",
        "",
        "- `TenureGroup` is a binned version of `tenure`; compare it against the continuous feature and consider using both only if validation supports the extra representation.",
        "- `TotalServices` aggregates the component service flags and will overlap with the individual service columns.",
        "- `IsLongTermContract`, `HasOnlineSecurity`, `HasTechSupport`, and `HasAutomaticPayment` are deterministic summaries of `Contract`, `OnlineSecurity`, `TechSupport`, and `PaymentMethod`. They should not automatically be included alongside full one-hot versions of those original fields.",
        "- `AverageMonthlySpend` is derived from `TotalCharges` and `tenure`. Phase 4 measured Pearson r = 0.826 between `tenure` and `TotalCharges`; treat this new ratio as an alternate billing signal and evaluate ablations to avoid redundant inputs.",
        "- No feature is removed from the exported dataset; feature selection belongs in a later train/validation workflow.",
        "",
        "## Excluded from predictive features",
        "",
        f"- `{IDENTIFIER}` is retained only for row/customer identification and excluded from model features because it is a unique identifier.",
        f"- `{TARGET}` is retained as the supervised label but is never read by `generate_features()` and never used to create predictors.",
        "- No feature was created from a future outcome. `Churn` is used only after generation to describe observed group rates in this report.",
        "- 'No internet service' and 'No phone service' remain meaningful non-subscription values; they are not converted to missing values.",
        "",
        "## Recommended feature candidates for later model comparison",
        "",
        "**Reference feature list (all original predictors, excluding `customerID` and `Churn`):** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`.",
        "",
        "**Engineered candidates to compare through train/validation ablation:** `TenureGroup` as an alternative representation of `tenure`; `TotalServices` as a compact alternative to some individual service indicators; and `AverageMonthlySpend` as an alternative to the combination of `TotalCharges` and `tenure`.",
        "",
        "Do not automatically add `IsLongTermContract`, `HasOnlineSecurity`, `HasTechSupport`, or `HasAutomaticPayment` alongside their source categories because each is a deterministic summary. Keep the original categorical inputs as the reference baseline. Final inclusion must be decided using training/validation data and the untouched Phase 3 test membership.",
        "",
        "## Validation and leakage checks",
        "",
        f"- No unexpected missing values: passed. `TotalCharges` retains {expected_total_missing} source missing values; `AverageMonthlySpend` has {expected_ratio_missing} expected undefined values (zero tenure and/or missing TotalCharges; zero-tenure rows: {zero_tenure_count}). Other features are complete.",
        "- No infinite numerical feature values: passed.",
        "- Duplicate complete records and duplicate customerID values: none.",
        "- customerID and Churn are absent from the engineered predictor list.",
        "- Original input columns and values are unchanged in memory; input file SHA-256 is unchanged after execution.",
        "- Original raw CSV checksum is unchanged after execution.",
        f"- Phase 3 split membership remains reproducible with test_size=0.20, random_state=42, stratify=Churn: {train_count:,} train / {test_count:,} test; this script does not write or modify the split artifact.",
        "- Single-record generation without a Churn field matches batch feature generation for the same customer.",
        "- No scaler/encoder was fitted, no model was trained, and no resampling was applied.",
        "",
        "## Reproducibility",
        "",
        "`generate_features(records)` in `backend/ml/src/feature_engineering.py` is the reusable implementation for both batch and single-customer inputs. It copies input records, appends engineered fields, and leaves input data untouched.",
        "",
    ]
    report = "\n".join(report_lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nEngineered dataset: {OUTPUT_PATH}")
    print(f"Feature report: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    run_feature_engineering()
