"""Clean the IBM Telco churn data and prepare a fixed, leakage-safe split.

Run from the repository root:
    python backend/ml/src/preprocess_dataset.py

The raw CSV is read-only from this script's perspective. The preprocessing
transformer is defined but deliberately not fitted here; fit it only on X_train.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_PATH = PROJECT_ROOT / "backend/ml/data/raw/telco_customer_churn.csv"
PROCESSED_DIR = PROJECT_ROOT / "backend/ml/data/processed"
CLEANED_PATH = PROCESSED_DIR / "cleaned_customer_churn.csv"
SPLIT_PATH = PROCESSED_DIR / "train_test_split_indices.csv"
REPORT_PATH = PROJECT_ROOT / "backend/ml/reports/preprocessing_report.txt"

TARGET = "Churn"
IDENTIFIER = "customerID"
NUMERICAL_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
# Keep the source schema's order explicit; this is also the expected input contract.
EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

CATEGORY_VALUES = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check", "Mailed check", "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}


def build_preprocessor(
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Return an unfitted transformer, optionally for an engineered feature set.

    Defaults preserve the Phase 3 raw-feature contract. Call fit on training
    rows only; this function never fits any statistics.
    """
    numerical_features = list(numerical_features or NUMERICAL_FEATURES)
    categorical_features = list(categorical_features or CATEGORICAL_FEATURES)
    if set(numerical_features) & set(categorical_features):
        raise ValueError("Numerical and categorical feature lists must not overlap.")
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _format_counts(series: pd.Series) -> str:
    counts = series.value_counts().reindex([0, 1], fill_value=0)
    total = int(counts.sum())
    lines = []
    for label, name in ((0, "No (0)"), (1, "Yes (1)")):
        count = int(counts.loc[label])
        percentage = (count / total * 100) if total else 0.0
        lines.append(f"  {name}: {count:,} ({percentage:.2f}%)")
    return "\n".join(lines)


def _validate_categories(df: pd.DataFrame) -> None:
    errors = []
    for column, allowed in CATEGORY_VALUES.items():
        observed = set(df[column].dropna().unique())
        unexpected = observed - allowed
        if unexpected:
            errors.append(f"{column}: unexpected values {sorted(unexpected)!r}")
    if errors:
        raise ValueError("Invalid categorical values:\n- " + "\n- ".join(errors))


def _validate_numeric_ranges(df: pd.DataFrame) -> None:
    checks = {
        "SeniorCitizen": df["SeniorCitizen"].isin([0, 1]).all(),
        "tenure": df["tenure"].between(0, 72).all(),
        "MonthlyCharges": df["MonthlyCharges"].ge(0).all(),
        "TotalCharges": df["TotalCharges"].dropna().ge(0).all(),
    }
    failures = [column for column, valid in checks.items() if not bool(valid)]
    if failures:
        raise ValueError(f"Numerical range validation failed for: {failures}")


def preprocess_dataset() -> str:
    if not RAW_PATH.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    raw = pd.read_csv(RAW_PATH)
    original_dimensions = raw.shape
    missing_before = raw.isna().sum()
    # The source stores whitespace-only TotalCharges cells as strings, not parser NA.
    # Count these as missing for an honest pre-cleaning quality report.
    raw_totalcharge_blanks = raw["TotalCharges"].astype("string").str.strip().eq("").sum()
    missing_before["TotalCharges"] += int(raw_totalcharge_blanks)

    # Normalize header whitespace first, then reject collisions and schema drift.
    raw.columns = raw.columns.astype(str).str.strip()
    if raw.columns.duplicated().any():
        raise ValueError("Column names collide after whitespace normalization.")
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(raw.columns))
    unexpected_columns = sorted(set(raw.columns) - set(EXPECTED_COLUMNS))
    if missing_columns or unexpected_columns:
        raise ValueError(
            f"Unexpected schema. Missing columns: {missing_columns}; "
            f"unexpected columns: {unexpected_columns}"
        )
    # Order columns deterministically to the known source schema.
    raw = raw.loc[:, EXPECTED_COLUMNS].copy()

    string_columns = [column for column in raw.columns if is_string_dtype(raw[column].dtype)]
    for column in string_columns:
        raw[column] = raw[column].astype("string").str.strip()

    # Explicitly coerce the known text-number column; do not drop its missing rows.
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    for column in ("SeniorCitizen", "tenure", "MonthlyCharges"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    missing_total_rows = raw["TotalCharges"].isna()
    missing_total_tenure = raw.loc[missing_total_rows, "tenure"]
    all_missing_total_tenure_zero = bool(missing_total_tenure.eq(0).all())
    if missing_total_rows.any() and not all_missing_total_tenure_zero:
        raise ValueError(
            "Some missing TotalCharges rows have tenure other than 0: "
            f"{missing_total_tenure.loc[~missing_total_tenure.eq(0)].to_dict()}"
        )

    # These source rows are newly missing after trimming/coercion, but are retained.
    missing_after = raw.isna().sum()
    duplicate_records = int(raw.duplicated().sum())
    duplicate_ids = int(raw[IDENTIFIER].duplicated().sum())
    if raw[IDENTIFIER].isna().any():
        raise ValueError("customerID contains missing values; cannot create safe split IDs.")
    _validate_categories(raw)
    if raw[TARGET].isna().any():
        raise ValueError("Missing target labels found.")
    invalid_target = set(raw[TARGET].unique()) - {"No", "Yes"}
    if invalid_target:
        raise ValueError(f"Invalid Churn labels: {sorted(invalid_target)!r}")
    _validate_numeric_ranges(raw)

    # Flag duplicates rather than silently deleting records. Duplicated IDs would
    # invalidate per-customer train/test isolation, so stop if they exist.
    if duplicate_records:
        raise ValueError(f"Found {duplicate_records} duplicate complete records; review before splitting.")
    if duplicate_ids:
        raise ValueError(f"Found {duplicate_ids} duplicate customerIDs; review before splitting.")

    raw[TARGET] = raw[TARGET].map({"No": 0, "Yes": 1}).astype("int8")
    target = raw[TARGET]
    source_indices = np.arange(len(raw))
    train_indices, test_indices = train_test_split(
        source_indices,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )
    train_set, test_set = set(train_indices.tolist()), set(test_indices.tolist())
    train_ids = set(raw.iloc[train_indices][IDENTIFIER])
    test_ids = set(raw.iloc[test_indices][IDENTIFIER])
    if train_set & test_set:
        raise AssertionError("Train/test source-row overlap detected.")
    if train_ids & test_ids:
        raise AssertionError("Train/test customerID overlap detected.")

    preprocessor = build_preprocessor()
    model_inputs = set(NUMERICAL_FEATURES + CATEGORICAL_FEATURES)
    if IDENTIFIER in model_inputs or TARGET in model_inputs:
        raise AssertionError("Identifier or target leaked into model feature configuration.")
    if preprocessor.transformers[0][2] is None:
        raise AssertionError("Preprocessor feature configuration is missing.")
    # Intentionally do not call fit/fit_transform here, including on train rows.

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(CLEANED_PATH, index=False)
    split_indices = pd.DataFrame(
        {
            "source_row_index": np.concatenate([train_indices, test_indices]),
            IDENTIFIER: pd.concat(
                [raw.iloc[train_indices][IDENTIFIER], raw.iloc[test_indices][IDENTIFIER]],
                ignore_index=True,
            ),
            "split": ["train"] * len(train_indices) + ["test"] * len(test_indices),
            TARGET: np.concatenate([target.iloc[train_indices].to_numpy(), target.iloc[test_indices].to_numpy()]),
        }
    ).sort_values("source_row_index")
    split_indices.to_csv(SPLIT_PATH, index=False)

    train_y = target.iloc[train_indices]
    test_y = target.iloc[test_indices]
    missing_before_text = missing_before.to_string()
    missing_after_text = missing_after.to_string()
    total_original_blanks = int(missing_total_rows.sum())
    total_rows = int(len(raw))
    duplicate_total, duplicate_id_count = duplicate_records, duplicate_ids

    report = "\n".join(
        [
            "FinGuard AI — Customer Churn Cleaning and Split Report",
            "=" * 62,
            f"Source: {RAW_PATH.relative_to(PROJECT_ROOT)}",
            f"Original dimensions: {original_dimensions[0]:,} rows × {original_dimensions[1]} columns",
            f"Cleaned dimensions: {raw.shape[0]:,} rows × {raw.shape[1]} columns",
            f"Records retained: {total_rows:,} / {original_dimensions[0]:,}; no rows removed.",
            "",
            "Missing values before cleaning (including whitespace-only blanks)",
            "-" * 48,
            missing_before_text,
            "",
            "Missing values after whitespace normalization and numeric conversion",
            "-" * 68,
            missing_after_text,
            "",
            "TotalCharges handling",
            "-" * 24,
            f"Converted with pd.to_numeric(errors='coerce'); {total_original_blanks} blank/whitespace entries became NaN.",
            f"All {total_original_blanks} affected rows have tenure = 0: {all_missing_total_tenure_zero}.",
            "No records were dropped or values filled before splitting. The configured median imputer will be fitted on training data only when a future model-training workflow calls fit().",
            "",
            "Duplicate checks",
            "-" * 16,
            f"Duplicate complete records: {duplicate_total}",
            f"Duplicate customerID values: {duplicate_id_count}",
            "Duplicates are reported and cause validation to stop rather than being silently deleted.",
            "",
            "Feature configuration",
            "-" * 22,
            f"Numerical features ({len(NUMERICAL_FEATURES)}): {', '.join(NUMERICAL_FEATURES)}",
            f"Categorical features ({len(CATEGORICAL_FEATURES)}): {', '.join(CATEGORICAL_FEATURES)}",
            f"Excluded from model input: {IDENTIFIER}, {TARGET}",
            "Meaningful values 'No internet service' and 'No phone service' are preserved as categorical levels.",
            "",
            "Target encoding",
            "-" * 14,
            "No → 0; Yes → 1. Only these two source labels are accepted.",
            "",
            "Train/test split (source-row indices are zero-based)",
            "-" * 52,
            f"Method: train_test_split(test_size=0.20, random_state=42, stratify=Churn)",
            f"Training records: {len(train_indices):,}",
            _format_counts(train_y),
            f"Testing records: {len(test_indices):,}",
            _format_counts(test_y),
            "Train/test source-row overlap: 0",
            "Train/test customerID overlap: 0",
            f"Split index artifact: {SPLIT_PATH.relative_to(PROJECT_ROOT)}",
            "",
            "Leakage and fit status",
            "-" * 23,
            "The preprocessing ColumnTransformer/Pipelines are defined in preprocess_dataset.py and are unfitted.",
            "No transformations were fit on the full dataset or test data. Future training must call preprocessor.fit(X_train) only, then transform validation/test/inference rows.",
            "customerID and Churn are excluded from the model feature lists; Churn is held separately as the target.",
            "No model was trained and no resampling/SMOTE was applied.",
            "",
            f"Cleaned output: {CLEANED_PATH.relative_to(PROJECT_ROOT)}",
        ]
    )
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nCleaned dataset: {CLEANED_PATH}")
    print(f"Split indices: {SPLIT_PATH}")
    print(f"Report: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    preprocess_dataset()
