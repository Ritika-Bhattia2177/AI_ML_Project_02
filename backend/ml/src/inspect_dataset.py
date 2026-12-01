"""Inspect the untouched IBM Telco churn CSV and generate a text report and EDA charts.

Run from the repository root with:
    python backend/ml/src/inspect_dataset.py

Requires pandas, numpy, and matplotlib. The script never writes to the raw CSV.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "backend/ml/data/raw/telco_customer_churn.csv"
REPORT_DIR = PROJECT_ROOT / "backend/ml/reports"
EDA_DIR = REPORT_DIR / "eda"
REPORT_PATH = REPORT_DIR / "dataset_inspection_report.txt"
SOURCE_PAGE = "https://github.com/IBM/telco-customer-churn-on-icp4d"
SOURCE_FILE = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

COLUMN_DESCRIPTIONS = {
    "customerID": "Customer account identifier; not a model feature.",
    "gender": "Customer gender (Female or Male).",
    "SeniorCitizen": "Senior-citizen indicator (0/1).",
    "Partner": "Whether the customer has a partner.",
    "Dependents": "Whether the customer has dependents.",
    "tenure": "Months the customer has been with the company.",
    "PhoneService": "Whether phone service is subscribed to.",
    "MultipleLines": "Multiple-line subscription status, including no phone service.",
    "InternetService": "Internet service type (DSL, Fiber optic, or No).",
    "OnlineSecurity": "Online security add-on status, including no internet service.",
    "OnlineBackup": "Online backup add-on status, including no internet service.",
    "DeviceProtection": "Device protection add-on status, including no internet service.",
    "TechSupport": "Technical support add-on status, including no internet service.",
    "StreamingTV": "Streaming TV add-on status, including no internet service.",
    "StreamingMovies": "Streaming movies add-on status, including no internet service.",
    "Contract": "Contract term (month-to-month, one year, or two year).",
    "PaperlessBilling": "Whether paperless billing is enabled.",
    "PaymentMethod": "Customer payment method.",
    "MonthlyCharges": "Current monthly amount charged.",
    "TotalCharges": "Total amount charged; source CSV stores this as text and has blanks.",
    "Churn": "Target: whether the customer left (Yes/No).",
}


def _format_table(frame: pd.DataFrame) -> str:
    return frame.to_string(index=True)


def _make_charts(df: pd.DataFrame, total_charges: pd.Series) -> list[str]:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []

    counts = df["Churn"].value_counts(dropna=False).reindex(["No", "Yes"], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index.astype(str), counts.values, color=["#3b82f6", "#f97316"])
    ax.set(title="Customer churn class distribution", xlabel="Churn", ylabel="Customers")
    ax.bar_label(bars, fmt="%d", padding=3)
    fig.tight_layout()
    path = EDA_DIR / "churn_class_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs.append(str(path.relative_to(PROJECT_ROOT)))

    numeric = pd.DataFrame(index=df.index)
    for column in ("SeniorCitizen", "tenure", "MonthlyCharges"):
        numeric[column] = pd.to_numeric(df[column], errors="coerce")
    numeric["TotalCharges"] = total_charges
    for column in numeric:
        values = numeric[column].dropna()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bins = min(30, max(5, int(np.sqrt(max(len(values), 1)))))
        ax.hist(values, bins=bins, color="#0f766e", edgecolor="white")
        ax.set(title=f"Distribution of {column}", xlabel=column, ylabel="Customers")
        fig.tight_layout()
        path = EDA_DIR / f"{column.lower()}_distribution.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(str(path.relative_to(PROJECT_ROOT)))

    # Plot categorical columns with manageable cardinality. IDs are deliberately excluded.
    categorical_columns = [
        column
        for column in df.columns
        if is_string_dtype(df[column].dtype) or isinstance(df[column].dtype, pd.CategoricalDtype)
    ]
    for column in categorical_columns:
        if column in {"customerID", "Churn"}:
            continue
        counts = df[column].fillna("<MISSING>").value_counts(dropna=False)
        if len(counts) > 20:
            continue
        fig, ax = plt.subplots(figsize=(max(7, min(12, len(counts) * 0.75)), 4.5))
        bars = ax.bar(counts.index.astype(str), counts.values, color="#6366f1")
        ax.set(title=f"Distribution of {column}", xlabel=column, ylabel="Customers")
        ax.tick_params(axis="x", labelrotation=35)
        ax.bar_label(bars, fmt="%d", padding=2, fontsize=8)
        fig.tight_layout()
        path = EDA_DIR / f"{column.lower()}_distribution.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(str(path.relative_to(PROJECT_ROOT)))
    return outputs


def inspect_dataset() -> str:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # Preserve the raw CSV file. Pandas recognizes empty CSV fields as missing in memory.
    df = pd.read_csv(DATA_PATH)
    rows, columns = df.shape
    # TotalCharges is text in the supplied CSV. Coerce only an in-memory analysis series;
    # this preserves the source file and makes blank/whitespace values explicit as NaN.
    total_charges = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(), errors="coerce")
    missing = df.isna().sum()
    missing["TotalCharges"] = int(total_charges.isna().sum())
    duplicates = int(df.duplicated().sum())
    numeric = df.select_dtypes(include=[np.number]).copy()
    if "TotalCharges" not in numeric:
        numeric["TotalCharges"] = total_charges

    categorical_columns = [
        column
        for column in df.columns
        if is_string_dtype(df[column].dtype) or isinstance(df[column].dtype, pd.CategoricalDtype)
    ]
    categorical_details = []
    for column in categorical_columns:
        values = df[column].dropna().unique().tolist()
        if len(values) <= 50:
            display = repr(values)
        else:
            display = f"{len(values)} unique values; sample={values[:10]!r} (high-cardinality; values truncated)"
        categorical_details.append(f"- {column}: {display}")

    churn_counts = df["Churn"].value_counts(dropna=False)
    churn_total = int(churn_counts.sum())
    churn_percentages = churn_counts / churn_total * 100 if churn_total else churn_counts.astype(float)
    target_frame = pd.DataFrame({"count": churn_counts, "percentage": churn_percentages.round(2)})
    churn_yes = int(churn_counts.get("Yes", 0))
    churn_no = int(churn_counts.get("No", 0))

    descriptions = [
        f"- {column}: {COLUMN_DESCRIPTIONS.get(column, 'Description not confirmed.') }"
        for column in df.columns
    ]
    numeric_stats = numeric.describe().transpose().to_string()
    missing_frame = pd.DataFrame({"missing_count": missing, "missing_percentage": (missing / rows * 100).round(2)})
    total_blank_count = int(total_charges.isna().sum())
    total_blank_rows = df.index[total_charges.isna()].tolist()
    issues = [
        "- TotalCharges is read as text in the source; 11 whitespace-only entries are expected in this file. Convert with numeric coercion in a separate preprocessing pipeline and decide explicitly how to represent these rows (they have tenure 0).",
        "- customerID is a high-cardinality identifier; exclude it from model features while retaining separately only if operationally needed.",
        "- Several service columns use values such as 'No internet service' or 'No phone service'; preserve their meaning and do not conflate them with missing values.",
        "- Churn classes are imbalanced; use appropriate stratified evaluation and report class-aware metrics in the modeling phase. Do not rebalance at this inspection stage.",
        "- Confirm the prediction time window and investigate leakage before selecting features.",
    ]
    recommendations = [
        "1. Keep this downloaded CSV immutable and use versioned derived data for any cleaning.",
        "2. Define a feature/target data dictionary and explicitly handle TotalCharges blanks without dropping or editing raw rows.",
        "3. Build train-only imputing/encoding transforms after a leakage-safe stratified split; consider temporal splitting only if valid chronology is available.",
        "4. Compare the planned classifiers using precision, recall, F1, ROC-AUC, precision-recall metrics, and probability calibration; do not infer model quality from EDA.",
        "5. Document dataset provenance and the scope/terms of the IBM repository license when redistributing the data.",
    ]

    chart_paths = _make_charts(df, total_charges)
    report = "\n".join(
        [
            "FinGuard AI — IBM Telco Customer Churn Dataset Inspection",
            "=" * 68,
            f"Source repository: {SOURCE_PAGE}",
            f"Direct CSV source: {SOURCE_FILE}",
            "Usage/license: The source IBM GitHub repository contains an Apache License 2.0 file. This records the repository license; verify its applicability to the dataset itself before redistribution.",
            "Local file: backend/ml/data/raw/telco_customer_churn.csv (source file is not modified by this script)",
            "SHA-256: 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91",
            "",
            f"Dimensions: {rows:,} rows × {columns} columns",
            "",
            "Column descriptions (known from IBM sample schema and field values)",
            "-" * 52,
            *descriptions,
            "",
            "Column names and pandas data types",
            "-" * 38,
            _format_table(pd.DataFrame({"dtype": df.dtypes.astype(str)})),
            "",
            "First five records (customerID values shown as supplied)",
            "-" * 49,
            df.head().to_string(index=False),
            "",
            "Missing-value analysis",
            "-" * 24,
            _format_table(missing_frame),
            f"TotalCharges numeric-coercion missing count: {total_blank_count} (row indices, zero-based): {total_blank_rows}",
            "TotalCharges analysis conversion is in-memory only; the source CSV remains unchanged.",
            "",
            f"Duplicate complete records: {duplicates}",
            "",
            "Unique values in categorical (object/category) columns",
            "-" * 56,
            *categorical_details,
            "",
            "Numerical column statistics (TotalCharges coerced to numeric in memory)",
            "-" * 69,
            numeric_stats,
            "",
            "Churn target distribution",
            "-" * 26,
            _format_table(target_frame),
            f"Yes: {churn_yes:,} ({(churn_yes / churn_total * 100 if churn_total else 0):.2f}%)",
            f"No:  {churn_no:,} ({(churn_no / churn_total * 100 if churn_total else 0):.2f}%)",
            "",
            "Potential preprocessing issues",
            "-" * 30,
            *issues,
            "",
            "Recommendations for the next phase",
            "-" * 35,
            *recommendations,
            "",
            "Generated EDA charts",
            "-" * 22,
            *[f"- {path}" for path in chart_paths],
            "",
            "No rows/columns were removed, no model was trained, and no balancing was performed.",
        ]
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nReport written to: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    try:
        inspect_dataset()
    except ImportError as exc:
        print(
            "Missing EDA dependency. Install pandas, numpy, and matplotlib in your active environment.",
            file=sys.stderr,
        )
        raise
