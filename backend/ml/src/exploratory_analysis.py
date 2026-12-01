"""Exploratory analysis for the cleaned IBM Telco customer churn dataset.

Run from the repository root:
    python backend/ml/src/exploratory_analysis.py

This script is descriptive only: it does not modify input data, fit a model, or
fit the Phase 3 preprocessing transformer. EDA charts use a phase4_ prefix so
the Phase 2 chart files in the same directory remain untouched.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "backend/ml/data/processed/cleaned_customer_churn.csv"
EDA_DIR = PROJECT_ROOT / "backend/ml/reports/eda"
REPORT_PATH = PROJECT_ROOT / "backend/ml/reports/eda_report.md"
TARGET = "Churn"

NUMERICAL = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CONTINUOUS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "Contract", "PaymentMethod", "InternetService", "OnlineSecurity",
    "TechSupport", "PaperlessBilling", "SeniorCitizen",
]

PALETTE = {0: "#2563eb", 1: "#f97316"}
CLASS_LABELS = {0: "Retained (0)", 1: "Churned (1)"}


def _markdown_table(frame: pd.DataFrame, percent_columns: tuple[str, ...] = ()) -> str:
    if frame.empty:
        return "_No rows._"
    headers = [str(value) for value in frame.columns]
    rows = []
    for values in frame.itertuples(index=False, name=None):
        cells = []
        for header, value in zip(headers, values):
            if pd.isna(value):
                cell = "—"
            elif header in percent_columns:
                cell = f"{float(value) * 100:.2f}%"
            elif isinstance(value, (float, np.floating)):
                cell = f"{float(value):,.3f}"
            else:
                cell = str(value)
            cells.append(cell.replace("|", "\\|"))
        rows.append("| " + " | ".join(cells) + " |")
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "\n".join(rows)


def _group_rates(df: pd.DataFrame, feature: str, label_map: dict | None = None) -> pd.DataFrame:
    result = (
        df.groupby(feature, dropna=False, observed=True)[TARGET]
        .agg(customers="size", churned="sum", churn_rate="mean")
        .reset_index()
    )
    result["churned"] = result["churned"].astype(int)
    result["retained"] = result["customers"] - result["churned"]
    if label_map:
        result[feature] = result[feature].map(label_map).fillna(result[feature].astype(str))
    return result


def _save(fig: plt.Figure, name: str) -> str:
    path = EDA_DIR / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path.relative_to(PROJECT_ROOT))


def _univariate_charts(df: pd.DataFrame) -> list[str]:
    paths = []
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    fig, axes = plt.subplots(2, 4, figsize=(19, 10))
    ax = axes.ravel()

    churn_counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    sns.barplot(x=[CLASS_LABELS[x] for x in churn_counts.index], y=churn_counts.values,
                hue=[CLASS_LABELS[x] for x in churn_counts.index], legend=False,
                palette=[PALETTE[0], PALETTE[1]], ax=ax[0])
    ax[0].set(title="Churn class distribution", xlabel="Customer status", ylabel="Customers")
    for bar, count in zip(ax[0].patches, churn_counts.values):
        ax[0].annotate(f"{count:,}\n{count / len(df):.1%}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       ha="center", va="bottom", fontsize=9)

    for axis, feature in zip(ax[1:4], CONTINUOUS):
        sns.histplot(data=df, x=feature, bins=30, kde=(feature != "tenure"), color="#0f766e", ax=axis)
        axis.set(title=f"{feature} distribution", xlabel=feature, ylabel="Customers")

    senior_labels = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    sns.countplot(x=senior_labels, order=["No", "Yes"], color="#6366f1", ax=ax[4])
    ax[4].set(title="Senior citizen distribution", xlabel="Senior citizen", ylabel="Customers")

    for axis, feature in zip(ax[5:], ["Contract", "PaymentMethod", "InternetService"]):
        order = df[feature].value_counts().index
        sns.countplot(data=df, x=feature, order=order, color="#6366f1", ax=axis)
        axis.set(title=f"{feature} distribution", xlabel=feature, ylabel="Customers")
        axis.tick_params(axis="x", rotation=30)
        for tick in axis.get_xticklabels():
            tick.set_ha("right")

    fig.suptitle("IBM Telco churn dataset: univariate distributions", fontsize=17, y=1.02)
    fig.tight_layout()
    paths.append(_save(fig, "phase4_univariate_distributions.png"))

    # PaymentMethod is crowded in the 2×4 overview; provide a large, legible view too.
    payment_counts = df["PaymentMethod"].value_counts().sort_values()
    fig, axis = plt.subplots(figsize=(9, 5))
    sns.barplot(x=payment_counts.values, y=payment_counts.index, color="#6366f1", ax=axis)
    axis.set(title="Customer distribution by payment method", xlabel="Customers", ylabel="Payment method")
    for bar, count in zip(axis.patches, payment_counts.values):
        axis.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2, f"{count:,}", va="center")
    fig.tight_layout()
    paths.append(_save(fig, "phase4_payment_method_distribution.png"))
    return paths


def _numerical_by_churn_chart(df: pd.DataFrame) -> str:
    plot_df = df.copy()
    plot_df["Churn status"] = plot_df[TARGET].map(CLASS_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for axis, feature in zip(axes, CONTINUOUS):
        sns.boxplot(data=plot_df, x="Churn status", y=feature,
                    order=[CLASS_LABELS[0], CLASS_LABELS[1]], hue="Churn status",
                    legend=False, palette={CLASS_LABELS[0]: PALETTE[0], CLASS_LABELS[1]: PALETTE[1]},
                    showfliers=False, ax=axis)
        axis.set(title=f"{feature} by churn status", xlabel="", ylabel=feature)
    fig.suptitle("Numerical customer profiles by observed churn", fontsize=16, y=1.04)
    fig.tight_layout()
    return _save(fig, "phase4_numerical_features_by_churn.png")


def _categorical_rate_chart(df: pd.DataFrame, features: list[str], filename: str, title: str) -> str:
    ncols = 2
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5.1 * nrows))
    axes = np.array(axes).reshape(-1)
    for axis, feature in zip(axes, features):
        plot_df = df.copy()
        if feature == "SeniorCitizen":
            plot_df[feature] = plot_df[feature].map({0: "No", 1: "Yes"})
        rates = _group_rates(plot_df, feature).sort_values("churn_rate", ascending=False)
        sns.barplot(data=rates, x=feature, y="churn_rate", color="#f97316", ax=axis)
        axis.set(title=f"Churn rate by {feature}", xlabel=feature, ylabel="Churn rate")
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axis.set_ylim(0, min(1, max(0.5, float(rates["churn_rate"].max()) * 1.2)))
        axis.tick_params(axis="x", rotation=28)
        for tick in axis.get_xticklabels():
            tick.set_ha("right")
        for bar, rate in zip(axis.patches, rates["churn_rate"]):
            axis.annotate(f"{rate:.1%}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          ha="center", va="bottom", fontsize=8)
    for axis in axes[len(features):]:
        axis.set_visible(False)
    fig.suptitle(title, fontsize=16, y=1.01)
    fig.tight_layout()
    return _save(fig, filename)


def _tenure_groups(df: pd.DataFrame) -> pd.Series:
    return pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 60, 72],
        labels=["0–12 months", "13–24 months", "25–48 months", "49–60 months", "61–72 months"],
        ordered=True,
    )


def _range_rate_chart(rates: pd.DataFrame, category: str, filename: str, title: str) -> str:
    fig, axis = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=rates, x=category, y="churn_rate", color="#f97316", ax=axis)
    axis.set(title=title, xlabel=category, ylabel="Observed churn rate")
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.set_ylim(0, min(1, max(0.5, float(rates["churn_rate"].max()) * 1.2)))
    axis.tick_params(axis="x", rotation=25)
    for tick in axis.get_xticklabels():
        tick.set_ha("right")
    for bar, row in zip(axis.patches, rates.itertuples(index=False)):
        axis.annotate(f"{row.churn_rate:.1%}\n(n={row.customers:,})",
                      (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                      ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return _save(fig, filename)


def _contract_segmentation_chart(df: pd.DataFrame) -> str:
    counts = (
        df.groupby(["Contract", TARGET], observed=True)
        .size().rename("customers").reset_index()
    )
    rates = _group_rates(df, "Contract")
    order = ["Month-to-month", "One year", "Two year"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    counts[TARGET] = counts[TARGET].map(CLASS_LABELS)
    sns.barplot(data=counts, x="Contract", y="customers", hue=TARGET,
                order=order, hue_order=[CLASS_LABELS[0], CLASS_LABELS[1]],
                palette={CLASS_LABELS[0]: PALETTE[0], CLASS_LABELS[1]: PALETTE[1]}, ax=axes[0])
    axes[0].set(title="Customer counts by contract and churn", xlabel="Contract type", ylabel="Customers")
    rates = rates.set_index("Contract").loc[order].reset_index()
    sns.barplot(data=rates, x="Contract", y="churn_rate", color="#f97316", ax=axes[1])
    axes[1].set(title="Observed churn rate by contract", xlabel="Contract type", ylabel="Churn rate")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for bar, rate in zip(axes[1].patches, rates["churn_rate"]):
        axes[1].annotate(f"{rate:.1%}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                         ha="center", va="bottom")
    fig.suptitle("Customer segmentation by contract type", fontsize=16, y=1.02)
    fig.tight_layout()
    return _save(fig, "phase4_contract_segmentation.png")


def _correlation_chart(numeric: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    corr = numeric.corr(method="pearson")
    fig, axis = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"label": "Pearson correlation"}, ax=axis)
    axis.set_title("Numerical feature and binary churn correlations")
    fig.tight_layout()
    return _save(fig, "phase4_numerical_correlation_heatmap.png"), corr


def _profile_chart(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    profile = df.groupby(TARGET)[CONTINUOUS].agg(["mean", "median"]).T
    profile.columns = [CLASS_LABELS[int(value)] for value in profile.columns]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, feature in zip(axes, CONTINUOUS):
        sns.violinplot(data=df, x=TARGET, y=feature, order=[0, 1], hue=TARGET,
                       legend=False, palette=PALETTE, cut=0, inner="quart", ax=axis)
        axis.set(title=f"{feature}: churned vs retained", xlabel="Churn label (0=retained, 1=churned)", ylabel=feature)
    fig.suptitle("Comparison of churned and retained customer profiles", fontsize=16, y=1.04)
    fig.tight_layout()
    return _save(fig, "phase4_customer_profile_comparison.png"), profile


def _rate_table(df: pd.DataFrame, feature: str, senior_labels: bool = False) -> pd.DataFrame:
    working = df.copy()
    if senior_labels:
        working[feature] = working[feature].map({0: "No", 1: "Yes"})
    return _group_rates(working, feature)


def run_eda() -> str:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required = {TARGET, *NUMERICAL, *CATEGORICAL, "customerID"}
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required cleaned dataset columns: {missing_columns}")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Churn must contain only non-missing binary values 0 and 1.")

    # Ensure numeric series have numeric dtype for descriptive analysis only.
    for feature in NUMERICAL:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")
    df[TARGET] = df[TARGET].astype(int)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    chart_paths = []
    chart_paths.extend(_univariate_charts(df))
    chart_paths.append(_numerical_by_churn_chart(df))
    chart_paths.append(_categorical_rate_chart(
        df, ["Contract", "PaymentMethod", "InternetService", "OnlineSecurity"],
        "phase4_churn_rates_primary_categories.png", "Churn rates across customer and service categories",
    ))
    chart_paths.append(_categorical_rate_chart(
        df, ["TechSupport", "PaperlessBilling", "SeniorCitizen"],
        "phase4_churn_rates_additional_categories.png", "Additional categorical churn rates",
    ))

    df["tenure_group"] = _tenure_groups(df)
    tenure_rates = _group_rates(df, "tenure_group")
    chart_paths.append(_range_rate_chart(
        tenure_rates, "tenure_group", "phase4_churn_by_tenure_group.png",
        "Observed churn rate by customer tenure group",
    ))

    # Quantile groups are derived only for EDA visualization and are not saved to data.
    df["monthly_charge_group"] = pd.qcut(df["MonthlyCharges"], q=4, duplicates="drop")
    monthly_rates = _group_rates(df, "monthly_charge_group")
    monthly_rates["monthly_charge_group"] = monthly_rates["monthly_charge_group"].astype(str)
    chart_paths.append(_range_rate_chart(
        monthly_rates, "monthly_charge_group", "phase4_churn_by_monthly_charge_group.png",
        "Observed churn rate by monthly charge quartile",
    ))
    chart_paths.append(_contract_segmentation_chart(df))

    correlation_data = df[NUMERICAL + [TARGET]].copy()
    correlation_data["SeniorCitizen"] = pd.to_numeric(correlation_data["SeniorCitizen"], errors="coerce")
    correlation_path, correlation = _correlation_chart(correlation_data)
    chart_paths.append(correlation_path)
    profile_path, profile = _profile_chart(df)
    chart_paths.append(profile_path)

    target_counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    target_table = pd.DataFrame({"status": ["Retained (0)", "Churned (1)"],
                                 "customers": [int(target_counts.loc[0]), int(target_counts.loc[1])],
                                 "share": [target_counts.loc[0] / len(df), target_counts.loc[1] / len(df)]})
    categorical_rate_tables = {feature: _rate_table(df, feature, feature == "SeniorCitizen") for feature in CATEGORICAL}
    spread_rows = []
    for feature, table in categorical_rate_tables.items():
        spread_rows.append({
            "feature": feature,
            "lowest_group_rate": float(table["churn_rate"].min()),
            "highest_group_rate": float(table["churn_rate"].max()),
            "rate_range_percentage_points": float((table["churn_rate"].max() - table["churn_rate"].min()) * 100),
            "highest_rate_group": str(table.loc[table["churn_rate"].idxmax(), feature]),
        })
    spread = pd.DataFrame(spread_rows).sort_values("rate_range_percentage_points", ascending=False)

    numeric_profiles = df.groupby(TARGET)[CONTINUOUS].agg(["count", "mean", "median"])
    numeric_profiles.index = numeric_profiles.index.map(CLASS_LABELS)
    numeric_profiles.columns = [f"{measure}_{feature}" for feature, measure in numeric_profiles.columns]
    correlation_rows = []
    for feature in NUMERICAL:
        correlation_rows.append({
            "feature": feature,
            "pearson_r_with_churn": float(correlation.loc[feature, TARGET]),
        })
    churn_corr = pd.DataFrame(correlation_rows).sort_values(
        "pearson_r_with_churn", key=lambda values: values.abs(), ascending=False
    )
    numeric_corr = correlation.loc[NUMERICAL, NUMERICAL].copy()
    pairs = []
    for i, left in enumerate(NUMERICAL):
        for right in NUMERICAL[i + 1:]:
            pairs.append({"feature_pair": f"{left} × {right}", "pearson_r": float(numeric_corr.loc[left, right])})
    pair_corr = pd.DataFrame(pairs).assign(abs_r=lambda x: x["pearson_r"].abs()).sort_values("abs_r", ascending=False)

    total_missing = int(df["TotalCharges"].isna().sum())
    class_rate = target_counts.loc[1] / len(df)
    high_spread = spread.iloc[0]
    top_corr = churn_corr.iloc[0]
    contract_rates = categorical_rate_tables["Contract"].sort_values("churn_rate", ascending=False)
    tenure_rates_md = tenure_rates.copy()
    monthly_rates_md = monthly_rates.copy()

    report_parts = [
        "# FinGuard AI — Exploratory Data Analysis",
        "",
        "## Dataset overview",
        "",
        f"- Source file: `{DATA_PATH.relative_to(PROJECT_ROOT)}`",
        f"- Shape: **{len(df):,} rows × 21 columns**.",
        f"- Target: `Churn` encoded as 0 = retained, 1 = churned; overall churn is **{class_rate:.2%}** ({int(target_counts.loc[1]):,} of {len(df):,}).",
        f"- Missing values: `{total_missing}` in `TotalCharges`; other analyzed fields have {int(df.drop(columns=['tenure_group', 'monthly_charge_group']).isna().sum().sum() - total_missing)} missing values.",
        "- This is descriptive EDA on the cleaned dataset. No source/processed data were written, no model was trained, no resampling was applied, and no preprocessing object was fitted.",
        "",
        "### Target distribution",
        "",
        _markdown_table(target_table, ("share",)),
        "",
        "## Univariate analysis",
        "",
        f"- Median tenure: **{df['tenure'].median():.1f} months** (IQR {df['tenure'].quantile(.25):.1f}–{df['tenure'].quantile(.75):.1f}).",
        f"- Monthly charges: median **${df['MonthlyCharges'].median():.2f}**, IQR ${df['MonthlyCharges'].quantile(.25):.2f}–${df['MonthlyCharges'].quantile(.75):.2f}.",
        f"- Total charges: median **${df['TotalCharges'].median():.2f}** among {int(df['TotalCharges'].notna().sum()):,} non-missing records; {total_missing} missing values remain.",
        f"- Senior citizens: {int((df['SeniorCitizen'] == 1).sum()):,} ({(df['SeniorCitizen'] == 1).mean():.2%}); non-senior customers: {int((df['SeniorCitizen'] == 0).sum()):,} ({(df['SeniorCitizen'] == 0).mean():.2%}).",
        "- Contract, PaymentMethod, and InternetService distributions are visualized in the univariate chart; exact group counts and percentages are derived from the source rows in the generated charts.",
        "",
        "## Bivariate analysis",
        "",
        "### Categorical churn rates",
        "",
    ]
    for feature, table in categorical_rate_tables.items():
        displayed = table.copy()
        report_parts.extend([f"#### {feature}", "", _markdown_table(displayed[[feature, "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)), ""])

    report_parts.extend([
        "### Numeric profiles by churn status",
        "",
        _markdown_table(numeric_profiles.reset_index().rename(columns={"index": "status"})),
        "",
        "Churned customers have lower average tenure and higher average monthly charges in this dataset. TotalCharges also reflects accumulated tenure, so its group comparison should be interpreted alongside tenure and its 11 missing values.",
        "",
        "### Churn by tenure groups",
        "",
        _markdown_table(tenure_rates_md[["tenure_group", "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)),
        "",
        "### Churn by monthly charge quartile",
        "",
        _markdown_table(monthly_rates_md[["monthly_charge_group", "customers", "churned", "retained", "churn_rate"]], ("churn_rate",)),
        "",
        "## Advanced analysis and important patterns",
        "",
        f"- Among the categorical fields analyzed, **{high_spread['feature']}** has the largest max-to-min group churn-rate range: **{high_spread['rate_range_percentage_points']:.2f} percentage points**. Its highest-rate group is `{high_spread['highest_rate_group']}`.",
        f"- The numerical feature with the largest absolute Pearson correlation with binary Churn is **{top_corr['feature']}** (r = {top_corr['pearson_r_with_churn']:.3f}). Correlation is descriptive and does not imply causation.",
        f"- Contract churn rates, from highest to lowest, are: " + "; ".join(f"{row.Contract}: {row.churn_rate:.2%} (n={row.customers:,})" for row in contract_rates.itertuples()) + ".",
        "- The rate tables show group churn proportions; group size is included to keep small-category rates in context.",
        "",
        "### Numerical correlation matrix",
        "",
        _markdown_table(correlation.reset_index().rename(columns={"index": "feature"})),
        "",
        "### Strongest numerical feature pairs (by absolute Pearson r)",
        "",
        _markdown_table(pair_corr[["feature_pair", "pearson_r"]].head(6)),
        "",
        "The heatmap includes the four numeric inputs and the binary target. High correlation between `tenure` and `TotalCharges` is expected because total charges accumulate over customer tenure; consider whether both add distinct value and compare regularized models/feature ablations during training. `MonthlyCharges` and `TotalCharges` may also share billing-level information.",
        "",
        "## Potentially useful predictive features and feature engineering",
        "",
        "Prioritize investigation of contract type, tenure, internet service, OnlineSecurity, TechSupport, PaymentMethod, MonthlyCharges, and PaperlessBilling. These show visible group-rate differences or numeric separation in the descriptive analysis; their usefulness must be tested on training data and confirmed on the untouched test set later.",
        "",
        "Ideas to evaluate in a later feature-engineering phase:",
        "- Nonlinear tenure bands and tenure × contract interactions.",
        "- Service adoption counts or grouped service categories, preserving the distinction between 'No' and 'No internet service'.",
        "- Monthly charge bands or a charge-per-tenure proxy, with explicit handling for zero tenure and missing TotalCharges.",
        "- Compare `tenure`, `TotalCharges`, and combinations through validation/ablation because they are correlated.",
        "- Keep `customerID` out of model features; do not infer causation from these associations.",
        "",
        "## Generated charts",
        "",
        *[f"- `{path}`" for path in chart_paths],
        "",
        "All figures were generated from the processed dataset values. EDA-derived group columns exist only in memory and were not saved back to the cleaned dataset.",
        "",
    ])

    report = "\n".join(report_parts)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nEDA report written to: {REPORT_PATH}")
    print(f"Generated {len(chart_paths)} charts in: {EDA_DIR}")
    return report


if __name__ == "__main__":
    run_eda()
