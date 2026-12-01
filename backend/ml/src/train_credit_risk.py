"""Train and evaluate an isolated educational UCI credit-default model suite."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "backend/ml/data/raw/default of credit card clients.xls"
OUT = ROOT / "backend/ml"
TARGET = "default payment next month"
CAT = ["SEX", "EDUCATION", "MARRIAGE"]
PAY = [f"PAY_{i}" for i in (0, 2, 3, 4, 5, 6)]


def clean_and_engineer(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.drop(columns=["ID"], errors="ignore").copy()
    df.columns = ["default_next_month" if col == TARGET else col for col in df.columns]
    # Source documentation identifies education codes 0/5/6 and marriage 0
    # as undocumented. Normalize them into explicit Other categories.
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    for c in CAT:
        df[c] = df[c].astype("category")
    bills = [f"BILL_AMT{i}" for i in range(1, 7)]
    payments = [f"PAY_AMT{i}" for i in range(1, 7)]
    df["mean_bill_6m"] = df[bills].mean(axis=1)
    df["mean_payment_6m"] = df[payments].mean(axis=1)
    df["max_recent_delay"] = df[PAY].clip(lower=0).max(axis=1)
    df["any_recent_delay"] = (df[PAY] > 0).any(axis=1).astype(int)
    return df


def main() -> None:
    raw = pd.read_excel(RAW, header=1)
    if raw[TARGET].isna().any() or not set(raw[TARGET].unique()) <= {0, 1}:
        raise ValueError("Expected complete binary UCI default target.")
    df = clean_and_engineer(raw)
    y = df.pop("default_next_month").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y)
    numeric = [c for c in df.columns if c not in CAT]
    pre = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                               ("scaler", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                   ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])
    specs = {
        "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=2000),
                                {"classifier__C": [0.1, 1.0, 10.0]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
                          {"classifier__max_depth": [3, 5, 8], "classifier__min_samples_leaf": [10, 30]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=42),
                              {"classifier__n_estimators": [100], "classifier__max_depth": [1, 2],
                               "classifier__learning_rate": [0.05, 0.1]}),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    records, fitted = [], {}
    for name, (model, grid) in specs.items():
        pipe = Pipeline([("preprocessor", pre), ("classifier", model)])
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        pred = search.predict(X_test)
        prob = search.predict_proba(X_test)[:, 1]
        records.append({"model": name, "best_params": search.best_params_,
                        "cv_f1": float(search.best_score_), "accuracy": float(accuracy_score(y_test, pred)),
                        "precision": float(precision_score(y_test, pred, zero_division=0)),
                        "recall": float(recall_score(y_test, pred, zero_division=0)),
                        "f1": float(f1_score(y_test, pred, zero_division=0)),
                        "roc_auc": float(roc_auc_score(y_test, prob)),
                        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist()})
    # Choose using training-only CV F1; test scores are final one-time reporting.
    winner = max(records, key=lambda r: (r["cv_f1"], r["roc_auc"]))
    models = OUT / "models/credit_risk_uci_20261126"
    reports = OUT / "reports/credit_risk"
    models.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    df.assign(default_next_month=y).to_csv(OUT / "data/processed/credit_risk_cleaned.csv", index=False)
    joblib.dump(fitted[winner["model"]], models / "selected_pipeline.joblib")
    joblib.dump(fitted[winner["model"]].named_steps["preprocessor"], models / "preprocessing_pipeline.joblib")
    joblib.dump(fitted[winner["model"]].named_steps["classifier"], models / "selected_estimator.joblib")
    metadata = {"dataset": "UCI Default of Credit Card Clients", "source": "https://doi.org/10.24432/C55S3H",
                "license": "CC BY 4.0", "target": "default payment next month", "positive_class": 1,
                "random_state": 42, "test_size": 0.2, "selection": "highest 5-fold training CV F1; ROC-AUC tie-break",
                "selected_model": winner["model"], "selected_test_metrics": winner,
                "rows": len(raw), "training_rows": len(y_train), "test_rows": len(y_test),
                "feature_columns": list(df.columns), "categorical_features": CAT,
                "numeric_features": numeric, "imbalance": "class_weight=balanced for LR and tree; Gradient Boosting trained with stratified data without synthetic resampling"}
    (models / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    reference = X_train.median(numeric_only=True).to_dict()
    for column in CAT:
        reference[column] = str(X_train[column].mode(dropna=True).iloc[0])
    (models / "reference_profile.json").write_text(json.dumps(reference, indent=2, default=float))
    (models / "model_comparison.json").write_text(json.dumps(records, indent=2))
    # Save actual training/test indices to make split reproducible and auditable.
    split = pd.DataFrame({"partition": ["train"] * len(X_train) + ["test"] * len(X_test),
                          "source_index": list(X_train.index) + list(X_test.index)})
    split.to_csv(reports / "split_indices.csv", index=False)
    (reports / "dataset_inspection.json").write_text(json.dumps({
        "shape": list(raw.shape), "columns": list(raw.columns), "missing_values": raw.isna().sum().to_dict(),
        "target_counts": raw[TARGET].value_counts().sort_index().to_dict(),
        "duplicate_rows": int(raw.duplicated().sum()), "documented_code_normalization":
        "EDUCATION 0/5/6 -> Other(4); MARRIAGE 0 -> Other(3)"}, indent=2, default=int))
    df.drop(columns=CAT).describe().T.to_csv(reports / "numeric_feature_summary.csv")
    category_tables = []
    for category in CAT:
        rates = pd.DataFrame({category: df[category].astype(str), "default": y}).groupby(category, observed=True)["default"].agg(
            applicants="size", defaults="sum", default_rate="mean").reset_index()
        rates.insert(0, "feature", category)
        rates = rates.rename(columns={category: "category"})
        category_tables.append(rates)
    pd.concat(category_tables, ignore_index=True).to_csv(reports / "categorical_default_rates.csv", index=False)
    (reports / "model_comparison.json").write_text(json.dumps(records, indent=2))
    pd.DataFrame([{k: v for k, v in item.items() if k != "best_params"} for item in records]).to_csv(
        reports / "model_comparison.csv", index=False)
    (reports / "model_selection.json").write_text(json.dumps(metadata, indent=2))
    (reports / "eda_summary.md").write_text(
        f"# Credit-risk dataset inspection and EDA\n\n- Rows: {len(raw):,}; columns: {raw.shape[1]}; missing cells: {int(raw.isna().sum().sum())}; duplicate rows: {int(raw.duplicated().sum())}.\n"
        f"- Default rate: {y.mean():.2%} ({int(y.sum()):,}/{len(y):,}); class counts: {y.value_counts().sort_index().to_dict()}.\n"
        "- The source has six months of repayment status, statement balances, and payments. Engineered features summarize six-month mean bill, mean payment, maximum positive delay, and any positive delay.\n"
        "- Numeric summary statistics are in `numeric_feature_summary.csv`; demographic category counts and observed default rates are in `categorical_default_rates.csv`. These are descriptive sample associations, not causal findings.\n")
    (reports / "evaluation_report.md").write_text(
        "# Credit-risk model evaluation\n\nHeld-out test data (6,000 rows), stratified 80/20 split; tuning and winner selection used only five-fold stratified CV on training data. Confusion matrices use rows=true [non-default, default], columns=predicted [non-default, default].\n\n"
        + "| Model | Precision | Recall | F1 | ROC-AUC | Confusion matrix | CV F1 |\n|---|---:|---:|---:|---:|---|---:|\n"
        + "\n".join(f"| {r['model']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc']:.4f} | `{r['confusion_matrix']}` | {r['cv_f1']:.4f} |" for r in records)
        + f"\n\nSelected by training CV F1: **{winner['model']}** (test F1 {winner['f1']:.4f}, ROC-AUC {winner['roc_auc']:.4f}). Accuracy is reported but not the selection criterion.\n")
    print(json.dumps({"selected": winner, "results": records}, indent=2))


if __name__ == "__main__":
    main()
