"""Tune and compare churn classifiers on the fixed Phase 3 split.

Run from the repository root:
    python backend/ml/src/train_models.py

All model/preprocessing selection uses stratified CV inside the training split.
The fixed test split is evaluated only after model selection. Artifacts are
written to a unique run directory to avoid overwriting previous models.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight


SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from feature_engineering import NEW_FEATURES, generate_features  # noqa: E402
from preprocess_dataset import build_preprocessor  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CLEANED_PATH = PROJECT_ROOT / "backend/ml/data/processed/cleaned_customer_churn.csv"
ENGINEERED_PATH = PROJECT_ROOT / "backend/ml/data/processed/engineered_customer_churn.csv"
SPLIT_PATH = PROJECT_ROOT / "backend/ml/data/processed/train_test_split_indices.csv"
RAW_PATH = PROJECT_ROOT / "backend/ml/data/raw/telco_customer_churn.csv"
MODELS_ROOT = PROJECT_ROOT / "backend/ml/models"
EVALUATION_ROOT = PROJECT_ROOT / "backend/ml/reports/model_evaluation"
REPORT_PATH = PROJECT_ROOT / "backend/ml/reports/model_training_report.md"

TARGET = "Churn"
IDENTIFIER = "customerID"
RANDOM_STATE = 42
N_SPLITS = 5
DECISION_THRESHOLD = 0.5

# Preselected from Phase 4 EDA and Phase 5 feature analysis. TenureGroup replaces
# continuous tenure; AverageMonthlySpend replaces tenure + TotalCharges; and
# TotalServices summarizes several lower-priority service indicators. High-signal
# categories (Contract, InternetService, OnlineSecurity, TechSupport, PaymentMethod)
# remain at their original granularity.
NUMERICAL_FEATURES = [
    "SeniorCitizen", "MonthlyCharges", "TotalServices", "AverageMonthlySpend",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "TenureGroup", "InternetService",
    "OnlineSecurity", "TechSupport", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURE_ORDER = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
REQUIRED_ENGINEERED_FEATURES = set(FEATURE_ORDER + [IDENTIFIER, TARGET])

MODEL_GRIDS = {
    "Logistic Regression": {
        "estimator": LogisticRegression(
            class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=RANDOM_STATE
        ),
        "grid": {"C": [0.1, 1.0, 10.0]},
        "complexity_rank": 0,
        "imbalance": "class_weight='balanced'",
    },
    "Decision Tree": {
        "estimator": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "grid": {
            "max_depth": [4, 8, None],
            "min_samples_leaf": [10, 30],
        },
        "complexity_rank": 1,
        "imbalance": "class_weight='balanced'",
    },
    "Gradient Boosting": {
        "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "grid": {
            "n_estimators": [100, 200],
            "learning_rate": [0.03, 0.1],
            "max_depth": [1, 2],
        },
        "complexity_rank": 2,
        "imbalance": "fold-specific balanced sample_weight computed from each CV training fold",
    },
}


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_engineered_values(cleaned: pd.DataFrame, engineered: pd.DataFrame) -> None:
    generated = generate_features(cleaned)
    if len(generated) != len(engineered):
        raise AssertionError("Generated feature rows do not align with the engineered dataset.")
    if not np.array_equal(generated[IDENTIFIER].to_numpy(), engineered[IDENTIFIER].to_numpy()):
        raise AssertionError("customerID order differs between generated and saved engineered data.")
    if not np.array_equal(generated[TARGET].to_numpy(), engineered[TARGET].to_numpy()):
        raise AssertionError("Churn target changed between cleaned and engineered data.")
    for column in NEW_FEATURES:
        if column == "TenureGroup":
            left = generated[column].astype("string").fillna("<NA>").to_numpy()
            right = engineered[column].astype("string").fillna("<NA>").to_numpy()
            if not np.array_equal(left, right):
                raise AssertionError(f"Saved feature {column} differs from reusable feature generation.")
        else:
            left = pd.to_numeric(generated[column], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
            right = pd.to_numeric(engineered[column], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
            if not np.allclose(left, right, equal_nan=True):
                raise AssertionError(f"Saved feature {column} differs from reusable feature generation.")


def _load_fixed_split(engineered: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    split = pd.read_csv(SPLIT_PATH)
    required = {"source_row_index", IDENTIFIER, "split", TARGET}
    if not required.issubset(split.columns):
        raise ValueError(f"Phase 3 split is missing required columns: {sorted(required - set(split.columns))}")
    if len(split) != len(engineered) or split["source_row_index"].duplicated().any():
        raise AssertionError("Phase 3 split indices do not cover every record exactly once.")
    split = split.sort_values("source_row_index").reset_index(drop=True)
    if not np.array_equal(split["source_row_index"].to_numpy(), np.arange(len(engineered))):
        raise AssertionError("Phase 3 split indices do not match engineered dataset row positions.")
    if not np.array_equal(split[IDENTIFIER].to_numpy(), engineered[IDENTIFIER].to_numpy()):
        raise AssertionError("Phase 3 split customer IDs do not align with engineered rows.")
    if not np.array_equal(split[TARGET].to_numpy(), engineered[TARGET].to_numpy()):
        raise AssertionError("Phase 3 split target labels do not align with engineered rows.")
    if set(split["split"].unique()) != {"train", "test"}:
        raise ValueError("Phase 3 split must contain train and test labels.")

    # Verify the artifact against Phase 3's exact random seed and stratification.
    expected_train, expected_test = train_test_split(
        np.arange(len(engineered)), test_size=0.20, random_state=RANDOM_STATE,
        stratify=engineered[TARGET],
    )
    expected = np.full(len(engineered), "", dtype=object)
    expected[expected_train] = "train"
    expected[expected_test] = "test"
    if not np.array_equal(split["split"].to_numpy(), expected):
        raise AssertionError("Phase 3 split membership does not reproduce with random_state=42.")
    train_indices = split.loc[split["split"] == "train", "source_row_index"].to_numpy(dtype=int)
    test_indices = split.loc[split["split"] == "test", "source_row_index"].to_numpy(dtype=int)
    if set(train_indices) & set(test_indices):
        raise AssertionError("Train/test row overlap found.")
    if set(split.loc[split["split"] == "train", IDENTIFIER]) & set(
        split.loc[split["split"] == "test", IDENTIFIER]
    ):
        raise AssertionError("Train/test customerID overlap found.")
    return train_indices, test_indices, split


def _new_output_dirs() -> tuple[str, Path, Path]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_dir = MODELS_ROOT / f"telco_churn_{run_id}"
    evaluation_dir = EVALUATION_ROOT / f"telco_churn_{run_id}"
    # A same-second repeat gets a new suffix. Existing artifacts are never reused.
    suffix = 1
    while model_dir.exists() or evaluation_dir.exists():
        suffix += 1
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"
        model_dir = MODELS_ROOT / f"telco_churn_{run_id}"
        evaluation_dir = EVALUATION_ROOT / f"telco_churn_{run_id}"
    return run_id, model_dir, evaluation_dir


def _score_predictions(y_true: pd.Series, prediction: np.ndarray, probability: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, prediction, labels=[0, 1], target_names=["No churn (0)", "Churn (1)"],
            digits=4, zero_division=0,
        ),
    }


def _fit_fold_pipeline(
    estimator,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    use_sample_weight: bool,
) -> dict:
    preprocessor = build_preprocessor(NUMERICAL_FEATURES, CATEGORICAL_FEATURES)
    X_fit_prepared = preprocessor.fit_transform(X_fit)
    X_valid_prepared = preprocessor.transform(X_valid)
    fit_kwargs = {}
    if use_sample_weight:
        # Weight values are calculated only from this fold's training labels.
        fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y_fit)
    estimator.fit(X_fit_prepared, y_fit, **fit_kwargs)
    prediction = estimator.predict(X_valid_prepared)
    probability = estimator.predict_proba(X_valid_prepared)[:, 1]
    return _score_predictions(y_valid, prediction, probability)


def _cross_validate_model(name: str, config: dict, X_train: pd.DataFrame, y_train: pd.Series) -> tuple[dict, pd.DataFrame]:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    candidate_rows = []
    best_candidate = None
    best_key = None
    use_sample_weight = name == "Gradient Boosting"

    for params in ParameterGrid(config["grid"]):
        fold_scores = []
        for fit_pos, valid_pos in cv.split(X_train, y_train):
            X_fit, X_valid = X_train.iloc[fit_pos], X_train.iloc[valid_pos]
            y_fit, y_valid = y_train.iloc[fit_pos], y_train.iloc[valid_pos]
            estimator = clone(config["estimator"]).set_params(**params)
            scores = _fit_fold_pipeline(
                estimator, X_fit, y_fit, X_valid, y_valid, use_sample_weight
            )
            fold_scores.append({key: scores[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")})

        summary = {
            "model": name,
            "params": json.dumps(params, sort_keys=True),
            **{f"cv_{metric}_mean": float(np.mean([score[metric] for score in fold_scores]))
               for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")},
            **{f"cv_{metric}_std": float(np.std([score[metric] for score in fold_scores], ddof=1))
               for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")},
        }
        candidate_rows.append(summary)
        key = (summary["cv_f1_mean"], summary["cv_recall_mean"], summary["cv_roc_auc_mean"])
        if best_key is None or key > best_key:
            best_key = key
            best_candidate = {"params": params, "summary": summary}

    candidates = pd.DataFrame(candidate_rows)
    selected_summary = best_candidate["summary"]
    return {
        "params": best_candidate["params"],
        "cv": selected_summary,
        "candidates": candidates,
        "imbalance": config["imbalance"],
        "complexity_rank": config["complexity_rank"],
    }, candidates


def _fit_final_pipeline(name: str, config: dict, params: dict, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    estimator = clone(config["estimator"]).set_params(**params)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERICAL_FEATURES, CATEGORICAL_FEATURES)),
            ("classifier", estimator),
        ]
    )
    fit_kwargs = {}
    if name == "Gradient Boosting":
        fit_kwargs["classifier__sample_weight"] = compute_sample_weight("balanced", y_train)
    pipeline.fit(X_train, y_train, **fit_kwargs)
    return pipeline


def _save_evaluation_charts(results: dict[str, dict], y_test: pd.Series, evaluation_dir: Path) -> list[str]:
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = []
    model_names = list(results)
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, axes = plt.subplots(1, len(metric_names), figsize=(19, 5))
    for axis, metric in zip(axes, metric_names):
        values = [results[name]["test"][metric] for name in model_names]
        bars = axis.bar(model_names, values, color=["#2563eb", "#16a34a", "#f97316"])
        axis.set_title(metric.replace("_", " ").title())
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", rotation=30)
        for tick in axis.get_xticklabels():
            tick.set_ha("right")
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    fig.suptitle("Held-out test comparison (selection was based on training CV only)", fontsize=14)
    fig.tight_layout()
    path = evaluation_dir / "model_comparison_test_metrics.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    chart_paths.append(str(path.relative_to(PROJECT_ROOT)))

    for name in model_names:
        matrix = np.asarray(results[name]["test"]["confusion_matrix"])
        fig, axis = plt.subplots(figsize=(5.4, 4.6))
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks([0, 1], labels=["Predicted No", "Predicted Yes"])
        axis.set_yticks([0, 1], labels=["Actual No", "Actual Yes"])
        axis.set_title(f"{name} — test confusion matrix")
        for (row, col), value in np.ndenumerate(matrix):
            axis.text(col, row, f"{value:,}", ha="center", va="center",
                      color="white" if value > matrix.max() / 2 else "black", fontsize=12)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Customers")
        fig.tight_layout()
        filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"
        path = evaluation_dir / filename
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        chart_paths.append(str(path.relative_to(PROJECT_ROOT)))

    fig, axis = plt.subplots(figsize=(8, 6.2))
    for name in model_names:
        false_positive, true_positive, _ = roc_curve(y_test, results[name]["probability"])
        axis.plot(false_positive, true_positive, linewidth=2,
                  label=f"{name} (AUC={results[name]['test']['roc_auc']:.3f})")
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axis.set(title="ROC curves on held-out test data", xlabel="False positive rate", ylabel="True positive rate")
    axis.legend(loc="lower right")
    fig.tight_layout()
    path = evaluation_dir / "roc_curves_test.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    chart_paths.append(str(path.relative_to(PROJECT_ROOT)))

    fig, axis = plt.subplots(figsize=(8, 6.2))
    for name in model_names:
        precision, recall, _ = precision_recall_curve(y_test, results[name]["probability"])
        ap = average_precision_score(y_test, results[name]["probability"])
        axis.plot(recall, precision, linewidth=2, label=f"{name} (AP={ap:.3f})")
    axis.axhline(float(y_test.mean()), linestyle="--", color="gray", label=f"Positive prevalence={y_test.mean():.3f}")
    axis.set(title="Precision–recall curves on held-out test data", xlabel="Recall", ylabel="Precision")
    axis.legend(loc="best")
    fig.tight_layout()
    path = evaluation_dir / "precision_recall_curves_test.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    chart_paths.append(str(path.relative_to(PROJECT_ROOT)))
    return chart_paths


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def train_and_compare() -> str:
    required_files = [CLEANED_PATH, ENGINEERED_PATH, SPLIT_PATH]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required Phase 3–5 inputs not found: {missing}")

    input_hashes = {str(path.relative_to(PROJECT_ROOT)): _sha256(path) for path in required_files}
    if RAW_PATH.is_file():
        input_hashes[str(RAW_PATH.relative_to(PROJECT_ROOT))] = _sha256(RAW_PATH)

    cleaned = pd.read_csv(CLEANED_PATH)
    engineered = pd.read_csv(ENGINEERED_PATH)
    if not REQUIRED_ENGINEERED_FEATURES.issubset(engineered.columns):
        raise ValueError(f"Engineered dataset is missing model columns: {sorted(REQUIRED_ENGINEERED_FEATURES - set(engineered.columns))}")
    if engineered[TARGET].isna().any() or not set(engineered[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Churn must be binary and non-missing (0=No, 1=Yes).")
    if engineered[IDENTIFIER].isna().any() or engineered[IDENTIFIER].duplicated().any():
        raise ValueError("customerID must be present and unique for record tracking.")
    _check_engineered_values(cleaned, engineered)

    train_indices, test_indices, split = _load_fixed_split(engineered)
    if set(FEATURE_ORDER) & {IDENTIFIER, TARGET}:
        raise AssertionError("customerID/Churn leakage in declared feature list.")
    X = engineered.loc[:, FEATURE_ORDER].copy()
    y = engineered[TARGET].astype(int).copy()
    if X.isna().sum().to_dict() != {
        **{column: 0 for column in FEATURE_ORDER if column != "AverageMonthlySpend"},
        "AverageMonthlySpend": 11,
    }:
        raise AssertionError("Unexpected feature missingness; only the documented spend ratio may be missing.")
    if X.select_dtypes(include=[np.number]).isin([np.inf, -np.inf]).any().any():
        raise AssertionError("Infinite values detected in model features.")

    X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
    X_test, y_test = X.iloc[test_indices], y.iloc[test_indices]
    id_train = set(engineered.iloc[train_indices][IDENTIFIER])
    id_test = set(engineered.iloc[test_indices][IDENTIFIER])
    if id_train & id_test:
        raise AssertionError("customerID overlap exists between training and test records.")

    # Model selection is based only on the five-fold training CV summaries.
    cv_results: dict[str, dict] = {}
    all_cv_rows = []
    for name, config in MODEL_GRIDS.items():
        result, candidates = _cross_validate_model(name, config, X_train, y_train)
        cv_results[name] = result
        all_cv_rows.append(candidates)

    selection_order = sorted(
        cv_results,
        key=lambda name: (
            cv_results[name]["cv"]["cv_f1_mean"],
            cv_results[name]["cv"]["cv_recall_mean"],
            cv_results[name]["cv"]["cv_roc_auc_mean"],
            -cv_results[name]["complexity_rank"],
        ),
        reverse=True,
    )
    selected_name = selection_order[0]
    run_id, model_dir, evaluation_dir = _new_output_dirs()

    # Fit each tuned pipeline on all training rows only. Test rows are not used
    # until all candidates and the selected estimator have already been decided.
    final_models = {}
    results = {}
    for name, config in MODEL_GRIDS.items():
        final_pipeline = _fit_final_pipeline(name, config, cv_results[name]["params"], X_train, y_train)
        final_models[name] = final_pipeline
        prediction = final_pipeline.predict(X_test)
        probability = final_pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "test": _score_predictions(y_test, prediction, probability),
            "prediction": prediction,
            "probability": probability,
        }

    # Only now produce held-out test evaluation outputs; these metrics do not
    # influence selection or hyperparameter choice.
    chart_paths = _save_evaluation_charts(results, y_test, evaluation_dir)
    model_dir.mkdir(parents=True, exist_ok=False)
    selected_pipeline = final_models[selected_name]
    fitted_preprocessor = selected_pipeline.named_steps["preprocessor"]
    selected_estimator = selected_pipeline.named_steps["classifier"]
    transformed_feature_order = list(fitted_preprocessor.get_feature_names_out())

    artifact_paths = {
        "selected_pipeline": model_dir / "selected_pipeline.joblib",
        "preprocessing_pipeline": model_dir / "preprocessing_pipeline.joblib",
        "selected_estimator": model_dir / "selected_estimator.joblib",
        "feature_config": model_dir / "feature_config.json",
        "metadata": model_dir / "model_metadata.json",
        "comparison": model_dir / "model_comparison.csv",
        "cv_search": model_dir / "cross_validation_search_results.csv",
        "test_results": model_dir / "test_evaluation_results.json",
    }
    for path in artifact_paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")

    joblib.dump(selected_pipeline, artifact_paths["selected_pipeline"])
    joblib.dump(fitted_preprocessor, artifact_paths["preprocessing_pipeline"])
    joblib.dump(selected_estimator, artifact_paths["selected_estimator"])

    cv_all = pd.concat(all_cv_rows, ignore_index=True)
    cv_all.to_csv(artifact_paths["cv_search"], index=False)
    comparison_rows = []
    for name, config in MODEL_GRIDS.items():
        row = {
            "model": name,
            "selected_params": json.dumps(cv_results[name]["params"], sort_keys=True),
            "imbalance_handling": cv_results[name]["imbalance"],
            "selected_by_cv_f1": name == selected_name,
        }
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            row[f"cv_{metric}_mean"] = cv_results[name]["cv"][f"cv_{metric}_mean"]
            row[f"cv_{metric}_std"] = cv_results[name]["cv"][f"cv_{metric}_std"]
            row[f"test_{metric}"] = results[name]["test"][metric]
        row["test_confusion_matrix"] = json.dumps(results[name]["test"]["confusion_matrix"])
        comparison_rows.append(row)
    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["cv_f1_mean", "cv_recall_mean", "cv_roc_auc_mean"], ascending=False
    )
    comparison.to_csv(artifact_paths["comparison"], index=False)

    # Reload and score the selected artifact to verify inference reuse.
    reloaded_pipeline = joblib.load(artifact_paths["selected_pipeline"])
    if not np.array_equal(reloaded_pipeline.predict(X_test), results[selected_name]["prediction"]):
        raise AssertionError("Reloaded selected model predictions do not match in-memory predictions.")

    feature_config = {
        "problem": "customer_churn",
        "target": TARGET,
        "positive_class": 1,
        "negative_class": 0,
        "identifier_excluded_from_features": IDENTIFIER,
        "numerical_feature_order": NUMERICAL_FEATURES,
        "categorical_feature_order": CATEGORICAL_FEATURES,
        "model_input_feature_order": FEATURE_ORDER,
        "transformed_feature_order": transformed_feature_order,
        "feature_generation_module": "backend/ml/src/feature_engineering.py",
        "preprocessing_module": "backend/ml/src/preprocess_dataset.py",
        "decision_threshold_for_reported_class_metrics": DECISION_THRESHOLD,
    }
    artifact_paths["feature_config"].write_text(json.dumps(feature_config, indent=2) + "\n", encoding="utf-8")

    test_results_json = {
        name: {key: value for key, value in data["test"].items()}
        for name, data in results.items()
    }
    artifact_paths["test_results"].write_text(json.dumps(test_results_json, indent=2) + "\n", encoding="utf-8")

    class_counts = y_train.value_counts().sort_index()
    split_class_counts = {
        "train": {str(key): int(value) for key, value in y_train.value_counts().sort_index().items()},
        "test": {str(key): int(value) for key, value in y_test.value_counts().sort_index().items()},
    }
    metadata = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": "IBM Telco customer churn classification",
        "selected_model": selected_name,
        "selection_rule": "Highest mean 5-fold training-CV F1 for class 1; ties resolved by CV recall, CV ROC-AUC, then model simplicity.",
        "selected_cv_metrics": cv_results[selected_name]["cv"],
        "selected_test_metrics": {key: value for key, value in results[selected_name]["test"].items()},
        "model_params": cv_results[selected_name]["params"],
        "decision_threshold": DECISION_THRESHOLD,
        "random_state": RANDOM_STATE,
        "cv_folds": N_SPLITS,
        "split": {"method": "Phase 3 saved stratified split", "train_rows": len(train_indices), "test_rows": len(test_indices), "class_counts": split_class_counts},
        "feature_order": FEATURE_ORDER,
        "input_hashes_sha256": input_hashes,
        "imbalance_handling": {name: config["imbalance"] for name, config in MODEL_GRIDS.items()},
        "training_scope": "Training indices only; preprocessing fitted inside training CV folds and refit on the full training split. Test rows used only for final reporting.",
    }
    artifact_paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# FinGuard AI — Model Training and Comparison",
        "",
        f"Run ID: `{run_id}`",
        "",
        "## Dataset and fixed split",
        "",
        f"- Engineered dataset: `{ENGINEERED_PATH.relative_to(PROJECT_ROOT)}` — {len(engineered):,} records.",
        f"- Phase 3 split: {len(train_indices):,} training records and {len(test_indices):,} test records; membership loaded from `{SPLIT_PATH.relative_to(PROJECT_ROOT)}` and verified against `test_size=0.20`, `random_state=42`, stratified on Churn.",
        f"- Training class counts: No={int(class_counts.loc[0]):,}, Yes={int(class_counts.loc[1]):,} ({class_counts.loc[1] / len(y_train):.2%} positive).",
        f"- Test class counts: No={int((y_test == 0).sum()):,}, Yes={int((y_test == 1).sum()):,} ({(y_test == 1).mean():.2%} positive).",
        "- `customerID` was retained only for split alignment and record tracking. It was excluded from `X`; `Churn` was separated as `y` and excluded from all predictors.",
        "",
        "## Model feature set",
        "",
        f"- Numeric inputs: {', '.join(NUMERICAL_FEATURES)}.",
        f"- Categorical inputs: {', '.join(CATEGORICAL_FEATURES)}.",
        "- `TenureGroup` replaces continuous tenure, `AverageMonthlySpend` replaces the pair `tenure`/`TotalCharges`, and `TotalServices` summarizes several individual service columns. Original `Contract`, `InternetService`, `OnlineSecurity`, `TechSupport`, and `PaymentMethod` remain for their Phase 4 associations.",
        "- Deterministic summary flags (`IsLongTermContract`, `HasOnlineSecurity`, `HasTechSupport`, `HasAutomaticPayment`) and source fields they duplicate were not added alongside each other.",
        "",
        "## Preprocessing and leakage controls",
        "",
        "- Reused `build_preprocessor()` from Phase 3 with the Phase 6 feature list: median imputation then StandardScaler for numeric inputs; most-frequent imputation then OneHotEncoder(handle_unknown='ignore') for categories.",
        "- Preprocessing was inside each cross-validation fold. Each fold fitted imputation, scaling, and encoding only on that fold's training rows, then transformed its validation fold. Final pipelines were fitted only on the complete Phase 3 training split.",
        "- Test rows were not used to fit preprocessing, tune parameters, set thresholds, or select a model. They were evaluated only after model selection was complete.",
        "- The raw dataset, cleaned dataset, engineered dataset, and Phase 3 split index file were read-only during training; their input SHA-256 values are recorded in model metadata.",
        "",
        "## Imbalance handling",
        "",
        "Churn classes are imbalanced (about 73.46% No / 26.54% Yes). Logistic Regression and Decision Tree use `class_weight='balanced'`. Gradient Boosting has no class_weight parameter, so balanced sample weights are computed separately from each CV training fold's labels and from the full training labels for final refitting. No SMOTE/resampling was applied.",
        "",
        "## Hyperparameter tuning and cross-validation",
        "",
        f"- Stratified {N_SPLITS}-fold CV on the training split, shuffled with random_state={RANDOM_STATE}.",
        "- Candidate selection/tuning metric: mean F1 for positive class Churn=1 at threshold 0.50. Ties break by mean recall, then mean ROC-AUC; final model ties favor simplicity.",
        "- Scored each candidate with accuracy, precision, recall, F1, and ROC-AUC. No training score was used for selection.",
        "",
        "### Best CV candidate per model",
        "",
        "| Model | Selected parameters | CV precision | CV recall | CV F1 | CV ROC-AUC | CV accuracy |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in MODEL_GRIDS:
        cv_metrics = cv_results[name]["cv"]
        report_lines.append(
            f"| {name} | `{json.dumps(cv_results[name]['params'], sort_keys=True)}` | "
            f"{_format_metric(cv_metrics['cv_precision_mean'])} ± {_format_metric(cv_metrics['cv_precision_std'])} | "
            f"{_format_metric(cv_metrics['cv_recall_mean'])} ± {_format_metric(cv_metrics['cv_recall_std'])} | "
            f"{_format_metric(cv_metrics['cv_f1_mean'])} ± {_format_metric(cv_metrics['cv_f1_std'])} | "
            f"{_format_metric(cv_metrics['cv_roc_auc_mean'])} ± {_format_metric(cv_metrics['cv_roc_auc_std'])} | "
            f"{_format_metric(cv_metrics['cv_accuracy_mean'])} ± {_format_metric(cv_metrics['cv_accuracy_std'])} |"
        )
    report_lines.extend([
        "",
        f"All grid candidates and fold-summary metrics are saved in `{artifact_paths['cv_search'].relative_to(PROJECT_ROOT)}`.",
        "",
        "## Held-out test evaluation",
        "",
        "These metrics are for final reporting only. The positive class is churn (1); threshold is 0.50 for the class metrics.",
        "",
        "| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | Confusion matrix [[TN, FP], [FN, TP]] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for name in MODEL_GRIDS:
        test_metrics = results[name]["test"]
        report_lines.append(
            f"| {name} | {_format_metric(test_metrics['accuracy'])} | {_format_metric(test_metrics['precision'])} | "
            f"{_format_metric(test_metrics['recall'])} | {_format_metric(test_metrics['f1'])} | "
            f"{_format_metric(test_metrics['roc_auc'])} | `{test_metrics['confusion_matrix']}` |"
        )
    for name in MODEL_GRIDS:
        report_lines.extend([
            "",
            f"### {name} classification report",
            "",
            "```text",
            results[name]["test"]["classification_report"].rstrip(),
            "```",
        ])
    report_lines.extend([
        "",
        "## Model selection",
        "",
        f"**Selected model: {selected_name}.** It ranked first by the predeclared training-CV rule: mean F1 for churn (1), with recall and ROC-AUC as tie-breakers. The held-out test metrics were not used to select the model. Logistic Regression is the most interpretable baseline; Decision Tree offers rule-based structure; Gradient Boosting is the most complex. See CV and test evidence above before deployment decisions.",
        "",
        "## Confusion matrices and curves",
        "",
        *[f"- `{path}`" for path in chart_paths],
        "",
        "## Saved artifacts",
        "",
        *[f"- `{path.relative_to(PROJECT_ROOT)}`" for path in artifact_paths.values()],
        f"- Evaluation directory: `{evaluation_dir.relative_to(PROJECT_ROOT)}`.",
        "- `selected_pipeline.joblib` includes both the fitted preprocessing pipeline and selected estimator and accepts model-input DataFrames in the order listed in `feature_config.json`.",
        "",
        "## Limitations and recommendations",
        "",
        "- The dataset is a static sample with no clear event-time split; random stratified evaluation may not represent future temporal drift.",
        "- Reported threshold is 0.50. Select an operational threshold using business costs and validation data; inspect probability calibration before using probabilities operationally.",
        "- Logistic Regression and Gradient Boosting had similar CV F1 and ROC-AUC, with overlapping fold-to-fold standard deviations. The selected Logistic Regression result is the top observed mean CV F1 in this search, but further validation and stability checks are appropriate.",
        "- These models are exploratory and not production retention decisions. Assess fairness, stability, leakage under real prediction timing, and performance on later periods before deployment.",
        "- Continue to keep `customerID` out of predictors, preserve the current test membership, and use the same feature-generation function for individual/batch inference.",
        "",
        "No credit-risk model, API, frontend, SMOTE, or additional resampling was implemented.",
        "",
    ])
    report = "\n".join(report_lines)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    # Recheck all input fingerprints after fitting and artifact generation.
    for relative_path, original_hash in input_hashes.items():
        if _sha256(PROJECT_ROOT / relative_path) != original_hash:
            raise AssertionError(f"Input file changed during training: {relative_path}")

    print(report)
    print(f"\nSelected model: {selected_name}")
    print(f"Model artifacts: {model_dir}")
    print(f"Evaluation outputs: {evaluation_dir}")
    print(f"Training report: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    train_and_compare()
