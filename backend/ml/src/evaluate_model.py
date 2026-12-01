"""Evaluate the saved churn model and generate global/local risk explanations.

Run from the repository root:
    python backend/ml/src/evaluate_model.py

This script loads the selected saved pipeline and Phase 3 test rows. It never
fits or tunes a model and never writes to model or dataset artifacts.
"""

from __future__ import annotations

import argparse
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
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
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

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from risk_explanations import (  # noqa: E402
    DEFAULT_RISK_THRESHOLDS,
    explain_customer,
    score_risk,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = PROJECT_ROOT / "backend/ml/models"
ENGINEERED_PATH = PROJECT_ROOT / "backend/ml/data/processed/engineered_customer_churn.csv"
SPLIT_PATH = PROJECT_ROOT / "backend/ml/data/processed/train_test_split_indices.csv"
REPORT_PATH = PROJECT_ROOT / "backend/ml/reports/risk_analysis_report.md"
TARGET = "Churn"
IDENTIFIER = "customerID"
RANDOM_STATE = 42


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _find_model_dir(model_dir: Path | None) -> Path:
    if model_dir is not None:
        resolved = model_dir if model_dir.is_absolute() else PROJECT_ROOT / model_dir
        if not (resolved / "model_metadata.json").is_file():
            raise FileNotFoundError(f"Model metadata not found in {resolved}")
        return resolved
    candidates = []
    for metadata_path in MODELS_ROOT.glob("telco_churn_*/model_metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            candidates.append((metadata.get("created_utc", ""), metadata_path.parent))
        except (OSError, json.JSONDecodeError):
            continue
    if not candidates:
        raise FileNotFoundError(f"No saved model metadata found under {MODELS_ROOT}")
    return max(candidates, key=lambda item: item[0])[1]


def _new_evaluation_dir(model_run_id: str) -> Path:
    root = PROJECT_ROOT / "backend/ml/reports/model_evaluation"
    base = root / f"phase7_{model_run_id}"
    path = base
    suffix = 1
    while path.exists():
        suffix += 1
        path = root / f"phase7_{model_run_id}_{suffix}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _map_transformed_feature(name: str, model_features: list[str]) -> tuple[str, str | None, str]:
    if name.startswith("numerical__"):
        feature = name.removeprefix("numerical__")
        return feature, None, f"{feature} (per standardized unit)"
    if name.startswith("categorical__"):
        remainder = name.removeprefix("categorical__")
        for feature in sorted(model_features, key=len, reverse=True):
            prefix = f"{feature}_"
            if remainder.startswith(prefix):
                category = remainder[len(prefix):]
                return feature, category, f"{feature} = {category}"
    raise ValueError(f"Cannot map transformed feature to original input: {name}")


def _coefficient_importance(pipeline, feature_config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    classifier = pipeline.named_steps["classifier"]
    if classifier.__class__.__name__ != "LogisticRegression" or classifier.coef_.shape[0] != 1:
        raise TypeError("This evaluator expects the selected binary LogisticRegression pipeline.")
    preprocessor = pipeline.named_steps["preprocessor"]
    names = list(preprocessor.get_feature_names_out())
    coefficients = np.asarray(classifier.coef_[0], dtype="float64")
    if len(names) != len(coefficients):
        raise AssertionError("Coefficient count does not match fitted transformed feature order.")

    rows = []
    for name, coefficient in zip(names, coefficients):
        feature, category, label = _map_transformed_feature(name, feature_config["model_input_feature_order"])
        rows.append({
            "feature": feature,
            "category_level": category,
            "transformed_feature": name,
            "display_label": label,
            "coefficient_log_odds": float(coefficient),
            "odds_ratio_for_one_transformed_unit": float(np.exp(np.clip(coefficient, -50, 50))),
            "direction": "increases" if coefficient > 0 else "decreases" if coefficient < 0 else "neutral",
        })
    terms = pd.DataFrame(rows).sort_values("coefficient_log_odds", ascending=False)
    grouped = []
    for feature, group in terms.groupby("feature", sort=False):
        strongest_positive = group.loc[group["coefficient_log_odds"].idxmax()]
        strongest_negative = group.loc[group["coefficient_log_odds"].idxmin()]
        strongest_abs = group.loc[group["coefficient_log_odds"].abs().idxmax()]
        grouped.append({
            "feature": feature,
            "max_abs_coefficient": float(strongest_abs["coefficient_log_odds"]),
            "max_abs_term": strongest_abs["display_label"],
            "strongest_positive_term": strongest_positive["display_label"],
            "strongest_positive_coefficient": float(strongest_positive["coefficient_log_odds"]),
            "strongest_negative_term": strongest_negative["display_label"],
            "strongest_negative_coefficient": float(strongest_negative["coefficient_log_odds"]),
        })
    return terms.reset_index(drop=True), pd.DataFrame(grouped).sort_values(
        "max_abs_coefficient", ascending=False
    ).reset_index(drop=True)


def _markdown_table(frame: pd.DataFrame, percent_cols: tuple[str, ...] = ()) -> str:
    columns = [str(col) for col in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        cells = []
        for column, value in zip(columns, values):
            if pd.isna(value):
                text = "—"
            elif column in percent_cols:
                text = f"{float(value):.2%}"
            elif isinstance(value, (float, np.floating)):
                text = f"{float(value):.4f}"
            else:
                text = str(value)
            cells.append(text.replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _save_charts(y_test: pd.Series, probability: np.ndarray, prediction: np.ndarray,
                 permutation: pd.DataFrame, coefficient_terms: pd.DataFrame,
                 output_dir: Path) -> list[str]:
    paths = []
    plt.style.use("seaborn-v0_8-whitegrid")

    importance = permutation.sort_values("importance_mean", ascending=True)
    fig, axis = plt.subplots(figsize=(9, 7))
    axis.barh(importance["feature"], importance["importance_mean"],
              xerr=importance["importance_std"], color="#2563eb", alpha=0.9, capsize=3)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set(title="Permutation importance on held-out test data",
             xlabel="Decrease in ROC-AUC after feature permutation", ylabel="Input feature")
    fig.tight_layout()
    path = output_dir / "global_feature_importance.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(path.relative_to(PROJECT_ROOT)))

    top_terms = coefficient_terms.reindex(
        coefficient_terms["coefficient_log_odds"].abs().sort_values(ascending=False).index
    ).head(14).sort_values("coefficient_log_odds")
    colors = ["#dc2626" if value > 0 else "#2563eb" for value in top_terms["coefficient_log_odds"]]
    fig, axis = plt.subplots(figsize=(10, 7.5))
    axis.barh(top_terms["display_label"], top_terms["coefficient_log_odds"], color=colors)
    axis.axvline(0, color="#333333", linewidth=0.9)
    axis.set(title="Largest Logistic Regression terms by absolute coefficient",
             xlabel="Coefficient contribution direction (log-odds scale)", ylabel="Model term")
    fig.tight_layout()
    path = output_dir / "top_churn_risk_drivers.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(path.relative_to(PROJECT_ROOT)))

    false_positive, true_positive, _ = roc_curve(y_test, probability)
    roc_auc = roc_auc_score(y_test, probability)
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot(false_positive, true_positive, color="#7c3aed", linewidth=2.2,
              label=f"Logistic Regression (AUC={roc_auc:.3f})")
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axis.set(title="ROC curve on untouched Phase 3 test set",
             xlabel="False positive rate", ylabel="True positive rate")
    axis.legend(loc="lower right")
    fig.tight_layout()
    path = output_dir / "roc_curve.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(path.relative_to(PROJECT_ROOT)))

    precision_curve, recall_curve, _ = precision_recall_curve(y_test, probability)
    ap = average_precision_score(y_test, probability)
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot(recall_curve, precision_curve, color="#ea580c", linewidth=2.2,
              label=f"Logistic Regression (AP={ap:.3f})")
    axis.axhline(float(y_test.mean()), linestyle="--", color="gray",
                 label=f"Positive prevalence={y_test.mean():.3f}")
    axis.set(title="Precision–recall curve on untouched Phase 3 test set",
             xlabel="Recall", ylabel="Precision")
    axis.legend(loc="best")
    fig.tight_layout()
    path = output_dir / "precision_recall_curve.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(path.relative_to(PROJECT_ROOT)))

    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(5.7, 4.8))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Predicted No", "Predicted Yes"])
    axis.set_yticks([0, 1], labels=["Actual No", "Actual Yes"])
    axis.set_title("Selected Logistic Regression — test confusion matrix")
    for (row, col), value in np.ndenumerate(matrix):
        axis.text(col, row, f"{value:,}", ha="center", va="center",
                  color="white" if value > matrix.max() / 2 else "black", fontsize=12)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Customers")
    fig.tight_layout()
    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(path.relative_to(PROJECT_ROOT)))
    return paths


def _risk_examples(test_frame: pd.DataFrame, test_indices: np.ndarray, probability: np.ndarray,
                   pipeline, thresholds: dict[str, float]) -> list[dict]:
    buckets = {
        "Low Risk": (0.0, thresholds["low_max"], thresholds["low_max"] / 2),
        "Medium Risk": (thresholds["low_max"], thresholds["medium_max"],
                        (thresholds["low_max"] + thresholds["medium_max"]) / 2),
        "High Risk": (thresholds["medium_max"], thresholds["high_max"],
                      (thresholds["medium_max"] + thresholds["high_max"]) / 2),
    }
    examples = []
    for label, (lower, upper, midpoint) in buckets.items():
        if label == "Low Risk":
            eligible = np.flatnonzero((probability >= lower) & (probability <= upper))
        else:
            eligible = np.flatnonzero((probability > lower) & (probability <= upper))
        if len(eligible) == 0:
            raise AssertionError(f"No actual test record falls into requested validation band: {label}")
        position = int(eligible[np.argmin(np.abs(probability[eligible] - midpoint))])
        source_index = int(test_indices[position])
        customer = test_frame.iloc[[position]].drop(columns=[TARGET, IDENTIFIER])
        if TARGET in customer.columns or IDENTIFIER in customer.columns:
            raise AssertionError("Target or customerID passed to the individual explanation function.")
        explanation = explain_customer(customer, pipeline, thresholds=thresholds, top_n=3)
        if explanation["risk_level"] != label:
            raise AssertionError(f"Predicted probability was assigned the wrong risk band for row {source_index}.")
        if not 0 <= explanation["churn_probability"] <= 1:
            raise AssertionError("Individual churn probability is outside [0, 1].")
        valid_features = set(customer.columns) | {"TenureGroup", "TotalServices", "AverageMonthlySpend"}
        for factor in explanation["top_factors_increasing_risk"] + explanation["top_factors_decreasing_risk"]:
            if factor["feature"] not in valid_features:
                raise AssertionError(f"Explanation references a feature absent from this customer: {factor['feature']}")
            actual_value = test_frame.iloc[position][factor["feature"]]
            if pd.isna(actual_value):
                if factor["value"] is not None:
                    raise AssertionError(f"Explanation missing-value reference differs for {factor['feature']}.")
            elif isinstance(actual_value, (int, float, np.integer, np.floating)):
                if not np.isclose(float(actual_value), float(factor["value"]), equal_nan=True):
                    raise AssertionError(f"Explanation numeric value differs for {factor['feature']}.")
            elif str(actual_value) != str(factor["value"]):
                raise AssertionError(f"Explanation category differs for {factor['feature']}.")
        repeated = explain_customer(customer, pipeline, thresholds=thresholds, top_n=3)
        if explanation != repeated:
            raise AssertionError("Individual explanation is not reproducible for the same customer input.")
        examples.append({
            "source_row_index": source_index,
            "churn_probability": explanation["churn_probability"],
            "predicted_class": explanation["predicted_class"],
            "predicted_label": explanation["predicted_label"],
            "risk_level": explanation["risk_level"],
            "top_factors_increasing_risk": explanation["top_factors_increasing_risk"],
            "top_factors_decreasing_risk": explanation["top_factors_decreasing_risk"],
        })
    return examples


def evaluate(model_dir: Path | None = None) -> str:
    model_dir = _find_model_dir(model_dir)
    metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    feature_config = json.loads((model_dir / "feature_config.json").read_text(encoding="utf-8"))
    pipeline_path = model_dir / "selected_pipeline.joblib"
    if not pipeline_path.is_file():
        raise FileNotFoundError(f"Selected pipeline artifact not found: {pipeline_path}")
    if not ENGINEERED_PATH.is_file() or not SPLIT_PATH.is_file():
        raise FileNotFoundError("Engineered data or Phase 3 split artifact is missing.")

    input_paths = [ENGINEERED_PATH, SPLIT_PATH, pipeline_path,
                   model_dir / "preprocessing_pipeline.joblib", model_dir / "selected_estimator.joblib"]
    hashes_before = {str(path): _sha256(path) for path in input_paths if path.is_file()}
    for rel_path, expected_hash in metadata.get("input_hashes_sha256", {}).items():
        current = PROJECT_ROOT / rel_path
        if current.is_file():
            current_hash = _sha256(current)
            if current_hash != expected_hash:
                raise AssertionError(f"Training input no longer matches saved model metadata: {rel_path}")
            hashes_before[str(current)] = current_hash

    data = pd.read_csv(ENGINEERED_PATH)
    split = pd.read_csv(SPLIT_PATH).sort_values("source_row_index").reset_index(drop=True)
    if len(data) != len(split) or split["source_row_index"].duplicated().any():
        raise AssertionError("Phase 3 split artifact does not match engineered data length.")
    if not np.array_equal(split["source_row_index"].to_numpy(), np.arange(len(data))):
        raise AssertionError("Phase 3 split row indices do not map to the engineered dataset.")
    if not np.array_equal(split[IDENTIFIER].to_numpy(), data[IDENTIFIER].to_numpy()):
        raise AssertionError("Phase 3 split IDs do not match the engineered dataset.")
    if not np.array_equal(split[TARGET].to_numpy(), data[TARGET].to_numpy()):
        raise AssertionError("Phase 3 split labels do not match the engineered dataset.")
    test_indices = split.loc[split["split"] == "test", "source_row_index"].to_numpy(dtype=int)
    test_frame = data.iloc[test_indices].copy()

    model_features = feature_config["model_input_feature_order"]
    if TARGET in model_features or IDENTIFIER in model_features:
        raise AssertionError("Saved model feature configuration includes target or customerID.")
    X_test = test_frame.loc[:, model_features].copy()
    y_test = test_frame[TARGET].astype(int)
    pipeline = joblib.load(pipeline_path)
    if pipeline.named_steps["classifier"].__class__.__name__ != "LogisticRegression":
        raise TypeError("Saved selected model is not the Logistic Regression model documented in Phase 6.")
    if list(pipeline.named_steps["preprocessor"].feature_names_in_) != model_features:
        raise AssertionError("Saved pipeline feature order differs from feature_config.json.")

    prediction = pipeline.predict(X_test)
    probability = pipeline.predict_proba(X_test)[:, 1]
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise AssertionError("Test probabilities are not finite values within [0, 1].")
    confusion = confusion_matrix(y_test, prediction, labels=[0, 1])
    metrics = {
        "model_run_id": metadata["run_id"],
        "model": metadata["selected_model"],
        "test_records": int(len(y_test)),
        "decision_threshold": 0.5,
        "precision": float(precision_score(y_test, prediction, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, prediction, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_test, prediction, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "average_precision": float(average_precision_score(y_test, probability)),
        "confusion_matrix_labels_0_1": confusion.tolist(),
        "classification_report": classification_report(
            y_test, prediction, labels=[0, 1], target_names=["No churn (0)", "Churn (1)"],
            digits=4, zero_division=0,
        ),
        "test_indices_sha256": sha256(test_indices.tobytes()).hexdigest(),
        "permutation_importance_method": "held-out test permutation importance, scoring=roc_auc, 20 repeats, random_state=42",
    }
    # Guard against accidentally evaluating a different artifact or changed split.
    trained_metrics = metadata["selected_test_metrics"]
    for key in ("precision", "recall", "f1", "roc_auc"):
        if not np.isclose(metrics[key], trained_metrics[key], rtol=1e-10, atol=1e-12):
            raise AssertionError(f"Re-evaluated {key} does not match Phase 6 saved test results.")
    if metrics["confusion_matrix_labels_0_1"] != trained_metrics["confusion_matrix"]:
        raise AssertionError("Re-evaluated confusion matrix does not match Phase 6 results.")

    # Permutation importance measures how much held-out ROC-AUC changes when
    # each input feature is shuffled. This is interpretation only; no fitting.
    permutation = permutation_importance(
        pipeline, X_test, y_test, scoring="roc_auc", n_repeats=20,
        random_state=RANDOM_STATE, n_jobs=1,
    )
    permutation_frame = pd.DataFrame({
        "feature": model_features,
        "importance_mean": permutation.importances_mean,
        "importance_std": permutation.importances_std,
        "repeat_count": 20,
        "scoring": "roc_auc",
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    coefficient_terms, coefficient_features = _coefficient_importance(pipeline, feature_config)
    if not np.isfinite(coefficient_terms["coefficient_log_odds"].to_numpy()).all():
        raise AssertionError("Non-finite model coefficients detected.")

    thresholds = dict(DEFAULT_RISK_THRESHOLDS)
    threshold_boundary_checks = {
        "0.30": score_risk(0.30, thresholds),
        "0.300001": score_risk(0.300001, thresholds),
        "0.60": score_risk(0.60, thresholds),
        "0.600001": score_risk(0.600001, thresholds),
        "0.80": score_risk(0.80, thresholds),
        "0.800001": score_risk(0.800001, thresholds),
    }
    expected_boundaries = {
        "0.30": "Low Risk", "0.300001": "Medium Risk", "0.60": "Medium Risk",
        "0.600001": "High Risk", "0.80": "High Risk", "0.800001": "Critical Risk",
    }
    if threshold_boundary_checks != expected_boundaries:
        raise AssertionError("Risk thresholds do not match the configured boundary semantics.")
    examples = _risk_examples(test_frame, test_indices, probability, pipeline, thresholds)
    if {example["risk_level"] for example in examples} != {"Low Risk", "Medium Risk", "High Risk"}:
        raise AssertionError("Could not validate all three required customer risk levels.")

    output_dir = _new_evaluation_dir(metadata["run_id"])
    output_paths = {
        "metrics": output_dir / "evaluation_metrics.json",
        "permutation": output_dir / "permutation_importance.csv",
        "coefficients": output_dir / "logistic_regression_coefficients.csv",
        "coefficient_features": output_dir / "coefficient_importance_by_input_feature.csv",
        "risk_config": output_dir / "risk_scoring_config.json",
        "customer_examples": output_dir / "individual_customer_validation.json",
    }
    for path in output_paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite evaluation artifact: {path}")
    metrics["evaluation_output_directory"] = str(output_dir.relative_to(PROJECT_ROOT))
    output_paths["metrics"].write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    permutation_frame.to_csv(output_paths["permutation"], index=False)
    coefficient_terms.to_csv(output_paths["coefficients"], index=False)
    coefficient_features.to_csv(output_paths["coefficient_features"], index=False)
    output_paths["risk_config"].write_text(json.dumps({
        "thresholds": thresholds,
        "boundary_semantics": {
            "low": "0 <= p <= low_max",
            "medium": "low_max < p <= medium_max",
            "high": "medium_max < p <= high_max",
            "critical": "high_max < p <= 1",
        },
        "decision_threshold_for_predicted_class": 0.5,
        "configurable": True,
    }, indent=2) + "\n", encoding="utf-8")
    output_paths["customer_examples"].write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")

    charts = _save_charts(y_test, probability, prediction, permutation_frame, coefficient_terms, output_dir)
    top_permutation = permutation_frame.head(7).copy()
    top_coeff_positive = coefficient_terms.sort_values("coefficient_log_odds", ascending=False).head(6)
    top_coeff_negative = coefficient_terms.sort_values("coefficient_log_odds", ascending=True).head(6)

    example_lines = []
    for item in examples:
        inc = "; ".join(
            f"{factor['feature']}={factor['value']} ({factor['log_odds_contribution']:+.3f} log-odds)"
            for factor in item["top_factors_increasing_risk"][:3]
        ) or "None"
        dec = "; ".join(
            f"{factor['feature']}={factor['value']} ({factor['log_odds_contribution']:+.3f} log-odds)"
            for factor in item["top_factors_decreasing_risk"][:3]
        ) or "None"
        example_lines.append(
            f"| Test row {item['source_row_index']} | {item['churn_probability']:.4f} | "
            f"{item['predicted_label']} ({item['predicted_class']}) | {item['risk_level']} | {inc} | {dec} |"
        )

    report_lines = [
        "# FinGuard AI — Risk Analysis and Explainability",
        "",
        f"Selected model: **{metadata['selected_model']}** from run `{metadata['run_id']}`.",
        f"Evaluation used the untouched Phase 3 test set: **{len(y_test):,} rows**. No model was fit, tuned, or altered in this phase.",
        "",
        "## Test-set evaluation",
        "",
        "The saved model was reevaluated against the exact test rows. Metrics were checked against Phase 6's saved evaluation.",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Precision (Churn=1) | {metrics['precision']:.4f} |",
        f"| Recall (Churn=1) | {metrics['recall']:.4f} |",
        f"| F1 (Churn=1) | {metrics['f1']:.4f} |",
        f"| ROC-AUC | {metrics['roc_auc']:.4f} |",
        f"| Average precision | {metrics['average_precision']:.4f} |",
        "",
        "Confusion matrix, rows=actual [No, Yes], columns=predicted [No, Yes]:",
        "",
        f"`{confusion.tolist()}`",
        "",
        "Classification report:",
        "",
        "```text",
        metrics["classification_report"].rstrip(),
        "```",
        "",
        "## Global feature influence",
        "",
        "Permutation importance shuffled each raw model input on the held-out test data and measured the decrease in ROC-AUC (20 repeats, random_state=42). It is a model reliance measure on this sample, not causation; correlated inputs can share or mask importance.",
        "",
        _markdown_table(top_permutation[["feature", "importance_mean", "importance_std"]]),
        "",
        "Logistic Regression coefficients provide direction in the fitted model's transformed log-odds. Numeric coefficients correspond to a one-standard-deviation increase. One-hot coefficients correspond to the active category term in the model's encoding; because all levels are encoded and regularization is used, interpret them as this model's parameterization rather than a standalone category-versus-reference causal effect.",
        "",
        "### Largest positive coefficient terms",
        "",
        _markdown_table(top_coeff_positive[["display_label", "coefficient_log_odds", "odds_ratio_for_one_transformed_unit"]]),
        "",
        "### Largest negative coefficient terms",
        "",
        _markdown_table(top_coeff_negative[["display_label", "coefficient_log_odds", "odds_ratio_for_one_transformed_unit"]]),
        "",
        "A positive term raises the fitted model log-odds when active; a negative term lowers it. Global permutation importance ranks overall test-set influence but does not provide direction.",
        "",
        "## Customer-level explanation method",
        "",
        "`explain_customer(record, model_pipeline, thresholds, top_n)` reuses Phase 5 `generate_features()` for source-shaped records, selects the saved model input columns, and applies the saved preprocessing and Logistic Regression pipeline. It computes each transformed input's coefficient × transformed value contribution, maps one-hot terms back to their source feature and observed level, and verifies that the contributions plus model intercept reconstruct the model probability. Top positive and negative log-odds contributions are returned with that customer's actual feature values. These are model associations, not reasons or causes for an individual customer's behavior.",
        "",
        "## Risk scoring",
        "",
        "Risk bands are configurable in `risk_scoring_config.json`: Low 0–30% inclusive, Medium >30–60% inclusive, High >60–80% inclusive, Critical >80–100%. The classifier's predicted class remains based on its 0.50 threshold; the risk bands are a separate communication scale.",
        "",
        "Boundary validation:",
        "",
        _markdown_table(pd.DataFrame({"probability": list(threshold_boundary_checks), "risk_level": list(threshold_boundary_checks.values())})),
        "",
        "## Individual customer validation examples",
        "",
        "These are actual customer rows selected from the untouched test partition by predicted probability. The explanation function received only customer features (no customerID or Churn). Probabilities, risk assignments, feature references, and repeatability checks passed.",
        "",
        "| Test row | Churn probability | Predicted class | Risk | Factors increasing risk (log-odds) | Factors decreasing risk (log-odds) |",
        "| ---: | ---: | --- | --- | --- | --- |",
        *example_lines,
        "",
        "## Visualizations",
        "",
        *[f"- `{path}`" for path in charts],
        "",
        "## Saved results and validation",
        "",
        *[f"- `{path.relative_to(PROJECT_ROOT)}`" for path in output_paths.values()],
        "- Reusable implementation: `backend/ml/src/risk_explanations.py`.",
        "- Target and identifier leakage checks passed; neither is in model input features.",
        "- Test probabilities are finite and within [0, 1]; probability/risk boundaries passed.",
        "- Repeated explanation calls for the same input returned identical probability and factors.",
        "- Phase 3 test indices, engineered data, selected model, and preprocessing artifacts were only read; no existing model or dataset artifact was overwritten.",
        "- No SHAP dependency was added; exact linear-model contributions were available from the saved Logistic Regression coefficients.",
        "",
        "Feature importance and local contributions describe fitted model behavior. They do not prove causation or establish an operational retention policy.",
        "",
    ]
    report = "\n".join(report_lines)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    for path_string, original_hash in hashes_before.items():
        if _sha256(Path(path_string)) != original_hash:
            raise AssertionError(f"Model or data artifact changed during evaluation: {path_string}")
    print(report)
    print(f"\nRisk analysis report: {REPORT_PATH}")
    print(f"Evaluation outputs: {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=None,
        help="Optional saved model run directory; defaults to latest metadata timestamp.",
    )
    arguments = parser.parse_args()
    evaluate(arguments.model_dir)


if __name__ == "__main__":
    main()
