"""Reusable business cost, threshold optimization, prediction, and SHAP logic for FraudMagnify."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: list[str] = [f"V{i}" for i in range(1, 29)] + ["Amount"]

DEFAULT_LOSS_PER_MISSED_FRAUD: float = 500.0
DEFAULT_COST_PER_REVIEW: float = 8.0
DEFAULT_MAX_ALERTS_PER_10K: float = 100.0
DEFAULT_THRESHOLD: float = 0.50

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH: Path = PROJECT_ROOT / "artifacts" / "selected_model.joblib"
DEFAULT_SUMMARY_PATH: Path = PROJECT_ROOT / "artifacts" / "evaluation_summary.json"
DEFAULT_PREDICTIONS_PATH: Path = PROJECT_ROOT / "artifacts" / "predictions.joblib"


def deduplicate_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact duplicate rows while reporting deduplication counts."""
    if df.empty:
        raise ValueError("Input dataframe is empty.")
    dup_mask = df.duplicated(keep="first")
    fraud_dups = int(df.loc[dup_mask, "Class"].sum()) if "Class" in df.columns else 0
    clean_df = df.loc[~dup_mask].reset_index(drop=True)
    stats = {
        "raw_rows": int(len(df)),
        "exact_duplicates_removed": int(dup_mask.sum()),
        "fraud_duplicates_removed": fraud_dups,
        "clean_rows": int(len(clean_df)),
    }
    return clean_df, stats


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split transactions chronologically without splitting identical timestamps."""
    if "Time" not in df.columns or "Class" not in df.columns:
        raise ValueError("Dataframe must contain 'Time' and 'Class' columns.")
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("Split fractions must be positive and sum to less than 1.0.")

    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n_rows = len(ordered)
    if n_rows < 6:
        raise ValueError("Not enough rows to create train, validation, and test splits.")

    train_end = int(round(train_frac * n_rows))
    val_end = int(round((train_frac + val_frac) * n_rows))

    # Keep identical timestamps in the same split to prevent boundary leakage.
    while (
        0 < train_end < n_rows
        and ordered.loc[train_end, "Time"] == ordered.loc[train_end - 1, "Time"]
    ):
        train_end += 1
    while (
        train_end < val_end < n_rows
        and ordered.loc[val_end, "Time"] == ordered.loc[val_end - 1, "Time"]
    ):
        val_end += 1

    train_df = ordered.iloc[:train_end].reset_index(drop=True)
    val_df = ordered.iloc[train_end:val_end].reset_index(drop=True)
    test_df = ordered.iloc[val_end:].reset_index(drop=True)

    for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        if part.empty:
            raise ValueError(f"Chronological {name} split is empty.")
        if part["Class"].nunique() < 2:
            raise ValueError(f"Chronological {name} split must contain both classes.")

    if float(train_df["Time"].max()) >= float(val_df["Time"].min()):
        raise ValueError("Temporal separation failed between train and validation splits.")
    if float(val_df["Time"].max()) >= float(test_df["Time"].min()):
        raise ValueError("Temporal separation failed between validation and test splits.")

    return train_df, val_df, test_df


def validate_cost_parameters(
    loss_per_missed_fraud: float,
    cost_per_review: float,
    max_alerts_per_10k: float,
) -> None:
    """Validate business cost and review capacity inputs."""
    params = {
        "loss_per_missed_fraud": loss_per_missed_fraud,
        "cost_per_review": cost_per_review,
        "max_alerts_per_10k": max_alerts_per_10k,
    }
    for name, val in params.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{name} must be a numeric value.")
        if not math.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"{name} must be finite and non-negative.")


def validate_scores_and_labels(
    y_true: Any,
    scores: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate binary labels and finite model risk scores."""
    y_arr = np.asarray(y_true)
    s_arr = np.asarray(scores, dtype=float)

    if y_arr.ndim != 1 or s_arr.ndim != 1:
        raise ValueError("y_true and scores must be one-dimensional arrays.")
    if len(y_arr) == 0 or len(y_arr) != len(s_arr):
        raise ValueError("y_true and scores must be non-empty and have identical lengths.")
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("scores must contain only finite numeric values.")
    if np.any((s_arr < 0.0) | (s_arr > 1.0)):
        raise ValueError("scores must lie in [0.0, 1.0].")

    unique_labels = set(np.unique(y_arr).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError("y_true must contain only binary values 0 and 1.")

    return y_arr.astype(int), s_arr


def validate_transaction_features(record: dict[str, Any]) -> pd.DataFrame:
    """Validate a single transaction record against the exact trained feature schema."""
    if not isinstance(record, dict):
        raise ValueError("Transaction input must be a dictionary.")

    expected = set(FEATURE_COLUMNS)
    provided = set(record.keys())
    missing = sorted(expected - provided)
    extra = sorted(provided - expected)
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing[:5])}")
    if extra:
        raise ValueError(f"Unexpected features provided: {', '.join(extra[:5])}")

    cleaned: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        raw_val = record[col]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(f"Feature '{col}' must be a numeric value.")
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Feature '{col}' must be finite.")
        cleaned[col] = val

    if cleaned["Amount"] < 0.0:
        raise ValueError("Feature 'Amount' must be non-negative.")

    return pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)


def evaluate_policy(
    y_true: Any,
    scores: Any,
    threshold: float,
    loss_per_missed_fraud: float = DEFAULT_LOSS_PER_MISSED_FRAUD,
    cost_per_review: float = DEFAULT_COST_PER_REVIEW,
    max_alerts_per_10k: float = DEFAULT_MAX_ALERTS_PER_10K,
) -> dict[str, Any]:
    """Evaluate confusion counts, review workload, capacity, and simulated EUR cost."""
    validate_cost_parameters(loss_per_missed_fraud, cost_per_review, max_alerts_per_10k)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a finite numeric value.")
    threshold_f = float(threshold)
    if not math.isfinite(threshold_f):
        raise ValueError("threshold must be finite.")

    y_arr, s_arr = validate_scores_and_labels(y_true, scores)
    preds = (s_arr >= threshold_f).astype(int)

    tp = int(np.sum((preds == 1) & (y_arr == 1)))
    fp = int(np.sum((preds == 1) & (y_arr == 0)))
    tn = int(np.sum((preds == 0) & (y_arr == 0)))
    fn = int(np.sum((preds == 0) & (y_arr == 1)))

    total_transactions = int(len(y_arr))
    total_fraud = int(tp + fn)
    review_workload = int(tp + fp)
    alerts_per_1000 = float(review_workload / total_transactions * 1000.0)
    alerts_per_10000 = float(review_workload / total_transactions * 10000.0)
    max_allowed_reviews = int(
        math.floor((float(max_alerts_per_10k) / 10000.0) * total_transactions + 1e-9)
    )
    within_capacity = bool(review_workload <= max_allowed_reviews)

    precision = float(tp / review_workload) if review_workload > 0 else 0.0
    recall = float(tp / total_fraud) if total_fraud > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    missed_fraud_cost = float(fn * float(loss_per_missed_fraud))
    manual_review_cost = float(review_workload * float(cost_per_review))
    total_cost = float(missed_fraud_cost + manual_review_cost)

    return {
        "threshold": threshold_f,
        "total_transactions": total_transactions,
        "total_fraud": total_fraud,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "review_workload": review_workload,
        "alerts_per_1000": round(alerts_per_1000, 2),
        "alerts_per_10000": round(alerts_per_10000, 2),
        "max_alerts_per_10k": float(max_alerts_per_10k),
        "max_allowed_reviews": max_allowed_reviews,
        "within_capacity": within_capacity,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed_fraud_cost_eur": round(missed_fraud_cost, 2),
        "manual_review_cost_eur": round(manual_review_cost, 2),
        "total_cost_eur": round(total_cost, 2),
    }


def compute_classification_metrics(
    y_true: Any,
    scores: Any,
    threshold: float,
    loss_per_missed_fraud: float = DEFAULT_LOSS_PER_MISSED_FRAUD,
    cost_per_review: float = DEFAULT_COST_PER_REVIEW,
    max_alerts_per_10k: float = DEFAULT_MAX_ALERTS_PER_10K,
) -> dict[str, Any]:
    """Compute ranking metrics (Average Precision, ROC-AUC) plus threshold policy metrics."""
    y_arr, s_arr = validate_scores_and_labels(y_true, scores)
    policy = evaluate_policy(
        y_arr,
        s_arr,
        threshold=threshold,
        loss_per_missed_fraud=loss_per_missed_fraud,
        cost_per_review=cost_per_review,
        max_alerts_per_10k=max_alerts_per_10k,
    )
    has_both = len(np.unique(y_arr)) == 2
    policy["average_precision"] = (
        round(float(average_precision_score(y_arr, s_arr)), 4) if has_both else 0.0
    )
    policy["roc_auc"] = round(float(roc_auc_score(y_arr, s_arr)), 4) if has_both else 0.0
    return policy


def no_alert_threshold(scores: Any) -> float:
    """Return a threshold just above the highest score, so no transaction is flagged."""
    max_score = float(np.max(scores))
    return min(1.0, max_score + 1e-6) if max_score < 1.0 else 1.0 + 1e-6


def generate_candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Build deterministic candidate thresholds across grid, tail quantiles, and boundaries."""
    s_arr = np.asarray(scores, dtype=float)
    grid = np.linspace(0.01, 0.99, 99)
    tail_quantiles = np.quantile(s_arr, np.linspace(0.95, 0.9995, 40))
    parts = [np.array([0.0, 0.5, no_alert_threshold(s_arr)]), grid, tail_quantiles]
    if len(s_arr) <= 500:
        parts.append(np.unique(s_arr))
    candidates = np.unique(np.round(np.concatenate(parts), 6))
    return np.sort(candidates)


def optimize_threshold(
    y_true: Any,
    scores: Any,
    loss_per_missed_fraud: float = DEFAULT_LOSS_PER_MISSED_FRAUD,
    cost_per_review: float = DEFAULT_COST_PER_REVIEW,
    max_alerts_per_10k: float = DEFAULT_MAX_ALERTS_PER_10K,
    candidate_thresholds: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Select lowest-cost threshold satisfying review capacity constraints.

    Deterministic tie-breaking order among feasible thresholds:
    1. Lowest total_cost_eur
    2. Highest recall
    3. Lowest review_workload
    4. Highest threshold
    """
    validate_cost_parameters(loss_per_missed_fraud, cost_per_review, max_alerts_per_10k)
    y_arr, s_arr = validate_scores_and_labels(y_true, scores)

    if candidate_thresholds is None:
        candidates = generate_candidate_thresholds(s_arr)
    else:
        candidates = np.unique(np.asarray(candidate_thresholds, dtype=float))
        if len(candidates) == 0 or not np.all(np.isfinite(candidates)):
            raise ValueError("candidate_thresholds must be non-empty and finite.")

    curve = [
        evaluate_policy(
            y_arr,
            s_arr,
            threshold=float(thr),
            loss_per_missed_fraud=loss_per_missed_fraud,
            cost_per_review=cost_per_review,
            max_alerts_per_10k=max_alerts_per_10k,
        )
        for thr in candidates
    ]

    feasible_policies = [p for p in curve if p["within_capacity"]]
    if not feasible_policies:
        return {
            "feasible": False,
            "selected_threshold": None,
            "selected_policy": None,
            "curve": curve,
            "message": "No candidate threshold satisfies the configured review capacity.",
        }

    best = min(
        feasible_policies,
        key=lambda p: (
            p["total_cost_eur"],
            -p["recall"],
            p["review_workload"],
            -p["threshold"],
        ),
    )
    return {
        "feasible": True,
        "selected_threshold": best["threshold"],
        "selected_policy": best,
        "curve": curve,
        "message": "Selected lowest-cost threshold within review capacity.",
    }


def compare_policies(
    y_true: Any,
    scores: Any,
    loss_per_missed_fraud: float = DEFAULT_LOSS_PER_MISSED_FRAUD,
    cost_per_review: float = DEFAULT_COST_PER_REVIEW,
    max_alerts_per_10k: float = DEFAULT_MAX_ALERTS_PER_10K,
) -> dict[str, dict[str, Any]]:
    """Compare Default, Cost-Optimized, High-Sensitivity, Low-Alert, and No-Alert policies."""
    validate_cost_parameters(loss_per_missed_fraud, cost_per_review, max_alerts_per_10k)
    y_arr, s_arr = validate_scores_and_labels(y_true, scores)

    default_policy = evaluate_policy(
        y_arr, s_arr, DEFAULT_THRESHOLD, loss_per_missed_fraud, cost_per_review, max_alerts_per_10k
    )

    opt_result = optimize_threshold(
        y_arr, s_arr, loss_per_missed_fraud, cost_per_review, max_alerts_per_10k
    )
    cost_optimized_policy = opt_result["selected_policy"]

    # High-sensitivity prioritizes fraud recall under 2x capacity and 2x missed-fraud penalty.
    high_sens_res = optimize_threshold(
        y_arr,
        s_arr,
        loss_per_missed_fraud=max(float(loss_per_missed_fraud) * 2.0, 1.0),
        cost_per_review=cost_per_review,
        max_alerts_per_10k=float(max_alerts_per_10k) * 2.0,
    )
    if high_sens_res["feasible"]:
        high_sens_policy = evaluate_policy(
            y_arr,
            s_arr,
            high_sens_res["selected_threshold"],
            loss_per_missed_fraud,
            cost_per_review,
            max_alerts_per_10k,
        )
    else:
        high_sens_policy = evaluate_policy(
            y_arr, s_arr, 0.10, loss_per_missed_fraud, cost_per_review, max_alerts_per_10k
        )

    if cost_optimized_policy is not None and cost_optimized_policy["alerts_per_10000"] > 0:
        low_cap = min(
            float(max_alerts_per_10k) * 0.5,
            max(5.0, float(cost_optimized_policy["alerts_per_10000"]) * 0.5),
        )
    else:
        low_cap = float(max_alerts_per_10k) * 0.5

    low_alert_res = optimize_threshold(
        y_arr,
        s_arr,
        loss_per_missed_fraud=loss_per_missed_fraud,
        cost_per_review=cost_per_review,
        max_alerts_per_10k=low_cap,
    )
    if low_alert_res["feasible"]:
        low_alert_policy = evaluate_policy(
            y_arr,
            s_arr,
            low_alert_res["selected_threshold"],
            loss_per_missed_fraud,
            cost_per_review,
            max_alerts_per_10k,
        )
    else:
        low_alert_policy = None

    no_alert_policy = evaluate_policy(
        y_arr,
        s_arr,
        no_alert_threshold(s_arr),
        loss_per_missed_fraud,
        cost_per_review,
        max_alerts_per_10k,
    )

    policies: dict[str, dict[str, Any]] = {
        "Default (0.50)": default_policy,
    }
    if cost_optimized_policy is not None:
        policies["Cost-Optimized"] = cost_optimized_policy
    policies["High-Sensitivity"] = high_sens_policy
    if low_alert_policy is not None:
        policies["Low-Alert-Volume"] = low_alert_policy
    policies["No-Alert Baseline"] = no_alert_policy
    return policies


def describe_policy_tradeoff(
    active_policy: dict[str, Any],
    reference_policy: dict[str, Any],
    reference_label: str = "the default 0.50 policy",
) -> str:
    """Generate deterministic business trade-off text from measured policy differences."""
    fn_diff = active_policy["fn"] - reference_policy["fn"]
    rev_diff = active_policy["review_workload"] - reference_policy["review_workload"]
    cost_diff = active_policy["total_cost_eur"] - reference_policy["total_cost_eur"]

    if fn_diff < 0:
        fraud_clause = f"reduces missed fraud cases by {abs(fn_diff)}"
    elif fn_diff > 0:
        fraud_clause = f"increases missed fraud cases by {fn_diff}"
    else:
        fraud_clause = "keeps missed fraud cases unchanged"

    if rev_diff < 0:
        review_clause = f"requires {abs(rev_diff):,} fewer manual reviews"
    elif rev_diff > 0:
        review_clause = f"requires {rev_diff:,} more manual reviews"
    else:
        review_clause = "requires the same manual review volume"

    if cost_diff < 0:
        cost_clause = (
            f"Simulated total operating cost is EUR {abs(cost_diff):,.2f} lower "
            f"than {reference_label} under the configured assumptions."
        )
    elif cost_diff > 0:
        cost_clause = (
            f"Simulated total operating cost is EUR {cost_diff:,.2f} higher "
            f"than {reference_label} under the configured assumptions."
        )
    else:
        cost_clause = (
            f"Simulated total operating cost matches {reference_label} "
            "under the configured assumptions."
        )

    capacity_clause = (
        "Review workload stays within configured capacity."
        if active_policy["within_capacity"]
        else "Review workload exceeds configured capacity."
    )
    return (
        f"Compared with {reference_label}, this policy {fraud_clause} and {review_clause}. "
        f"{cost_clause} {capacity_clause}"
    )


def load_model_artifact(path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the trusted locally generated model artifact."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Model artifact not found: {resolved}")
    return joblib.load(resolved)


def load_evaluation_summary(path: Path = DEFAULT_SUMMARY_PATH) -> dict[str, Any]:
    """Load consolidated evaluation summary JSON."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Evaluation summary not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_predictions_artifact(path: Path = DEFAULT_PREDICTIONS_PATH) -> dict[str, Any]:
    """Load consolidated validation and test predictions artifact."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Predictions artifact not found: {resolved}")
    return joblib.load(resolved)


def score_dataframe(model_artifact: dict[str, Any], features_df: pd.DataFrame) -> np.ndarray:
    """Compute positive-class risk scores using the saved pipeline."""
    cols = model_artifact.get("feature_columns", FEATURE_COLUMNS)
    pipeline = model_artifact["pipeline"]
    return np.asarray(pipeline.predict_proba(features_df[cols])[:, 1], dtype=float)


def predict_transaction(
    model_artifact: dict[str, Any],
    record: dict[str, Any],
    threshold: float | None = None,
) -> dict[str, Any]:
    """Validate one transaction record and return a risk score and review decision."""
    features_df = validate_transaction_features(record)
    risk_score = float(score_dataframe(model_artifact, features_df)[0])
    active_threshold = (
        float(model_artifact["operating_threshold"]) if threshold is None else float(threshold)
    )
    decision = "manual_review" if risk_score >= active_threshold else "no_review"
    return {
        "risk_score": round(risk_score, 6),
        "review_decision": decision,
        "operating_threshold": round(active_threshold, 6),
        "model_id": str(model_artifact["model_id"]),
    }


def _extract_shap_matrix(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across tree and linear explainers to a 2D array."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def _extract_base_value(expected_value: Any) -> float:
    """Convert SHAP expected_value to a scalar float."""
    arr = np.asarray(expected_value, dtype=float).ravel()
    return float(arr[-1])


def build_shap_explainer(model_artifact: dict[str, Any]) -> Any:
    """Build the model-appropriate SHAP explainer from the saved artifact."""
    model_type = model_artifact["model_type"]
    pipeline = model_artifact["pipeline"]
    cols = model_artifact.get("feature_columns", FEATURE_COLUMNS)

    if model_type == "xgboost":
        estimator = pipeline.named_steps["model"] if hasattr(pipeline, "named_steps") else pipeline
        return shap.TreeExplainer(estimator)

    if model_type == "logistic_regression":
        background_df = model_artifact["background_sample"][cols]
        scaler = pipeline.named_steps["scaler"]
        linear_model = pipeline.named_steps["model"]
        return shap.LinearExplainer(linear_model, scaler.transform(background_df))

    raise ValueError(f"Unsupported model_type for SHAP explanation: {model_type}")


def compute_local_explanation(
    model_artifact: dict[str, Any],
    feature_row: pd.DataFrame,
    top_n: int = 8,
    explainer: Any | None = None,
) -> dict[str, Any]:
    """Compute top local SHAP feature contributions for a single transaction."""
    cols = model_artifact.get("feature_columns", FEATURE_COLUMNS)
    row_df = feature_row[cols].iloc[[0]]
    active_explainer = build_shap_explainer(model_artifact) if explainer is None else explainer

    model_type = model_artifact["model_type"]
    if model_type == "logistic_regression":
        x_input = model_artifact["pipeline"].named_steps["scaler"].transform(row_df)
    else:
        x_input = row_df

    sv_matrix = _extract_shap_matrix(active_explainer.shap_values(x_input))
    row_shap = sv_matrix[0]
    base_value = _extract_base_value(active_explainer.expected_value)

    ranked_idx = np.argsort(np.abs(row_shap))[::-1][:top_n]
    contributions = []
    for idx in ranked_idx:
        val = float(row_shap[idx])
        contributions.append(
            {
                "feature": cols[int(idx)],
                "feature_value": round(float(row_df.iloc[0, int(idx)]), 4),
                "shap_value": round(val, 4),
                "direction": "Increases risk" if val >= 0.0 else "Decreases risk",
            }
        )

    return {
        "base_value": round(base_value, 4),
        "scale_description": (
            "SHAP values are on the log-odds (raw model margin) scale, "
            "not direct probability changes or causal effects."
        ),
        "contributions": contributions,
    }


def compute_global_importance(
    model_artifact: dict[str, Any],
    sample_df: pd.DataFrame,
    top_n: int = 10,
    explainer: Any | None = None,
) -> list[dict[str, Any]]:
    """Compute mean absolute SHAP importance across a representative sample."""
    cols = model_artifact.get("feature_columns", FEATURE_COLUMNS)
    sample_features = sample_df[cols]
    active_explainer = build_shap_explainer(model_artifact) if explainer is None else explainer

    if model_artifact["model_type"] == "logistic_regression":
        x_input = model_artifact["pipeline"].named_steps["scaler"].transform(sample_features)
    else:
        x_input = sample_features

    sv_matrix = _extract_shap_matrix(active_explainer.shap_values(x_input))
    mean_abs = np.mean(np.abs(sv_matrix), axis=0)
    ranked_idx = np.argsort(mean_abs)[::-1][:top_n]

    return [
        {
            "feature": cols[int(idx)],
            "mean_abs_shap": round(float(mean_abs[idx]), 4),
        }
        for idx in ranked_idx
    ]


def generate_synthetic_demo_bundle(
    n_val: int = 2000,
    n_test: int = 2000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Generate a clearly labeled synthetic demo bundle when trained artifacts are absent."""
    rng = np.random.RandomState(random_state)
    n_total = 1000 + n_val + n_test
    X = rng.normal(0.0, 1.0, size=(n_total, len(FEATURE_COLUMNS)))
    amounts = np.round(np.exp(rng.normal(3.0, 1.0, size=n_total)), 2)
    X[:, -1] = amounts

    # Inject synthetic signal into V14, V17, and V12 for demo purposes only.
    logits = -6.0 - 1.4 * X[:, 13] - 1.1 * X[:, 16] - 0.8 * X[:, 11] + rng.normal(0.0, 0.5, n_total)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n_total) < probs).astype(int)
    if int(y[:1000].sum()) < 5:
        y[:10] = 1
    if int(y[1000 : 1000 + n_val].sum()) < 5:
        y[1000:1010] = 1
    if int(y[1000 + n_val :].sum()) < 5:
        y[1000 + n_val : 1000 + n_val + 10] = 1

    df = pd.DataFrame(X, columns=FEATURE_COLUMNS)
    df["Time"] = np.arange(n_total, dtype=float) * 10.0
    df["Class"] = y

    train_df = df.iloc[:1000].reset_index(drop=True)
    val_df = df.iloc[1000 : 1000 + n_val].reset_index(drop=True)
    test_df = df.iloc[1000 + n_val :].reset_index(drop=True)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
        ]
    )
    pipeline.fit(train_df[FEATURE_COLUMNS], train_df["Class"])

    val_scores = pipeline.predict_proba(val_df[FEATURE_COLUMNS])[:, 1]
    test_scores = pipeline.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]
    opt_res = optimize_threshold(val_df["Class"], val_scores)
    opt_thr = float(opt_res["selected_threshold"] or DEFAULT_THRESHOLD)

    model_artifact: dict[str, Any] = {
        "pipeline": pipeline,
        "model_type": "logistic_regression",
        "model_id": "synthetic_demo_logistic_regression",
        "feature_columns": FEATURE_COLUMNS,
        "operating_threshold": opt_thr,
        "cost_assumptions": {
            "loss_per_missed_fraud_eur": DEFAULT_LOSS_PER_MISSED_FRAUD,
            "cost_per_review_eur": DEFAULT_COST_PER_REVIEW,
            "max_alerts_per_10k": DEFAULT_MAX_ALERTS_PER_10K,
        },
        "background_sample": train_df[FEATURE_COLUMNS].iloc[:200].copy(),
        "global_importance": [],
        "trained_at_utc": "synthetic-demo",
    }
    global_imp = compute_global_importance(model_artifact, val_df[FEATURE_COLUMNS].iloc[:300])
    model_artifact["global_importance"] = global_imp

    val_pred_df = pd.DataFrame(
        {
            "transaction_id": [f"SYN-VAL-{i:05d}" for i in range(len(val_df))],
            "Time": val_df["Time"].to_numpy(),
            "Amount": val_df["Amount"].to_numpy(),
            "Class": val_df["Class"].to_numpy(),
            "risk_score": val_scores,
        }
    )
    test_pred_df = pd.DataFrame(
        {
            "transaction_id": [f"SYN-TST-{i:05d}" for i in range(len(test_df))],
            "Time": test_df["Time"].to_numpy(),
            "Amount": test_df["Amount"].to_numpy(),
            "Class": test_df["Class"].to_numpy(),
            "risk_score": test_scores,
        }
    )
    queue_df = test_df.copy()
    queue_df["transaction_id"] = test_pred_df["transaction_id"]
    queue_df["risk_score"] = test_scores
    queue_df = queue_df.sort_values("risk_score", ascending=False).head(100).reset_index(drop=True)

    summary = {
        "is_synthetic_demo": True,
        "selected_model_id": model_artifact["model_id"],
        "selected_model_label": "Synthetic Demo Logistic Regression",
        "operating_threshold": opt_thr,
        "cost_assumptions": model_artifact["cost_assumptions"],
        "test_metrics_optimized": compute_classification_metrics(
            test_df["Class"], test_scores, opt_thr
        ),
        "test_metrics_default": compute_classification_metrics(
            test_df["Class"], test_scores, DEFAULT_THRESHOLD
        ),
        "test_metrics_no_alert": compute_classification_metrics(
            test_df["Class"], test_scores, no_alert_threshold(test_scores)
        ),
        "global_importance": global_imp,
        "validation_comparison": {},
        "splits": {},
        "deduplication": {},
        "dataset": {},
    }

    return {
        "model_artifact": model_artifact,
        "summary": summary,
        "predictions": {
            "validation": val_pred_df,
            "test": test_pred_df,
            "review_queue": queue_df,
        },
    }
