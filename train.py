"""Training, chronological evaluation, cost-based threshold selection, and artifact export."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from model import (
    DEFAULT_COST_PER_REVIEW,
    DEFAULT_LOSS_PER_MISSED_FRAUD,
    DEFAULT_MAX_ALERTS_PER_10K,
    DEFAULT_THRESHOLD,
    FEATURE_COLUMNS,
    chronological_split,
    compare_policies,
    compute_classification_metrics,
    compute_global_importance,
    deduplicate_transactions,
    optimize_threshold,
    score_dataframe,
)

RANDOM_STATE = 42
REQUIRED_RAW_COLUMNS = ["Time"] + FEATURE_COLUMNS + ["Class"]


def load_and_validate_dataset(data_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the CSV dataset and measure raw schema and distribution statistics."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    df = pd.read_csv(data_path)
    missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    missing_values = int(df[REQUIRED_RAW_COLUMNS].isna().sum().sum())
    if missing_values > 0:
        raise ValueError(f"Dataset contains {missing_values} missing values.")

    fraud_count = int(df["Class"].sum())
    non_fraud_count = int(len(df) - fraud_count)
    stats = {
        "total_rows": int(len(df)),
        "num_columns": int(df.shape[1]),
        "missing_values": missing_values,
        "fraud_count": fraud_count,
        "non_fraud_count": non_fraud_count,
        "fraud_rate_pct": round(float(df["Class"].mean() * 100.0), 4),
        "time_min_sec": float(df["Time"].min()),
        "time_max_sec": float(df["Time"].max()),
        "time_span_hours": round(float((df["Time"].max() - df["Time"].min()) / 3600.0), 2),
        "amount_min": round(float(df["Amount"].min()), 2),
        "amount_median": round(float(df["Amount"].median()), 2),
        "amount_mean": round(float(df["Amount"].mean()), 2),
        "amount_max": round(float(df["Amount"].max()), 2),
    }
    return df, stats


def summarize_split(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Summarize row counts, fraud prevalence, and time span for one split."""
    fraud_count = int(df["Class"].sum())
    return {
        "split": name,
        "rows": int(len(df)),
        "fraud_count": fraud_count,
        "non_fraud_count": int(len(df) - fraud_count),
        "fraud_rate_pct": round(float(df["Class"].mean() * 100.0), 4),
        "time_min_sec": float(df["Time"].min()),
        "time_max_sec": float(df["Time"].max()),
    }


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit an imbalance-aware Logistic Regression pipeline on training data only."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipeline.fit(X_train[FEATURE_COLUMNS], y_train)
    return pipeline


def train_xgboost_candidate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
) -> Pipeline:
    """Fit a CPU-compatible XGBoost classifier pipeline on training data only."""
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pipeline = Pipeline([("model", clf)])
    pipeline.fit(X_train[FEATURE_COLUMNS], y_train)
    return pipeline


def evaluate_candidate(
    model_id: str,
    model_type: str,
    label: str,
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, Any]:
    """Evaluate one model candidate on validation data at default and cost-optimized thresholds."""
    scores = np.asarray(pipeline.predict_proba(X_val[FEATURE_COLUMNS])[:, 1], dtype=float)
    default_metrics = compute_classification_metrics(y_val, scores, DEFAULT_THRESHOLD)
    opt_result = optimize_threshold(
        y_val,
        scores,
        loss_per_missed_fraud=DEFAULT_LOSS_PER_MISSED_FRAUD,
        cost_per_review=DEFAULT_COST_PER_REVIEW,
        max_alerts_per_10k=DEFAULT_MAX_ALERTS_PER_10K,
    )
    if not opt_result["feasible"]:
        raise RuntimeError(f"No feasible threshold found on validation data for {model_id}.")

    opt_threshold = float(opt_result["selected_threshold"])
    optimized_metrics = compute_classification_metrics(y_val, scores, opt_threshold)
    return {
        "model_id": model_id,
        "model_type": model_type,
        "label": label,
        "pipeline": pipeline,
        "val_scores": scores,
        "default_metrics": default_metrics,
        "optimized_metrics": optimized_metrics,
        "optimized_threshold": opt_threshold,
    }


def select_best_model(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """Select final model using validation cost-optimized total cost, AP tie-break within 1%."""
    min_cost = min(c["optimized_metrics"]["total_cost_eur"] for c in candidates)
    close_candidates = [
        c for c in candidates if c["optimized_metrics"]["total_cost_eur"] <= min_cost * 1.01
    ]
    winner = max(
        close_candidates,
        key=lambda c: (
            c["optimized_metrics"]["average_precision"],
            -c["optimized_metrics"]["total_cost_eur"],
        ),
    )
    reason = (
        "Selected on validation data using lowest feasible simulated operating cost "
        "(preferring higher validation Average Precision when costs are within 1%)."
    )
    return winner, reason


def build_validation_shap_sample(val_df: pd.DataFrame, max_rows: int = 500) -> pd.DataFrame:
    """Create a deterministic validation sample including all fraud rows for global SHAP."""
    fraud_rows = val_df[val_df["Class"] == 1]
    non_fraud_rows = val_df[val_df["Class"] == 0]
    n_non_fraud = max(0, max_rows - len(fraud_rows))
    sampled_non_fraud = non_fraud_rows.sample(
        n=min(n_non_fraud, len(non_fraud_rows)),
        random_state=RANDOM_STATE,
    )
    return pd.concat([fraud_rows, sampled_non_fraud], axis=0).reset_index(drop=True)


def run_training(data_path: Path, artifacts_dir: Path) -> dict[str, Any]:
    """Run end-to-end training, validation selection, frozen test evaluation, and export."""
    raw_df, dataset_stats = load_and_validate_dataset(data_path)
    clean_df, dedup_stats = deduplicate_transactions(raw_df)
    train_df, val_df, test_df = chronological_split(clean_df, train_frac=0.6, val_frac=0.2)

    # Verify zero exact full-row overlap across splits.
    assert set(train_df["Time"]).isdisjoint(set(val_df["Time"]))
    assert set(val_df["Time"]).isdisjoint(set(test_df["Time"]))

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["Class"]
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["Class"]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["Class"]

    # Model 1: Logistic Regression baseline.
    lr_pipeline = train_logistic_regression(X_train, y_train)
    lr_eval = evaluate_candidate(
        model_id="logistic_regression_balanced",
        model_type="logistic_regression",
        label="Logistic Regression (Balanced)",
        pipeline=lr_pipeline,
        X_val=X_val,
        y_val=y_val,
    )

    # Model 2: XGBoost with a small 2-variant validation weighting check (full vs sqrt ratio).
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    imbalance_ratio = float(n_neg / n_pos)
    xgb_variants = []
    for variant_name, spw in [
        ("full_ratio", imbalance_ratio),
        ("sqrt_ratio", float(np.sqrt(imbalance_ratio))),
    ]:
        xgb_pipe = train_xgboost_candidate(X_train, y_train, scale_pos_weight=spw)
        variant_eval = evaluate_candidate(
            model_id=f"xgboost_{variant_name}",
            model_type="xgboost",
            label=f"XGBoost (scale_pos_weight={round(spw, 2)})",
            pipeline=xgb_pipe,
            X_val=X_val,
            y_val=y_val,
        )
        variant_eval["scale_pos_weight"] = round(spw, 4)
        xgb_variants.append(variant_eval)

    best_xgb = min(
        xgb_variants,
        key=lambda c: (
            c["optimized_metrics"]["total_cost_eur"],
            -c["optimized_metrics"]["average_precision"],
        ),
    )

    winner, selection_reason = select_best_model([lr_eval, best_xgb])
    frozen_threshold = float(winner["optimized_threshold"])

    # Freeze model and threshold before touching the test set.
    model_artifact: dict[str, Any] = {
        "pipeline": winner["pipeline"],
        "model_type": winner["model_type"],
        "model_id": winner["model_id"],
        "model_label": winner["label"],
        "feature_columns": FEATURE_COLUMNS,
        "operating_threshold": frozen_threshold,
        "cost_assumptions": {
            "loss_per_missed_fraud_eur": DEFAULT_LOSS_PER_MISSED_FRAUD,
            "cost_per_review_eur": DEFAULT_COST_PER_REVIEW,
            "max_alerts_per_10k": DEFAULT_MAX_ALERTS_PER_10K,
        },
        "background_sample": X_train.sample(n=min(200, len(X_train)), random_state=RANDOM_STATE),
        "global_importance": [],
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    shap_sample_df = build_validation_shap_sample(val_df, max_rows=500)
    global_importance = compute_global_importance(model_artifact, shap_sample_df, top_n=10)
    model_artifact["global_importance"] = global_importance

    # Single untouched evaluation on the frozen test split.
    test_scores = score_dataframe(model_artifact, X_test)
    test_default = compute_classification_metrics(y_test, test_scores, DEFAULT_THRESHOLD)
    test_optimized = compute_classification_metrics(y_test, test_scores, frozen_threshold)
    no_alert_thr = (
        min(1.0, float(np.max(test_scores)) + 1e-6)
        if float(np.max(test_scores)) < 1.0
        else 1.0 + 1e-6
    )
    test_no_alert = compute_classification_metrics(y_test, test_scores, no_alert_thr)

    val_policies = compare_policies(
        y_val,
        winner["val_scores"],
        loss_per_missed_fraud=DEFAULT_LOSS_PER_MISSED_FRAUD,
        cost_per_review=DEFAULT_COST_PER_REVIEW,
        max_alerts_per_10k=DEFAULT_MAX_ALERTS_PER_10K,
    )

    summary = {
        "is_synthetic_demo": False,
        "dataset": dataset_stats,
        "deduplication": dedup_stats,
        "time_feature_note": (
            "Raw Time is used exclusively for chronological splitting and excluded from model "
            "features because train, validation, and test splits occupy disjoint time ranges."
        ),
        "splits": {
            "train": summarize_split(train_df, "train"),
            "validation": summarize_split(val_df, "validation"),
            "test": summarize_split(test_df, "test"),
        },
        "validation_comparison": {
            "logistic_regression": {
                "model_id": lr_eval["model_id"],
                "label": lr_eval["label"],
                "default_metrics": lr_eval["default_metrics"],
                "optimized_metrics": lr_eval["optimized_metrics"],
                "optimized_threshold": lr_eval["optimized_threshold"],
            },
            "xgboost_selected": {
                "model_id": best_xgb["model_id"],
                "label": best_xgb["label"],
                "scale_pos_weight": best_xgb["scale_pos_weight"],
                "default_metrics": best_xgb["default_metrics"],
                "optimized_metrics": best_xgb["optimized_metrics"],
                "optimized_threshold": best_xgb["optimized_threshold"],
            },
            "xgboost_variants": [
                {
                    "model_id": v["model_id"],
                    "scale_pos_weight": v["scale_pos_weight"],
                    "average_precision": v["optimized_metrics"]["average_precision"],
                    "optimized_threshold": v["optimized_threshold"],
                    "optimized_total_cost_eur": v["optimized_metrics"]["total_cost_eur"],
                }
                for v in xgb_variants
            ],
        },
        "selected_model_id": winner["model_id"],
        "selected_model_label": winner["label"],
        "selected_model_type": winner["model_type"],
        "model_selection_rationale": selection_reason,
        "operating_threshold": frozen_threshold,
        "cost_assumptions": model_artifact["cost_assumptions"],
        "validation_policy_comparison": val_policies,
        "test_metrics_default": test_default,
        "test_metrics_optimized": test_optimized,
        "test_metrics_no_alert": test_no_alert,
        "global_importance": global_importance,
    }

    val_pred_df = pd.DataFrame(
        {
            "transaction_id": [f"VAL-{i:06d}" for i in range(len(val_df))],
            "Time": val_df["Time"].to_numpy(),
            "Amount": val_df["Amount"].to_numpy(),
            "Class": y_val.to_numpy(),
            "risk_score": winner["val_scores"],
        }
    )
    test_pred_df = pd.DataFrame(
        {
            "transaction_id": [f"TST-{i:06d}" for i in range(len(test_df))],
            "Time": test_df["Time"].to_numpy(),
            "Amount": test_df["Amount"].to_numpy(),
            "Class": y_test.to_numpy(),
            "risk_score": test_scores,
        }
    )
    queue_df = test_df[FEATURE_COLUMNS + ["Time", "Class"]].copy()
    queue_df.insert(0, "transaction_id", test_pred_df["transaction_id"])
    queue_df["risk_score"] = test_scores
    queue_df = queue_df.sort_values("risk_score", ascending=False).head(200).reset_index(drop=True)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_artifact, artifacts_dir / "selected_model.joblib", compress=3)
    joblib.dump(
        {
            "validation": val_pred_df,
            "test": test_pred_df,
            "review_queue": queue_df,
        },
        artifacts_dir / "predictions.joblib",
        compress=3,
    )
    with (artifacts_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate FraudMagnify models.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/creditcard.csv"),
        help="Path to the ULB creditcard.csv file.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory where model, evaluation summary, and predictions are saved.",
    )
    args = parser.parse_args()
    summary = run_training(args.data_path, args.artifacts_dir)
    print(f"Selected model: {summary['selected_model_label']} ({summary['selected_model_id']})")
    print(f"Frozen threshold: {summary['operating_threshold']}")
    print("Frozen test (optimized):", summary["test_metrics_optimized"])
    print("Frozen test (default 0.50):", summary["test_metrics_default"])


if __name__ == "__main__":
    main()
