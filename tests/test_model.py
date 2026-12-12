"""Automated unit tests for FraudMagnify core business, ML, and SHAP logic."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import dashboard
from model import (
    FEATURE_COLUMNS,
    chronological_split,
    compute_local_explanation,
    deduplicate_transactions,
    describe_policy_tradeoff,
    evaluate_policy,
    generate_synthetic_demo_bundle,
    optimize_threshold,
    predict_transaction,
    validate_transaction_features,
)


def _sample_record(amount: float = 42.5) -> dict[str, float]:
    record = {f"V{i}": 0.1 * i for i in range(1, 29)}
    record["Amount"] = amount
    return record


def test_evaluate_policy_includes_all_reviewed_transactions() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    # Threshold 0.50 flags: TP=1 (0.9), FP=2 (0.8, 0.7), FN=1 (0.2), TN=6.
    res = evaluate_policy(
        y_true,
        scores,
        threshold=0.50,
        loss_per_missed_fraud=500.0,
        cost_per_review=10.0,
        max_alerts_per_10k=5000.0,
    )
    assert res["tp"] == 1
    assert res["fp"] == 2
    assert res["fn"] == 1
    assert res["tn"] == 6
    assert res["review_workload"] == 3  # TP + FP, not only FP
    assert res["missed_fraud_cost_eur"] == 500.0
    assert res["manual_review_cost_eur"] == 30.0
    assert res["total_cost_eur"] == 530.0
    assert res["within_capacity"] is True


def test_optimize_threshold_respects_review_capacity_constraint() -> None:
    # 10 transactions: threshold 0.20 yields lower cost (0 missed + 5*8=40)
    # but flags 50% (5000 per 10k), violating capacity of 2000 per 10k (max 2 reviews).
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.3, 0.8, 0.25, 0.2, 0.05, 0.05, 0.05, 0.05, 0.05])

    res = optimize_threshold(
        y_true,
        scores,
        loss_per_missed_fraud=500.0,
        cost_per_review=8.0,
        max_alerts_per_10k=2000.0,
        candidate_thresholds=[0.20, 0.75, 0.95],
    )
    assert res["feasible"] is True
    assert res["selected_threshold"] == 0.75
    assert res["selected_policy"]["review_workload"] == 2
    assert res["selected_policy"]["within_capacity"] is True


def test_review_capacity_uses_hard_integer_maximum() -> None:
    # 56,746 rows at 100 alerts per 10,000 allows at most 567 reviews (568 exceeds 100.0/10k).
    n = 56746
    y_true = np.zeros(n, dtype=int)
    y_true[:10] = 1
    scores = np.zeros(n, dtype=float)
    scores[:567] = 0.8
    scores[567] = 0.6

    at_limit = evaluate_policy(y_true, scores, threshold=0.7, max_alerts_per_10k=100.0)
    assert at_limit["max_allowed_reviews"] == 567
    assert isinstance(at_limit["max_allowed_reviews"], int)
    assert at_limit["review_workload"] == 567
    assert at_limit["within_capacity"] is True

    over_limit = evaluate_policy(y_true, scores, threshold=0.5, max_alerts_per_10k=100.0)
    assert over_limit["review_workload"] == 568
    assert over_limit["within_capacity"] is False


def test_optimize_threshold_handles_infeasible_capacity_and_boundaries() -> None:
    y_true = np.array([1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])

    # Custom candidates all exceed 1000 per 10k capacity (0.5 allowed reviews).
    infeasible = optimize_threshold(
        y_true,
        scores,
        max_alerts_per_10k=1000.0,
        candidate_thresholds=[0.5, 0.7],
    )
    assert infeasible["feasible"] is False
    assert infeasible["selected_threshold"] is None
    assert infeasible["selected_policy"] is None

    # Boundary 0.0 flags all; > max(score) flags none.
    all_flagged = evaluate_policy(y_true, scores, threshold=0.0, max_alerts_per_10k=10000.0)
    assert all_flagged["review_workload"] == 5
    none_flagged = evaluate_policy(y_true, scores, threshold=0.99, max_alerts_per_10k=100.0)
    assert none_flagged["review_workload"] == 0
    assert none_flagged["fn"] == 1


def test_optimize_threshold_tie_breaking_is_deterministic() -> None:
    y_true = np.array([1, 0, 0, 0])
    scores = np.array([0.9, 0.2, 0.2, 0.1])
    # Thresholds 0.4 and 0.6 give identical cost, recall, and workload -> higher threshold wins.
    res = optimize_threshold(
        y_true,
        scores,
        loss_per_missed_fraud=500.0,
        cost_per_review=8.0,
        max_alerts_per_10k=5000.0,
        candidate_thresholds=[0.4, 0.6],
    )
    assert res["feasible"] is True
    assert res["selected_threshold"] == 0.6


@pytest.mark.parametrize(
    "kwargs",
    [
        {"loss_per_missed_fraud": -1.0},
        {"cost_per_review": -5.0},
        {"max_alerts_per_10k": float("nan")},
        {"loss_per_missed_fraud": float("inf")},
    ],
)
def test_invalid_cost_parameters_raise_value_error(kwargs: dict[str, float]) -> None:
    y_true = np.array([1, 0, 0, 0])
    scores = np.array([0.8, 0.2, 0.1, 0.05])
    with pytest.raises(ValueError):
        evaluate_policy(y_true, scores, threshold=0.5, **kwargs)


def test_validate_transaction_features_rejects_bad_inputs() -> None:
    valid = _sample_record()
    df = validate_transaction_features(valid)
    assert list(df.columns) == FEATURE_COLUMNS
    assert df.shape == (1, 29)

    missing = _sample_record()
    del missing["V14"]
    with pytest.raises(ValueError, match="Missing required features"):
        validate_transaction_features(missing)

    extra = _sample_record()
    extra["Time"] = 10.0
    with pytest.raises(ValueError, match="Unexpected features"):
        validate_transaction_features(extra)

    nan_rec = _sample_record()
    nan_rec["V1"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_transaction_features(nan_rec)

    neg_amount = _sample_record(amount=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        validate_transaction_features(neg_amount)


def test_chronological_split_and_deduplication_prevent_leakage() -> None:
    rows = []
    for t in range(100):
        label = 1 if t in {10, 20, 70, 90} else 0
        row = {f"V{i}": float(t) * 0.01 for i in range(1, 29)}
        row["Amount"] = 10.0 + t
        row["Time"] = float(t // 2)  # Intentional duplicate timestamps
        row["Class"] = label
        rows.append(row)
    # Add exact duplicate row
    rows.append(dict(rows[0]))
    df = pd.DataFrame(rows)

    clean_df, dedup_stats = deduplicate_transactions(df)
    assert dedup_stats["exact_duplicates_removed"] == 1
    assert dedup_stats["clean_rows"] == 100

    train_df, val_df, test_df = chronological_split(clean_df, train_frac=0.6, val_frac=0.2)
    assert float(train_df["Time"].max()) < float(val_df["Time"].min())
    assert float(val_df["Time"].max()) < float(test_df["Time"].min())
    assert set(train_df["Time"]).isdisjoint(set(val_df["Time"]))
    assert set(val_df["Time"]).isdisjoint(set(test_df["Time"]))


def test_prediction_shap_and_tradeoff_text_on_synthetic_bundle() -> None:
    bundle = generate_synthetic_demo_bundle(n_val=300, n_test=300, random_state=7)
    artifact = bundle["model_artifact"]
    queue_row = bundle["predictions"]["review_queue"].iloc[[0]]
    record = {col: float(queue_row.iloc[0][col]) for col in FEATURE_COLUMNS}

    pred = predict_transaction(artifact, record)
    assert set(pred.keys()) == {
        "risk_score",
        "review_decision",
        "operating_threshold",
        "model_id",
    }
    assert 0.0 <= pred["risk_score"] <= 1.0
    assert pred["review_decision"] in {"manual_review", "no_review"}

    exp = compute_local_explanation(artifact, queue_row[FEATURE_COLUMNS], top_n=6)
    assert len(exp["contributions"]) == 6
    mags = [abs(c["shap_value"]) for c in exp["contributions"]]
    assert mags == sorted(mags, reverse=True)
    assert "log-odds" in exp["scale_description"]

    val_df = bundle["predictions"]["validation"]
    no_alert = bundle["summary"]["test_metrics_no_alert"]
    assert no_alert["review_workload"] == 0
    assert no_alert["total_cost_eur"] == no_alert["total_fraud"] * 500.0
    p_low = evaluate_policy(val_df["Class"], val_df["risk_score"], threshold=0.20)
    p_def = evaluate_policy(val_df["Class"], val_df["risk_score"], threshold=0.50)
    msg = describe_policy_tradeoff(p_low, p_def)
    assert "Compared with the default 0.50 policy" in msg
    assert "simulated" in msg.lower()


def test_dashboard_mode_resolution_and_standalone_public_demo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m_path = tmp_path / "selected_model.joblib"
    s_path = tmp_path / "evaluation_summary.json"
    p_path = tmp_path / "predictions.joblib"

    assert dashboard.resolve_dashboard_mode(m_path, s_path, p_path) == (
        "demo",
        ["selected_model.joblib", "evaluation_summary.json", "predictions.joblib"],
    )

    m_path.write_text("partial", encoding="utf-8")
    mode, missing = dashboard.resolve_dashboard_mode(m_path, s_path, p_path)
    assert mode == "incomplete"
    assert missing == ["evaluation_summary.json", "predictions.joblib"]

    s_path.write_text("{}", encoding="utf-8")
    p_path.write_text("x", encoding="utf-8")
    assert dashboard.resolve_dashboard_mode(m_path, s_path, p_path) == ("real", [])

    # Verify standalone public demo starts cleanly without warnings, info banners, or checkbox.
    empty_dir = tmp_path / "empty_artifacts"
    monkeypatch.setattr(dashboard, "DEFAULT_MODEL_PATH", empty_dir / "selected_model.joblib")
    monkeypatch.setattr(dashboard, "DEFAULT_SUMMARY_PATH", empty_dir / "evaluation_summary.json")
    monkeypatch.setattr(dashboard, "DEFAULT_PREDICTIONS_PATH", empty_dir / "predictions.joblib")

    at = AppTest.from_string("import dashboard\ndashboard.main()", default_timeout=60).run()
    assert len(at.exception) == 0
    assert len(at.warning) == 0
    assert len(at.info) == 0
    assert len(at.error) == 0
    assert len(at.checkbox) == 0

    # Verify partial local artifacts surface an explicit error instead of silently falling back.
    monkeypatch.setattr(dashboard, "DEFAULT_MODEL_PATH", m_path)
    monkeypatch.setattr(dashboard, "DEFAULT_SUMMARY_PATH", empty_dir / "evaluation_summary.json")
    at_err = AppTest.from_string("import dashboard\ndashboard.main()", default_timeout=60).run()
    assert len(at_err.exception) == 0
    assert len(at_err.error) == 1
    assert "Incomplete local artifacts" in at_err.error[0].value
