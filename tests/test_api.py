"""Automated API tests for FraudMagnify FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

import api
from model import FEATURE_COLUMNS, generate_synthetic_demo_bundle


def _sample_payload(amount: float = 50.0) -> dict[str, float]:
    payload = {f"V{i}": 0.05 * i for i in range(1, 29)}
    payload["Amount"] = amount
    return payload


def _stage_synthetic_api_artifacts(tmp_path: Path, monkeypatch) -> None:
    bundle = generate_synthetic_demo_bundle(n_val=250, n_test=250, random_state=11)
    model_path = tmp_path / "selected_model.joblib"
    summary_path = tmp_path / "evaluation_summary.json"
    joblib.dump(bundle["model_artifact"], model_path)
    summary_path.write_text(
        json.dumps(bundle["summary"]),
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "DEFAULT_MODEL_PATH", model_path)
    monkeypatch.setattr(api, "DEFAULT_SUMMARY_PATH", summary_path)


def test_health_and_metrics_with_loaded_artifacts(tmp_path: Path, monkeypatch) -> None:
    _stage_synthetic_api_artifacts(tmp_path, monkeypatch)
    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert isinstance(body["operating_threshold"], float)

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        metrics_body = metrics.json()
        assert "selected_model_id" in metrics_body
        assert "test_metrics_optimized" in metrics_body
        assert "/Users/" not in str(metrics_body)


def test_health_and_predict_when_artifacts_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api, "DEFAULT_MODEL_PATH", tmp_path / "missing_model.joblib")
    monkeypatch.setattr(api, "DEFAULT_SUMMARY_PATH", tmp_path / "missing_summary.json")
    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False

        resp = client.post("/predict", json=_sample_payload())
        assert resp.status_code == 503


def test_predict_valid_and_invalid_inputs(tmp_path: Path, monkeypatch) -> None:
    _stage_synthetic_api_artifacts(tmp_path, monkeypatch)
    with TestClient(api.app) as client:
        valid_resp = client.post("/predict", json=_sample_payload(amount=120.0))
        assert valid_resp.status_code == 200
        pred = valid_resp.json()
        assert set(pred.keys()) == {
            "risk_score",
            "review_decision",
            "operating_threshold",
            "model_id",
        }
        assert 0.0 <= pred["risk_score"] <= 1.0
        assert pred["review_decision"] in {"manual_review", "no_review"}

        # Missing feature
        missing = _sample_payload()
        del missing[FEATURE_COLUMNS[0]]
        assert client.post("/predict", json=missing).status_code == 422

        # Extra unexpected field
        extra = _sample_payload()
        extra["Time"] = 100.0
        assert client.post("/predict", json=extra).status_code == 422

        # Negative Amount
        assert client.post("/predict", json=_sample_payload(amount=-10.0)).status_code == 422

        # Wrong type
        bad_type = _sample_payload()
        bad_type["V1"] = "invalid"  # type: ignore[assignment]
        assert client.post("/predict", json=bad_type).status_code == 422

        # Non-finite value
        nan_payload = _sample_payload()
        nan_payload["V2"] = "NaN"  # type: ignore[assignment]
        assert client.post("/predict", json=nan_payload).status_code == 422

        # Booleans and numeric strings are not accepted as numbers
        for bad_value in (True, "1.5"):
            coerced = _sample_payload()
            coerced["V3"] = bad_value  # type: ignore[assignment]
            assert client.post("/predict", json=coerced).status_code == 422

        # Raw NaN token (not valid JSON) must give a clean 422, not a server error
        json_header = {"content-type": "application/json"}
        resp = client.post("/predict", content='{"V1": NaN}', headers=json_header)
        assert resp.status_code == 422
        full_nan = json.dumps(_sample_payload()).replace('"V4": 0.2', '"V4": NaN')
        resp = client.post("/predict", content=full_nan, headers=json_header)
        assert resp.status_code == 422
        assert "NaN" not in resp.text
