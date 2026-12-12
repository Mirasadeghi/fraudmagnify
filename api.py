"""Minimal FastAPI scoring service for FraudMagnify."""

from __future__ import annotations

import math
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from model import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SUMMARY_PATH,
    load_evaluation_summary,
    load_model_artifact,
    predict_transaction,
)


class TransactionRequest(BaseModel):
    """Strict schema for scoring a single transaction compatible with the trained model."""

    # Strict mode rejects booleans and numeric strings instead of silently converting them.
    model_config = ConfigDict(extra="forbid", strict=True)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def validate_finite_values(self) -> TransactionRequest:
        for field_name in type(self).model_fields:
            value = getattr(self, field_name)
            if not math.isfinite(float(value)):
                raise ValueError(f"Field '{field_name}' must be a finite number.")
        return self


class PredictionResponse(BaseModel):
    """Prediction response containing risk score and threshold-based review decision."""

    risk_score: float
    review_decision: str
    operating_threshold: float
    model_id: str


def _load_app_artifacts(app: FastAPI) -> None:
    """Load locally generated model and evaluation artifacts into app state."""
    try:
        app.state.model_artifact = load_model_artifact(DEFAULT_MODEL_PATH)
    except FileNotFoundError:
        app.state.model_artifact = None

    try:
        app.state.evaluation_summary = load_evaluation_summary(DEFAULT_SUMMARY_PATH)
    except FileNotFoundError:
        app.state.evaluation_summary = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_app_artifacts(app)
    yield


app = FastAPI(
    title="FraudMagnify API",
    description="Explainable, cost-aware fraud risk scoring API for educational decision support.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Report invalid input without echoing submitted values (they can hold NaN or Inf)."""
    problems = [
        {"field": ".".join(str(part) for part in err["loc"]), "message": err["msg"]}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": problems})


@app.get("/health")
def get_health(request: Request) -> dict[str, Any]:
    """Return service and model availability status."""
    model_artifact = getattr(request.app.state, "model_artifact", None)
    if model_artifact is None:
        return {
            "status": "degraded",
            "model_loaded": False,
            "model_id": None,
            "operating_threshold": None,
        }
    return {
        "status": "ok",
        "model_loaded": True,
        "model_id": str(model_artifact["model_id"]),
        "operating_threshold": float(model_artifact["operating_threshold"]),
    }


@app.get("/metrics")
def get_metrics(request: Request) -> dict[str, Any]:
    """Return measured model evaluation results and frozen operating threshold."""
    summary = getattr(request.app.state, "evaluation_summary", None)
    if summary is None:
        raise HTTPException(
            status_code=503,
            detail="Evaluation summary is unavailable. Run python train.py first.",
        )
    allowed_keys = [
        "dataset",
        "deduplication",
        "splits",
        "validation_comparison",
        "selected_model_id",
        "selected_model_label",
        "selected_model_type",
        "model_selection_rationale",
        "operating_threshold",
        "cost_assumptions",
        "test_metrics_default",
        "test_metrics_optimized",
        "test_metrics_no_alert",
        "global_importance",
    ]
    return {k: summary[k] for k in allowed_keys if k in summary}


@app.post("/predict", response_model=PredictionResponse)
def post_predict(payload: TransactionRequest, request: Request) -> PredictionResponse:
    """Score a validated transaction record and return a review decision."""
    model_artifact = getattr(request.app.state, "model_artifact", None)
    if model_artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact is unavailable. Run python train.py first.",
        )
    try:
        result = predict_transaction(model_artifact, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResponse(**result)
