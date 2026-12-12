# FraudMagnify - Project Rules and Status

## Overview

FraudMagnify is an explainable, cost-aware fraud detection and decision support portfolio project by Samira Sadeghi.
Tagline: Detect smarter. Reduce losses.

## Hard Rules

- Never use Unicode em dashes (U+2014) or en dashes (U+2013) anywhere in authored text. Use ASCII hyphens `-` only.
- Strict zero additional cost policy (EUR 0). No paid APIs, LLMs, or cloud billing.
- Keep code junior-friendly, minimal, DRY, and free of unnecessary abstractions.
- Single source of truth for prediction, threshold optimization, cost calculation, and SHAP logic in `model.py`.
- Chronological train/validation/test split with deduplication and training-only preprocessing fit. Test set remains untouched until model and threshold are frozen.
- Label simulated EUR costs clearly as hypothetical assumptions and model scores as risk scores (not calibrated probabilities).
- Never claim real financial savings, prevented fraud, or production readiness.

## Fixed Architecture

- `model.py`: Reusable business cost, threshold optimization, validation, prediction, and SHAP explainability logic.
- `train.py`: Data ingestion, chronological split, Logistic Regression vs XGBoost comparison, validation optimization, and frozen test evaluation.
- `api.py`: FastAPI service with `GET /health`, `GET /metrics`, and `POST /predict`.
- `dashboard.py`: Single-page Streamlit dashboard using the Burgundy and Warm Ivory palette (`#4F171A`, `#361213`, `#ECE8E7`, `#D5D2CF`, `#A9A19C`, `#1C0908`).
- `tests/test_model.py`, `tests/test_api.py`: Automated pytest suite using synthetic fixtures.

## Status

- Phase 1-19: Local implementation, training, FastAPI service, Streamlit dashboard, pytest suite, Docker image build/test, GitHub Actions CI workflow, browser visual verification, screenshots, and README completed. External GitHub push and public hosting remain pending user authorization.
