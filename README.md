# FraudMagnify

[![FraudMagnify CI](https://github.com/Mirasadeghi/fraudmagnify/actions/workflows/ci.yml/badge.svg)](https://github.com/Mirasadeghi/fraudmagnify/actions/workflows/ci.yml)

**Explainable Fraud & Cost Intelligence** - *Detect smarter. Reduce losses.*

- **Live Demo (Synthetic Mode):** https://fraudmagnify.streamlit.app
- **Repository:** https://github.com/Mirasadeghi/fraudmagnify

> **Can a more accurate fraud detection model actually cost a business more money?**

FraudMagnify is an educational, end-to-end FinTech machine learning prototype that links fraud classification directly to operational review costs and analyst capacity. Instead of judging models solely by default accuracy or a fixed `0.50` score cutoff, it selects operating thresholds by minimizing simulated total cost (`missed fraud losses + manual review workload`) subject to human investigation capacity.

The hosted demo at https://fraudmagnify.streamlit.app runs the same `dashboard.py` entrypoint in standalone **Synthetic Demonstration Mode** using in-memory synthetic fixtures (not the ULB Kaggle dataset or real banking transactions), requiring no local dataset, private model artifacts, or separate API server.

---

## Dashboard Preview

![FraudMagnify Executive Overview and Business Decision Simulator](images/dashboard-overview.png)

---

## Business Context

- **Business problem:** A fraud model that maximizes recall at `0.50` can overwhelm fraud analysts with false alerts, raising manual review expenses and delaying urgent investigations. Conversely, a high-threshold model keeps alert queues quiet while absorbing expensive missed fraud losses.
- **Target users:** Fraud operations managers, risk analysts, FinTech founders, and ML/AI engineers evaluating classification policies under operational constraints.
- **Existing manual workflow:** Operations teams receive alerts from static rules or default `0.50` model scores, manually investigate flagged transactions up to daily capacity, and absorb unflagged fraud losses.
- **Proposed solution:** Pair an imbalance-aware classifier with a deterministic, capacity-constrained cost optimizer and per-transaction SHAP explanations in one dashboard and REST API.
- **Main value proposition:** Communicates fraud detection rate, analyst workload, missed fraud count, and simulated EUR operating cost side by side so teams can compare policies explicitly.
- **Business success criteria:** Lower simulated total operating cost than baseline `0.50` and no-alert policies on validation data while staying within review capacity.
- **Reusable business model:** The cost and threshold optimization functions in `model.py` are independent of the trained fraud model and can be reused by payment companies, banks, and risk analytics developers on any binary risk score output.
- **Estimated operational costs:** Illustrated using configurable hypothetical assumptions (`EUR 500` average loss per missed fraud case, `EUR 8` per manually reviewed alert including both true and false positives, `100` alerts per `10,000` transactions capacity).
- **Key limitations:** Historical 48-hour anonymized dataset, simulated EUR assumptions rather than verified financial savings, uncalibrated model risk scores, and mandatory human analyst review.

---

## Key Capabilities

- **Imbalanced Fraud Classification:** Chronological train/validation/test pipeline comparing `Logistic Regression` and `XGBoost` without data leakage.
- **Cost-Aware Threshold Optimization:** Selects the lowest-cost decision threshold satisfying review capacity constraints on validation data.
- **Review Capacity Analysis:** Tracks alerts per `10,000` transactions (`TP + FP`) across Default, Cost-Optimized, High-Sensitivity, Low-Alert-Volume, and No-Alert policies.
- **Explainable Predictions:** Global feature importance and on-demand local SHAP log-odds explanations for flagged transactions.
- **Reusable Policy Simulator:** Pure-Python functions (`evaluate_policy`, `optimize_threshold`, `compare_policies`) plus an optional CSV upload simulator in the dashboard.
- **REST API:** FastAPI service exposing `GET /health`, `GET /metrics`, and `POST /predict` with strict Pydantic validation.

---

## Quick Start

### Native macOS / Local Setup

```bash
git clone https://github.com/Mirasadeghi/fraudmagnify.git
cd fraudmagnify

# On macOS Apple Silicon, XGBoost requires OpenMP:
brew install libomp

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Download the ULB Credit Card Fraud Detection dataset (`creditcard.csv`) from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv`, then train and run the services:

```bash
python train.py
uvicorn api:app --host 127.0.0.1 --port 8003
streamlit run dashboard.py --server.port 8503
```

- Dashboard: `http://127.0.0.1:8503` (runs standalone in Synthetic Demonstration Mode without `data/`, `artifacts/`, or the FastAPI server; compatible with free Streamlit Community Cloud using `requirements.txt` and Python 3.11)
- API OpenAPI docs: `http://127.0.0.1:8003/docs`

### Optional Docker Setup

```bash
docker build -t fraudmagnify:local .

# Run automated tests inside the container
docker run --rm fraudmagnify:local pytest -q

# Run FastAPI (mount locally generated artifacts/)
docker run --rm -p 8003:8003 -v "$(pwd)/artifacts:/app/artifacts" fraudmagnify:local

# Run Streamlit dashboard using the same image
docker run --rm -p 8503:8503 -v "$(pwd)/artifacts:/app/artifacts" fraudmagnify:local \
  streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8503 --server.headless true
```

---

## Reusable Implementation

Developers can apply FraudMagnify's threshold optimization logic directly to any binary labels (`0`/`1`) and model scores (`[0, 1]`) without loading the fraud dataset or trained model:

```python
from model import evaluate_policy, optimize_threshold

y_true = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
scores = [0.92, 0.35, 0.80, 0.30, 0.20, 0.10, 0.05, 0.04, 0.02, 0.01]

result = optimize_threshold(
    y_true=y_true,
    scores=scores,
    loss_per_missed_fraud=500.0,
    cost_per_review=8.0,
    max_alerts_per_10k=2500.0,
)
default_policy = evaluate_policy(
    y_true, scores, threshold=0.50,
    loss_per_missed_fraud=500.0, cost_per_review=8.0, max_alerts_per_10k=2500.0,
)

print("Selected threshold:", result["selected_threshold"])
print("Optimized simulated cost (EUR):", result["selected_policy"]["total_cost_eur"])
print("Default 0.50 simulated cost (EUR):", default_policy["total_cost_eur"])
```

---

## Actual Model Evaluation

### Dataset and Chronological Split

- **Source:** ULB Machine Learning Group Credit Card Fraud Detection (`284,807` raw rows, `31` columns, `0` missing values, `492` fraud cases = `0.1727%`, `48.0` hours span).
- **Deduplication:** Removed `1,081` exact duplicate rows (`19` fraud duplicates), leaving `283,726` clean transactions.
- **Leakage prevention:** Chronological 60/20/20 split keeping identical timestamps together, `StandardScaler` fitted on training data only, and raw `Time` excluded from model features due to disjoint split windows.

| Split | Rows | Fraud Cases | Fraud Rate | Time Window (sec) |
| --- | ---: | ---: | ---: | ---: |
| Train | 170,236 | 342 | 0.2009% | 0 - 120,393 |
| Validation | 56,746 | 57 | 0.1004% | 120,394 - 145,234 |
| Test (Frozen) | 56,744 | 74 | 0.1304% | 145,235 - 172,792 |

### Validation Model Comparison

| Model | Policy | Threshold | Avg Precision | ROC-AUC | Recall | Precision | Reviews | Within Cap. | Sim. Cost (EUR) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Logistic Regression (Balanced) | Default | 0.50 | 0.7727 | 0.9708 | 89.5% | 2.6% | 1,996 | No (351.7/10k) | 18,968 |
| Logistic Regression (Balanced) | Cost-Optimized | 0.89 | 0.7727 | 0.9708 | 86.0% | 14.5% | 338 | Yes (59.6/10k) | 6,704 |
| XGBoost (`scale_pos_weight=22.29`) | Default | 0.50 | 0.7659 | 0.9811 | 75.4% | 74.1% | 58 | Yes (10.2/10k) | 7,464 |
| **XGBoost (`scale_pos_weight=22.29`)** | **Cost-Optimized** | **0.21** | **0.7659** | **0.9811** | **80.7%** | **43.0%** | **107** | **Yes (18.9/10k)** | **6,356** |

Even though Logistic Regression achieved slightly higher validation Average Precision (`0.7727` vs `0.7659`) and higher default recall (`89.5%`), its uncalibrated `0.50` cutoff generated `1,996` reviews (`EUR 18,968` simulated cost, exceeding the `100/10k` analyst capacity). `XGBoost (scale_pos_weight=22.29)` was selected and frozen at threshold `0.21` because it achieved the lowest feasible validation operating cost (`EUR 6,356`).

### Frozen Test Evaluation (`56,744` Transactions, `74` Fraud Cases)

- **Average Precision:** `0.7967` | **ROC-AUC:** `0.9847`
- **At Frozen Threshold (`0.21`):** Recall `77.0%` (`57` TP, `17` FN), Precision `54.8%` (`47` FP), F1 `0.6404`, `104` reviews (`18.33` alerts per `10,000` transactions, within capacity).

---

## Business Cost Analysis (Hypothetical EUR Assumptions)

Assumptions: `EUR 500` loss per missed fraud case, `EUR 8` per manual review (`TP + FP`), and `100` alerts per `10,000` transactions maximum capacity. All EUR totals are simulated estimates assuming flagged fraud is caught in time.

| Split | Policy | Threshold | TP / FN / FP | Reviews | Missed Fraud (EUR) | Manual Review (EUR) | Total Sim. Cost (EUR) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Validation | Default (0.50) | 0.50 | 43 / 14 / 15 | 58 | 7,000 | 464 | 7,464 |
| Validation | Cost-Optimized | 0.21 | 46 / 11 / 61 | 107 | 5,500 | 856 | 6,356 |
| Validation | High-Sensitivity | 0.08 | 47 / 10 / 168 | 215 | 5,000 | 1,720 | 6,720 |
| Validation | Low-Alert-Volume | 0.80 | 43 / 14 / 2 | 45 | 7,000 | 360 | 7,360 |
| Validation | No-Alert Baseline | >0.997 | 0 / 57 / 0 | 0 | 28,500 | 0 | 28,500 |
| Test (Frozen) | Default (0.50) | 0.50 | 57 / 17 / 19 | 76 | 8,500 | 608 | 9,108 |
| Test (Frozen) | Frozen Optimized | 0.21 | 57 / 17 / 47 | 104 | 8,500 | 832 | 9,332 |
| Test (Frozen) | No-Alert Baseline | >0.996 | 0 / 74 / 0 | 0 | 37,000 | 0 | 37,000 |

On the untouched test split, the validation advantage of `0.21` (`-14.8%`, `EUR 7,464` to `EUR 6,356`) did not carry over: both `0.21` and `0.50` captured `57/74` fraud cases, while `0.21` triggered `28` additional false alerts. Simulated test cost was `EUR 9,332` at `0.21` versus `EUR 9,108` at `0.50` (`+2.5%`, `EUR 224` higher, all extra review cost). The threshold was frozen on validation and deliberately not changed after seeing test results. With only `57` validation and `74` test fraud cases, one or two fraud cases move the cost by `EUR 500` to `EUR 1,000`, so this difference is not evidence of a cause such as data drift. Both policies remain far below the `EUR 37,000` no-alert baseline and well within capacity.

---

## Architecture

```mermaid
flowchart LR
    D["ULB Dataset (creditcard.csv)"] --> T["train.py (Chronological Split & Model Selection)"]
    M["model.py (Cost Optimizer, Validation, Prediction, SHAP)"] --> T
    T --> A["artifacts/selected_model.joblib + evaluation_summary.json"]
    A --> API["api.py (FastAPI: /health, /metrics, /predict)"]
    A --> UI["dashboard.py (Streamlit + Plotly)"]
    M --> API
    M --> UI
```

---

## Explainability

FraudMagnify uses `shap.TreeExplainer` for the selected XGBoost model (and `shap.LinearExplainer` if Logistic Regression is selected). On the validation sample, the highest-magnitude global drivers are `V14` (`1.219`), `V4` (`1.074`), `V12` (`0.466`), `V10` (`0.368`), `V8` (`0.289`), `V17` (`0.278`), and `Amount` (`0.214`). Local explanations display the top 8 log-odds feature contributions for any selected transaction in the review queue.

![FraudMagnify Transaction Review Queue and Local SHAP Explanation](images/transaction-explanation.png)

---

## Limitations and Licensing

- **Prototype status:** Educational decision support prototype only; not validated for production banking deployment or automated transaction blocking.
- **Data constraints:** Covers 48 hours of historical European cardholder transactions (September 2013). Features `V1`-`V28` are anonymized PCA components whose original domain meanings cannot be reconstructed, and the dataset does not explicitly verify the currency of `Amount`.
- **Score and SHAP interpretation:** Model outputs are uncalibrated risk scores (not calibrated probabilities), and SHAP contributions explain model log-odds behavior rather than causal proof.
- **Licenses:** FraudMagnify source code is released under the [MIT License](LICENSE). The third-party ULB dataset (`mlg-ulb/creditcardfraud`) is governed separately: Kaggle lists it under the Open Database License (database) and the Database Contents License, DbCL v1.0 (contents). Check the Kaggle dataset page for the current terms. The dataset is not redistributed in this repository.
- **Generated artifacts:** `artifacts/` (model, predictions, evaluation summary) contains rows and statistics derived from the dataset, including sample transactions, so it is gitignored and should not be published. A hosted or cloud demo uses the built-in synthetic demonstration mode instead.
- **Duplicates and source-level PCA:** Only exact duplicate rows (including `Time`) were removed. After that, `1,720` of the `56,744` test rows still have a feature-identical row (same `V1`-`V28` and `Amount`, different `Time`) in earlier splits (`561` validation rows match train features). None of those overlapping rows is fraud and no labels disagree, but recurring legitimate patterns remain across splits. In addition, the PCA transformation (`V1`-`V28`) was computed by the dataset authors before publication, so source-level leakage cannot be independently ruled out.

---

## Author

**Samira Sadeghi**
M.Sc. Data Science candidate - Machine Learning and Applied AI Engineering
