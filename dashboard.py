"""Single-page Streamlit decision support dashboard for FraudMagnify."""

from __future__ import annotations

import os
from typing import Any

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import (
    DEFAULT_COST_PER_REVIEW,
    DEFAULT_LOSS_PER_MISSED_FRAUD,
    DEFAULT_MAX_ALERTS_PER_10K,
    DEFAULT_MODEL_PATH,
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_SUMMARY_PATH,
    DEFAULT_THRESHOLD,
    FEATURE_COLUMNS,
    build_shap_explainer,
    compare_policies,
    compute_local_explanation,
    describe_policy_tradeoff,
    evaluate_policy,
    generate_synthetic_demo_bundle,
    load_evaluation_summary,
    load_model_artifact,
    load_predictions_artifact,
    optimize_threshold,
    predict_transaction,
)

PALETTE = {
    "burgundy": "#4F171A",
    "deep_wine": "#361213",
    "ivory": "#ECE8E7",
    "stone": "#D5D2CF",
    "taupe": "#A9A19C",
    "espresso": "#1C0908",
}

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
API_BASE_URL = os.environ.get("FRAUDMAGNIFY_API_URL", "http://127.0.0.1:8003")


def inject_brand_css() -> None:
    """Apply centralized Burgundy and Warm Ivory visual styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["ivory"]};
            color: {PALETTE["espresso"]};
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}
        .fm-header {{
            background-color: {PALETTE["deep_wine"]};
            color: {PALETTE["ivory"]};
            padding: 1.4rem 1.8rem;
            border-radius: 10px;
            border-bottom: 4px solid {PALETTE["burgundy"]};
            margin-bottom: 1rem;
        }}
        .fm-title {{
            font-size: 2rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.02em;
            color: {PALETTE["ivory"]};
        }}
        .fm-subtitle {{
            font-size: 1.05rem;
            font-weight: 500;
            margin: 0.2rem 0 0.5rem 0;
            color: {PALETTE["stone"]};
        }}
        .fm-question {{
            background-color: {PALETTE["burgundy"]};
            color: {PALETTE["ivory"]};
            padding: 0.6rem 0.9rem;
            border-radius: 8px;
            font-size: 0.98rem;
            font-weight: 600;
            margin-top: 0.6rem;
            display: inline-block;
        }}
        .fm-kpi-card {{
            background-color: {PALETTE["stone"]};
            border: 1px solid {PALETTE["taupe"]};
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            min-height: 138px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricValue"],
        [data-testid="stWidgetLabel"] p {{
            color: {PALETTE["espresso"]} !important;
        }}
        .fm-kpi-label {{
            font-size: 0.85rem;
            font-weight: 600;
            color: {PALETTE["espresso"]};
            margin-bottom: 0.25rem;
        }}
        .fm-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE["burgundy"]};
            line-height: 1.2;
        }}
        .fm-kpi-sub {{
            font-size: 0.8rem;
            color: {PALETTE["espresso"]};
            margin-top: 0.3rem;
        }}
        .fm-callout {{
            background-color: {PALETTE["stone"]};
            border-left: 4px solid {PALETTE["burgundy"]};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            color: {PALETTE["espresso"]};
            margin: 0.5rem 0 1rem 0;
        }}
        .fm-section-heading {{
            color: {PALETTE["deep_wine"]};
            border-bottom: 2px solid {PALETTE["taupe"]};
            padding-bottom: 0.3rem;
            margin-top: 1.2rem;
            margin-bottom: 0.8rem;
        }}
        div.stButton > button {{
            background-color: {PALETTE["burgundy"]};
            color: {PALETTE["ivory"]};
            border: 1px solid {PALETTE["deep_wine"]};
            border-radius: 8px;
            font-weight: 600;
        }}
        div.stButton > button:hover {{
            background-color: {PALETTE["deep_wine"]};
            color: {PALETTE["ivory"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_cached_model_and_explainer() -> tuple[dict[str, Any], Any]:
    """Load the saved model artifact and SHAP explainer once per session."""
    artifact = load_model_artifact(DEFAULT_MODEL_PATH)
    explainer = build_shap_explainer(artifact)
    return artifact, explainer


@st.cache_data
def load_cached_eval_and_predictions() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load consolidated evaluation summary and prediction dataframes."""
    summary = load_evaluation_summary(DEFAULT_SUMMARY_PATH)
    predictions = load_predictions_artifact(DEFAULT_PREDICTIONS_PATH)
    return summary, predictions


@st.cache_resource
def load_cached_synthetic_bundle() -> tuple[dict[str, Any], Any, dict[str, Any], dict[str, Any]]:
    """Generate and cache a clearly labeled synthetic demo bundle."""
    bundle = generate_synthetic_demo_bundle()
    artifact = bundle["model_artifact"]
    explainer = build_shap_explainer(artifact)
    return artifact, explainer, bundle["summary"], bundle["predictions"]


def render_kpi_card(label: str, value: str, subtext: str) -> None:
    """Render one KPI card using the Soft Stone and Burgundy palette."""
    st.markdown(
        f"""
        <div class="fm-kpi-card">
            <div class="fm-kpi-label">{label}</div>
            <div class="fm-kpi-value">{value}</div>
            <div class="fm-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_policy_cost_chart(policies: dict[str, dict[str, Any]]) -> go.Figure:
    """Create one stacked bar chart comparing simulated EUR costs across policies."""
    names = []
    missed_costs = []
    review_costs = []
    totals = []
    hover_texts = []

    short_names = {
        "Default (0.50)": "Default (0.50)",
        "Cost-Optimized": "Cost-Opt.",
        "High-Sensitivity": "High-Sens.",
        "Low-Alert-Volume": "Low-Alert",
        "No-Alert Baseline": "No-Alert",
    }
    for name, p in policies.items():
        cap_tag = "Within cap." if p["within_capacity"] else "Over cap."
        names.append(f"{short_names.get(name, name)}<br>({cap_tag})")
        missed_costs.append(p["missed_fraud_cost_eur"])
        review_costs.append(p["manual_review_cost_eur"])
        totals.append(p["total_cost_eur"])
        hover_texts.append(
            f"Policy: {name}<br>"
            f"Threshold: {p['threshold']:.2f}<br>"
            f"Recall: {p['recall'] * 100:.1f}% ({p['tp']}/{p['total_fraud']})<br>"
            f"Review workload: {p['review_workload']:,} ({p['alerts_per_10000']:.1f} / 10k)<br>"
            f"Missed fraud cost: EUR {p['missed_fraud_cost_eur']:,.0f}<br>"
            f"Manual review cost: EUR {p['manual_review_cost_eur']:,.0f}<br>"
            f"Total simulated cost: EUR {p['total_cost_eur']:,.0f}"
        )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Missed Fraud Cost (EUR)",
            x=names,
            y=missed_costs,
            marker=dict(color=PALETTE["burgundy"], line=dict(color=PALETTE["deep_wine"], width=1)),
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Manual Review Cost (EUR)",
            x=names,
            y=review_costs,
            marker=dict(
                color=PALETTE["taupe"],
                pattern=dict(shape="/", fgcolor=PALETTE["deep_wine"], solidity=0.25),
                line=dict(color=PALETTE["deep_wine"], width=1),
            ),
            text=[f"EUR {tot:,.0f}" for tot in totals],
            textposition="outside",
            textfont=dict(color=PALETTE["espresso"], size=11),
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )

    max_total = max(totals) if totals else 1000.0
    fig.update_layout(
        barmode="stack",
        title=dict(
            text="Simulated Cost by Policy (Validation Split, EUR)",
            font=dict(color=PALETTE["deep_wine"], size=15),
            y=0.95,
        ),
        paper_bgcolor=PALETTE["ivory"],
        plot_bgcolor=PALETTE["ivory"],
        font=dict(color=PALETTE["espresso"], size=12),
        xaxis=dict(
            title=dict(text="Decision Policy", font=dict(color=PALETTE["espresso"])),
            tickfont=dict(color=PALETTE["espresso"], size=11),
            showgrid=False,
            linecolor=PALETTE["taupe"],
        ),
        yaxis=dict(
            title=dict(text="Simulated Cost (EUR)", font=dict(color=PALETTE["espresso"])),
            tickfont=dict(color=PALETTE["espresso"], size=11),
            gridcolor=PALETTE["taupe"],
            range=[0, max_total * 1.2],
            tickprefix="EUR ",
            separatethousands=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(color=PALETTE["espresso"], size=11),
        ),
        margin=dict(l=70, r=20, t=90, b=65),
        height=400,
    )
    return fig


def build_local_shap_chart(explanation: dict[str, Any]) -> go.Figure:
    """Build a horizontal bar chart of top local SHAP contributions."""
    contribs = list(reversed(explanation["contributions"]))
    labels = [f"{c['feature']} (val={c['feature_value']:.2f})" for c in contribs]
    values = [c["shap_value"] for c in contribs]
    directions = [c["direction"] for c in contribs]
    colors = [
        PALETTE["burgundy"] if v >= 0 else PALETTE["stone"] for v in values
    ]
    border_colors = [
        PALETTE["deep_wine"] if v >= 0 else PALETTE["espresso"] for v in values
    ]
    patterns = [
        "" if v >= 0 else "/" for v in values
    ]
    text_labels = [f"{v:+.3f}" for v in values]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(color=border_colors, width=1.2),
                pattern=dict(shape=patterns, fgcolor=PALETTE["deep_wine"], solidity=0.2),
            ),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=PALETTE["espresso"], size=11),
            customdata=directions,
            hovertemplate=(
                "%{y}<br>Direction: %{customdata}<br>SHAP log-odds: %{x:+.4f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0.0, line_width=1.5, line_color=PALETTE["espresso"])
    max_abs = max((abs(v) for v in values), default=0.5)
    pad = max(max_abs * 0.42, 0.35)
    fig.update_layout(
        title=dict(
            text="Local SHAP Contributions (Burgundy: +Risk | Hatched: -Risk)",
            font=dict(color=PALETTE["deep_wine"], size=13),
        ),
        paper_bgcolor=PALETTE["ivory"],
        plot_bgcolor=PALETTE["ivory"],
        font=dict(color=PALETTE["espresso"], size=12),
        xaxis=dict(
            title=dict(text="SHAP Value (Log-Odds)", font=dict(color=PALETTE["espresso"])),
            tickfont=dict(color=PALETTE["espresso"], size=11),
            gridcolor=PALETTE["taupe"],
            range=[-max_abs - pad, max_abs + pad],
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color=PALETTE["espresso"], size=11),
            showgrid=False,
            automargin=True,
        ),
        margin=dict(l=10, r=25, t=55, b=45),
        height=340,
    )
    return fig


def build_global_importance_chart(global_importance: list[dict[str, Any]]) -> go.Figure:
    """Build a compact horizontal bar chart of global mean absolute SHAP importance."""
    top_items = list(reversed(global_importance[:8]))
    features = [item["feature"] for item in top_items]
    values = [item["mean_abs_shap"] for item in top_items]

    fig = go.Figure(
        go.Bar(
            y=features,
            x=values,
            orientation="h",
            marker=dict(color=PALETTE["deep_wine"], line=dict(color=PALETTE["burgundy"], width=1)),
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
            textfont=dict(color=PALETTE["espresso"], size=11),
        )
    )
    max_val = max(values) if values else 1.0
    fig.update_layout(
        title=dict(
            text="Global Feature Importance (Mean |SHAP|)",
            font=dict(color=PALETTE["deep_wine"], size=14),
        ),
        paper_bgcolor=PALETTE["ivory"],
        plot_bgcolor=PALETTE["ivory"],
        font=dict(color=PALETTE["espresso"], size=12),
        xaxis=dict(
            title=dict(text="Mean |SHAP| (Log-Odds)", font=dict(color=PALETTE["espresso"])),
            tickfont=dict(color=PALETTE["espresso"], size=11),
            gridcolor=PALETTE["taupe"],
            range=[0, max_val * 1.25],
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color=PALETTE["espresso"], size=11),
            showgrid=False,
            automargin=True,
        ),
        margin=dict(l=10, r=25, t=50, b=45),
        height=320,
    )
    return fig


def score_via_api_or_local(
    model_artifact: dict[str, Any],
    record: dict[str, float],
) -> tuple[dict[str, Any], str]:
    """Score one transaction via local FastAPI if running, falling back cleanly to model.py."""
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.post(f"{API_BASE_URL}/predict", json=record)
            if resp.status_code == 200:
                return resp.json(), "FastAPI service (POST /predict)"
    except httpx.HTTPError:
        pass
    return predict_transaction(model_artifact, record), "Local model.py fallback (API offline)"


def render_csv_optimizer_expander(
    loss_per_missed_fraud: float,
    cost_per_review: float,
    max_alerts_per_10k: float,
) -> None:
    """Optional reusable CSV optimizer for user-supplied binary labels and model risk scores."""
    with st.expander("Test Reusable Policy Optimizer with Your Own Scores (CSV)"):
        st.caption(
            "Upload a CSV file (max 2 MB) containing columns 'y_true' (binary 0 or 1) and "
            "'score' (finite values in [0, 1]) to run FraudMagnify's threshold optimizer."
        )
        uploaded = st.file_uploader("Upload labeled score CSV", type=["csv"], key="csv_uploader")
        if uploaded is None:
            return
        if uploaded.size > MAX_UPLOAD_BYTES:
            st.error("File exceeds the 2 MB upload limit.")
            return
        try:
            user_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not parse CSV file: {exc}")
            return

        required = {"y_true", "score"}
        if not required.issubset(set(user_df.columns)):
            st.error("CSV must contain 'y_true' and 'score' columns.")
            return

        try:
            opt = optimize_threshold(
                user_df["y_true"],
                user_df["score"],
                loss_per_missed_fraud=loss_per_missed_fraud,
                cost_per_review=cost_per_review,
                max_alerts_per_10k=max_alerts_per_10k,
            )
            policies = compare_policies(
                user_df["y_true"],
                user_df["score"],
                loss_per_missed_fraud=loss_per_missed_fraud,
                cost_per_review=cost_per_review,
                max_alerts_per_10k=max_alerts_per_10k,
            )
        except ValueError as exc:
            st.error(f"Invalid CSV data: {exc}")
            return

        if opt["feasible"]:
            pol = opt["selected_policy"]
            st.success(
                f"Recommended threshold: {opt['selected_threshold']:.2f} | "
                f"Simulated total cost: EUR {pol['total_cost_eur']:,.2f} | "
                f"Recall: {pol['recall'] * 100:.1f}% | "
                f"Reviews: {pol['review_workload']:,}"
            )
        else:
            st.warning(opt["message"])

        rows = [
            {
                "Policy": name,
                "Threshold": round(p["threshold"], 4),
                "Recall": f"{p['recall'] * 100:.1f}%",
                "Precision": f"{p['precision'] * 100:.1f}%",
                "Reviews": p["review_workload"],
                "Total Cost (EUR)": p["total_cost_eur"],
                "Capacity": "Within" if p["within_capacity"] else "Exceeded",
            }
            for name, p in policies.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="FraudMagnify | Explainable Fraud & Cost Intelligence",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_brand_css()

    # Header
    st.markdown(
        """
        <div class="fm-header">
            <div class="fm-title">FraudMagnify</div>
            <div class="fm-subtitle">
                Explainable Fraud &amp; Cost Intelligence - Better detection, better decisions.
            </div>
            <div class="fm-question">
                Can a more accurate fraud detection model actually cost a business more money?
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    artifacts_exist = (
        DEFAULT_MODEL_PATH.is_file()
        and DEFAULT_SUMMARY_PATH.is_file()
        and DEFAULT_PREDICTIONS_PATH.is_file()
    )

    if artifacts_exist:
        model_artifact, explainer = load_cached_model_and_explainer()
        summary, predictions = load_cached_eval_and_predictions()
        is_demo = bool(summary.get("is_synthetic_demo", False))
    else:
        st.warning(
            "Trained model artifacts were not found in 'artifacts/'. Run `python train.py` "
            "after placing `data/creditcard.csv` to view real benchmark results."
        )
        use_demo = st.checkbox(
            "Launch Synthetic Demonstration Mode (for UI preview only - not real Kaggle data)",
            value=False,
        )
        if not use_demo:
            st.stop()
        model_artifact, explainer, summary, predictions = load_cached_synthetic_bundle()
        is_demo = True

    if is_demo:
        st.info(
            "SYNTHETIC DEMONSTRATION MODE: Displaying generated synthetic fixtures, not real ULB "
            "Kaggle transactions."
        )

    val_df = predictions["validation"]
    queue_df = predictions["review_queue"]
    frozen_threshold = float(summary["operating_threshold"])

    if "sim_threshold" not in st.session_state:
        st.session_state["sim_threshold"] = round(frozen_threshold, 2)

    # ------------------------------------------------------------------
    # Section 1 & 2 state preparation (Validation simulation controls)
    # ------------------------------------------------------------------
    st.markdown(
        '<h2 class="fm-section-heading">1. Executive Overview (Validation Split Simulation)</h2>',
        unsafe_allow_html=True,
    )

    sim_col1, sim_col2, sim_col3, sim_col4 = st.columns(4)
    with sim_col1:
        loss_per_missed = st.number_input(
            "Assumed loss per missed fraud (EUR)",
            min_value=0.0,
            max_value=50000.0,
            value=DEFAULT_LOSS_PER_MISSED_FRAUD,
            step=50.0,
            help="Hypothetical business loss assumption per unflagged fraud transaction.",
        )
    with sim_col2:
        cost_per_review = st.number_input(
            "Assumed cost per manual review (EUR)",
            min_value=0.0,
            max_value=1000.0,
            value=DEFAULT_COST_PER_REVIEW,
            step=1.0,
            help=(
                "Hypothetical analyst investigation cost applied to every flagged "
                "transaction (TP + FP)."
            ),
        )
    with sim_col3:
        max_alerts_10k = st.number_input(
            "Max review capacity (alerts / 10k txns)",
            min_value=1.0,
            max_value=10000.0,
            value=DEFAULT_MAX_ALERTS_PER_10K,
            step=10.0,
            help="Maximum number of alerts per 10,000 transactions that investigators can review.",
        )

    opt_result = optimize_threshold(
        val_df["Class"],
        val_df["risk_score"],
        loss_per_missed_fraud=loss_per_missed,
        cost_per_review=cost_per_review,
        max_alerts_per_10k=max_alerts_10k,
    )

    def _apply_optimal_threshold() -> None:
        if opt_result["feasible"] and opt_result["selected_threshold"] is not None:
            st.session_state["sim_threshold"] = round(float(opt_result["selected_threshold"]), 2)

    with sim_col4:
        active_threshold = st.slider(
            "Active decision threshold",
            min_value=0.00,
            max_value=1.00,
            step=0.01,
            key="sim_threshold",
        )
        btn_label = (
            f"Apply Recommended ({opt_result['selected_threshold']:.2f})"
            if opt_result["feasible"]
            else "No Feasible Threshold"
        )
        st.button(
            btn_label,
            on_click=_apply_optimal_threshold,
            disabled=not opt_result["feasible"],
            width="stretch",
        )

    active_policy = evaluate_policy(
        val_df["Class"],
        val_df["risk_score"],
        threshold=active_threshold,
        loss_per_missed_fraud=loss_per_missed,
        cost_per_review=cost_per_review,
        max_alerts_per_10k=max_alerts_10k,
    )
    default_policy = evaluate_policy(
        val_df["Class"],
        val_df["risk_score"],
        threshold=DEFAULT_THRESHOLD,
        loss_per_missed_fraud=loss_per_missed,
        cost_per_review=cost_per_review,
        max_alerts_per_10k=max_alerts_10k,
    )
    policies = compare_policies(
        val_df["Class"],
        val_df["risk_score"],
        loss_per_missed_fraud=loss_per_missed,
        cost_per_review=cost_per_review,
        max_alerts_per_10k=max_alerts_10k,
    )

    split_label = "Synthetic Validation Demo" if is_demo else "Validation Split (56,746 txns)"
    st.caption(
        f"Active View: {split_label} | Active Threshold: {active_threshold:.2f} | "
        f"Frozen Test Threshold: {frozen_threshold:.2f} | "
        "Counts are measured model outputs; EUR figures are hypothetical financial simulations."
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        tp_val = active_policy["tp"]
        tot_fraud = active_policy["total_fraud"]
        render_kpi_card(
            "Fraud Detection Rate",
            f"{active_policy['recall'] * 100:.1f}%",
            f"{tp_val} detected of {tot_fraud} benchmark fraud cases",
        )
    with kpi2:
        cap_label = "Within capacity" if active_policy["within_capacity"] else "Exceeds capacity"
        render_kpi_card(
            "Transactions Requiring Review",
            f"{active_policy['review_workload']:,}",
            f"{active_policy['alerts_per_10000']:.1f} per 10k txns ({cap_label})",
        )
    with kpi3:
        render_kpi_card(
            "Missed Fraud Cases",
            f"{active_policy['fn']}",
            f"Simulated loss: EUR {active_policy['missed_fraud_cost_eur']:,.0f}",
        )
    with kpi4:
        rev_cost = active_policy["manual_review_cost_eur"]
        render_kpi_card(
            "Estimated Total Operating Cost",
            f"EUR {active_policy['total_cost_eur']:,.0f}",
            f"Hypothetical EUR simulation (Review: EUR {rev_cost:,.0f})",
        )

    tradeoff_text = describe_policy_tradeoff(active_policy, default_policy)
    st.markdown(f'<div class="fm-callout">{tradeoff_text}</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Section 2: Business Decision Simulator (Validation Only)
    # ------------------------------------------------------------------
    st.markdown(
        '<h2 class="fm-section-heading">2. Business Decision Simulator (Validation Data)</h2>',
        unsafe_allow_html=True,
    )

    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    m_col1.metric("Detected Fraud (TP)", f"{active_policy['tp']}")
    m_col2.metric("False Alerts (FP)", f"{active_policy['fp']:,}")
    m_col3.metric("Precision", f"{active_policy['precision'] * 100:.1f}%")
    m_col4.metric(
        "Manual Review Cost (Sim.)",
        f"EUR {active_policy['manual_review_cost_eur']:,.0f}",
    )
    m_col5.metric(
        "Capacity Status",
        "Within Limit" if active_policy["within_capacity"] else "Over Capacity",
        f"Limit: {active_policy['max_allowed_reviews']:.0f} reviews",
    )

    if not opt_result["feasible"]:
        st.warning(opt_result["message"])

    chart_col, table_col = st.columns([1.25, 1.0])
    with chart_col:
        st.plotly_chart(build_policy_cost_chart(policies), width="stretch", theme=None)

    with table_col:
        st.markdown("**Policy Comparison (Validation Split, Simulated EUR)**")
        policy_rows = [
            {
                "Policy": name,
                "Thr": round(p["threshold"], 2),
                "Recall": f"{p['recall'] * 100:.1f}%",
                "Reviews": p["review_workload"],
                "Total (EUR)": int(round(p["total_cost_eur"])),
                "Cap.": "OK" if p["within_capacity"] else "Over",
            }
            for name, p in policies.items()
        ]
        st.dataframe(pd.DataFrame(policy_rows), hide_index=True, width="stretch")

    render_csv_optimizer_expander(loss_per_missed, cost_per_review, max_alerts_10k)

    # ------------------------------------------------------------------
    # Section 3: Transaction Review Queue & Local SHAP Explanation
    # ------------------------------------------------------------------
    st.markdown(
        '<h2 class="fm-section-heading">3. Transaction Review Queue &amp; Explainability</h2>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Decision support notice: Review recommendations assist human analysts and are not "
        "confirmed fraud labels. Model scores are uncalibrated risk scores, not probabilities."
    )

    top_queue = queue_df.head(50).copy()
    top_queue["Decision"] = np.where(
        top_queue["risk_score"] >= frozen_threshold, "Manual Review", "No Review"
    )
    top_queue["Benchmark"] = np.where(
        top_queue["Class"] == 1, "Fraud (1)", "Legitimate (0)"
    )

    display_queue = top_queue[
        [
            "transaction_id",
            "Amount",
            "risk_score",
            "Decision",
            "Benchmark",
        ]
    ].rename(
        columns={
            "transaction_id": "ID",
            "Amount": "Amount",
            "risk_score": "Score",
        }
    )

    q_col, exp_col = st.columns([1.05, 1.15])
    with q_col:
        st.markdown("**Top Suspicious Test Transactions (Ordered by Risk Score)**")
        st.dataframe(
            display_queue.style.format({"Amount": "{:.2f}", "Score": "{:.4f}"}),
            hide_index=True,
            height=360,
            width="stretch",
        )

    with exp_col:
        selected_id = st.selectbox(
            "Select a transaction to inspect local SHAP explanation",
            options=top_queue["transaction_id"].tolist(),
        )
        selected_row = top_queue.loc[top_queue["transaction_id"] == selected_id].iloc[[0]]
        feature_record = {
            col: float(selected_row.iloc[0][col]) for col in FEATURE_COLUMNS
        }
        pred_result, scoring_source = score_via_api_or_local(model_artifact, feature_record)
        local_exp = compute_local_explanation(
            model_artifact,
            selected_row[FEATURE_COLUMNS],
            top_n=8,
            explainer=explainer,
        )

        d1, d2, d3 = st.columns([0.85, 1.4, 0.85])
        d1.metric("Risk Score", f"{pred_result['risk_score']:.4f}")
        d2.metric(
            "Recommendation",
            "Manual Review" if pred_result["review_decision"] == "manual_review" else "No Review",
        )
        d3.metric("Amount (Units)", f"{float(selected_row.iloc[0]['Amount']):.2f}")

        st.plotly_chart(build_local_shap_chart(local_exp), width="stretch", theme=None)
        st.caption(
            f"Scoring source: {scoring_source}. Base log-odds: {local_exp['base_value']:.4f}. "
            f"{local_exp['scale_description']} "
            "Features V1-V28 are anonymized PCA components without real-world semantic labels."
        )

    # ------------------------------------------------------------------
    # Section 4: Model Performance (Frozen Test Benchmark)
    # ------------------------------------------------------------------
    st.markdown(
        '<h2 class="fm-section-heading">4. Frozen Test Performance &amp; Global Importance</h2>',
        unsafe_allow_html=True,
    )
    test_opt = summary["test_metrics_optimized"]
    test_def = summary["test_metrics_default"]
    st.caption(
        f"Selected Model: {summary['selected_model_label']} | "
        f"Frozen Threshold (selected on validation): {frozen_threshold:.2f} | "
        f"Test Split: {test_opt['total_transactions']:,} transactions "
        f"({test_opt['total_fraud']} benchmark fraud cases)"
    )

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Average Precision", f"{test_opt['average_precision']:.4f}")
    p2.metric("ROC-AUC", f"{test_opt['roc_auc']:.4f}")
    p3.metric("Test Recall", f"{test_opt['recall'] * 100:.1f}%")
    p4.metric("Test Precision", f"{test_opt['precision'] * 100:.1f}%")
    p5.metric("Test F1 Score", f"{test_opt['f1']:.4f}")

    cm_col, gi_col = st.columns([0.9, 1.3])
    with cm_col:
        st.markdown("**Frozen Test Confusion Matrix**")
        cm_df = pd.DataFrame(
            [
                {
                    "Outcome": "Fraud (1)",
                    "Flagged": test_opt["tp"],
                    "Unflagged": test_opt["fn"],
                },
                {
                    "Outcome": "Legitimate (0)",
                    "Flagged": test_opt["fp"],
                    "Unflagged": test_opt["tn"],
                },
            ]
        )
        st.dataframe(cm_df, hide_index=True, width="stretch")
        st.markdown(
            f"Frozen threshold ({frozen_threshold:.2f}) flags **{test_opt['review_workload']}** "
            f"transactions ({test_opt['alerts_per_10000']:.2f} per 10k) for a simulated cost of "
            f"**EUR {test_opt['total_cost_eur']:,.0f}** "
            f"(vs **EUR {test_def['total_cost_eur']:,.0f}** at default 0.50 and "
            f"**EUR {summary.get('test_metrics_no_alert', {}).get('total_cost_eur', 0):,.0f}** "
            "with no alerts)."
        )

    with gi_col:
        st.plotly_chart(
            build_global_importance_chart(summary.get("global_importance", [])),
            width="stretch",
            theme=None,
        )

    with st.expander("Technical Details, Validation Model Comparison, and Limitations"):
        val_comp = summary.get("validation_comparison", {})
        if val_comp:
            st.markdown("**Validation Model Comparison (Untouched Test Split Excluded)**")
            comp_rows = []
            for key in ["logistic_regression", "xgboost_selected"]:
                item = val_comp.get(key)
                if not item:
                    continue
                regimes = [
                    ("Default (0.50)", "default_metrics"),
                    ("Cost-Optimized", "optimized_metrics"),
                ]
                for regime, m_key in regimes:
                    m = item[m_key]
                    comp_rows.append(
                        {
                            "Model": item["label"],
                            "Policy": regime,
                            "Threshold": round(m["threshold"], 2),
                            "Avg Precision": m["average_precision"],
                            "ROC-AUC": m["roc_auc"],
                            "Recall": f"{m['recall'] * 100:.1f}%",
                            "Precision": f"{m['precision'] * 100:.1f}%",
                            "Reviews": m["review_workload"],
                            "Within Cap.": "Yes" if m["within_capacity"] else "No",
                            "Sim. Cost (EUR)": m["total_cost_eur"],
                        }
                    )
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")
            st.caption(summary.get("model_selection_rationale", ""))

        splits = summary.get("splits", {})
        if splits:
            st.markdown("**Chronological Split & Deduplication Summary**")
            split_rows = [
                {
                    "Split": s["split"].title(),
                    "Rows": f"{s['rows']:,}",
                    "Fraud Cases": s["fraud_count"],
                    "Fraud Rate": f"{s['fraud_rate_pct']:.4f}%",
                    "Time Window (sec)": f"{int(s['time_min_sec']):,} - {int(s['time_max_sec']):,}",
                }
                for s in splits.values()
            ]
            st.dataframe(pd.DataFrame(split_rows), hide_index=True, width="stretch")
            st.caption(summary.get("time_feature_note", ""))

        st.markdown("**Responsible AI & Prototype Limitations**")
        st.markdown(
            "- Educational prototype only; not validated on current production banking data.\n"
            "- Historical anonymized 48-hour dataset (V1-V28 are PCA components); currency of "
            "Amount is unspecified in the source dataset.\n"
            "- EUR cost parameters are hypothetical simulations assuming flagged fraud is caught "
            "in time.\n"
            "- Model risk scores are uncalibrated; SHAP values are log-odds attributions, not "
            "causal proof.\n"
            "- Human review remains essential before taking action on customer transactions."
        )


if __name__ == "__main__":
    main()
