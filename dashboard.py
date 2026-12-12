"""Single-page Streamlit decision support dashboard for FraudMagnify."""

from __future__ import annotations

import os
from pathlib import Path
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

BRAND = {
    "burgundy": "#4F171A",
    "deep_wine": "#361213",
    "ivory": "#ECE8E7",
    "stone": "#D5D2CF",
    "taupe": "#A9A19C",
    "espresso": "#1C0908",
}

CHART = {
    "surface": "#FAF9F7",
    "petrol_blue": "#376F85",
    "muted_teal": "#318579",
    "terracotta": "#BE624D",
    "ochre": "#C49A45",
    "slate_blue": "#687B9E",
    "sage_green": "#829B85",
}

PLOT_CONFIG = {"displayModeBar": False}
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
API_BASE_URL = os.environ.get("FRAUDMAGNIFY_API_URL", "http://127.0.0.1:8003")
GITHUB_REPO_URL = "https://github.com/Mirasadeghi/fraudmagnify"


def resolve_dashboard_mode(
    model_path: Path = DEFAULT_MODEL_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> tuple[str, list[str]]:
    """Determine whether to load real artifacts, standalone demo mode, or report partial state."""
    paths = [model_path, summary_path, predictions_path]
    missing = [p.name for p in paths if not p.is_file()]
    if not missing:
        return "real", []
    if len(missing) == len(paths):
        return "demo", missing
    return "incomplete", missing


def inject_minimal_styles() -> None:
    """Apply restrained typographic and layout refinements on top of config.toml."""
    st.html(
        f"""
        <style>
        .fm-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.25rem;
            padding: 0.15rem 0 0.65rem 0.85rem;
            border-left: 4px solid {BRAND["burgundy"]};
            border-bottom: 1px solid {BRAND["taupe"]};
            margin-bottom: 0.75rem;
            flex-wrap: wrap;
        }}
        .fm-brand-row {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            flex-wrap: wrap;
        }}
        .fm-brand-name {{
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: {BRAND["deep_wine"]};
            line-height: 1.1;
            margin: 0;
        }}
        .fm-demo-tag {{
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            color: {BRAND["burgundy"]};
            background-color: {BRAND["stone"]};
            border: 1px solid {BRAND["taupe"]};
            border-radius: 6px;
            padding: 0.16rem 0.55rem;
            line-height: 1.3;
        }}
        .fm-demo-notice {{
            font-size: 0.88rem;
            color: {BRAND["espresso"]};
            background-color: {CHART["surface"]};
            border: 1px solid {BRAND["stone"]};
            border-left: 3px solid {BRAND["taupe"]};
            border-radius: 6px;
            padding: 0.55rem 0.85rem;
            margin: 0 0 0.75rem 0;
            line-height: 1.45;
        }}
        .fm-demo-notice a {{
            color: {BRAND["burgundy"]};
            font-weight: 600;
            text-decoration: underline;
        }}
        .fm-brand-sub {{
            font-size: 0.93rem;
            font-weight: 600;
            color: {BRAND["burgundy"]};
            margin: 0.1rem 0 0.15rem 0;
        }}
        .fm-brand-desc {{
            font-size: 0.9rem;
            color: {BRAND["espresso"]};
            margin: 0;
        }}
        .fm-scope {{
            font-size: 0.84rem;
            color: {BRAND["espresso"]};
            background-color: {CHART["surface"]};
            border: 1px solid {BRAND["taupe"]};
            border-radius: 6px;
            padding: 0.4rem 0.7rem;
            font-variant-numeric: tabular-nums;
            line-height: 1.35;
        }}
        .fm-focal {{
            background-color: {CHART["surface"]};
            border: 1px solid {BRAND["stone"]};
            border-left: 4px solid {BRAND["burgundy"]};
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            height: 100%;
        }}
        .fm-focal-label {{
            font-size: 0.86rem;
            font-weight: 600;
            color: {BRAND["espresso"]};
            margin-bottom: 0.2rem;
        }}
        .fm-focal-value {{
            font-size: 2.1rem;
            font-weight: 700;
            color: {BRAND["burgundy"]};
            letter-spacing: -0.02em;
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
        }}
        .fm-focal-delta {{
            font-size: 0.9rem;
            font-weight: 600;
            margin-top: 0.3rem;
            font-variant-numeric: tabular-nums;
        }}
        .fm-focal-meta {{
            font-size: 0.83rem;
            color: {BRAND["espresso"]};
            margin-top: 0.25rem;
            font-variant-numeric: tabular-nums;
        }}
        .fm-stat {{
            border-top: 2px solid {BRAND["stone"]};
            padding: 0.55rem 0.2rem 0.15rem 0.2rem;
        }}
        .fm-stat-label {{
            font-size: 0.85rem;
            font-weight: 500;
            color: {BRAND["espresso"]};
            margin-bottom: 0.15rem;
        }}
        .fm-stat-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {BRAND["deep_wine"]};
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .fm-stat-note {{
            font-size: 0.82rem;
            color: {BRAND["espresso"]};
            margin-top: 0.2rem;
            font-variant-numeric: tabular-nums;
        }}
        .fm-insight {{
            font-size: 0.9rem;
            color: {BRAND["espresso"]};
            background-color: {CHART["surface"]};
            border: 1px solid {BRAND["stone"]};
            border-radius: 8px;
            padding: 0.55rem 0.9rem;
            margin: 0.55rem 0 0.15rem 0;
            line-height: 1.4;
        }}
        .fm-ref-strip {{
            font-size: 0.86rem;
            color: {BRAND["espresso"]};
            background-color: {CHART["surface"]};
            border-left: 3px solid {CHART["slate_blue"]};
            padding: 0.45rem 0.75rem;
            border-radius: 6px;
            margin: 0.3rem 0 0.65rem 0;
            font-variant-numeric: tabular-nums;
        }}
        .fm-section-title {{
            font-size: 1.24rem;
            font-weight: 600;
            color: {BRAND["deep_wine"]};
            margin: 0.95rem 0 0.15rem 0;
            letter-spacing: -0.01em;
        }}
        .fm-section-sub {{
            font-size: 0.88rem;
            color: {BRAND["espresso"]};
            margin: 0 0 0.55rem 0;
        }}
        </style>
        """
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


def render_section_header(title: str, subtitle: str) -> None:
    """Render a clean sentence-case section heading with concise context."""
    st.html(
        f'<div class="fm-section-title">{title}</div>'
        f'<p class="fm-section-sub">{subtitle}</p>'
    )


def render_supporting_stat(label: str, value: str, note: str) -> None:
    """Render a quiet typographic supporting KPI without a heavy box."""
    st.html(
        f"""
        <div class="fm-stat">
            <div class="fm-stat-label">{label}</div>
            <div class="fm-stat-value">{value}</div>
            <div class="fm-stat-note">{note}</div>
        </div>
        """
    )


def build_policy_cost_chart(
    policies: dict[str, dict[str, Any]],
    active_threshold: float,
) -> go.Figure:
    """Create a horizontal stacked bar chart comparing the four active decision policies."""
    display_order = [
        "Cost-Optimized",
        "High-Sensitivity",
        "Low-Alert-Volume",
        "Default (0.50)",
    ]
    label_map = {
        "Cost-Optimized": "Cost-optimized (Recommended)",
        "High-Sensitivity": "High-sensitivity",
        "Low-Alert-Volume": "Low-alert volume",
        "Default (0.50)": "Default (0.50)",
    }

    ordered_keys = [k for k in reversed(display_order) if k in policies]
    y_labels: list[str] = []
    missed_vals: list[float] = []
    review_vals: list[float] = []
    totals: list[float] = []
    hovers: list[str] = []
    missed_borders: list[str] = []
    missed_widths: list[float] = []
    review_borders: list[str] = []
    review_widths: list[float] = []

    for key in ordered_keys:
        p = policies[key]
        is_opt = key == "Cost-Optimized"
        cap_note = "" if p["within_capacity"] else " [Over cap.]"
        active_note = " *Active" if abs(p["threshold"] - active_threshold) < 1e-6 else ""
        y_labels.append(f"{label_map[key]}{active_note}{cap_note}")
        missed_vals.append(p["missed_fraud_cost_eur"])
        review_vals.append(p["manual_review_cost_eur"])
        totals.append(p["total_cost_eur"])

        outline = BRAND["burgundy"] if is_opt else CHART["surface"]
        width = 2.0 if is_opt else 0.8
        missed_borders.append(outline)
        missed_widths.append(width)
        review_borders.append(outline)
        review_widths.append(width)

        hovers.append(
            f"<b>{label_map[key]}</b><br>"
            f"Threshold: {p['threshold']:g}<br>"
            f"Fraud caught: {p['tp']} / {p['total_fraud']} ({p['recall'] * 100:.1f}%)<br>"
            f"Manual reviews: {p['review_workload']:,} ({p['alerts_per_10000']:.1f} / 10k)<br>"
            f"Missed fraud cost: EUR {p['missed_fraud_cost_eur']:,.0f}<br>"
            f"Manual review cost: EUR {p['manual_review_cost_eur']:,.0f}<br>"
            f"Total simulated cost: EUR {p['total_cost_eur']:,.0f}"
        )

    max_total = max(totals) if totals else 1000.0
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Missed fraud cost (EUR)",
            y=y_labels,
            x=missed_vals,
            orientation="h",
            marker=dict(
                color=CHART["terracotta"],
                line=dict(color=missed_borders, width=missed_widths),
            ),
            hovertext=hovers,
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Manual review cost (EUR)",
            y=y_labels,
            x=review_vals,
            orientation="h",
            marker=dict(
                color=CHART["petrol_blue"],
                pattern=dict(
                    shape="/",
                    bgcolor=CHART["petrol_blue"],
                    fgcolor=CHART["surface"],
                    solidity=0.22,
                ),
                line=dict(color=review_borders, width=review_widths),
            ),
            text=[f"  EUR {tot:,.0f}" for tot in totals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=BRAND["espresso"], size=13),
            hovertext=hovers,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        barmode="stack",
        title=dict(
            text="Simulated operating cost by policy (validation split)",
            font=dict(color=BRAND["deep_wine"], size=15),
            x=0.0,
            y=0.96,
        ),
        paper_bgcolor=CHART["surface"],
        plot_bgcolor=CHART["surface"],
        font=dict(color=BRAND["espresso"], size=13),
        xaxis=dict(
            title=dict(
                text="Simulated cost (EUR)",
                font=dict(color=BRAND["espresso"], size=12),
                standoff=8,
            ),
            tickfont=dict(color=BRAND["espresso"], size=12),
            tickangle=0,
            nticks=5,
            gridcolor=BRAND["stone"],
            range=[0, max_total * 1.32],
            tickprefix="EUR ",
            separatethousands=True,
            zeroline=True,
            zerolinecolor=BRAND["taupe"],
            automargin=True,
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color=BRAND["espresso"], size=12),
            ticksuffix="  ",
            showgrid=False,
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(color=BRAND["espresso"], size=12),
        ),
        margin=dict(l=12, r=44, t=70, b=42),
        height=268,
    )
    return fig


def build_local_shap_chart(explanation: dict[str, Any]) -> go.Figure:
    """Build a diverging horizontal bar chart of local SHAP log-odds contributions."""
    contribs = list(reversed(explanation["contributions"]))
    labels = [f"{c['feature']} ({c['feature_value']:.2f})" for c in contribs]
    values = [c["shap_value"] for c in contribs]
    directions = [c["direction"] for c in contribs]

    pos_x = [v if v >= 0 else 0.0 for v in values]
    neg_x = [v if v < 0 else 0.0 for v in values]
    pos_text = [f" {v:+.2f}" if v >= 0 else "" for v in values]
    neg_text = [f"{v:+.2f} " if v < 0 else "" for v in values]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Increases risk score (+)",
            y=labels,
            x=pos_x,
            orientation="h",
            marker=dict(color=CHART["terracotta"]),
            text=pos_text,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=BRAND["espresso"], size=12),
            customdata=directions,
            hovertemplate="%{y}<br>%{customdata}<br>SHAP log-odds: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Decreases risk score (-)",
            y=labels,
            x=neg_x,
            orientation="h",
            marker=dict(
                color=CHART["muted_teal"],
                pattern=dict(
                    shape="/",
                    bgcolor=CHART["muted_teal"],
                    fgcolor=CHART["surface"],
                    solidity=0.22,
                ),
            ),
            text=neg_text,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=BRAND["espresso"], size=12),
            customdata=directions,
            hovertemplate="%{y}<br>%{customdata}<br>SHAP log-odds: %{x:+.4f}<extra></extra>",
        )
    )

    fig.add_vline(x=0.0, line_width=1.6, line_color=BRAND["espresso"])
    max_abs = max((abs(v) for v in values), default=0.5)
    pad = max(max_abs * 0.32, 0.35)

    fig.update_layout(
        barmode="relative",
        title=dict(
            text="Why was this transaction flagged?",
            font=dict(color=BRAND["deep_wine"], size=15),
            x=0.0,
            y=0.96,
        ),
        paper_bgcolor=CHART["surface"],
        plot_bgcolor=CHART["surface"],
        font=dict(color=BRAND["espresso"], size=13),
        xaxis=dict(
            title=dict(
                text="SHAP contribution (log-odds)",
                font=dict(color=BRAND["espresso"], size=13),
                standoff=8,
            ),
            tickfont=dict(color=BRAND["espresso"], size=12),
            gridcolor=BRAND["stone"],
            range=[-max_abs - pad, max_abs + pad],
            zeroline=False,
            automargin=True,
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color=BRAND["espresso"], size=12),
            ticksuffix="  ",
            showgrid=False,
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(color=BRAND["espresso"], size=12),
        ),
        margin=dict(l=12, r=32, t=86, b=46),
        height=355,
    )
    return fig


def build_validation_vs_test_chart(
    val_default_cost: float,
    val_opt_cost: float,
    test_default_cost: float,
    test_opt_cost: float,
    frozen_threshold: float,
) -> tuple[go.Figure, float, float]:
    """Build grouped comparison of validation vs frozen test simulated costs."""
    val_pct = (
        ((val_opt_cost - val_default_cost) / val_default_cost * 100.0) if val_default_cost else 0.0
    )
    test_pct = (
        ((test_opt_cost - test_default_cost) / test_default_cost * 100.0)
        if test_default_cost
        else 0.0
    )

    splits = ["Validation split (tuned)", "Frozen test split (unseen)"]
    default_vals = [val_default_cost, test_default_cost]
    opt_vals = [val_opt_cost, test_opt_cost]
    opt_labels = [
        f"EUR {val_opt_cost:,.0f} ({val_pct:+.1f}%)",
        f"EUR {test_opt_cost:,.0f} ({test_pct:+.1f}%)",
    ]
    def_labels = [f"EUR {v:,.0f}" for v in default_vals]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Default policy (0.50)",
            x=splits,
            y=default_vals,
            marker=dict(color=CHART["slate_blue"]),
            text=def_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=BRAND["espresso"], size=13),
            hovertemplate="%{x}<br>Default (0.50): EUR %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"Validation-selected policy ({frozen_threshold:g})",
            x=splits,
            y=opt_vals,
            marker=dict(
                color=BRAND["burgundy"],
                pattern=dict(
                    shape="/",
                    bgcolor=BRAND["burgundy"],
                    fgcolor=CHART["surface"],
                    solidity=0.18,
                ),
            ),
            text=opt_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=BRAND["burgundy"], size=13),
            hovertemplate="%{x}<br>Selected policy: EUR %{y:,.0f}<extra></extra>",
        )
    )

    max_y = max(default_vals + opt_vals)
    fig.update_layout(
        barmode="group",
        bargap=0.3,
        bargroupgap=0.12,
        title=dict(
            text="Validation gains did not carry over to unseen test data",
            font=dict(color=BRAND["deep_wine"], size=15),
            x=0.0,
            y=0.95,
        ),
        paper_bgcolor=CHART["surface"],
        plot_bgcolor=CHART["surface"],
        font=dict(color=BRAND["espresso"], size=13),
        xaxis=dict(
            title="",
            tickfont=dict(color=BRAND["espresso"], size=13),
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="Simulated cost (EUR)",
                font=dict(color=BRAND["espresso"], size=12),
                standoff=16,
            ),
            tickfont=dict(color=BRAND["espresso"], size=12),
            gridcolor=BRAND["stone"],
            range=[0, max_y * 1.26],
            tickprefix="EUR ",
            separatethousands=True,
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(color=BRAND["espresso"], size=12),
        ),
        margin=dict(l=24, r=24, t=82, b=38),
        height=330,
    )
    return fig, val_pct, test_pct


def build_confusion_matrix_chart(test_opt: dict[str, Any]) -> go.Figure:
    """Build a restrained sequential heatmap with explicit numeric and semantic labels."""
    tp = int(test_opt["tp"])
    fn = int(test_opt["fn"])
    fp = int(test_opt["fp"])
    tn = int(test_opt["tn"])

    # Log-scaled intensity keeps extreme class imbalance readable while labels carry exact counts.
    z_intensity = np.log1p(np.array([[tp, fn], [fp, tn]], dtype=float))
    cell_text = [
        [f"True pos.<br><b>{tp:,}</b>", f"Missed<br><b>{fn:,}</b>"],
        [f"False alert<br><b>{fp:,}</b>", f"True neg.<br><b>{tn:,}</b>"],
    ]

    fig = go.Figure(
        go.Heatmap(
            z=z_intensity,
            x=["Flagged", "Not flagged"],
            y=["Fraud (1)", "Legitimate (0)"],
            text=cell_text,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorscale=[
                [0.0, CHART["surface"]],
                [0.5, "#C7DCE2"],
                [1.0, CHART["petrol_blue"]],
            ],
            showscale=False,
            hovertemplate="Actual: %{y}<br>Decision: %{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Frozen test confusion matrix",
            font=dict(color=BRAND["deep_wine"], size=15),
            x=0.0,
        ),
        paper_bgcolor=CHART["surface"],
        plot_bgcolor=CHART["surface"],
        font=dict(color=BRAND["espresso"], size=12),
        xaxis=dict(side="bottom", tickfont=dict(color=BRAND["espresso"], size=12), automargin=True),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(color=BRAND["espresso"], size=12),
            ticksuffix=" ",
            automargin=True,
        ),
        margin=dict(l=12, r=12, t=48, b=36),
        height=300,
    )
    return fig


def build_global_importance_chart(global_importance: list[dict[str, Any]]) -> go.Figure:
    """Build a horizontal bar chart of top global mean |SHAP| drivers."""
    top_items = list(reversed(global_importance[:8]))
    features = [item["feature"] for item in top_items]
    values = [item["mean_abs_shap"] for item in top_items]
    max_val = max(values) if values else 1.0
    colors = [
        BRAND["burgundy"] if v == max_val else CHART["petrol_blue"] for v in values
    ]

    fig = go.Figure(
        go.Bar(
            y=features,
            x=values,
            orientation="h",
            marker=dict(color=colors),
            text=[f" {v:.3f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=BRAND["espresso"], size=12),
            hovertemplate="Feature: %{y}<br>Mean |SHAP| (log-odds): %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Top global feature drivers (mean |SHAP|)",
            font=dict(color=BRAND["deep_wine"], size=15),
            x=0.0,
        ),
        paper_bgcolor=CHART["surface"],
        plot_bgcolor=CHART["surface"],
        font=dict(color=BRAND["espresso"], size=13),
        xaxis=dict(
            title=dict(text="Mean |SHAP| (log-odds)", font=dict(color=BRAND["espresso"], size=13)),
            tickfont=dict(color=BRAND["espresso"], size=12),
            gridcolor=BRAND["stone"],
            range=[0, max_val * 1.24],
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color=BRAND["espresso"], size=12),
            showgrid=False,
            automargin=True,
        ),
        margin=dict(l=12, r=24, t=48, b=44),
        height=300,
    )
    return fig


def score_via_api_or_local(
    model_artifact: dict[str, Any],
    record: dict[str, float],
) -> tuple[dict[str, Any], str, bool]:
    """Score one transaction via FastAPI if running, falling back to model.py."""
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.post(f"{API_BASE_URL}/predict", json=record)
            if resp.status_code == 200:
                return resp.json(), "FastAPI service (POST /predict)", True
    except httpx.HTTPError:
        pass
    return (
        predict_transaction(model_artifact, record),
        "Local model.py scoring (FastAPI service not running)",
        False,
    )


def render_csv_optimizer_expander(
    loss_per_missed_fraud: float,
    cost_per_review: float,
    max_alerts_per_10k: float,
) -> None:
    """Optional reusable CSV optimizer for user-supplied binary labels and scores."""
    with st.expander("Test policy optimizer with your own CSV"):
        st.caption(
            "Upload a CSV file (max 2 MB) with columns 'y_true' (0 or 1) and 'score' "
            "(finite values in [0, 1]) to evaluate FraudMagnify's threshold optimizer."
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

        if not {"y_true", "score"}.issubset(set(user_df.columns)):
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
                f"Recommended threshold: {opt['selected_threshold']:g} | "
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
                "Recall": p["recall"],
                "Precision": p["precision"],
                "Reviews": p["review_workload"],
                "Total cost (EUR)": p["total_cost_eur"],
                "Capacity": "Within limit" if p["within_capacity"] else "Over capacity",
            }
            for name, p in policies.items()
        ]
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            alt="Policy comparison results for uploaded CSV scores",
            column_config={
                "Recall": st.column_config.NumberColumn("Recall", format="percent"),
                "Precision": st.column_config.NumberColumn("Precision", format="percent"),
                "Reviews": st.column_config.NumberColumn("Reviews", format="%d"),
                "Total cost (EUR)": st.column_config.NumberColumn(
                    "Total cost (EUR)", format="EUR %.0f"
                ),
            },
        )


def main() -> None:
    st.set_page_config(
        page_title="FraudMagnify | Fraud detection and cost intelligence",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_minimal_styles()

    mode, missing_files = resolve_dashboard_mode(
        DEFAULT_MODEL_PATH, DEFAULT_SUMMARY_PATH, DEFAULT_PREDICTIONS_PATH
    )
    if mode == "incomplete":
        st.error(
            "Incomplete local artifacts in 'artifacts/'. Missing: "
            f"{', '.join(missing_files)}. Run `python train.py` to regenerate all artifacts."
        )
        st.stop()

    try:
        if mode == "real":
            model_artifact, explainer = load_cached_model_and_explainer()
            summary, predictions = load_cached_eval_and_predictions()
            is_demo = bool(summary.get("is_synthetic_demo", False))
        else:
            model_artifact, explainer, summary, predictions = load_cached_synthetic_bundle()
            is_demo = True
    except Exception as exc:
        st.error(f"Failed to load dashboard data: {exc}")
        st.stop()

    val_df = predictions["validation"]
    queue_df = predictions["review_queue"]
    frozen_threshold = float(summary["operating_threshold"])
    demo_suffix = " (synthetic demo)" if is_demo else ""

    if "sim_threshold" not in st.session_state:
        st.session_state["sim_threshold"] = frozen_threshold

    # Compact product header (always first visible content)
    demo_badge_html = '<span class="fm-demo-tag">Public demo</span>' if is_demo else ""
    scope_text = (
        f"<strong>Synthetic fixtures ({len(val_df):,} txns)</strong><br>"
        f"Demo threshold: {frozen_threshold:g} | Not historical ULB data"
        if is_demo
        else f"<strong>Validation split ({len(val_df):,} txns)</strong><br>"
        f"Frozen test threshold: {frozen_threshold:g} | Simulated EUR assumptions"
    )
    st.html(
        f"""
        <div class="fm-top">
            <div>
                <div class="fm-brand-row">
                    <span class="fm-brand-name">FraudMagnify</span>
                    {demo_badge_html}
                </div>
                <div class="fm-brand-sub">Fraud detection and cost intelligence</div>
                <p class="fm-brand-desc">
                    Compare fraud detection policies by financial cost and review workload.
                </p>
            </div>
            <div class="fm-scope">{scope_text}</div>
        </div>
        """
    )

    if is_demo:
        st.html(
            f"""
            <div class="fm-demo-notice">
                Explore the simulator using synthetic transaction data. Historical benchmark
                results are available on
                <a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub</a>.
                This public demo uses in-memory synthetic fixtures rather than the historical
                ULB dataset or the trained fraud model.
            </div>
            """
        )

    # Read current simulator assumptions (default values on first run)
    loss_val = float(st.session_state.get("loss_per_missed", DEFAULT_LOSS_PER_MISSED_FRAUD))
    rev_val = float(st.session_state.get("cost_per_review", DEFAULT_COST_PER_REVIEW))
    cap_val = float(st.session_state.get("max_alerts_10k", DEFAULT_MAX_ALERTS_PER_10K))
    active_threshold = float(st.session_state["sim_threshold"])

    active_policy = evaluate_policy(
        val_df["Class"],
        val_df["risk_score"],
        threshold=active_threshold,
        loss_per_missed_fraud=loss_val,
        cost_per_review=rev_val,
        max_alerts_per_10k=cap_val,
    )
    default_policy = evaluate_policy(
        val_df["Class"],
        val_df["risk_score"],
        threshold=DEFAULT_THRESHOLD,
        loss_per_missed_fraud=loss_val,
        cost_per_review=rev_val,
        max_alerts_per_10k=cap_val,
    )
    opt_result = optimize_threshold(
        val_df["Class"],
        val_df["risk_score"],
        loss_per_missed_fraud=loss_val,
        cost_per_review=rev_val,
        max_alerts_per_10k=cap_val,
    )
    policies = compare_policies(
        val_df["Class"],
        val_df["risk_score"],
        loss_per_missed_fraud=loss_val,
        cost_per_review=rev_val,
        max_alerts_per_10k=cap_val,
    )

    # ------------------------------------------------------------------
    # Business overview
    # ------------------------------------------------------------------
    split_phrase = (
        "synthetic validation fixtures" if is_demo else "the chronological validation split"
    )
    render_section_header(
        f"Business overview{demo_suffix}",
        (
            f"Active threshold {active_threshold:g} on {split_phrase}. "
            "Detection counts are measured; EUR amounts are hypothetical assumptions."
        ),
    )

    cost_diff = active_policy["total_cost_eur"] - default_policy["total_cost_eur"]
    pct_diff = (
        (cost_diff / default_policy["total_cost_eur"] * 100.0)
        if default_policy["total_cost_eur"] > 0
        else 0.0
    )
    if cost_diff < 0:
        delta_color = CHART["muted_teal"]
        delta_str = f"EUR {abs(cost_diff):,.0f} lower ({pct_diff:+.1f}%) vs default 0.50 policy"
    elif cost_diff > 0:
        delta_color = CHART["terracotta"]
        delta_str = f"EUR {cost_diff:,.0f} higher ({pct_diff:+.1f}%) vs default 0.50 policy"
    else:
        delta_color = BRAND["espresso"]
        delta_str = "Matches default 0.50 policy cost"

    focal_col, stats_col = st.columns([1.25, 2.25], gap="large")
    with focal_col:
        st.html(
            f"""
            <div class="fm-focal">
                <div class="fm-focal-label">Estimated total operating cost (simulated)</div>
                <div class="fm-focal-value">EUR {active_policy["total_cost_eur"]:,.0f}</div>
                <div class="fm-focal-delta" style="color: {delta_color};">{delta_str}</div>
                <div class="fm-focal-meta">
                    Missed fraud: EUR {active_policy["missed_fraud_cost_eur"]:,.0f} |
                    Manual review: EUR {active_policy["manual_review_cost_eur"]:,.0f}
                </div>
            </div>
            """
        )

    with stats_col:
        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            render_supporting_stat(
                "Fraud detection rate",
                f"{active_policy['recall'] * 100:.1f}%",
                f"{active_policy['tp']} of {active_policy['total_fraud']} benchmark cases caught",
            )
        with s2:
            over_cap = active_policy["review_workload"] - active_policy["max_allowed_reviews"]
            cap_status = (
                f"Within cap (max {active_policy['max_allowed_reviews']:,})"
                if active_policy["within_capacity"]
                else f"Over cap by {over_cap:,}"
            )
            render_supporting_stat(
                "Manual review workload",
                f"{active_policy['review_workload']:,}",
                f"{active_policy['alerts_per_10000']:.1f} per 10k txns | {cap_status}",
            )
        with s3:
            prec_pct = active_policy["precision"] * 100
            render_supporting_stat(
                "Missed fraud cases",
                f"{active_policy['fn']}",
                f"Precision: {prec_pct:.1f}% ({active_policy['fp']:,} false alerts)",
            )

    tradeoff_text = describe_policy_tradeoff(active_policy, default_policy)
    st.html(f'<div class="fm-insight">{tradeoff_text}</div>')

    # ------------------------------------------------------------------
    # Explore your fraud strategy (Validation simulator)
    # ------------------------------------------------------------------
    render_section_header(
        f"Explore your fraud strategy{demo_suffix}",
        (
            "Adjust cost and capacity assumptions on validation data. "
            "Frozen test results below remain fixed."
        ),
    )

    def _apply_optimal_threshold() -> None:
        if opt_result["feasible"] and opt_result["selected_threshold"] is not None:
            st.session_state["sim_threshold"] = float(opt_result["selected_threshold"])

    ctrl_col, viz_col = st.columns([1.0, 2.05], gap="large")
    with ctrl_col:
        with st.container(border=True):
            st.markdown("**Policy assumptions**")
            st.number_input(
                "Cost per missed fraud (EUR)",
                min_value=0.0,
                max_value=50000.0,
                value=DEFAULT_LOSS_PER_MISSED_FRAUD,
                step=50.0,
                key="loss_per_missed",
                help="Hypothetical average loss for each unflagged fraudulent transaction.",
            )
            st.number_input(
                "Cost per manual review (EUR)",
                min_value=0.0,
                max_value=1000.0,
                value=DEFAULT_COST_PER_REVIEW,
                step=1.0,
                key="cost_per_review",
                help="Hypothetical analyst cost applied to every flagged alert (TP + FP).",
            )
            st.number_input(
                "Max review capacity (alerts per 10,000)",
                min_value=1.0,
                max_value=10000.0,
                value=DEFAULT_MAX_ALERTS_PER_10K,
                step=10.0,
                key="max_alerts_10k",
                help="Hard upper bound on manual reviews per 10,000 transactions.",
            )
            st.slider(
                "Decision threshold",
                min_value=0.00,
                max_value=1.00,
                step=0.01,
                key="sim_threshold",
            )
            btn_label = (
                f"Apply recommended ({opt_result['selected_threshold']:g})"
                if opt_result["feasible"]
                else "No feasible threshold"
            )
            st.button(
                btn_label,
                type="primary",
                on_click=_apply_optimal_threshold,
                disabled=not opt_result["feasible"],
                width="stretch",
            )
            if active_policy["within_capacity"]:
                st.caption(
                    f"Capacity check: {active_policy['review_workload']:,} of "
                    f"{active_policy['max_allowed_reviews']:,} max reviews."
                )
            else:
                over_by = active_policy["review_workload"] - active_policy["max_allowed_reviews"]
                st.html(
                    f'<div style="border-left: 3px solid {CHART["ochre"]}; '
                    f'background-color: {CHART["surface"]}; padding: 0.45rem 0.65rem; '
                    f'font-size: 0.85rem; margin-top: 0.4rem;">'
                    f'<strong>Capacity exceeded:</strong> {over_by:,} alerts above the '
                    f'{active_policy["max_allowed_reviews"]:,} hard limit.</div>'
                )

    with viz_col:
        st.plotly_chart(
            build_policy_cost_chart(policies, active_threshold),
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt=(
                "Horizontal stacked bar chart comparing simulated missed fraud cost and "
                "manual review cost across four validation policies"
            ),
        )
        no_alert_p = policies["No-Alert Baseline"]
        st.html(
            f'<div class="fm-ref-strip">'
            f'<strong>No-alert baseline (0 reviews):</strong> '
            f'EUR {no_alert_p["total_cost_eur"]:,.0f} simulated loss '
            f'({no_alert_p["fn"]} missed fraud cases). Shown separately so the four active '
            f'policies remain readable on a zero-based scale.</div>'
        )

        policy_rows = [
            {
                "Policy": name,
                "Threshold": round(p["threshold"], 4),
                "Recall": p["recall"],
                "Precision": p["precision"],
                "Reviews": p["review_workload"],
                "Total cost": p["total_cost_eur"],
                "Capacity": "Within limit" if p["within_capacity"] else "Over cap.",
            }
            for name, p in policies.items()
        ]
        st.dataframe(
            pd.DataFrame(policy_rows),
            hide_index=True,
            width="stretch",
            alt=(
                "Policy comparison table showing threshold, recall, precision, reviews, "
                "and simulated cost"
            ),
            column_config={
                "Policy": st.column_config.TextColumn("Policy"),
                "Threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
                "Recall": st.column_config.NumberColumn("Recall", format="percent"),
                "Precision": st.column_config.NumberColumn("Precision", format="percent"),
                "Reviews": st.column_config.NumberColumn("Reviews", format="localized"),
                "Total cost": st.column_config.NumberColumn("Total cost", format="EUR %,.0f"),
                "Capacity": st.column_config.TextColumn("Capacity"),
            },
        )

    render_csv_optimizer_expander(loss_val, rev_val, cap_val)

    # ------------------------------------------------------------------
    # Transaction risk analysis
    # ------------------------------------------------------------------
    render_section_header(
        f"Transaction risk analysis{demo_suffix}",
        (
            "Inspect prioritized test transactions and the feature contributions behind each "
            "alert. Recommendations guide human analysts and are not confirmed fraud labels."
        ),
    )

    top_queue = queue_df.head(50).copy()
    top_queue["Recommendation"] = np.where(
        top_queue["risk_score"] >= frozen_threshold, "Manual review", "No review"
    )
    top_queue["Benchmark label"] = np.where(
        top_queue["Class"] == 1, "Fraud (1)", "Legit (0)"
    )

    display_queue = top_queue[
        ["transaction_id", "Amount", "risk_score", "Recommendation", "Benchmark label"]
    ].rename(
        columns={
            "transaction_id": "ID",
            "Amount": "Amount",
            "risk_score": "Score",
        }
    )

    q_col, exp_col = st.columns([1.05, 1.3], gap="large")
    with q_col:
        st.markdown("**Prioritized test review queue**")
        st.dataframe(
            display_queue,
            hide_index=True,
            height=410,
            width="stretch",
            alt="Top 50 test transactions ordered by model risk score with review recommendations",
            column_config={
                "ID": st.column_config.TextColumn("ID"),
                "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
                "Score": st.column_config.NumberColumn("Risk score", format="%.4f"),
                "Recommendation": st.column_config.TextColumn("Action"),
                "Benchmark label": st.column_config.TextColumn("Benchmark"),
            },
        )
        st.caption(
            "Historical benchmark outcomes are shown for evaluation only and are unavailable "
            "when scoring live transactions. Amount currency is unspecified in the source dataset."
        )

    with exp_col:
        selected_id = st.selectbox(
            "Select transaction to inspect",
            options=top_queue["transaction_id"].tolist(),
        )
        selected_row = top_queue.loc[top_queue["transaction_id"] == selected_id].iloc[[0]]
        feature_record = {col: float(selected_row.iloc[0][col]) for col in FEATURE_COLUMNS}
        pred_result, scoring_source, _ = score_via_api_or_local(model_artifact, feature_record)
        local_exp = compute_local_explanation(
            model_artifact,
            selected_row[FEATURE_COLUMNS],
            top_n=8,
            explainer=explainer,
        )

        rec_text = (
            "Manual review" if pred_result["review_decision"] == "manual_review" else "No review"
        )
        bench_text = str(selected_row.iloc[0]["Benchmark label"])
        amt_val = float(selected_row.iloc[0]["Amount"])

        t1, t2, t3 = st.columns(3)
        with t1:
            render_supporting_stat(
                "Model risk score",
                f"{pred_result['risk_score']:.4f}",
                f"Threshold: {pred_result['operating_threshold']:g} (uncalibrated)",
            )
        with t2:
            render_supporting_stat("Recommended action", rec_text, bench_text)
        with t3:
            render_supporting_stat(
                "Transaction amount", f"{amt_val:,.2f}", "Neutral currency units"
            )

        st.plotly_chart(
            build_local_shap_chart(local_exp),
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt=(
                f"Diverging horizontal SHAP chart showing top log-odds feature contributions "
                f"for transaction {selected_id}"
            ),
        )
        feature_note = (
            "Features V1-V28 are synthetic demo values."
            if is_demo
            else "Features V1-V28 are anonymized PCA components without real-world meanings."
        )
        st.caption(
            "Log-odds contributions (not direct probability changes or causal proof). "
            f"{feature_note}"
        )
        with st.expander("Technical explanation details"):
            st.markdown(
                f"- **Selected transaction:** `{selected_id}`\n"
                f"- **Scoring path:** {scoring_source}\n"
                f"- **Model identifier:** `{pred_result['model_id']}`\n"
                f"- **SHAP base log-odds:** `{local_exp['base_value']:.4f}`\n"
                "- **Interpretation:** Risk scores rank suspiciousness relative to training data "
                "and are not calibrated fraud probabilities."
            )

    # ------------------------------------------------------------------
    # Model performance and reliability (Frozen test benchmark)
    # ------------------------------------------------------------------
    test_opt = summary["test_metrics_optimized"]
    test_def = summary["test_metrics_default"]
    test_no_alert = summary["test_metrics_no_alert"]

    render_section_header(
        f"Model performance and reliability{demo_suffix}",
        (
            f"Frozen evaluation for {summary['selected_model_label']} at threshold "
            f"{frozen_threshold:g} on {test_opt['total_transactions']:,} unseen test transactions "
            f"({test_opt['total_fraud']} benchmark fraud cases)."
        ),
    )

    val_comp = summary.get("validation_comparison", {})
    val_selected_entry = val_comp.get("xgboost_selected") or val_comp.get("logistic_regression")
    if val_selected_entry and not is_demo:
        val_def_cost = float(val_selected_entry["default_metrics"]["total_cost_eur"])
        val_opt_cost = float(val_selected_entry["optimized_metrics"]["total_cost_eur"])
        test_def_cost = float(test_def["total_cost_eur"])
        test_opt_cost = float(test_opt["total_cost_eur"])

        rel_fig, val_pct, test_pct = build_validation_vs_test_chart(
            val_def_cost, val_opt_cost, test_def_cost, test_opt_cost, frozen_threshold
        )
        rel_col, note_col = st.columns([1.65, 1.0], gap="large")
        with rel_col:
            st.plotly_chart(
                rel_fig,
                width="stretch",
                theme=None,
                config=PLOT_CONFIG,
                alt=(
                    "Grouped bar chart comparing default and validation-optimized simulated costs "
                    "on validation versus unseen frozen test splits"
                ),
            )
        with note_col:
            extra_fp = test_opt["fp"] - test_def["fp"]
            st.html(
                f"""
                <div class="fm-focal" style="border-left-color: {CHART["slate_blue"]};">
                    <div class="fm-focal-label">Reliability finding</div>
                    <p style="font-size: 0.94rem; margin: 0.35rem 0 0.65rem 0; line-height: 1.5;">
                        The validation-selected policy (threshold {frozen_threshold:g}) did not
                        reduce simulated costs on unseen test data.
                    </p>
                    <div class="fm-focal-meta" style="line-height: 1.55;">
                        <strong>Validation:</strong> EUR {val_def_cost:,.0f} to
                        EUR {val_opt_cost:,.0f} ({val_pct:+.1f}%)<br>
                        <strong>Frozen test:</strong> EUR {test_def_cost:,.0f} to
                        EUR {test_opt_cost:,.0f} ({test_pct:+.1f}%)<br>
                        <strong>Test fraud caught:</strong> {test_opt["tp"]} of
                        {test_opt["total_fraud"]} at both 0.50 and {frozen_threshold:g}
                        ({extra_fp:+d} extra false alerts).
                    </div>
                    <p style="font-size: 0.83rem; margin: 0.65rem 0 0 0; line-height: 1.45;">
                        The threshold remained frozen after test evaluation. With small fraud
                        counts, these differences reflect out-of-sample variability rather than
                        confirmed drift.
                    </p>
                </div>
                """
            )

    # Compact frozen test metrics row
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        render_supporting_stat(
            "Average precision", f"{test_opt['average_precision']:.4f}", "PR ranking"
        )
    with m2:
        render_supporting_stat("ROC-AUC", f"{test_opt['roc_auc']:.4f}", "Overall separation")
    with m3:
        render_supporting_stat(
            "Test recall",
            f"{test_opt['recall'] * 100:.1f}%",
            f"{test_opt['tp']} of {test_opt['total_fraud']}",
        )
    with m4:
        render_supporting_stat(
            "Test precision",
            f"{test_opt['precision'] * 100:.1f}%",
            f"{test_opt['fp']} false alerts",
        )
    with m5:
        render_supporting_stat(
            "Test F1 score", f"{test_opt['f1']:.4f}", f"Threshold {frozen_threshold:g}"
        )
    with m6:
        render_supporting_stat(
            "Test reviews",
            f"{test_opt['review_workload']:,}",
            f"{test_opt['alerts_per_10000']:.1f} per 10k",
        )

    cm_col, gi_col = st.columns([1.0, 1.25], gap="large")
    with cm_col:
        st.plotly_chart(
            build_confusion_matrix_chart(test_opt),
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt=(
                "Confusion matrix of frozen test predictions showing true positives, "
                "missed fraud, false alerts, and true negatives"
            ),
        )
        st.caption(
            f"Frozen threshold ({frozen_threshold:g}) simulated test cost: "
            f"EUR {test_opt['total_cost_eur']:,.0f} vs EUR {test_def['total_cost_eur']:,.0f} "
            f"at default 0.50 and EUR {test_no_alert['total_cost_eur']:,.0f} with no alerts."
        )

    with gi_col:
        st.plotly_chart(
            build_global_importance_chart(summary.get("global_importance", [])),
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt="Horizontal bar chart of top eight features ranked by mean absolute SHAP value",
        )

    with st.expander("Validation model comparison, split audit, and limitations"):
        if val_comp:
            st.markdown("**Validation model comparison (test split untouched)**")
            comp_rows = []
            for key in ["logistic_regression", "xgboost_selected"]:
                item = val_comp.get(key)
                if not item:
                    continue
                for regime, m_key in [
                    ("Default (0.50)", "default_metrics"),
                    ("Cost-optimized", "optimized_metrics"),
                ]:
                    m = item[m_key]
                    comp_rows.append(
                        {
                            "Model": item["label"],
                            "Policy": regime,
                            "Threshold": round(m["threshold"], 2),
                            "Avg precision": m["average_precision"],
                            "ROC-AUC": m["roc_auc"],
                            "Recall": m["recall"],
                            "Precision": m["precision"],
                            "Reviews": m["review_workload"],
                            "Within cap.": "Yes" if m["within_capacity"] else "No",
                            "Simulated cost": m["total_cost_eur"],
                        }
                    )
            st.dataframe(
                pd.DataFrame(comp_rows),
                hide_index=True,
                width="stretch",
                alt="Validation comparison table for Logistic Regression and XGBoost",
                column_config={
                    "Recall": st.column_config.NumberColumn("Recall", format="percent"),
                    "Precision": st.column_config.NumberColumn("Precision", format="percent"),
                    "Reviews": st.column_config.NumberColumn("Reviews", format="localized"),
                    "Simulated cost": st.column_config.NumberColumn(
                        "Simulated cost", format="EUR %,.0f"
                    ),
                },
            )
            st.caption(summary.get("model_selection_rationale", ""))

        splits = summary.get("splits", {})
        if splits:
            st.markdown("**Chronological split and deduplication summary**")
            split_rows = [
                {
                    "Split": s["split"].title(),
                    "Rows": s["rows"],
                    "Fraud cases": s["fraud_count"],
                    "Fraud rate (%)": s["fraud_rate_pct"],
                    "Time window (sec)": f"{int(s['time_min_sec']):,} - {int(s['time_max_sec']):,}",
                }
                for s in splits.values()
            ]
            st.dataframe(
                pd.DataFrame(split_rows),
                hide_index=True,
                width="stretch",
                alt="Chronological train, validation, and test split sizes and fraud counts",
                column_config={
                    "Rows": st.column_config.NumberColumn("Rows", format="localized"),
                    "Fraud rate (%)": st.column_config.NumberColumn(
                        "Fraud rate (%)", format="%.4f%%"
                    ),
                },
            )
            st.caption(summary.get("time_feature_note", ""))

        if is_demo:
            st.markdown(
                "**Local benchmark setup:** Place `data/creditcard.csv` locally and run "
                "`python train.py` to evaluate the trained XGBoost model on the ULB dataset."
            )

        st.markdown("**Prototype limitations and responsible AI notice**")
        st.markdown(
            "- Educational decision support prototype; not validated on current banking data.\n"
            "- Historical 48-hour anonymized dataset (V1-V28 are PCA components); currency of "
            "Amount is unspecified in the source dataset.\n"
            "- EUR costs are hypothetical simulations assuming flagged fraud is caught in time.\n"
            "- Model scores are uncalibrated risk scores; SHAP values show log-odds "
            "contributions rather than causal evidence.\n"
            "- Human analyst review remains required before acting on any transaction."
        )


if __name__ == "__main__":
    main()
