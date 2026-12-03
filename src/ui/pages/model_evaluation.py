"""Page 5: Real EMSCAD Model Evaluation, EDA, Leakage Audit, and Global Weights."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import EVALUATION_METRICS_PATH
from src.fraud_detection.model import load_evaluation_metrics


def render_model_evaluation_page() -> None:
    """Render real held-out EMSCAD evaluation results and EDA diagnostics."""
    st.header("Fraud Model Evaluation & EMSCAD Diagnostics")
    st.caption(
        "All metrics below are computed directly from the held-out stratified EMSCAD test split "
        "after duplicate removal and zero-leakage verification."
    )

    if not EVALUATION_METRICS_PATH.exists():
        st.error("Evaluation metrics file not found. Run `scripts/train_fraud_model.py` first.")
        return

    metrics = load_evaluation_metrics(EVALUATION_METRICS_PATH)
    split = metrics.get("split_summary", {})
    leak = split.get("leakage_check", {})
    dedup = split.get("deduplication", {})
    eda = metrics.get("eda", {})

    # Core Test Metrics
    st.subheader("Held-Out Test Performance (Positive Class = Fraudulent)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
    m2.metric("F1-Score", f"{metrics['f1_score']:.4f}")
    m3.metric("Precision", f"{metrics['precision']:.4f}")
    m4.metric("Recall", f"{metrics['recall']:.4f}")
    m5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

    st.info(
        f"**Why PR-AUC & F1 matter here:** Fraudulent postings represent only "
        f"**{metrics['baseline_fraud_prevalence']:.2%}** of the deduplicated test set "
        f"({metrics['test_fraud_positives']} positives out of {metrics['test_samples']:,} postings). "
        f"Under severe class imbalance, PR-AUC directly measures the precision-recall trade-off on the minority fraud class."
    )

    # Duplicate Leakage & Split Audit
    st.subheader("Duplicate Leakage Check & Stratified Split Audit")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Original EMSCAD Rows", f"{dedup.get('original_rows', 0):,}")
    s2.metric("Duplicates Removed", f"{dedup.get('duplicates_removed', 0):,}")
    s3.metric("Train / Test Rows", f"{split.get('train_rows', 0):,} / {split.get('test_rows', 0):,}")
    s4.metric(
        "Train-Test Overlap",
        f"{leak.get('overlap_count', 'N/A')} ({'Leakage-Free' if leak.get('leakage_free') else 'LEAK'})",
    )

    # PR Curve & Confusion Matrix side by side
    c_left, c_right = st.columns(2)
    with c_left:
        pr_data = metrics.get("pr_curve", {})
        fig_pr = go.Figure()
        fig_pr.add_trace(
            go.Scatter(
                x=pr_data.get("recall", []),
                y=pr_data.get("precision", []),
                mode="lines",
                name=f"LogReg (PR-AUC = {metrics['pr_auc']:.3f})",
                line=dict(color="#1f77b4", width=3),
            )
        )
        fig_pr.add_hline(
            y=metrics["baseline_fraud_prevalence"],
            line_dash="dash",
            line_color="gray",
            annotation_text=f"Random Baseline ({metrics['baseline_fraud_prevalence']:.3f})",
        )
        fig_pr.update_layout(
            title="Precision-Recall Curve (Held-Out Test Set)",
            xaxis_title="Recall",
            yaxis_title="Precision",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1.02]),
            height=400,
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    with c_right:
        cm = metrics["confusion_matrix"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = px.imshow(
            z,
            x=["Predicted Legitimate (0)", "Predicted Fraudulent (1)"],
            y=["Actual Legitimate (0)", "Actual Fraudulent (1)"],
            text_auto=True,
            color_continuous_scale="Blues",
            title=f"Confusion Matrix (Threshold = {metrics['threshold']:.2f})",
        )
        fig_cm.update_layout(height=400)
        st.plotly_chart(fig_cm, use_container_width=True)

    # EDA Structural Signals
    if eda:
        st.subheader("Exploratory Data Analysis: Structural Fraud Signals")
        sig = eda.get("structural_signals", {})
        if "legitimate" in sig and "fraudulent" in sig:
            sig_df = pd.DataFrame(
                [
                    {
                        "Indicator": "Missing Company Profile",
                        "Legitimate": sig["legitimate"]["missing_company_profile_rate"],
                        "Fraudulent": sig["fraudulent"]["missing_company_profile_rate"],
                    },
                    {
                        "Indicator": "Has Company Logo",
                        "Legitimate": sig["legitimate"]["has_company_logo_rate"],
                        "Fraudulent": sig["fraudulent"]["has_company_logo_rate"],
                    },
                    {
                        "Indicator": "Telecommuting Flag",
                        "Legitimate": sig["legitimate"]["telecommuting_rate"],
                        "Fraudulent": sig["fraudulent"]["telecommuting_rate"],
                    },
                    {
                        "Indicator": "Has Screening Questions",
                        "Legitimate": sig["legitimate"]["has_questions_rate"],
                        "Fraudulent": sig["fraudulent"]["has_questions_rate"],
                    },
                ]
            )
            fig_sig = go.Figure()
            fig_sig.add_trace(
                go.Bar(name="Legitimate (0)", x=sig_df["Indicator"], y=sig_df["Legitimate"], marker_color="#2ca02c")
            )
            fig_sig.add_trace(
                go.Bar(name="Fraudulent (1)", x=sig_df["Indicator"], y=sig_df["Fraudulent"], marker_color="#d62728")
            )
            fig_sig.update_layout(
                barmode="group",
                title="Structural Metadata Rates by Class in EMSCAD",
                yaxis_title="Proportion",
                yaxis=dict(tickformat=".0%"),
                height=380,
            )
            st.plotly_chart(fig_sig, use_container_width=True)

    # Global Model Feature Weights
    global_weights = metrics.get("global_weights", {})
    if global_weights:
        st.subheader("Global Model Interpretability (Top Learned Weights)")
        g1, g2 = st.columns(2)
        with g1:
            df_f = pd.DataFrame(global_weights.get("top_fraud_indicators", []))
            st.markdown("**Top Fraud-Indicative Features (+weight)**")
            st.dataframe(df_f, use_container_width=True, hide_index=True)
        with g2:
            df_l = pd.DataFrame(global_weights.get("top_legitimate_indicators", []))
            st.markdown("**Top Legitimate-Indicative Features (-weight)**")
            st.dataframe(df_l, use_container_width=True, hide_index=True)
