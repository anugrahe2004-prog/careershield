"""Scientific model evaluation view backed only by saved artifacts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import EVALUATION_METRICS_PATH
from src.ui.components import render_page_header
from src.ui.resources import get_evaluation_metrics
from src.ui.theme import PALETTE, apply_plotly_theme


def render_model_evaluation_page() -> None:
    render_page_header("RESEARCH", "Model Performance", "Held-out evaluation, data integrity and model methodology from saved EMSCAD artifacts.")
    if not EVALUATION_METRICS_PATH.exists():
        st.error("Evaluation metrics file not found. Build the saved model evaluation artifacts first.")
        return
    metrics = get_evaluation_metrics()
    split, eda = metrics.get("split_summary", {}), metrics.get("eda", {})
    tabs = st.tabs(["Model Performance", "Dataset & Data Integrity", "Explainability & Methodology"])
    with tabs[0]:
        st.caption("Held-out test set · positive class: fraudulent postings")
        cols = st.columns(4)
        for col, label, key in zip(cols, ["Precision", "Recall", "F1-score", "Average Precision"], ["precision", "recall", "f1_score", "pr_auc"]):
            col.metric(label, f"{metrics[key]:.4f}")
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        explain = st.expander("What these metrics mean")
        with explain:
            st.write("Precision measures how many flagged postings were fraudulent in the test set. Recall measures how many fraudulent test postings were found. F1 balances precision and recall. Average Precision summarizes the precision-recall curve, useful when classes are imbalanced.")
        left, right = st.columns(2, gap="large")
        with left:
            pr = metrics.get("pr_curve", {})
            fig = go.Figure(go.Scatter(x=pr.get("recall", []), y=pr.get("precision", []), mode="lines", name="Precision–recall", line={"color":PALETTE["brand_blue"],"width":3}))
            fig.add_hline(y=metrics["baseline_fraud_prevalence"], line_dash="dash", line_color=PALETTE["text_secondary"], annotation_text="Test prevalence baseline")
            fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", xaxis={"range":[0,1]}, yaxis={"range":[0,1.02]})
            st.plotly_chart(apply_plotly_theme(fig, height=360), width="stretch")
        with right:
            cm = metrics["confusion_matrix"]
            fig = px.imshow([[cm["tn"],cm["fp"]],[cm["fn"],cm["tp"]]], x=["Predicted legitimate","Predicted fraud"], y=["Actual legitimate","Actual fraud"], text_auto=True, color_continuous_scale="Blues", labels={"x":"Prediction","y":"Actual"})
            fig.update_layout(title=f"Confusion matrix · threshold {metrics['threshold']:.2f}")
            st.plotly_chart(apply_plotly_theme(fig, height=360, show_legend=False), width="stretch")
    with tabs[1]:
        dedup, leak = split.get("deduplication", {}), split.get("leakage_check", {})
        original = dedup.get("original_rows", 0)
        removed = dedup.get("duplicates_removed", 0)
        deduped = dedup.get("unique_rows", original - removed)
        st.subheader("Dataset composition and split")
        st.write(f"EMSCAD original rows: **{original:,}** · after deduplication: **{deduped:,}** · training: **{split.get('train_rows', 0):,}** · testing: **{split.get('test_rows', 0):,}**")
        st.write(f"Test set: {split.get('test_fraud_count', 0):,} fraudulent of {split.get('test_rows', 0):,} postings ({split.get('test_fraud_rate', 0):.2%}).")
        st.success(f"Train-test overlap check: {leak.get('overlap_count', 'N/A')} overlapping records · {'no overlap found' if leak.get('leakage_free') else 'overlap reported'}.")
        st.caption("Deduplication helps prevent the same record appearing in both partitions and inflating held-out results. The dataset is class-imbalanced; precision-recall metrics show minority-class performance.")
        sig = eda.get("structural_signals", {})
        if "legitimate" in sig and "fraudulent" in sig:
            frame = pd.DataFrame([{ "Indicator":"Missing company profile", "Legitimate":sig["legitimate"]["missing_company_profile_rate"], "Fraudulent":sig["fraudulent"]["missing_company_profile_rate"] }, {"Indicator":"Company logo present","Legitimate":sig["legitimate"]["has_company_logo_rate"],"Fraudulent":sig["fraudulent"]["has_company_logo_rate"]},{"Indicator":"Telecommuting flag","Legitimate":sig["legitimate"]["telecommuting_rate"],"Fraudulent":sig["fraudulent"]["telecommuting_rate"]},{"Indicator":"Screening questions","Legitimate":sig["legitimate"]["has_questions_rate"],"Fraudulent":sig["fraudulent"]["has_questions_rate"]}])
            fig = go.Figure()
            fig.add_bar(name="Legitimate",x=frame.Indicator,y=frame.Legitimate,marker_color=PALETTE["risk_low"])
            fig.add_bar(name="Fraudulent",x=frame.Indicator,y=frame.Fraudulent,marker_color=PALETTE["risk_high"])
            fig.update_layout(barmode="group",yaxis_title="Share of class",yaxis_tickformat=".0%")
            st.plotly_chart(apply_plotly_theme(fig, height=340), width="stretch")
    with tabs[2]:
        weights = metrics.get("global_weights", {})
        left, right = st.columns(2)
        with left:
            st.markdown("**Fraud indicative features**")
            st.dataframe(pd.DataFrame(weights.get("top_fraud_indicators", [])), width="stretch", hide_index=True)
        with right:
            st.markdown("**Legitimacy indicative features**")
            st.dataframe(pd.DataFrame(weights.get("top_legitimate_indicators", [])), width="stretch", hide_index=True)
        with st.expander("Model configuration and methodology"):
            config = metrics.get("hyperparameters")
            if config:
                st.json(config)
            else:
                st.caption("Model configuration details were not included in the saved evaluation artifact.")
            st.write("Text is represented with TF-IDF and classified using Logistic Regression. The saved training configuration uses class weighting to account for the imbalanced labels.")
            st.caption("Evaluation is based on this historical dataset and held-out split; results do not establish performance on current job listings or other populations.")
