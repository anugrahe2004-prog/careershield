"""Page 2: Trust-Aware Job Recommendations combining semantic relevance and fraud risk."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CATALOG_EMBEDDINGS_PATH, FRAUD_MODEL_PATH, JOB_CATALOG_PATH
from src.fraud_detection.explainer import explain_prediction
from src.fraud_detection.model import load_fraud_model, predict_fraud_risk
from src.ranking.trust_ranker import rank_jobs_with_trust
from src.recommendation.embedder import recommend_jobs
from src.ui.state import render_epistemic_disclaimer


@st.cache_resource(show_spinner="Loading local job catalog and embeddings...")
def _load_catalog_and_embeddings() -> tuple[pd.DataFrame, np.ndarray]:
    catalog = pd.read_csv(JOB_CATALOG_PATH)
    embeddings = np.load(CATALOG_EMBEDDINGS_PATH)
    return catalog, embeddings


@st.cache_resource(show_spinner="Loading fraud detection pipeline...")
def _get_fraud_model() -> Any:
    return load_fraud_model(FRAUD_MODEL_PATH)


def render_recommendations_page() -> None:
    """Render the Trust-Aware Job Recommendations page."""
    st.header("Trust-Aware Job Recommendations")
    render_epistemic_disclaimer()

    if not st.session_state.get("resume_text"):
        st.warning("Please upload a PDF résumé (or load the sample résumé) on the **Résumé Upload** page first.")
        return

    if not JOB_CATALOG_PATH.exists() or not CATALOG_EMBEDDINGS_PATH.exists():
        st.error(
            "Local job catalog or embeddings not found. Run `scripts/train_fraud_model.py` "
            "and `scripts/build_job_catalog.py` first."
        )
        return

    catalog_df, catalog_embeddings = _load_catalog_and_embeddings()
    fraud_model = _get_fraud_model()

    # Compute semantic similarity & skill gaps once per résumé
    if st.session_state.get("recommendations_df") is None:
        with st.spinner("Encoding résumé with all-MiniLM-L6-v2 on CPU and matching jobs..."):
            base_recs = recommend_jobs(
                resume_text=st.session_state["resume_text"],
                catalog_df=catalog_df,
                job_embeddings=catalog_embeddings,
            )
            if "fraud_risk" not in base_recs.columns:
                base_recs["fraud_risk"] = predict_fraud_risk(fraud_model, base_recs)
            st.session_state["recommendations_df"] = base_recs

    base_df = st.session_state["recommendations_df"]

    st.subheader("Trust-Aware Ranking Controls")
    c1, c2, c3, c4 = st.columns([2, 2, 1.5, 1.5])
    with c1:
        fraud_penalty = st.slider(
            "Fraud-Risk Penalty (λ)",
            min_value=0.0,
            max_value=2.0,
            value=float(st.session_state["fraud_penalty"]),
            step=0.05,
            help="TrustScore = Normalized_Relevance - λ × Fraud_Risk. Set λ=0 for pure relevance.",
        )
        st.session_state["fraud_penalty"] = fraud_penalty
    with c2:
        high_risk_thresh = st.slider(
            "Verification Flag Threshold",
            min_value=0.35,
            max_value=0.90,
            value=float(st.session_state["high_risk_threshold"]),
            step=0.05,
            help="Postings with model-predicted risk >= threshold are flagged for independent verification.",
        )
        st.session_state["high_risk_threshold"] = high_risk_thresh
    with c3:
        top_n = st.selectbox("Show Top Results", options=[10, 20, 30, 50], index=0)
    with c4:
        hide_flagged = st.checkbox("Hide High-Risk Flagged", value=False)

    ranked_df = rank_jobs_with_trust(
        base_df,
        fraud_penalty=fraud_penalty,
        high_threshold=high_risk_thresh,
    )

    if hide_flagged:
        display_df = ranked_df[~ranked_df["verification_flag"]].head(top_n).copy()
    else:
        display_df = ranked_df.head(top_n).copy()

    # KPI Summary
    flagged_total = int(ranked_df["verification_flag"].sum())
    demoted_count = int((ranked_df["rank_shift"] < 0).sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Catalog Jobs Scored", len(ranked_df))
    k2.metric("Flagged High-Risk Jobs", flagged_total)
    k3.metric("Top-K Avg Relevance", f"{display_df['normalized_relevance'].mean():.2f}" if not display_df.empty else "N/A")
    k4.metric("Jobs Re-ordered by Trust", demoted_count)

    # Interactive Relevance vs Fraud Risk Trade-off Scatter Plot
    st.subheader("Relevance vs. Model-Predicted Fraud Risk")
    plot_df = ranked_df.head(50).copy()
    fig = px.scatter(
        plot_df,
        x="normalized_relevance",
        y="fraud_risk",
        color="risk_tier",
        color_discrete_map={
            "Low Risk": "#2ca02c",
            "Moderate Risk": "#ff7f0e",
            "High Risk": "#d62728",
        },
        hover_data=["title", "trust_rank", "relevance_rank", "trust_score"],
        labels={
            "normalized_relevance": "Normalized Semantic Relevance (r̃)",
            "fraud_risk": "Model-Predicted Fraud Risk (p)",
            "risk_tier": "Predicted Risk Tier",
        },
        title="Top 50 Semantic Matches: Relevance vs. Statistical Fraud Risk",
    )
    fig.add_hline(
        y=high_risk_thresh,
        line_dash="dash",
        line_color="#d62728",
        annotation_text=f"Verification Threshold ({high_risk_thresh:.0%})",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Separate Relevance & Risk Table
    st.subheader("Ranked Job Recommendations (Relevance & Risk Displayed Separately)")
    table_cols = [
        "trust_rank",
        "relevance_rank",
        "rank_shift",
        "title",
        "location",
        "normalized_relevance",
        "cosine_similarity",
        "fraud_risk",
        "trust_score",
        "risk_tier",
        "verification_flag",
    ]
    pretty_table = display_df[[c for c in table_cols if c in display_df.columns]].rename(
        columns={
            "trust_rank": "Trust Rank",
            "relevance_rank": "Relevance Rank",
            "rank_shift": "Rank Shift",
            "title": "Job Title",
            "location": "Location",
            "normalized_relevance": "Normalized Relevance",
            "cosine_similarity": "Cosine Sim",
            "fraud_risk": "Predicted Fraud Risk",
            "trust_score": "Trust Score",
            "risk_tier": "Risk Tier",
            "verification_flag": "Verify Flag",
        }
    )
    st.dataframe(
        pretty_table.style.format(
            {
                "Normalized Relevance": "{:.3f}",
                "Cosine Sim": "{:.3f}",
                "Predicted Fraud Risk": "{:.1%}",
                "Trust Score": "{:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Detailed Job Cards with Feature-Level Fraud Explanations
    st.subheader("Detailed Job Breakdown & Explainability")
    for _, row in display_df.iterrows():
        flag_badge = "⚠️ VERIFY" if row["verification_flag"] else "✅"
        header = (
            f"#{int(row['trust_rank'])} {flag_badge} | {row['title']} — "
            f"Relevance: {row['normalized_relevance']:.2f} | "
            f"Predicted Risk: {row['fraud_risk']:.1%} ({row['risk_tier']}) | "
            f"Trust Score: {row['trust_score']:.2f}"
        )
        with st.expander(header):
            if row["verification_flag"]:
                st.error(row["verification_notice"])
            elif row["risk_tier"] == "Moderate Risk":
                st.warning(row["verification_notice"])

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown(f"**Location:** {row.get('location') or 'Not specified'}")
                st.markdown(f"**Employment Type:** {row.get('employment_type') or 'Not specified'}")
                st.markdown(f"**Raw Cosine Similarity:** `{row['cosine_similarity']:.4f}`")
                st.markdown(
                    f"**Rank Comparison:** Relevance Rank `#{int(row['relevance_rank'])}` → "
                    f"Trust Rank `#{int(row['trust_rank'])}` (Shift: `{int(row['rank_shift']):+d}`)"
                )
            with c_right:
                matched = row.get("matched_skills") or []
                missing = row.get("missing_skills") or []
                st.markdown(
                    f"**Matched Skills ({len(matched)}):** "
                    + (", ".join(f"`{s}`" for s in matched) if matched else "None detected")
                )
                st.markdown(
                    f"**Missing Skills / Gap ({len(missing)}):** "
                    + (", ".join(f"`{s}`" for s in missing) if missing else "None")
                )

            st.markdown("**Job Description Snippet:**")
            desc = str(row.get("description") or "")
            st.write(desc[:600] + ("..." if len(desc) > 600 else ""))

            # Compute exact feature-level fraud explanation for this job posting
            explanation = explain_prediction(fraud_model, row, top_k=5)
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Top Fraud-Increasing Model Features (+log-odds)**")
                if explanation["top_fraud_drivers"]:
                    for item in explanation["top_fraud_drivers"]:
                        st.markdown(f"- `{item['feature']}`: `+{item['contribution']:.4f}`")
                else:
                    st.caption("No positive fraud drivers.")
            with d2:
                st.markdown("**Top Legitimacy-Supporting Features (-log-odds)**")
                if explanation["top_legitimate_drivers"]:
                    for item in explanation["top_legitimate_drivers"]:
                        st.markdown(f"- `{item['feature']}`: `{item['contribution']:.4f}`")
                else:
                    st.caption("No negative legitimacy drivers.")
