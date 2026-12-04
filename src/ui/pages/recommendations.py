"""Trust-aware job discovery with progressive detail and on-demand explanations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CATALOG_EMBEDDINGS_PATH, FRAUD_MODEL_PATH, JOB_CATALOG_PATH
from src.fraud_detection.explainer import explain_prediction
from src.fraud_detection.model import predict_fraud_risk
from src.ranking.trust_ranker import rank_jobs_with_trust
from src.recommendation.embedder import recommend_jobs
from src.ui.components import render_page_header, render_skill_pills
from src.ui.navigation import set_active_page
from src.ui.resources import get_catalog_and_embeddings, get_fraud_model
from src.ui.state import render_epistemic_disclaimer
from src.ui.theme import RISK_TIER_COLORS, apply_plotly_theme


def _job_id(row: pd.Series) -> str:
    return str(row.name)


def render_recommendations_page() -> None:
    render_page_header("CAREER JOURNEY / 02", "Discover Jobs", "Explore historical EMSCAD records ranked for profile relevance and predicted recruitment risk.")
    render_epistemic_disclaimer()
    if not st.session_state.get("resume_text"):
        st.info("Build a profile to generate recommendations from your resume.")
        st.button("Open Your Profile", type="primary", on_click=set_active_page, args=("profile",), key="discover_profile_cta")
        return
    if not JOB_CATALOG_PATH.exists() or not CATALOG_EMBEDDINGS_PATH.exists() or not FRAUD_MODEL_PATH.exists():
        st.error("Local job catalog, embeddings, or fraud model are unavailable. Build the project artifacts first.")
        return
    catalog, embeddings = get_catalog_and_embeddings()
    model = get_fraud_model()
    if st.session_state.get("recommendations_df") is None:
        with st.spinner("Matching your profile against the local catalog…"):
            base = recommend_jobs(st.session_state["resume_text"], catalog, embeddings)
            if "fraud_risk" not in base:
                base["fraud_risk"] = predict_fraud_risk(model, base)
            st.session_state["recommendations_df"] = base
    base = st.session_state["recommendations_df"]
    with st.expander("Ranking settings", expanded=False):
        c1, c2, c3 = st.columns(3)
        penalty = c1.slider("Fraud-risk penalty", 0.0, 2.0, float(st.session_state["fraud_penalty"]), 0.05, help="Controls how predicted risk affects trust ranking; it does not change relevance or risk predictions.", key="rank_penalty")
        threshold = c2.slider("Verification threshold", 0.35, 0.90, float(st.session_state["high_risk_threshold"]), 0.05, help="Flag postings at or above this model-predicted risk for independent verification.", key="rank_threshold")
        limit = c3.selectbox("Results", [10, 20, 30, 50], key="rank_limit")
    st.session_state["fraud_penalty"] = penalty
    st.session_state["high_risk_threshold"] = threshold
    ranked = rank_jobs_with_trust(base, fraud_penalty=penalty, high_threshold=threshold)
    shown = ranked.head(limit).copy()
    if shown.empty:
        st.info("No recommendations are available for this profile.")
        return
    if st.session_state.get("discover_view") not in {"Recommended Jobs", "Relevance & Risk Analysis", "Detailed Comparison"}:
        st.session_state["discover_view"] = "Recommended Jobs"
    view = st.radio("Viewing mode", ["Recommended Jobs", "Relevance & Risk Analysis", "Detailed Comparison"], horizontal=True, key="discover_view")
    if view == "Relevance & Risk Analysis":
        st.subheader("Relevance and predicted risk")
        st.caption("Each point represents a historical job record. Relevance and fraud risk are separate model signals; the dashed line marks the current verification threshold.")
        fig = px.scatter(ranked.head(50), x="normalized_relevance", y="fraud_risk", color="risk_tier", color_discrete_map=RISK_TIER_COLORS, hover_data=[c for c in ["title", "trust_rank", "relevance_rank", "trust_score"] if c in ranked.columns], labels={"normalized_relevance": "Profile relevance", "fraud_risk": "Predicted fraud risk", "risk_tier": "Predicted risk"})
        fig.add_hline(y=threshold, line_dash="dash", line_color="#D97706", annotation_text=f"Verify at {threshold:.0%}")
        st.plotly_chart(apply_plotly_theme(fig, height=440), width="stretch")
        s1, s2, s3 = st.columns(3)
        s1.metric("Records scored", len(ranked))
        s2.metric("Flagged at threshold", int(ranked["verification_flag"].sum()))
        s3.metric("Reordered by trust", int((ranked["rank_shift"] < 0).sum()))
        return
    if view == "Detailed Comparison":
        st.subheader("Compare recommendations")
        essential = ["trust_rank", "title", "location", "normalized_relevance", "fraud_risk", "risk_tier", "verification_flag"]
        labels = {"trust_rank":"Trust rank", "title":"Job title", "location":"Location", "normalized_relevance":"Profile relevance", "fraud_risk":"Predicted risk", "risk_tier":"Risk tier", "verification_flag":"Verification guidance"}
        table = shown[[c for c in essential if c in shown]].rename(columns=labels)
        if "Verification guidance" in table:
            table["Verification guidance"] = table["Verification guidance"].map(
                lambda flagged: "Recommended" if bool(flagged) else "Not flagged"
            )
        st.dataframe(table, width="stretch", hide_index=True, column_config={"Profile relevance": st.column_config.NumberColumn(format="%.0%%"), "Predicted risk": st.column_config.NumberColumn(format="%.1%%")})
        with st.expander("Technical ranking columns"):
            rest = [c for c in ["relevance_rank", "rank_shift", "cosine_similarity", "trust_score"] if c in shown]
            st.dataframe(shown[["title", *rest]], width="stretch", hide_index=True)
        return

    query = st.text_input("Search title, location, or skills", placeholder="e.g. Python, remote, analyst", key="discover_search").strip().lower()
    if st.session_state.get("jobs_page_query") != query:
        st.session_state["jobs_page_query"] = query
        st.session_state["jobs_page_num"] = 1
    filtered = shown
    if query:
        mask = filtered.apply(lambda r: query in " ".join(str(r.get(c, "")) for c in ["title", "location", "description", "matched_skills"]).lower(), axis=1)
        filtered = filtered[mask]
    pages = max(1, (len(filtered) + 5) // 6)
    page = min(max(1, int(st.session_state.get("jobs_page_num", 1))), pages)
    st.session_state["jobs_page_num"] = page
    left, right = st.columns([0.92, 1.08], gap="large")
    with left:
        st.caption(f"{len(filtered)} historical records · page {page} of {pages}")
        st.caption("Fit: green ≥70% · amber 40–69% · red <40%. Risk colors follow the model risk tier.")
        batch = filtered.iloc[(page - 1) * 6:page * 6]
        for _, row in batch.iterrows():
            title = str(row.get("title", "Untitled role"))
            location = str(row.get("location", "") or "")
            risk = float(row.get("fraud_risk", 0))
            relevance = float(row.get("normalized_relevance", 0))
            fit_tone = "good" if relevance >= 0.70 else "caution" if relevance >= 0.40 else "poor"
            risk_tier = str(row.get("risk_tier", "Moderate Risk"))
            risk_tone = {
                "Low Risk": "good",
                "Moderate Risk": "caution",
                "High Risk": "poor",
            }.get(risk_tier, "caution")
            risk_label = {
                "Low Risk": "Low",
                "Moderate Risk": "Moderate",
                "High Risk": "High",
            }.get(risk_tier, "Unrated")
            selected = st.session_state.get("selected_job_id") == _job_id(row)
            rid = _job_id(row)
            with st.container(key=f"job_select_card_{rid}", border=True):
                if st.button(
                    title,
                    key=f"select_job_{rid}",
                    type="primary" if selected else "secondary",
                    width="stretch",
                    help="View details for this job record.",
                ):
                    st.session_state["selected_job_id"] = rid
                    st.rerun()
                st.markdown(
                    f'<div class="cs-job-score-pair">'
                    f'<div class="cs-job-score-chip cs-job-score-chip--{fit_tone}">'
                    f'<span>Profile fit</span><strong>{relevance:.0%}</strong></div>'
                    f'<div class="cs-job-score-chip cs-job-score-chip--{risk_tone}">'
                    f'<span>Predicted risk · {risk_label}</span><strong>{risk:.0%}</strong></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.caption(location or "Location not specified")
        with st.container(key="jobs_pagination"):
            previous_col, indicator_col, next_col = st.columns([1, 1.15, 1], vertical_alignment="center")
            with previous_col:
                if st.button("← Previous", key="jobs_previous_page", disabled=page <= 1, width="stretch"):
                    st.session_state["jobs_page_num"] = page - 1
                    st.rerun()
            with indicator_col:
                st.markdown(f'<div class="cs-jobs-page-indicator">Page {page} of {pages}</div>', unsafe_allow_html=True)
            with next_col:
                if st.button("Next →", key="jobs_next_page", disabled=page >= pages, width="stretch"):
                    st.session_state["jobs_page_num"] = page + 1
                    st.rerun()
    selection = filtered[filtered.apply(lambda r: _job_id(r) == st.session_state.get("selected_job_id"), axis=1)]
    if selection.empty:
        selection = shown.iloc[[0]]
        st.session_state["selected_job_id"] = _job_id(selection.iloc[0])
    row = selection.iloc[0]
    with right:
        st.markdown(f"## {str(row.get('title', 'Untitled role'))}")
        st.caption("Historical EMSCAD dataset record · not a currently available vacancy")
        st.markdown(f"**{str(row.get('location') or 'Location not specified')}** · {str(row.get('employment_type') or 'Employment type not specified')}")
        a, b = st.columns(2)
        a.metric("Profile relevance", f"{float(row.get('normalized_relevance', 0)):.0%}")
        b.metric("Predicted risk", f"{float(row.get('fraud_risk', 0)):.1%}", str(row.get("risk_tier", "")))
        if bool(row.get("verification_flag", False)):
            st.warning(str(row.get("verification_notice", "Verify this posting independently.")))
        st.markdown("**Matched skills**")
        render_skill_pills(list(row.get("matched_skills") or []), "matched", "No matched vocabulary skills", 8)
        st.markdown("**Not detected in resume**")
        render_skill_pills(list(row.get("missing_skills") or []), "missing", "No additional vocabulary skills identified", 8)
        with st.expander("Job description"):
            st.write(str(row.get("description") or "Description unavailable"))
        rid = _job_id(row)
        if rid not in st.session_state["revealed_explanations"]:
            if st.button("Explain predicted risk", icon=":material/manage_search:", key=f"explain_{rid}"):
                explanation = explain_prediction(model, row, top_k=5)
                st.session_state["job_explanation"] = (rid, explanation)
                st.session_state["revealed_explanations"].add(rid)
                st.rerun()
        explanation_state = st.session_state.get("job_explanation")
        if explanation_state and explanation_state[0] == rid:
            explanation = explanation_state[1]
            st.markdown("**Factors increasing predicted risk**")
            st.write(" · ".join(f"{x['feature']} (+{x['contribution']:.3f})" for x in explanation["top_fraud_drivers"]) or "No positive feature contributions surfaced.")
            st.markdown("**Factors decreasing predicted risk**")
            st.write(" · ".join(f"{x['feature']} ({x['contribution']:.3f})" for x in explanation["top_legitimate_drivers"]) or "No negative feature contributions surfaced.")
        st.button("Explore skill insights for this job", type="primary", icon=":material/arrow_forward:", on_click=lambda job=rid: (st.session_state.update({"skill_gap_target_job_id": job, "active_page": "skills", "skill_insights_viewed": True})), key=f"skills_for_{rid}")
