"""Recruitment security scanner for manual job advertisement assessment."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FRAUD_MODEL_PATH
from src.fraud_detection.explainer import explain_prediction
from src.ranking.trust_ranker import assess_risk_status
from src.recommendation.embedder import build_job_semantic_text, compute_cosine_scores, encode_texts
from src.recommendation.skills import compare_skills, extract_skills
from src.ui.components import render_page_header, render_skill_pills
from src.ui.resources import get_fraud_model
from src.ui.state import render_epistemic_disclaimer
from src.ui.theme import PALETTE, apply_plotly_theme

_LEGIT_EXAMPLE = {"title":"Senior Python Backend Engineer", "location":"US, NY, New York", "company_profile":"Established B2B cloud software provider founded in 2016 with 250 engineers building enterprise data infrastructure.", "description":"Join our platform engineering team to design and maintain scalable Python microservices, REST APIs, and PostgreSQL data pipelines.", "requirements":"4+ years of experience with Python, FastAPI or Django, PostgreSQL, Docker, automated unit testing with Pytest, and CI/CD.", "benefits":"Medical, dental, vision insurance, 401k match, and annual learning stipend.", "salary_range":"130000-155000", "telecommuting":False, "has_company_logo":True, "has_questions":True}
_SUSPICIOUS_EXAMPLE = {"title":"Urgent Work From Home Data Entry & Payment Assistant", "location":"US, FL", "company_profile":"", "description":"Immediate start! Work from home 2 hours per day and earn $1500 weekly cash fast! No experience or interview required. Reply with full bank details and wire transfer confirmation to begin training today.", "requirements":"Must have active checking account and personal email for instant payouts.", "benefits":"Weekly cash bonus, easy money, work from home.", "salary_range":"", "telecommuting":True, "has_company_logo":False, "has_questions":False}


def _apply_preset(values: dict[str, object]) -> None:
    for key, value in values.items():
        st.session_state[f"manual_{key}"] = value


def render_manual_analysis_page() -> None:
    render_page_header("VERIFICATION", "Know the risks before you apply.", "Assess a job advertisement using the saved recruitment risk model.")
    render_epistemic_disclaimer()
    if not FRAUD_MODEL_PATH.exists():
        st.error("Trained fraud model not found. Build the project model artifact first.")
        return
    model = get_fraud_model()
    st.markdown("**Load a sample advertisement**")
    p1, p2, _ = st.columns([1, 1, 2])
    p1.button("Typical listing", key="preset_legit", on_click=_apply_preset, args=(_LEGIT_EXAMPLE,))
    p2.button("High-risk pattern", key="preset_risk", on_click=_apply_preset, args=(_SUSPICIOUS_EXAMPLE,))
    with st.form("manual_job_form"):
        title = st.text_input("Job title", key="manual_title")
        description = st.text_area("Job description", key="manual_description", height=150)
        with st.expander("Company, requirements and posting details"):
            location = st.text_input("Location", key="manual_location")
            salary_range = st.text_input("Salary range", key="manual_salary_range")
            company_profile = st.text_area("Company profile", key="manual_company_profile", height=90)
            requirements = st.text_area("Requirements", key="manual_requirements", height=90)
            benefits = st.text_area("Benefits", key="manual_benefits", height=80)
            c1, c2, c3 = st.columns(3)
            logo = c1.checkbox("Company logo present", key="manual_has_company_logo")
            remote = c2.checkbox("Telecommuting", key="manual_telecommuting")
            questions = c3.checkbox("Screening questions", key="manual_has_questions")
        submitted = st.form_submit_button("Analyze Job", type="primary", icon=":material/search:", width="stretch")
    if submitted:
        posting = {"title":title,"location":location,"salary_range":salary_range,"company_profile":company_profile,"description":description,"requirements":requirements,"benefits":benefits,"telecommuting":int(remote),"has_company_logo":int(logo),"has_questions":int(questions)}
        explanation = explain_prediction(model, posting, top_k=10)
        st.session_state["manual_analysis_result"] = {"posting":posting,"explanation":explanation}
    result = st.session_state.get("manual_analysis_result")
    if not result:
        return
    posting, explanation = result["posting"], result["explanation"]
    prob = explanation["fraud_probability"]
    tier, verify, notice = assess_risk_status(prob)
    st.divider()
    st.subheader("Risk assessment")
    color = PALETTE["risk_high"] if tier == "High Risk" else PALETTE["amber"] if tier == "Moderate Risk" else PALETTE["risk_low"]
    gauge = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number={"suffix":"%", "font":{"size":44,"color":color}}, title={"text":f"{tier} · {('Verify independently' if verify else 'Review the posting carefully') if tier != 'Low Risk' else 'No elevated signal detected'}"}, gauge={"axis":{"range":[0,100],"ticksuffix":"%"},"bar":{"color":color},"bgcolor":"white","borderwidth":0,"steps":[{"range":[0,35],"color":"#ECFDF5"},{"range":[35,65],"color":"#FFFBEB"},{"range":[65,100],"color":"#FEF2F2"}] }))
    gauge.update_layout(height=260, margin={"l":24,"r":24,"t":48,"b":10})
    st.plotly_chart(apply_plotly_theme(gauge, height=260, show_legend=False, show_ygrid=False), width="stretch", config={"displayModeBar":False})
    st.info(notice)
    st.caption("Prediction from historical patterns; this is not a verified fraud finding.")
    drivers = explanation["top_fraud_drivers"] + list(reversed(explanation["top_legitimate_drivers"]))
    if drivers:
        df = pd.DataFrame(drivers).sort_values("contribution")
        fig = go.Figure(go.Bar(x=df.contribution, y=df.feature, orientation="h", marker_color=[PALETTE["risk_low"] if v < 0 else PALETTE["risk_high"] for v in df.contribution], hovertemplate="%{y}<br>Contribution: %{x:.3f}<extra></extra>"))
        fig.update_layout(xaxis_title="Log-odds contribution", yaxis_title="Feature")
        st.subheader("What influenced the prediction")
        st.plotly_chart(apply_plotly_theme(fig, height=max(300, len(df)*28)), width="stretch")
        positive, negative = st.columns(2)
        with positive:
            st.markdown("**Factors increasing predicted risk**")
            st.write(" · ".join(x["feature"] for x in explanation["top_fraud_drivers"]) or "No positive contributions surfaced.")
        with negative:
            st.markdown("**Factors decreasing predicted risk**")
            st.write(" · ".join(x["feature"] for x in explanation["top_legitimate_drivers"]) or "No negative contributions surfaced.")
    with st.expander("Advanced explanation: feature contributions and model quantities"):
        st.caption(f"Intercept {explanation['intercept']:+.3f} · total log-odds {explanation['total_logit']:+.3f} · legitimate probability {explanation['legitimate_probability']:.1%}")
        st.dataframe(pd.DataFrame(drivers), width="stretch", hide_index=True)
    if st.session_state.get("resume_text"):
        with st.expander("Candidate relevance and detected skills"):
            text = build_job_semantic_text(posting)
            embeddings = encode_texts([st.session_state["resume_text"], text], normalize=True)
            similarity = float(compute_cosine_scores(embeddings[0], embeddings[1:2])[0])
            comp = compare_skills(st.session_state["resume_skills"], extract_skills(text))
            st.metric("Semantic similarity", f"{similarity:.3f}")
            st.markdown("**Matched**")
            render_skill_pills(comp["matched_skills"], "matched")
            st.markdown("**Not detected in resume**")
            render_skill_pills(comp["missing_skills"], "missing")
