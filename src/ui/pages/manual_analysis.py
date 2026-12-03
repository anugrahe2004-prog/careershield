"""Page 3: Manual Job Advertisement Analysis with feature-level explanations."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FRAUD_MODEL_PATH
from src.fraud_detection.explainer import explain_prediction
from src.fraud_detection.model import load_fraud_model
from src.ranking.trust_ranker import assess_risk_status
from src.recommendation.embedder import build_job_semantic_text, compute_cosine_scores, encode_texts
from src.recommendation.skills import compare_skills, extract_skills
from src.ui.state import render_epistemic_disclaimer


@st.cache_resource(show_spinner="Loading fraud detection pipeline...")
def _get_fraud_model() -> Any:
    return load_fraud_model(FRAUD_MODEL_PATH)


_LEGIT_EXAMPLE = {
    "title": "Senior Python Backend Engineer",
    "location": "US, NY, New York",
    "company_profile": (
        "Established B2B cloud software provider founded in 2016 with 250 engineers "
        "building enterprise data infrastructure."
    ),
    "description": (
        "Join our platform engineering team to design and maintain scalable Python "
        "microservices, REST APIs, and PostgreSQL data pipelines."
    ),
    "requirements": (
        "4+ years of experience with Python, FastAPI or Django, PostgreSQL, Docker, "
        "automated unit testing with Pytest, and CI/CD."
    ),
    "benefits": "Medical, dental, vision insurance, 401k match, and annual learning stipend.",
    "salary_range": "130000-155000",
    "telecommuting": False,
    "has_company_logo": True,
    "has_questions": True,
}

_SUSPICIOUS_EXAMPLE = {
    "title": "Urgent Work From Home Data Entry & Payment Assistant",
    "location": "US, FL",
    "company_profile": "",
    "description": (
        "Immediate start! Work from home 2 hours per day and earn $1500 weekly cash fast! "
        "No experience or interview required. Reply with full bank details and wire transfer "
        "confirmation to begin training today."
    ),
    "requirements": "Must have active checking account and personal email for instant payouts.",
    "benefits": "Weekly cash bonus, easy money, work from home.",
    "salary_range": "",
    "telecommuting": True,
    "has_company_logo": False,
    "has_questions": False,
}


def render_manual_analysis_page() -> None:
    """Render the Manual Job Advertisement Analysis page."""
    st.header("Manual Job Advertisement Analysis")
    render_epistemic_disclaimer()

    if not FRAUD_MODEL_PATH.exists():
        st.error("Trained fraud model not found. Run `scripts/train_fraud_model.py` first.")
        return

    fraud_model = _get_fraud_model()

    # Preset buttons for academic demonstrations
    p1, p2 = st.columns(2)
    if p1.button("Load Typical Legitimate Example", use_container_width=True):
        for k, v in _LEGIT_EXAMPLE.items():
            st.session_state[f"manual_{k}"] = v
    if p2.button("Load High-Risk Pattern Example", use_container_width=True):
        for k, v in _SUSPICIOUS_EXAMPLE.items():
            st.session_state[f"manual_{k}"] = v

    with st.form("manual_job_form"):
        title = st.text_input(
            "Job Title", value=st.session_state.get("manual_title", _LEGIT_EXAMPLE["title"])
        )
        col_loc, col_sal = st.columns(2)
        location = col_loc.text_input(
            "Location", value=st.session_state.get("manual_location", _LEGIT_EXAMPLE["location"])
        )
        salary_range = col_sal.text_input(
            "Salary Range (optional)",
            value=st.session_state.get("manual_salary_range", _LEGIT_EXAMPLE["salary_range"]),
        )
        company_profile = st.text_area(
            "Company Profile",
            value=st.session_state.get("manual_company_profile", _LEGIT_EXAMPLE["company_profile"]),
            height=90,
        )
        description = st.text_area(
            "Job Description",
            value=st.session_state.get("manual_description", _LEGIT_EXAMPLE["description"]),
            height=130,
        )
        requirements = st.text_area(
            "Requirements",
            value=st.session_state.get("manual_requirements", _LEGIT_EXAMPLE["requirements"]),
            height=100,
        )
        benefits = st.text_area(
            "Benefits",
            value=st.session_state.get("manual_benefits", _LEGIT_EXAMPLE["benefits"]),
            height=80,
        )

        m1, m2, m3 = st.columns(3)
        has_company_logo = m1.checkbox(
            "Company Logo Present",
            value=bool(st.session_state.get("manual_has_company_logo", True)),
        )
        telecommuting = m2.checkbox(
            "Telecommuting / Remote Flag",
            value=bool(st.session_state.get("manual_telecommuting", False)),
        )
        has_questions = m3.checkbox(
            "Screening Questions Present",
            value=bool(st.session_state.get("manual_has_questions", True)),
        )

        submitted = st.form_submit_button("Analyze Job Advertisement", type="primary")

    if not submitted:
        return

    posting = {
        "title": title,
        "location": location,
        "salary_range": salary_range,
        "company_profile": company_profile,
        "description": description,
        "requirements": requirements,
        "benefits": benefits,
        "telecommuting": int(telecommuting),
        "has_company_logo": int(has_company_logo),
        "has_questions": int(has_questions),
    }

    explanation = explain_prediction(fraud_model, posting, top_k=10)
    prob = explanation["fraud_probability"]
    tier, verify_flag, notice = assess_risk_status(prob)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Fraud Risk", f"{prob:.1%}")
    c2.metric("Legitimate Probability", f"{explanation['legitimate_probability']:.1%}")
    c3.metric("Predicted Risk Tier", tier)
    c4.metric("Total Log-Odds (z)", f"{explanation['total_logit']:+.3f}")

    if verify_flag:
        st.error(notice)
    elif tier == "Moderate Risk":
        st.warning(notice)
    else:
        st.success(notice)

    # Feature-level contribution bar chart
    st.subheader("Feature-Level Log-Odds Explanations")
    st.caption(
        f"Logistic Regression decomposes the prediction as: "
        f"log-odds z = intercept ({explanation['intercept']:+.3f}) + sum(w_j × x_j) = {explanation['total_logit']:+.3f}. "
        f"Positive bars push toward Fraud; negative bars push toward Legitimate."
    )

    combined_drivers = explanation["top_fraud_drivers"] + list(
        reversed(explanation["top_legitimate_drivers"])
    )
    if combined_drivers:
        df_drv = pd.DataFrame(combined_drivers).sort_values("contribution")
        colors = ["#2ca02c" if val < 0 else "#d62728" for val in df_drv["contribution"]]
        fig = go.Figure(
            go.Bar(
                x=df_drv["contribution"],
                y=df_drv["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in df_drv["contribution"]],
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Top Feature Contributions to Fraud Log-Odds",
            xaxis_title="Log-Odds Contribution (w_j × x_j)",
            yaxis_title="Feature",
            height=max(360, len(df_drv) * 28),
        )
        st.plotly_chart(fig, use_container_width=True)

        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Top Fraud-Risk Drivers (+)**")
            st.dataframe(
                pd.DataFrame(explanation["top_fraud_drivers"]),
                use_container_width=True,
                hide_index=True,
            )
        with t2:
            st.markdown("**Top Legitimacy Drivers (-)**")
            st.dataframe(
                pd.DataFrame(explanation["top_legitimate_drivers"]),
                use_container_width=True,
                hide_index=True,
            )

    # Optional: if user has a résumé loaded, also show semantic fit & skill gap
    if st.session_state.get("resume_text"):
        st.subheader("Fit Against Loaded Résumé")
        job_sem_text = build_job_semantic_text(posting)
        embs = encode_texts([st.session_state["resume_text"], job_sem_text], normalize=True)
        sim = float(compute_cosine_scores(embs[0], embs[1:2])[0])
        job_skills = extract_skills(job_sem_text)
        comp = compare_skills(st.session_state["resume_skills"], job_skills)

        r1, r2, r3 = st.columns(3)
        r1.metric("Semantic Cosine Similarity", f"{sim:.3f}")
        r2.metric("Matched Skills", comp["matched_count"])
        r3.metric("Missing Skills (Gap)", comp["missing_count"])
        st.markdown(
            f"**Matched:** {', '.join(comp['matched_skills']) or 'None'} | "
            f"**Missing:** {', '.join(comp['missing_skills']) or 'None'}"
        )
