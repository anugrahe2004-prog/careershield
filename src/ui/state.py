"""Ephemeral session state helpers and shared UI contracts (privacy-by-design)."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_FRAUD_PENALTY, HIGH_RISK_THRESHOLD
from src.recommendation.skills import extract_skills, extract_skills_with_categories

SAMPLE_ANONYMOUS_RESUME = """
SUMMARY
Machine Learning & Backend Software Engineer with 4 years of experience building
NLP pipelines, REST APIs, and data-intensive Python services.

TECHNICAL SKILLS
Languages: Python, SQL, Bash
Machine Learning & NLP: scikit-learn, PyTorch, Hugging Face Transformers, Sentence Transformers, NLP, Pandas, NumPy
Backend & Data: FastAPI, Flask, PostgreSQL, Redis, Docker, Git, Pytest, REST APIs, Linux
Cloud & Analytics: AWS, CI/CD, Streamlit, Data Visualization

EXPERIENCE
Senior Python / ML Developer — Enterprise Analytics Platform
- Built production text classification and semantic search services using scikit-learn,
  PyTorch, and Sentence Transformers deployed via FastAPI and Docker.
- Engineered ETL pipelines backed by PostgreSQL and automated unit testing with Pytest.
- Collaborated in Agile Scrum teams with GitHub Actions CI/CD workflows.

EDUCATION
B.S. in Computer Science
""".strip()


def init_session_state() -> None:
    """Initialize ephemeral in-memory Streamlit session keys."""
    defaults: dict[str, object] = {
        # Core preserved ML & cross-page contracts
        "resume_text": None,
        "resume_stats": None,
        "resume_skills": [],
        "resume_skill_categories": {},
        "recommendations_df": None,
        "fraud_penalty": DEFAULT_FRAUD_PENALTY,
        "high_risk_threshold": HIGH_RISK_THRESHOLD,
        # UI navigation & interaction state
        "active_page": "overview",
        "selected_job_id": None,
        "jobs_page_num": 1,
        "jobs_page_query": "",
        "discover_view": "Recommended Jobs",
        "revealed_explanations": set(),
        "skill_insights_viewed": False,
        "skill_gap_target_job_id": None,
        "manual_analysis_result": None,
        "profile_upload_signature": None,
        "job_explanation": None,
        "manual_title": "Senior Python Backend Engineer",
        "manual_description": "Join our platform engineering team to design and maintain scalable Python microservices, REST APIs, and PostgreSQL data pipelines.",
        "manual_location": "US, NY, New York",
        "manual_salary_range": "130000-155000",
        "manual_company_profile": "Established B2B cloud software provider founded in 2016 with 250 engineers building enterprise data infrastructure.",
        "manual_requirements": "4+ years of experience with Python, FastAPI or Django, PostgreSQL, Docker, automated unit testing with Pytest, and CI/CD.",
        "manual_benefits": "Medical, dental, vision insurance, 401k match, and annual learning stipend.",
        "manual_has_company_logo": True,
        "manual_telecommuting": False,
        "manual_has_questions": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def store_parsed_resume(
    text: str,
    page_count: int,
    word_count: int,
    char_count: int,
    source_name: str = "Uploaded PDF",
) -> None:
    """Store parsed resume details strictly in ephemeral Streamlit session state."""
    skills = extract_skills(text)
    categorized = extract_skills_with_categories(text)
    st.session_state["resume_text"] = text
    st.session_state["resume_stats"] = {
        "page_count": page_count,
        "word_count": word_count,
        "char_count": char_count,
        "source_name": source_name,
    }
    st.session_state["resume_skills"] = skills
    st.session_state["resume_skill_categories"] = categorized
    # Invalidate dependent recommendation and journey state whenever resume changes
    st.session_state["recommendations_df"] = None
    st.session_state["selected_job_id"] = None
    st.session_state["jobs_page_num"] = 1
    st.session_state["revealed_explanations"] = set()
    st.session_state["skill_insights_viewed"] = False
    st.session_state["skill_gap_target_job_id"] = None
    st.session_state["job_explanation"] = None
    st.session_state["manual_analysis_result"] = None


def clear_resume_session() -> None:
    """Erase all in-memory resume text and dependent candidate state."""
    st.session_state["resume_text"] = None
    st.session_state["resume_stats"] = None
    st.session_state["resume_skills"] = []
    st.session_state["resume_skill_categories"] = {}
    st.session_state["recommendations_df"] = None
    st.session_state["selected_job_id"] = None
    st.session_state["jobs_page_num"] = 1
    st.session_state["revealed_explanations"] = set()
    st.session_state["skill_insights_viewed"] = False
    st.session_state["skill_gap_target_job_id"] = None
    st.session_state["profile_upload_signature"] = None
    st.session_state["job_explanation"] = None
    st.session_state["manual_analysis_result"] = None


def render_epistemic_disclaimer() -> None:
    """Display compact distinction between statistical predictions and verified fraud."""
    from src.ui.components import render_notice

    render_notice(
        "<strong>Model Prediction Notice:</strong> Fraud-risk probabilities and verification "
        "flags are statistical estimates from a model trained on historical EMSCAD data—not "
        "verified fraud findings. Always verify flagged postings independently via official channels.",
        tone="info",
    )
