"""Main Streamlit entry point for the Explainable Trust-Aware Job Recommendation System."""

from __future__ import annotations

import streamlit as st

from src.ui.pages.manual_analysis import render_manual_analysis_page
from src.ui.pages.model_evaluation import render_model_evaluation_page
from src.ui.pages.recommendations import render_recommendations_page
from src.ui.pages.resume_upload import render_resume_upload_page
from src.ui.pages.skill_gap import render_skill_gap_page
from src.ui.state import init_session_state, render_privacy_notice

PAGES = {
    "1. Résumé Upload": render_resume_upload_page,
    "2. Job Recommendations": render_recommendations_page,
    "3. Manual Job Analysis": render_manual_analysis_page,
    "4. Skill-Gap Analysis": render_skill_gap_page,
    "5. Model Evaluation": render_model_evaluation_page,
}


def main() -> None:
    """Configure page layout and dispatch selected dashboard view."""
    st.set_page_config(
        page_title="Trust-Aware Job Recommendation System",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    st.sidebar.title("🛡️ Trust-Aware Job AI")
    st.sidebar.caption("Explainable ML & Semantic Similarity Prototype (CPU-Only)")

    selected = st.sidebar.radio(
        "Navigation",
        options=list(PAGES.keys()),
        index=0,
    )

    render_privacy_notice()
    PAGES[selected]()


if __name__ == "__main__":
    main()
