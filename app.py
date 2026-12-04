"""Main Streamlit entry point for CareerShield AI."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.navigation import render_sidebar
from src.ui.pages.manual_analysis import render_manual_analysis_page
from src.ui.pages.model_evaluation import render_model_evaluation_page
from src.ui.pages.overview import render_overview_page
from src.ui.pages.recommendations import render_recommendations_page
from src.ui.pages.resume_upload import render_resume_upload_page
from src.ui.pages.skill_gap import render_skill_gap_page
from src.ui.state import init_session_state

_STYLES_PATH = Path(__file__).resolve().parent / "src" / "ui" / "styles.css"

PAGE_DISPATCH = {
    "overview": render_overview_page,
    "profile": render_resume_upload_page,
    "discover": render_recommendations_page,
    "skills": render_skill_gap_page,
    "safety": render_manual_analysis_page,
    "evaluation": render_model_evaluation_page,
}


def _inject_styles() -> None:
    """Load and inject the centralized Precision Trust Intelligence CSS."""
    if _STYLES_PATH.exists():
        css = _STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def main() -> None:
    """Configure page layout, inject design system, and dispatch active view."""
    st.set_page_config(
        page_title="CareerShield AI — Trust-Aware Job Intelligence",
        page_icon=":material/verified_user:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    _inject_styles()

    active_page = render_sidebar()
    # A page-specific key remounts this content area only when navigating,
    # enabling a short CSS fade without adding JavaScript or affecting widgets.
    with st.container(key=f"page-transition-{active_page}"):
        PAGE_DISPATCH[active_page]()


if __name__ == "__main__":
    main()
