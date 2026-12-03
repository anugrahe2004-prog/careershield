"""Candidate profile and in-memory resume workspace."""

from __future__ import annotations

import streamlit as st

from src.recommendation.pdf_parser import extract_text_from_pdf_bytes
from src.ui.components import render_page_header, render_skill_pills
from src.ui.navigation import set_active_page
from src.ui.state import SAMPLE_ANONYMOUS_RESUME, store_parsed_resume


def render_resume_upload_page() -> None:
    render_page_header("CAREER JOURNEY / 01", "Your Profile", "Build a private, in-memory skills profile from a resume PDF.")
    uploaded = st.file_uploader("Upload a PDF resume", type=["pdf"], help="Read in memory; never saved to disk.", key="profile_pdf")
    upload_signature = (uploaded.name, getattr(uploaded, "size", None)) if uploaded is not None else None
    if uploaded is not None and st.session_state.get("profile_upload_signature") != upload_signature:
        try:
            parsed = extract_text_from_pdf_bytes(uploaded.getvalue())
            store_parsed_resume(parsed.text, parsed.page_count, parsed.word_count, parsed.char_count, uploaded.name)
            st.session_state["profile_upload_signature"] = upload_signature
        except ValueError as exc:
            st.error(f"Could not parse PDF: {exc}")
    if not st.session_state.get("resume_text"):
        st.markdown('<div class="cs-card"><strong>Your resume stays in session memory</strong><br><span class="cs-muted">Upload a PDF above or use the anonymous sample to explore the workflow.</span></div>', unsafe_allow_html=True)
        if st.button("Load anonymous sample resume", icon=":material/description:", key="profile_sample"):
            text = SAMPLE_ANONYMOUS_RESUME
            store_parsed_resume(text, 1, len(text.split()), len(text), "Anonymous sample resume")
            st.session_state["profile_upload_signature"] = None
            st.rerun()
        return

    stats = st.session_state.get("resume_stats") or {}
    skills = st.session_state.get("resume_skills") or []
    cats = st.session_state.get("resume_skill_categories") or {}
    left, right = st.columns([1.3, 2], gap="large")
    with left:
        st.markdown('<div class="cs-card"><div class="cs-eyebrow">DOCUMENT IN SESSION</div><h3>Resume profile</h3></div>', unsafe_allow_html=True)
        st.caption(stats.get("source_name", "Uploaded PDF"))
        st.caption(f"{stats.get('page_count', 0)} pages · {stats.get('word_count', 0):,} words · {stats.get('char_count', 0):,} characters")
        st.metric("Detected skills", len(skills))
        st.info("Resume text is held in session memory and is not written to disk.")
    with right:
        st.subheader("Extracted skills")
        if cats:
            for category, values in cats.items():
                st.markdown(f"**{category}**")
                render_skill_pills(list(values), "accent")
        else:
            st.caption("No skills from the current vocabulary were detected.")
    with st.expander("View extracted resume text"):
        st.text_area("Extracted resume text", value=st.session_state["resume_text"], height=220, disabled=True, label_visibility="collapsed", key="profile_text_preview")
    st.button("Discover matching jobs", type="primary", icon=":material/arrow_forward:", on_click=set_active_page, args=("discover",), key="profile_discover")
