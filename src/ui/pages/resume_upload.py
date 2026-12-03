"""Page 1: Résumé Upload & Skill Extraction (in-memory via PyMuPDF)."""

from __future__ import annotations

import streamlit as st

from src.recommendation.pdf_parser import extract_text_from_pdf_bytes
from src.recommendation.skills import extract_skills, extract_skills_with_categories
from src.ui.state import SAMPLE_ANONYMOUS_RESUME, clear_resume_session


def _store_parsed_resume(text: str, page_count: int, word_count: int, char_count: int) -> None:
    """Store parsed résumé details strictly in ephemeral Streamlit session state."""
    skills = extract_skills(text)
    categorized = extract_skills_with_categories(text)
    st.session_state["resume_text"] = text
    st.session_state["resume_stats"] = {
        "page_count": page_count,
        "word_count": word_count,
        "char_count": char_count,
    }
    st.session_state["resume_skills"] = skills
    st.session_state["resume_skill_categories"] = categorized
    # Reset cached recommendations when résumé changes
    st.session_state["recommendations_df"] = None


def render_resume_upload_page() -> None:
    """Render the Résumé Upload & Profile Extraction page."""
    st.header("Résumé Upload & Skill Extraction")
    st.markdown(
        "Upload a **PDF résumé** to extract text strictly in memory using **PyMuPDF** "
        "and identify technical skills against the curated skill vocabulary."
    )

    col_up, col_demo = st.columns([2, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload PDF Résumé (processed in memory only)",
            type=["pdf"],
            help="File bytes are read directly into RAM and never written to disk.",
        )
    with col_demo:
        st.markdown("##### Quick Demo Option")
        if st.button("Load Anonymous Sample Résumé", use_container_width=True):
            _store_parsed_resume(
                SAMPLE_ANONYMOUS_RESUME,
                page_count=1,
                word_count=len(SAMPLE_ANONYMOUS_RESUME.split()),
                char_count=len(SAMPLE_ANONYMOUS_RESUME),
            )
            st.success("Loaded anonymous sample résumé into session memory.")

    if uploaded_file is not None:
        try:
            parsed = extract_text_from_pdf_bytes(uploaded_file.getvalue())
            _store_parsed_resume(
                parsed.text,
                page_count=parsed.page_count,
                word_count=parsed.word_count,
                char_count=parsed.char_count,
            )
            st.success(
                f"Extracted {parsed.word_count:,} words across {parsed.page_count} page(s) in memory."
            )
        except ValueError as exc:
            st.error(f"Could not parse PDF: {exc}")

    if not st.session_state.get("resume_text"):
        st.info("Upload a PDF résumé or load the anonymous sample résumé to begin.")
        return

    stats = st.session_state["resume_stats"]
    skills = st.session_state["resume_skills"]
    categorized = st.session_state["resume_skill_categories"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pages", stats["page_count"])
    m2.metric("Words", f"{stats['word_count']:,}")
    m3.metric("Characters", f"{stats['char_count']:,}")
    m4.metric("Skills Detected", len(skills))

    st.subheader("Extracted Technical Skills by Category")
    if categorized:
        cols = st.columns(min(3, len(categorized)))
        for idx, (category, cat_skills) in enumerate(categorized.items()):
            with cols[idx % len(cols)]:
                st.markdown(f"**{category}**")
                st.write(", ".join(f"`{s}`" for s in cat_skills))
    else:
        st.warning("No technical skills from the curated vocabulary were detected.")

    with st.expander("Preview Extracted Résumé Text (Session Only)"):
        st.text_area(
            "Extracted text",
            value=st.session_state["resume_text"],
            height=240,
            disabled=True,
            label_visibility="collapsed",
        )
        if st.button("Erase Résumé Text from Session"):
            clear_resume_session()
            st.rerun()
