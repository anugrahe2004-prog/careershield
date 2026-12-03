"""Page 1 (Workspace): Overview landing page with Career Journey roadmap."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.components import esc, render_notice
from src.ui.navigation import get_journey_completion, set_active_page

_HERO_IMAGE = Path(__file__).resolve().parents[3] / "assets" / "careershield-hero.png"


def render_overview_page() -> None:
    """Render the CareerShield AI Overview landing page."""
    hero_copy, hero_art = st.columns([1.12, 0.88], gap="medium", vertical_alignment="center")
    with hero_copy:
        st.markdown('<div class="cs-breadcrumb">WORKSPACE / OVERVIEW</div>', unsafe_allow_html=True)
        st.markdown(
            '<h1 class="cs-page-title" style="font-size:2.275rem;">Discover opportunities with confidence.</h1>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="cs-page-subtitle">'
            "CareerShield AI pairs semantic resume-to-job matching with transparent recruitment "
            "fraud risk assessment—helping candidates evaluate role fit and spot deceptive listings before applying."
            "</p>",
            unsafe_allow_html=True,
        )
    with hero_art:
        if _HERO_IMAGE.exists():
            with st.container(key="overview_hero_art"):
                st.image(str(_HERO_IMAGE), width="stretch", caption=None)

    # Personalized session status when a resume is loaded
    has_resume = bool(st.session_state.get("resume_text"))
    completion = get_journey_completion()
    if has_resume:
        stats = st.session_state.get("resume_stats") or {}
        skill_count = len(st.session_state.get("resume_skills") or [])
        word_count = stats.get("word_count", 0)
        if not completion["discover"]:
            next_hint = "Next step: open <strong>02 — Discover Jobs</strong> to score and rank matching roles."
        elif not completion["skills"]:
            next_hint = "Next step: open <strong>03 — Skill Insights</strong> to inspect matched and missing skills."
        else:
            next_hint = "All three career journey stages are active for your current session resume."
        render_notice(
            f"<strong>Active Profile Ready:</strong> {esc(word_count)} words parsed and "
            f"<strong>{esc(skill_count)}</strong> technical skills detected in session memory. {next_hint}",
            tone="safe",
        )

    # Primary & Secondary CTAs
    cta_col1, cta_col2, _ = st.columns([1.4, 1.4, 2.2])
    with cta_col1:
        primary_label = "Discover matching jobs" if has_resume else "Build your career profile"
        primary_target = "discover" if has_resume else "profile"
        primary_icon = ":material/work_outline:" if has_resume else ":material/person:"
        st.button(
            primary_label,
            key="overview_primary_cta",
            type="primary",
            icon=primary_icon,
            width="stretch",
            on_click=set_active_page,
            args=(primary_target,),
        )
    with cta_col2:
        st.button(
            "Check a job advertisement",
            key="overview_secondary_cta",
            type="secondary",
            icon=":material/verified_user:",
            width="stretch",
            on_click=set_active_page,
            args=("safety",),
        )

    # Horizontal 3-stage Career Journey roadmap
    st.markdown(
        '<div class="cs-section-header">Your Career Journey</div>'
        '<div class="cs-section-sub">Follow three guided steps from resume parsing to trust-aware opportunity discovery.</div>',
        unsafe_allow_html=True,
    )

    journey_cards = [
        (
            "STAGE 01",
            "Build your profile",
            "Upload a PDF resume or load an anonymous sample. Text is extracted strictly in memory and matched against a curated technical skill taxonomy.",
            completion["profile"],
            "profile",
            "Open Profile",
        ),
        (
            "STAGE 02",
            "Discover opportunities",
            "Rank historical job records using semantic similarity balanced against an adjustable fraud-risk penalty, keeping relevance and risk distinct.",
            completion["discover"],
            "discover",
            "Explore Jobs",
        ),
        (
            "STAGE 03",
            "Understand your skill gaps",
            "Compare detected resume skills against any role's requirements to identify matched strengths and unrepresented skills.",
            completion["skills"],
            "skills",
            "View Insights",
        ),
    ]

    with st.container(key="overview_journey_cards"):
        j_cols = st.columns(3)
        for card_index, (col, (num, title, desc, done, target, btn_text)) in enumerate(zip(j_cols, journey_cards), start=1):
            badge = (
                '<span class="cs-risk-badge cs-risk-badge--low">Completed</span>'
                if done
                else '<span class="cs-pill">Pending</span>'
            )
            with col:
                with st.container(key=f"overview_stage_{card_index}"):
                    st.markdown(
                        f"""
                        <div class="cs-roadmap-card">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                                <span class="cs-roadmap-num" style="margin:0;">{esc(num)}</span>
                                {badge}
                            </div>
                            <div class="cs-roadmap-title">{esc(title)}</div>
                            <div class="cs-roadmap-desc">{esc(desc)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        btn_text,
                        key=f"roadmap_btn_{target}",
                        width="stretch",
                        on_click=set_active_page,
                        args=(target,),
                    )

    # Compact two-engine explanation
    st.markdown(
        '<div class="cs-section-header">Core Intelligence Engines</div>',
        unsafe_allow_html=True,
    )
    e1, e2 = st.columns(2)
    with e1:
        st.markdown(
            """
            <div class="cs-card cs-engine-card">
                <div style="font-size:0.865rem;font-weight:700;letter-spacing:0.06em;color:#2563EB;margin-bottom:0.3rem;">ENGINE 01 · RELEVANCE</div>
                <div style="font-size:1.145rem;font-weight:600;color:#0F172A;margin-bottom:0.35rem;">Semantic Career Matching</div>
                <div style="font-size:0.985rem;color:#64748B;line-height:1.55;">
                    Captures contextual alignment between candidate experience and job descriptions beyond exact keyword matching, paired with transparent skill comparisons across technical domains.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e2:
        st.markdown(
            """
            <div class="cs-card cs-engine-card">
                <div style="font-size:0.865rem;font-weight:700;letter-spacing:0.06em;color:#2563EB;margin-bottom:0.3rem;">ENGINE 02 · SAFETY</div>
                <div style="font-size:1.145rem;font-weight:600;color:#0F172A;margin-bottom:0.35rem;">Recruitment Risk Detection</div>
                <div style="font-size:0.985rem;color:#64748B;line-height:1.55;">
                    Evaluates linguistic patterns and posting metadata to surface statistical fraud-risk indicators, feature-level explanations, and independent verification prompts.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
