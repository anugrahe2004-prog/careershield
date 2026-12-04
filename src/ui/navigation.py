"""Grouped sidebar navigation and session-aware Career Journey tracking."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from src.ui.state import clear_resume_session


@dataclass(frozen=True)
class NavItem:
    """Sidebar navigation item definition."""

    key: str
    label: str
    group: str
    icon: str


NAV_ITEMS: tuple[NavItem, ...] = (
    NavItem("overview", "Overview", "WORKSPACE", ":material/dashboard:"),
    NavItem("profile", "Your profile", "CAREER JOURNEY", ":material/person:"),
    NavItem("discover", "Discover jobs", "CAREER JOURNEY", ":material/work_outline:"),
    NavItem("skills", "Skill insights", "CAREER JOURNEY", ":material/analytics:"),
    NavItem("safety", "Job safety check", "VERIFICATION", ":material/gpp_maybe:"),
    NavItem("evaluation", "Model performance", "RESEARCH", ":material/monitoring:"),
)

VALID_PAGE_KEYS: set[str] = {item.key for item in NAV_ITEMS}


def set_active_page(page_key: str) -> None:
    """Callback to navigate cleanly between pages."""
    if page_key in VALID_PAGE_KEYS:
        st.session_state["active_page"] = page_key


def get_journey_completion() -> dict[str, bool]:
    """Derive actual completion of Career Journey stages from session state."""
    profile_done = bool(st.session_state.get("resume_text"))
    discover_done = profile_done and (st.session_state.get("recommendations_df") is not None)
    skills_done = profile_done and bool(st.session_state.get("skill_insights_viewed"))
    return {
        "profile": profile_done,
        "discover": discover_done,
        "skills": skills_done,
    }


def _render_journey_rail(active_page: str, completion: dict[str, bool]) -> None:
    """Render clickable career stages with a connected, state-aware stepper."""
    stages = [
        ("profile", "Your profile", "01"),
        ("discover", "Discover jobs", "02"),
        ("skills", "Skill insights", "03"),
    ]
    with st.sidebar.container(key="career_journey_stepper"):
        for index, (key, text, number) in enumerate(stages):
            is_active = active_page == key
            is_done = completion[key] and not is_active
            marker = "✓" if is_done else number
            state_class = "active" if is_active else "done" if is_done else "pending"
            last_class = " cs-step-marker--last" if index == len(stages) - 1 else ""
            with st.container(key=f"career_step_{key}"):
                circle_col, label_col = st.columns([0.42, 3.5], gap="small", vertical_alignment="center")
                with circle_col:
                    st.markdown(
                        f'<div class="cs-step-marker cs-step-marker--{state_class}{last_class}">{marker}</div>',
                        unsafe_allow_html=True,
                    )
                with label_col:
                    st.button(
                        text,
                        key=f"nav_{key}",
                        type="primary" if is_active else "secondary",
                        on_click=set_active_page,
                        args=(key,),
                        help=f"Open {text}",
                        width="stretch",
                    )


def _render_sidebar_privacy_footer() -> None:
    """Render compact privacy status and a single Clear Resume button when loaded."""
    has_resume = bool(st.session_state.get("resume_text"))
    st.sidebar.markdown('<div class="cs-sidebar-footer-rule"></div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="cs-sidebar-privacy"><span class="cs-privacy-dot">●</span>'
        '<span class="cs-footer-label">Local ML engine</span></div>',
        unsafe_allow_html=True,
    )
    if has_resume:
        with st.sidebar.container(key="sidebar_clear_resume"):
            st.button(
                "Clear Resume",
                key="sidebar_clear_resume_btn",
                icon=":material/delete_outline:",
                type="secondary",
                on_click=clear_resume_session,
                help="Clear the resume and dependent candidate data from this session.",
                width="stretch",
            )


def render_sidebar() -> str:
    """Render the CareerShield AI grouped sidebar and return the active page key."""
    active_page = st.session_state.get("active_page", "overview")
    if active_page not in VALID_PAGE_KEYS:
        active_page = "overview"
        st.session_state["active_page"] = active_page

    st.sidebar.markdown(
        """
        <div class="cs-brand-lockup">
            <div class="cs-brand-row">
                <div class="cs-brand-icon">
                    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                        <polyline points="9 12 11 14 15 10"/>
                    </svg>
                </div>
            <div class="cs-brand-name">CareerShield</div>
            </div>
            <div class="cs-brand-sub">Career intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    completion = get_journey_completion()
    groups_order = ("WORKSPACE", "CAREER JOURNEY", "VERIFICATION", "RESEARCH")

    for group_name in groups_order:
        if group_name == "CAREER JOURNEY":
            st.sidebar.markdown('<div class="cs-nav-group-label">CAREER JOURNEY</div>', unsafe_allow_html=True)
            _render_journey_rail(active_page, completion)
            continue
        st.sidebar.markdown(
            f'<div class="cs-nav-group-label">{group_name}</div>',
            unsafe_allow_html=True,
        )
        for item in NAV_ITEMS:
            if item.group != group_name:
                continue
            btn_type = "primary" if active_page == item.key else "secondary"
            with st.sidebar.container(key=f"sidebar_nav_{item.key}"):
                st.button(
                    item.label,
                    key=f"nav_{item.key}",
                    icon=item.icon,
                    type=btn_type,
                    width="stretch",
                    on_click=set_active_page,
                    args=(item.key,),
                )

    _render_sidebar_privacy_footer()
    return active_page
