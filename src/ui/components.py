"""Reusable UI components for CareerShield AI with strict HTML escaping."""

from __future__ import annotations

import html
from typing import Callable

import streamlit as st

_SVG_ICONS: dict[str, str] = {
    "info": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
    ),
    "warn": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    ),
    "danger": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
    ),
    "safe": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<polyline points="9 12 11 14 15 10"/></svg>'
    ),
    "file": (
        '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#2563EB" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/>'
        '<line x1="16" y1="17" x2="8" y2="17"/></svg>'
    ),
}


def esc(value: object) -> str:
    """Escape dynamic user or dataset text before inserting into HTML."""
    return html.escape(str(value if value is not None else ""), quote=True)


def render_page_header(breadcrumb: str, title: str, subtitle: str) -> None:
    """Render a standardized editorial page header with breadcrumb and subtitle."""
    st.markdown(
        f"""
        <div>
            <div class="cs-breadcrumb">{esc(breadcrumb)}</div>
            <h1 class="cs-page-title">{esc(title)}</h1>
            <p class="cs-page-subtitle">{esc(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str | None = None) -> None:
    """Render a consistent section header with subtle bottom divider."""
    sub_html = f'<div class="cs-section-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="cs-section-header">{esc(title)}</div>{sub_html}',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    helper: str | None = None,
    tone: str = "blue",
) -> None:
    """Render a framed KPI metric card with tabular numerals."""
    tone_cls = f" cs-kpi-card--{tone}" if tone in {"green", "amber", "red", "slate"} else ""
    helper_html = f'<div class="cs-kpi-helper">{esc(helper)}</div>' if helper else ""
    st.markdown(
        f"""
        <div class="cs-kpi-card{tone_cls}">
            <div class="cs-kpi-label">{esc(label)}</div>
            <div class="cs-kpi-value">{esc(value)}</div>
            {helper_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notice(
    message: str,
    tone: str = "info",
    *,
    raw_html: bool = True,
) -> None:
    """Render a compact contextual notice banner with an outlined SVG icon."""
    icon_key = tone if tone in _SVG_ICONS else "info"
    icon_color = {
        "info": "#2563EB",
        "warn": "#D97706",
        "danger": "#DC2626",
        "safe": "#059669",
    }.get(tone, "#2563EB")
    body = message if raw_html else esc(message)
    st.markdown(
        f"""
        <div class="cs-notice cs-notice--{esc(tone)}">
            <span style="color:{icon_color};flex-shrink:0;margin-top:2px;">{_SVG_ICONS[icon_key]}</span>
            <div>{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_skill_pills(
    skills: list[str],
    variant: str = "neutral",
    empty_text: str = "None detected",
    max_items: int | None = None,
) -> None:
    """Render semantic skill chips inside a flex-wrap pill container."""
    if not skills:
        st.caption(empty_text)
        return

    items = skills[:max_items] if max_items is not None else skills
    cls = f"cs-pill cs-pill--{variant}" if variant in {"matched", "missing", "accent"} else "cs-pill"
    pills_html = "".join(f'<span class="{cls}">{esc(s)}</span>' for s in items)
    extra = len(skills) - len(items)
    if extra > 0:
        pills_html += f'<span class="cs-pill">+{extra} more</span>'
    st.markdown(f'<div class="cs-pill-wrap">{pills_html}</div>', unsafe_allow_html=True)


def risk_badge_html(risk_tier: str, fraud_prob: float) -> str:
    """Return HTML markup for a semantic risk tier badge."""
    if risk_tier == "High Risk":
        cls = "cs-risk-badge--high"
        label = f"High Risk · Verify · {fraud_prob:.0%}"
    elif risk_tier == "Moderate Risk":
        cls = "cs-risk-badge--moderate"
        label = f"Moderate Caution · {fraud_prob:.0%}"
    else:
        cls = "cs-risk-badge--low"
        label = f"Low Risk · {fraud_prob:.0%}"
    return f'<span class="cs-risk-badge {cls}">{esc(label)}</span>'


def render_score_meter(label: str, pct: float, value_text: str, color: str) -> None:
    """Render a clean horizontal progress bar meter for relevance or risk."""
    clamped = max(0.0, min(100.0, pct))
    st.markdown(
        f"""
        <div class="cs-meter-row">
            <div class="cs-meter-header">
                <span>{esc(label)}</span>
                <span>{esc(value_text)}</span>
            </div>
            <div class="cs-meter-track">
                <div class="cs-meter-fill" style="width:{clamped:.1f}%;background-color:{esc(color)};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_job_summary_card(
    *,
    title: str,
    location: str,
    employment_type: str,
    relevance_pct: float,
    fraud_prob: float,
    risk_tier: str,
    matched_skills: list[str],
    is_selected: bool = False,
) -> None:
    """Render a compact master-list job summary card."""
    selected_cls = " cs-job-card--selected" if is_selected else ""
    meta_parts = [p for p in (location.strip(), employment_type.strip()) if p and p.lower() != "nan"]
    meta_str = " · ".join(meta_parts) if meta_parts else "Historical EMSCAD Posting"

    chips = "".join(
        f'<span class="cs-pill cs-pill--matched">{esc(s)}</span>' for s in matched_skills[:3]
    )
    if len(matched_skills) > 3:
        chips += f'<span class="cs-pill">+{len(matched_skills) - 3}</span>'

    st.markdown(
        f"""
        <div class="cs-job-card{selected_cls}">
            <div class="cs-job-title">{esc(title)}</div>
            <div class="cs-job-meta">{esc(meta_str)}</div>
            <div class="cs-job-scores">
                <span style="color:#0F172A;font-weight:600;">Relevance: {relevance_pct:.0%}</span>
                {risk_badge_html(risk_tier, fraud_prob)}
            </div>
            <div class="cs-pill-wrap">{chips if chips else '<span class="cs-pill">No matched vocab skills</span>'}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(
    *,
    title: str,
    description: str,
    cta_label: str,
    on_cta_click: Callable[..., None],
    cta_args: tuple[object, ...] = (),
    icon: str = ":material/upload_file:",
) -> None:
    """Render a structured empty-state card with a functional cross-page CTA."""
    st.markdown(
        f"""
        <div class="cs-card" style="text-align:left;max-width:640px;margin-top:0.5rem;">
            <div style="margin-bottom:0.55rem;">{_SVG_ICONS["file"]}</div>
            <div style="font-size:1.205rem;font-weight:600;color:#0F172A;margin-bottom:0.3rem;">{esc(title)}</div>
            <div style="font-size:1.005rem;color:#64748B;line-height:1.5;margin-bottom:0.4rem;">{esc(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        cta_label,
        type="primary",
        icon=icon,
        on_click=on_cta_click,
        args=cta_args,
    )
