"""Career development comparison against a selected or custom job description."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import JOB_CATALOG_PATH
from src.recommendation.embedder import build_job_semantic_text
from src.recommendation.skills import compare_skills, extract_skills, extract_skills_with_categories
from src.ui.components import render_page_header, render_skill_pills
from src.ui.navigation import set_active_page
from src.ui.theme import PALETTE, apply_plotly_theme


def render_skill_gap_page() -> None:
    render_page_header("CAREER JOURNEY / 03", "Skill Insights", "Compare skills detected in your resume with a target role.")
    if not st.session_state.get("resume_text"):
        st.info("Build a profile before comparing resume skills with a role.")
        st.button("Open Your Profile", type="primary", on_click=set_active_page, args=("profile",), key="skills_profile_cta")
        return
    mode = st.radio("Target job", ["Recommended catalog", "Custom job description"], horizontal=True, key="skill_mode")
    target_text, title = "", "Target role"
    if mode == "Recommended catalog":
        base = st.session_state.get("recommendations_df")
        if base is None:
            if not JOB_CATALOG_PATH.exists():
                st.error("Job catalog is unavailable.")
                return
            base = pd.read_csv(JOB_CATALOG_PATH)
        selected_id = st.session_state.get("skill_gap_target_job_id")
        match = base.loc[[int(selected_id)]] if selected_id is not None and str(selected_id).isdigit() and int(selected_id) in base.index else base.iloc[0:0]
        index = int(match.index[0]) if not match.empty else 0
        rows = list(base.iterrows())
        options = list(range(len(rows)))
        default = next((i for i, (idx, _) in enumerate(rows) if idx == index), 0)
        selected = st.selectbox("Select a role", options, index=default, format_func=lambda i: str(rows[i][1].get("title", "Untitled role")), key="skill_target_selector")
        row = rows[selected][1]
        title, target_text = str(row.get("title", "Target role")), build_job_semantic_text(row)
    else:
        title = st.text_input("Target role title", "Target Machine Learning Role", key="custom_target_title")
        target_text = st.text_area("Job description and requirements", height=160, placeholder="Paste a job description…", key="custom_target_desc")
    if not target_text.strip():
        st.info("Enter or select a job description to see skill coverage.")
        return
    resume_skills = st.session_state.get("resume_skills", [])
    resume_cats = st.session_state.get("resume_skill_categories", {})
    job_skills, job_cats = extract_skills(target_text), extract_skills_with_categories(target_text)
    comp = compare_skills(resume_skills, job_skills)
    st.session_state["skill_insights_viewed"] = True
    st.subheader(title)
    if not job_skills:
        st.info("No required skills from the current vocabulary were detected in this description. Coverage cannot be calculated.")
    else:
        coverage = comp["skill_match_ratio"]
        fig = go.Figure(go.Pie(values=[comp["matched_count"], comp["missing_count"]], labels=["Detected in resume", "Not detected"], hole=0.74, sort=False, marker_colors=[PALETTE["risk_low"], PALETTE["border"]], textinfo="none", hovertemplate="%{label}: %{value}<extra></extra>"))
        fig.update_layout(annotations=[dict(text=f"{coverage:.0%}<br><sup>coverage</sup>", x=.5, y=.5, showarrow=False, font=dict(size=22, color=PALETTE["text_primary"]))])
        a, b = st.columns([1, 2], gap="large")
        with a:
            st.plotly_chart(apply_plotly_theme(fig, height=260, show_legend=False, show_ygrid=False), width="stretch", config={"displayModeBar": False})
            st.caption(f"{comp['matched_count']} of {len(job_skills)} detected required skills are represented in the resume.")
        with b:
            x, y = st.columns(2)
            with x:
                st.markdown("**Skills matched**")
                render_skill_pills(comp["matched_skills"], "matched", "No overlap detected")
            with y:
                st.markdown("**Not detected in resume**")
                render_skill_pills(comp["missing_skills"], "missing", "All detected job skills appear in resume")
        st.caption("‘Not detected’ describes the resume text only; it does not establish that a candidate lacks that skill.")
    if comp["additional_resume_skills"]:
        with st.expander(f"Additional resume skills ({len(comp['additional_resume_skills'])})"):
            render_skill_pills(comp["additional_resume_skills"], "accent")
    cats = sorted(set(resume_cats) | set(job_cats))
    if cats and job_skills:
        rows = []
        for category in cats:
            resume_set, job_set = set(resume_cats.get(category, [])), set(job_cats.get(category, []))
            rows.append((category, len(resume_set & job_set), len(job_set - resume_set)))
        frame = pd.DataFrame(rows, columns=["Category", "Detected in resume", "Not detected"])
        fig = go.Figure()
        fig.add_bar(name="Detected in resume", x=frame.Category, y=frame["Detected in resume"], marker_color=PALETTE["risk_low"])
        fig.add_bar(name="Not detected", x=frame.Category, y=frame["Not detected"], marker_color=PALETTE["amber"])
        fig.update_layout(barmode="group", xaxis_title="Skill category", yaxis_title="Skill count")
        st.subheader("Coverage by category")
        st.plotly_chart(apply_plotly_theme(fig, height=330), width="stretch")
    with st.expander("Detailed skill breakdown", expanded=False):
        st.caption("Skills grouped by category. ‘Not detected’ refers only to the resume text.")
        detail_categories = sorted(set(job_cats) | set(resume_cats))
        if not detail_categories:
            st.info("No skills from the current vocabulary were detected in either text.")
        for category in detail_categories:
            required = job_cats.get(category, [])
            detected = resume_cats.get(category, [])
            with st.container(border=True):
                st.markdown(f"**{category}**")
                target_col, resume_col = st.columns(2, gap="large")
                with target_col:
                    st.caption(f"In target role · {len(required)}")
                    render_skill_pills(required, "accent", "No skills detected in this category")
                with resume_col:
                    st.caption(f"Detected in resume · {len(detected)}")
                    render_skill_pills(detected, "matched", "None detected in this category")
