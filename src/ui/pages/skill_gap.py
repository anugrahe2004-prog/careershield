"""Page 4: Interactive Skill-Gap Analysis using curated technical skill vocabulary."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import JOB_CATALOG_PATH
from src.recommendation.embedder import build_job_semantic_text
from src.recommendation.skills import (
    compare_skills,
    extract_skills,
    extract_skills_with_categories,
)


def render_skill_gap_page() -> None:
    """Render the Skill-Gap Analysis page."""
    st.header("Technical Skill-Gap Analysis")
    st.markdown(
        "Compare your extracted résumé skills against any job posting using our "
        "curated, boundary-aware technical skill vocabulary."
    )

    if not st.session_state.get("resume_text"):
        st.warning("Please upload a PDF résumé (or load the sample résumé) on the **Résumé Upload** page first.")
        return

    resume_skills = st.session_state["resume_skills"]
    resume_cats = st.session_state["resume_skill_categories"]

    mode = st.radio(
        "Select Target Job Source",
        options=["Select from Recommended Catalog", "Paste Custom Job Description"],
        horizontal=True,
    )

    target_text = ""
    target_label = "Target Job"

    if mode == "Select from Recommended Catalog":
        base_df = st.session_state.get("recommendations_df")
        if base_df is None:
            if not JOB_CATALOG_PATH.exists():
                st.error("Job catalog not found. Run `scripts/build_job_catalog.py` first.")
                return
            base_df = pd.read_csv(JOB_CATALOG_PATH)

        options = [
            f"[{i + 1}] {row['title']} (Risk: {row.get('fraud_risk', 0.0):.1%})"
            for i, (_, row) in enumerate(base_df.head(50).iterrows())
        ]
        selected_idx = st.selectbox(
            "Choose a job posting to inspect",
            options=range(len(options)),
            format_func=lambda idx: options[idx],
        )
        selected_row = base_df.iloc[selected_idx]
        target_label = str(selected_row["title"])
        target_text = build_job_semantic_text(selected_row)
    else:
        target_label = st.text_input("Target Role Title", value="Target Machine Learning Role")
        target_text = st.text_area(
            "Paste Job Description & Requirements",
            height=180,
            placeholder="Paste job requirements here (e.g., Python, PyTorch, Kubernetes, PostgreSQL, AWS)...",
        )

    if not target_text.strip():
        st.info("Provide or select a job posting to analyze skill gaps.")
        return

    job_skills = extract_skills(target_text)
    job_cats = extract_skills_with_categories(target_text)
    comp = compare_skills(resume_skills, job_skills)

    st.subheader(f"Skill Comparison: {target_label}")
    m1, m2, m3, m4 = st.columns(4)
    ratio_str = (
        f"{comp['skill_match_ratio']:.0%}" if comp["skill_match_ratio"] is not None else "N/A"
    )
    m1.metric("Job Skill Coverage", ratio_str)
    m2.metric("Matched Skills", comp["matched_count"])
    m3.metric("Missing Skills (Gap)", comp["missing_count"])
    m4.metric("Additional Résumé Skills", len(comp["additional_resume_skills"]))

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.success("**Matched Skills**")
        if comp["matched_skills"]:
            for s in comp["matched_skills"]:
                st.markdown(f"- `{s}`")
        else:
            st.caption("No direct skill overlap found.")

    with col_b:
        st.warning("**Missing Skills (Upskilling Priorities)**")
        if comp["missing_skills"]:
            for s in comp["missing_skills"]:
                st.markdown(f"- `{s}`")
        else:
            st.caption("No missing skills detected from vocabulary!")

    with col_c:
        st.info("**Additional Résumé Strengths**")
        if comp["additional_resume_skills"]:
            for s in comp["additional_resume_skills"]:
                st.markdown(f"- `{s}`")
        else:
            st.caption("None")

    # Category-level breakdown chart
    all_categories = sorted(set(resume_cats.keys()).union(job_cats.keys()))
    if all_categories:
        cat_rows = []
        for cat in all_categories:
            r_set = set(resume_cats.get(cat, []))
            j_set = set(job_cats.get(cat, []))
            cat_rows.append(
                {
                    "category": cat,
                    "Matched": len(r_set.intersection(j_set)),
                    "Missing from Résumé": len(j_set.difference(r_set)),
                    "Extra in Résumé": len(r_set.difference(j_set)),
                }
            )
        cat_df = pd.DataFrame(cat_rows)
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Matched", x=cat_df["category"], y=cat_df["Matched"], marker_color="#2ca02c"))
        fig.add_trace(
            go.Bar(name="Missing (Gap)", x=cat_df["category"], y=cat_df["Missing from Résumé"], marker_color="#d62728")
        )
        fig.add_trace(
            go.Bar(name="Extra in Résumé", x=cat_df["category"], y=cat_df["Extra in Résumé"], marker_color="#1f77b4")
        )
        fig.update_layout(
            barmode="group",
            title="Skill Coverage Across Technical Categories",
            xaxis_title="Skill Category",
            yaxis_title="Number of Skills",
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)
