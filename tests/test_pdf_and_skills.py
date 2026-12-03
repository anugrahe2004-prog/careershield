"""Unit tests for in-memory PDF parsing and curated skill extraction."""

from __future__ import annotations

import fitz
import pytest

from src.recommendation.pdf_parser import extract_text_from_pdf_bytes
from src.recommendation.skills import compare_skills, extract_skills


def _build_pdf_bytes(pages: list[str]) -> bytes:
    doc = fitz.open()
    for content in pages:
        page = doc.new_page()
        page.insert_text((72, 72), content)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_text_from_pdf_bytes_multi_page() -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Jane Doe\nMachine Learning Engineer\nSkills: Python, PyTorch, scikit-learn",
            "Experience:\nBuilt NLP pipelines using Hugging Face and PostgreSQL.",
        ]
    )
    parsed = extract_text_from_pdf_bytes(pdf_bytes)
    assert parsed.page_count == 2
    assert parsed.word_count >= 10
    assert "Jane Doe" in parsed.text
    assert "PostgreSQL" in parsed.text


def test_extract_text_from_pdf_bytes_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract_text_from_pdf_bytes(b"")

    with pytest.raises(ValueError, match="Unable to open PDF"):
        extract_text_from_pdf_bytes(b"not a valid pdf")

    blank_pdf = _build_pdf_bytes([""])
    with pytest.raises(ValueError, match="No extractable text"):
        extract_text_from_pdf_bytes(blank_pdf)


def test_extract_skills_handles_aliases_and_special_tokens() -> None:
    text = (
        "Experienced with Python, sklearn, C++, .NET, postgres, and NLP. "
        "We go to meetings daily and write R scripts."
    )
    skills = extract_skills(text)
    assert "Python" in skills
    assert "scikit-learn" in skills
    assert "C++" in skills
    assert ".NET" in skills
    assert "PostgreSQL" in skills
    assert "Natural Language Processing" in skills
    assert "R" in skills
    # Ensure common English word "go" does not falsely trigger "Go"
    assert "Go" not in skills


def test_compare_skills_computes_matched_and_missing() -> None:
    resume_skills = ["Python", "SQL", "Pandas", "Docker"]
    job_skills = ["Python", "SQL", "PyTorch", "Kubernetes"]

    comp = compare_skills(resume_skills, job_skills)
    assert comp["matched_skills"] == ["Python", "SQL"]
    assert comp["missing_skills"] == ["Kubernetes", "PyTorch"]
    assert comp["additional_resume_skills"] == ["Docker", "Pandas"]
    assert comp["skill_match_ratio"] == 0.5
