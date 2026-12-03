"""Unit tests for text preprocessing, deduplication, and leakage detection."""

from __future__ import annotations

import pandas as pd
import pytest

from src.fraud_detection.preprocessing import (
    clean_text,
    deduplicate_postings,
    prepare_features_dataframe,
    verify_no_duplicate_leakage,
)


def test_clean_text_strips_html_and_normalizes_emscad_tokens() -> None:
    raw = (
        "<p>Apply at #URL_ab12CD# or email #EMAIL_99ff# &amp; "
        "call #PHONE_1234#!</p> Visit https://example.com/jobs."
    )
    cleaned = clean_text(raw)
    assert "<p>" not in cleaned
    assert "&amp;" not in cleaned
    assert "url_token" in cleaned
    assert "email_token" in cleaned
    assert "phone_token" in cleaned
    assert "ab12cd" not in cleaned
    assert "example.com" not in cleaned


def test_clean_text_handles_missing_values() -> None:
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("   ") == ""
    assert clean_text("nan") == ""


def test_deduplicate_postings_removes_exact_text_duplicates() -> None:
    df = pd.DataFrame(
        [
            {
                "job_id": 1,
                "title": "Data Analyst",
                "location": "US, NY",
                "company_profile": "Acme Corp",
                "description": "Analyze SQL dashboards.",
                "requirements": "SQL and Python",
                "fraudulent": 0,
            },
            {
                "job_id": 2,
                "title": "Data Analyst",
                "location": "US, CA",  # different location, identical core text
                "company_profile": "Acme Corp",
                "description": "<p>Analyze SQL dashboards.</p>",
                "requirements": "SQL and Python",
                "fraudulent": 0,
            },
            {
                "job_id": 3,
                "title": "ML Engineer",
                "location": "US, TX",
                "company_profile": "Beta Labs",
                "description": "Build ML pipelines.",
                "requirements": "PyTorch",
                "fraudulent": 0,
            },
        ]
    )
    prepared = prepare_features_dataframe(df)
    deduped, stats = deduplicate_postings(prepared)
    assert stats["original_rows"] == 3
    assert stats["unique_rows"] == 2
    assert stats["duplicates_removed"] == 1
    assert len(deduped) == 2


def test_verify_no_duplicate_leakage_detects_overlap() -> None:
    train_df = pd.DataFrame({"text_fingerprint": ["fp_a", "fp_b"]})
    test_clean = pd.DataFrame({"text_fingerprint": ["fp_c", "fp_d"]})
    test_leaked = pd.DataFrame({"text_fingerprint": ["fp_b", "fp_e"]})

    report = verify_no_duplicate_leakage(train_df, test_clean)
    assert report["leakage_free"] is True
    assert report["overlap_count"] == 0

    with pytest.raises(ValueError, match="Duplicate leakage detected"):
        verify_no_duplicate_leakage(train_df, test_leaked)
