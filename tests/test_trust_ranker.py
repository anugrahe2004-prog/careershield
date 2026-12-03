"""Unit tests for trust-aware ranking combining relevance and fraud risk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ranking.trust_ranker import (
    assess_risk_status,
    normalize_relevance_scores,
    rank_jobs_with_trust,
)


def test_normalize_relevance_scores_handles_negatives_and_ties() -> None:
    scores = normalize_relevance_scores([-0.4, 0.2, 0.8], method="minmax")
    assert np.allclose(scores, [0.0, 0.25, 1.0])

    ties = normalize_relevance_scores([0.5, 0.5], method="minmax")
    assert np.allclose(ties, [0.5, 0.5])


def test_rank_jobs_with_trust_penalizes_high_risk_postings() -> None:
    df = pd.DataFrame(
        [
            {"job_id": 1, "title": "High Rel Risky", "cosine_similarity": 0.90, "fraud_risk": 0.85},
            {"job_id": 2, "title": "Good Rel Safe", "cosine_similarity": 0.80, "fraud_risk": 0.05},
            {"job_id": 3, "title": "Low Rel Safe", "cosine_similarity": 0.20, "fraud_risk": 0.02},
        ]
    )

    # With zero penalty, pure relevance order holds
    no_penalty = rank_jobs_with_trust(df, fraud_penalty=0.0)
    assert list(no_penalty["job_id"]) == [1, 2, 3]

    # With penalty lambda=0.8, risky job 1 is demoted below safe job 2
    penalized = rank_jobs_with_trust(df, fraud_penalty=0.8)
    assert list(penalized["job_id"]) == [2, 1, 3]

    job1_row = penalized[penalized["job_id"] == 1].iloc[0]
    assert job1_row["verification_flag"] == True  # noqa: E712
    assert job1_row["risk_tier"] == "High Risk"
    assert job1_row["rank_shift"] < 0  # demoted relative to relevance_rank
    assert "normalized_relevance" in penalized.columns
    assert "fraud_risk" in penalized.columns


def test_rank_jobs_with_trust_rejects_negative_penalty() -> None:
    df = pd.DataFrame([{"cosine_similarity": 0.5, "fraud_risk": 0.1}])
    with pytest.raises(ValueError, match="non-negative"):
        rank_jobs_with_trust(df, fraud_penalty=-0.1)


def test_assess_risk_status_tiers() -> None:
    tier_low, flag_low, _ = assess_risk_status(0.12)
    assert tier_low == "Low Risk"
    assert flag_low is False

    tier_mod, flag_mod, _ = assess_risk_status(0.45)
    assert tier_mod == "Moderate Risk"
    assert flag_mod is False

    tier_high, flag_high, msg = assess_risk_status(0.75)
    assert tier_high == "High Risk"
    assert flag_high is True
    assert "independent verification" in msg.lower()
