"""Trust-aware job ranking combining normalized semantic relevance and fraud risk."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_FRAUD_PENALTY,
    HIGH_RISK_THRESHOLD,
    MODERATE_RISK_THRESHOLD,
)


def normalize_relevance_scores(
    scores: np.ndarray | list[float],
    method: str = "minmax",
) -> np.ndarray:
    """Normalize raw cosine similarity scores into [0, 1].

    Cosine similarity is first clipped at 0.0 because negative similarity
    represents semantic opposition rather than positive relevance.

    Args:
        scores: Raw cosine similarity values.
        method: ``'minmax'`` scales relative to the candidate pool [0, 1]
            (falling back to clipped values when all scores are equal);
            ``'clip'`` preserves absolute clipped values in [0, 1].
    """
    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        return arr

    clipped = np.clip(arr, 0.0, 1.0)
    if method == "clip":
        return clipped
    if method != "minmax":
        raise ValueError(f"Unsupported normalization method: {method}")

    min_val = float(clipped.min())
    max_val = float(clipped.max())
    if np.isclose(max_val, min_val):
        return clipped

    return (clipped - min_val) / (max_val - min_val)


def assess_risk_status(
    fraud_probability: float,
    moderate_threshold: float = MODERATE_RISK_THRESHOLD,
    high_threshold: float = HIGH_RISK_THRESHOLD,
) -> tuple[str, bool, str]:
    """Return (risk_tier, verification_required, advisory_message) for a score.

    Explicitly frames outputs as statistical model predictions rather than
    verified fraud determinations.
    """
    if fraud_probability >= high_threshold:
        return (
            "High Risk",
            True,
            (
                f"Flagged for independent verification: model-estimated fraud risk "
                f"({fraud_probability:.1%}) meets or exceeds {high_threshold:.0%}. "
                "Verify company domain, official careers page, and recruiter identity."
            ),
        )
    if fraud_probability >= moderate_threshold:
        return (
            "Moderate Risk",
            False,
            (
                f"Moderate model-estimated risk ({fraud_probability:.1%}). "
                "Review company profile and compensation details carefully."
            ),
        )
    return (
        "Low Risk",
        False,
        "Low model-estimated fraud risk; standard due diligence still advised.",
    )


def rank_jobs_with_trust(
    jobs_df: pd.DataFrame,
    fraud_penalty: float = DEFAULT_FRAUD_PENALTY,
    normalization_method: str = "minmax",
    moderate_threshold: float = MODERATE_RISK_THRESHOLD,
    high_threshold: float = HIGH_RISK_THRESHOLD,
) -> pd.DataFrame:
    """Re-rank recommended jobs using TrustScore = normalized_relevance - lambda * fraud_risk.

    Keeps relevance scores and fraud-risk probabilities in separate columns and
    computes rank shifts relative to pure relevance ranking.
    """
    if fraud_penalty < 0:
        raise ValueError("fraud_penalty must be non-negative (>= 0).")

    if jobs_df.empty:
        return jobs_df.copy()

    if "cosine_similarity" not in jobs_df.columns:
        raise ValueError("Input DataFrame must contain 'cosine_similarity'.")
    if "fraud_risk" not in jobs_df.columns:
        raise ValueError("Input DataFrame must contain 'fraud_risk'.")

    out = jobs_df.copy().reset_index(drop=True)
    out["raw_relevance"] = np.clip(out["cosine_similarity"].astype(float), 0.0, 1.0)
    out["normalized_relevance"] = normalize_relevance_scores(
        out["cosine_similarity"].to_numpy(), method=normalization_method
    )
    out["fraud_risk"] = np.clip(out["fraud_risk"].astype(float), 0.0, 1.0)

    # Ensure relevance_rank reflects pure semantic relevance order
    if "relevance_rank" not in out.columns:
        out["relevance_rank"] = (
            out["cosine_similarity"]
            .rank(ascending=False, method="first")
            .astype(int)
        )

    out["trust_score"] = (
        out["normalized_relevance"] - float(fraud_penalty) * out["fraud_risk"]
    )
    out["fraud_penalty_applied"] = float(fraud_penalty)

    statuses = [
        assess_risk_status(
            float(p),
            moderate_threshold=moderate_threshold,
            high_threshold=high_threshold,
        )
        for p in out["fraud_risk"]
    ]
    out["risk_tier"] = [s[0] for s in statuses]
    out["verification_flag"] = [s[1] for s in statuses]
    out["verification_notice"] = [s[2] for s in statuses]

    out = out.sort_values(
        by=["trust_score", "normalized_relevance"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)

    out["trust_rank"] = np.arange(1, len(out) + 1)
    # Positive rank_shift means job moved UP; negative means penalized DOWN
    out["rank_shift"] = out["relevance_rank"] - out["trust_rank"]
    return out
