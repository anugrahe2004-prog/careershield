"""Feature-level prediction explainability for TF-IDF + Logistic Regression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import HIGH_RISK_THRESHOLD, MODERATE_RISK_THRESHOLD
from src.fraud_detection.preprocessing import prepare_features_dataframe

_META_LABELS: dict[str, str] = {
    "telecommuting": "Metadata: Remote / Telecommuting Flag",
    "has_company_logo": "Metadata: Company Logo Present",
    "has_questions": "Metadata: Screening Questions Present",
    "missing_company_profile": "Metadata: Missing Company Profile",
    "has_salary_range": "Metadata: Salary Range Provided",
}


@dataclass(frozen=True)
class FeatureContribution:
    """Single active feature's contribution to fraud log-odds."""

    feature: str
    feature_type: str
    value: float
    weight: float
    contribution: float


def _format_feature_name(raw_name: str) -> tuple[str, str]:
    """Convert ColumnTransformer feature name to human-readable label and type."""
    if raw_name.startswith("text__"):
        return raw_name[len("text__") :], "text"
    if raw_name.startswith("meta__"):
        key = raw_name[len("meta__") :]
        return _META_LABELS.get(key, f"Metadata: {key}"), "metadata"
    return raw_name, "other"


def classify_risk_tier(probability: float) -> str:
    """Map predicted fraud probability to an interpretable risk tier."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    if probability >= MODERATE_RISK_THRESHOLD:
        return "Moderate Risk"
    return "Low Risk"


def explain_prediction(
    pipeline: Pipeline,
    posting: dict[str, Any] | pd.Series,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute exact additive log-odds contributions for a single job posting.

    In Logistic Regression, log-odds z = b + sum(w_j * x_j). Each non-zero
    feature j contributes w_j * x_j toward either Fraud (+log-odds) or
    Legitimate (-log-odds).
    """
    row_dict = posting.to_dict() if isinstance(posting, pd.Series) else dict(posting)
    prepared = prepare_features_dataframe(pd.DataFrame([row_dict]))

    features_step = pipeline.named_steps["features"]
    clf = pipeline.named_steps["classifier"]

    x_transformed = features_step.transform(prepared)
    feature_names = features_step.get_feature_names_out()
    weights = clf.coef_[0]
    intercept = float(clf.intercept_[0])

    x_csr = x_transformed.tocsr()
    row_indices = x_csr.indices
    row_values = x_csr.data

    contributions: list[FeatureContribution] = []
    total_feature_logit = 0.0
    for idx, val in zip(row_indices, row_values):
        w = float(weights[idx])
        c = float(val * w)
        total_feature_logit += c
        label, ftype = _format_feature_name(str(feature_names[idx]))
        contributions.append(
            FeatureContribution(
                feature=label,
                feature_type=ftype,
                value=round(float(val), 4),
                weight=round(w, 4),
                contribution=round(c, 4),
            )
        )

    logit = intercept + total_feature_logit
    fraud_prob = float(1.0 / (1.0 + np.exp(-logit)))

    fraud_drivers = sorted(
        (c for c in contributions if c.contribution > 0),
        key=lambda item: item.contribution,
        reverse=True,
    )[:top_k]

    legit_drivers = sorted(
        (c for c in contributions if c.contribution < 0),
        key=lambda item: item.contribution,
    )[:top_k]

    risk_tier = classify_risk_tier(fraud_prob)

    return {
        "fraud_probability": round(fraud_prob, 4),
        "legitimate_probability": round(1.0 - fraud_prob, 4),
        "risk_tier": risk_tier,
        "intercept": round(intercept, 4),
        "total_logit": round(logit, 4),
        "active_feature_count": len(contributions),
        "top_fraud_drivers": [
            {
                "feature": c.feature,
                "type": c.feature_type,
                "value": c.value,
                "weight": c.weight,
                "contribution": c.contribution,
            }
            for c in fraud_drivers
        ],
        "top_legitimate_drivers": [
            {
                "feature": c.feature,
                "type": c.feature_type,
                "value": c.value,
                "weight": c.weight,
                "contribution": c.contribution,
            }
            for c in legit_drivers
        ],
    }
