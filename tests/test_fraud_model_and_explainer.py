"""Unit tests for fraud detection pipeline, Joblib persistence, and explainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.fraud_detection.explainer import classify_risk_tier, explain_prediction
from src.fraud_detection.model import (
    load_fraud_model,
    predict_fraud_risk,
    save_fraud_artifacts,
    train_and_evaluate,
)


def _make_synthetic_emscad(n_legit: int = 40, n_fraud: int = 12) -> pd.DataFrame:
    rows = []
    for i in range(n_legit):
        rows.append(
            {
                "title": f"Senior Software Engineer {i}",
                "location": "US, NY, New York",
                "department": "Engineering",
                "company_profile": "Established cloud analytics company building enterprise software.",
                "description": f"Design scalable Python microservices and PostgreSQL databases for team {i}.",
                "requirements": "3+ years Python, SQL, REST APIs, unit testing.",
                "benefits": "Health insurance, 401k, paid time off.",
                "telecommuting": 0,
                "has_company_logo": 1,
                "has_questions": 1,
                "employment_type": "Full-time",
                "required_experience": "Mid-Senior level",
                "required_education": "Bachelor's Degree",
                "industry": "Computer Software",
                "function": "Engineering",
                "salary_range": "110000-140000",
                "fraudulent": 0,
            }
        )
    for i in range(n_fraud):
        rows.append(
            {
                "title": f"Urgent Work From Home Data Entry Clerk {i}",
                "location": "US, FL",
                "department": "",
                "company_profile": "",
                "description": f"Earn weekly cash fast from home! No experience needed, wire transfer setup #{i}.",
                "requirements": "Send bank details and personal ID via email_token immediately.",
                "benefits": "Instant daily payout",
                "telecommuting": 1,
                "has_company_logo": 0,
                "has_questions": 0,
                "employment_type": "Part-time",
                "required_experience": "Entry level",
                "required_education": "",
                "industry": "",
                "function": "",
                "salary_range": "",
                "fraudulent": 1,
            }
        )
    return pd.DataFrame(rows)


def test_train_evaluate_and_joblib_roundtrip(tmp_path: Path) -> None:
    df = _make_synthetic_emscad()
    pipeline, metrics, _, test_df = train_and_evaluate(df, min_df=1)

    assert metrics["split_summary"]["leakage_check"]["leakage_free"] is True
    for key in ("precision", "recall", "f1_score", "pr_auc", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0

    cm = metrics["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == len(test_df)

    model_file = tmp_path / "fraud.joblib"
    metrics_file = tmp_path / "metrics.json"
    save_fraud_artifacts(pipeline, metrics, model_path=model_file, metrics_path=metrics_file)

    loaded = load_fraud_model(model_file)
    probs_orig = predict_fraud_risk(pipeline, test_df)
    probs_loaded = predict_fraud_risk(loaded, test_df)
    assert np.allclose(probs_orig, probs_loaded)


def test_explainer_returns_faithful_feature_contributions() -> None:
    df = _make_synthetic_emscad()
    pipeline, _, _, _ = train_and_evaluate(df, min_df=1)

    suspicious_ad = {
        "title": "Urgent Work From Home Clerk",
        "company_profile": "",
        "description": "Earn weekly cash fast from home! Send bank details.",
        "requirements": "No experience needed.",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_questions": 0,
    }
    explanation = explain_prediction(pipeline, suspicious_ad, top_k=5)

    assert 0.0 <= explanation["fraud_probability"] <= 1.0
    expected_prob = float(1.0 / (1.0 + np.exp(-explanation["total_logit"])))
    assert abs(explanation["fraud_probability"] - expected_prob) < 1e-3
    assert all(d["contribution"] > 0 for d in explanation["top_fraud_drivers"])
    assert all(d["contribution"] < 0 for d in explanation["top_legitimate_drivers"])


def test_classify_risk_tier_thresholds() -> None:
    assert classify_risk_tier(0.10) == "Low Risk"
    assert classify_risk_tier(0.30) == "Moderate Risk"
    assert classify_risk_tier(0.59) == "Moderate Risk"
    assert classify_risk_tier(0.60) == "High Risk"
    assert classify_risk_tier(0.95) == "High Risk"
