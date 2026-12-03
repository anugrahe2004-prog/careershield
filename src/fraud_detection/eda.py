"""Exploratory Data Analysis (EDA) utilities for the EMSCAD dataset."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.fraud_detection.preprocessing import clean_text, compute_text_fingerprint


def run_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive EDA statistics on the EMSCAD dataset.

    Includes class imbalance metrics, missing value rates, duplicate analysis,
    text length statistics, and structural risk indicators across classes.
    """
    total_rows = len(df)
    fraud_col = df["fraudulent"].astype(int)
    fraud_count = int((fraud_col == 1).sum())
    legit_count = int((fraud_col == 0).sum())
    fraud_rate = float(fraud_count / total_rows) if total_rows else 0.0

    # Missingness per column
    missing_rates = {
        col: round(float(df[col].isna().mean()), 4)
        for col in df.columns
    }

    # Duplicate analysis on core text fingerprint
    fingerprints = df.apply(compute_text_fingerprint, axis=1)
    unique_fingerprints = int(fingerprints.nunique())
    duplicate_rows = int(total_rows - unique_fingerprints)

    # Check how many duplicates appear inside fraudulent vs legitimate classes
    fp_df = pd.DataFrame({"fp": fingerprints, "fraudulent": fraud_col})
    conflicting_label_fps = int(
        (fp_df.groupby("fp")["fraudulent"].nunique() > 1).sum()
    )

    # Text length statistics on description
    desc_word_counts = df["description"].apply(
        lambda x: len(clean_text(x).split())
    )
    length_stats = {
        "legitimate_mean_words": round(
            float(desc_word_counts[fraud_col == 0].mean()), 2
        ),
        "fraudulent_mean_words": round(
            float(desc_word_counts[fraud_col == 1].mean()), 2
        ),
        "legitimate_median_words": round(
            float(desc_word_counts[fraud_col == 0].median()), 2
        ),
        "fraudulent_median_words": round(
            float(desc_word_counts[fraud_col == 1].median()), 2
        ),
    }

    # Key structural signals by class
    missing_profile = df["company_profile"].apply(clean_text).eq("")
    structural_signals = {}
    for label_name, mask in [("legitimate", fraud_col == 0), ("fraudulent", fraud_col == 1)]:
        subset = df[mask]
        structural_signals[label_name] = {
            "count": int(mask.sum()),
            "missing_company_profile_rate": round(float(missing_profile[mask].mean()), 4),
            "has_company_logo_rate": round(
                float(pd.to_numeric(subset["has_company_logo"], errors="coerce").fillna(0).mean()),
                4,
            ),
            "telecommuting_rate": round(
                float(pd.to_numeric(subset["telecommuting"], errors="coerce").fillna(0).mean()),
                4,
            ),
            "has_questions_rate": round(
                float(pd.to_numeric(subset["has_questions"], errors="coerce").fillna(0).mean()),
                4,
            ),
        }

    return {
        "total_rows": int(total_rows),
        "num_columns": int(df.shape[1]),
        "legitimate_count": legit_count,
        "fraudulent_count": fraud_count,
        "fraud_rate": round(fraud_rate, 4),
        "imbalance_ratio_legit_to_fraud": round(
            float(legit_count / fraud_count), 2
        )
        if fraud_count > 0
        else None,
        "unique_text_fingerprints": unique_fingerprints,
        "duplicate_rows_count": duplicate_rows,
        "duplicate_rate": round(float(duplicate_rows / total_rows), 4) if total_rows else 0.0,
        "conflicting_label_fingerprints": conflicting_label_fps,
        "missing_rates": missing_rates,
        "description_length_stats": length_stats,
        "structural_signals": structural_signals,
    }
