"""Build a local non-scraped job catalog & CPU embeddings from EMSCAD held-out test postings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CATALOG_EMBEDDINGS_PATH,
    EMSCAD_CSV_PATH,
    FRAUD_MODEL_PATH,
    JOB_CATALOG_PATH,
    RANDOM_STATE,
)
from src.fraud_detection.model import load_fraud_model, predict_fraud_risk, split_dataset
from src.recommendation.embedder import build_job_semantic_text, encode_texts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build local prototype job catalog from held-out EMSCAD test split."
    )
    parser.add_argument("--data", type=Path, default=EMSCAD_CSV_PATH)
    parser.add_argument("--model", type=Path, default=FRAUD_MODEL_PATH)
    parser.add_argument("--catalog-out", type=Path, default=JOB_CATALOG_PATH)
    parser.add_argument("--embeddings-out", type=Path, default=CATALOG_EMBEDDINGS_PATH)
    parser.add_argument("--legit-count", type=int, default=180)
    parser.add_argument("--risky-count", type=int, default=20)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    _, test_df, _ = split_dataset(df, deduplicate=True)
    fraud_model = load_fraud_model(args.model)

    # Filter postings with substantive descriptions for realistic recommendations
    non_empty = test_df[test_df["description"].fillna("").str.len() > 120].copy()

    # Sample strictly from held-out test split (never training rows) to prevent leakage.
    legit_pool = non_empty[non_empty["fraudulent"] == 0]
    risky_pool = non_empty[non_empty["fraudulent"] == 1]

    # Prioritize diverse technical, data, engineering, and business postings
    tech_mask = legit_pool["title"].fillna("").str.contains(
        r"engineer|developer|data|analyst|python|software|scientist|cloud|devops|security|product|designer",
        case=False,
        regex=True,
    )
    tech_legit = legit_pool[tech_mask]
    other_legit = legit_pool[~tech_mask]

    n_tech = min(len(tech_legit), int(args.legit_count * 0.75))
    n_other = min(len(other_legit), args.legit_count - n_tech)

    sampled_legit = pd.concat(
        [
            tech_legit.sample(n=n_tech, random_state=RANDOM_STATE),
            other_legit.sample(n=n_other, random_state=RANDOM_STATE),
        ]
    )
    sampled_risky = risky_pool.sample(
        n=min(len(risky_pool), args.risky_count), random_state=RANDOM_STATE
    )

    catalog = pd.concat([sampled_legit, sampled_risky], ignore_index=True)
    catalog = catalog.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    # Score fraud risk using the trained model (never expose ground truth to ranker)
    catalog["fraud_risk"] = predict_fraud_risk(fraud_model, catalog).round(4)

    keep_cols = [
        "job_id",
        "title",
        "location",
        "department",
        "salary_range",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "telecommuting",
        "has_company_logo",
        "has_questions",
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
        "fraud_risk",
    ]
    catalog_clean = catalog[[c for c in keep_cols if c in catalog.columns]].copy()

    args.catalog_out.parent.mkdir(parents=True, exist_ok=True)
    catalog_clean.to_csv(args.catalog_out, index=False)

    print(
        f"Encoding {len(catalog_clean)} catalog jobs with all-MiniLM-L6-v2 on CPU ..."
    )
    texts = [build_job_semantic_text(row) for _, row in catalog_clean.iterrows()]
    embeddings = encode_texts(texts, normalize=True)

    args.embeddings_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.embeddings_out, embeddings)

    print(
        f"Saved catalog ({len(catalog_clean)} jobs) -> {args.catalog_out}\n"
        f"Saved embeddings {embeddings.shape} -> {args.embeddings_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
