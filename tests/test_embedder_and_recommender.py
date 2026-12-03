"""Unit tests for semantic embedding, cosine similarity, and job recommendation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.recommendation.embedder import (
    build_job_semantic_text,
    compute_cosine_scores,
    recommend_jobs,
)


class _DeterministicKeywordEncoder:
    """Fast CPU test encoder mapping domain keywords to orthogonal unit vectors."""

    def encode(
        self,
        sentences: list[str] | str,
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        items = [sentences] if isinstance(sentences, str) else list(sentences)
        vectors = []
        for s in items:
            low = s.lower()
            v = np.array(
                [
                    1.0 if ("python" in low or "machine learning" in low or "nlp" in low) else 0.1,
                    1.0 if ("accounting" in low or "audit" in low or "tax" in low) else 0.1,
                    1.0 if ("marketing" in low or "seo" in low or "sales" in low) else 0.1,
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                norm = np.linalg.norm(v)
                if norm > 0:
                    v = v / norm
            vectors.append(v)
        return np.vstack(vectors)


def test_compute_cosine_scores_orders_similar_vectors_first() -> None:
    res = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    jobs = np.array([[0.9, 0.1, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    scores = compute_cosine_scores(res, jobs)
    assert scores[0] > scores[1]


def test_recommend_jobs_ranks_relevant_job_and_computes_skill_gap() -> None:
    catalog = pd.DataFrame(
        [
            {
                "job_id": 101,
                "title": "Tax Accountant",
                "description": "Manage corporate accounting, audit, and tax compliance.",
                "requirements": "CPA, Excel",
            },
            {
                "job_id": 102,
                "title": "NLP Machine Learning Engineer",
                "description": "Develop Python NLP and machine learning models.",
                "requirements": "Python, PyTorch, Docker, SQL",
            },
            {
                "job_id": 103,
                "title": "Digital Marketing Specialist",
                "description": "Lead SEO campaigns and outbound sales growth.",
                "requirements": "SEO, Google Analytics",
            },
        ]
    )
    resume = "Machine learning engineer skilled in Python, NLP, and SQL."
    encoder = _DeterministicKeywordEncoder()

    ranked = recommend_jobs(resume, catalog, encoder=encoder)
    assert ranked.iloc[0]["job_id"] == 102
    assert ranked.iloc[0]["relevance_rank"] == 1
    assert ranked.iloc[0]["matched_skills"] == [
        "Machine Learning",
        "Natural Language Processing",
        "Python",
        "SQL",
    ]
    assert ranked.iloc[0]["missing_skills"] == ["Docker", "PyTorch"]
    assert "Title: NLP Machine Learning Engineer" in build_job_semantic_text(
        catalog.iloc[1]
    )
