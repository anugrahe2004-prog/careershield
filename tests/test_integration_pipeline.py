"""End-to-end integration tests across Modules 1, 2, 3, and 4."""

from __future__ import annotations

import fitz
import numpy as np
import pandas as pd

from src.fraud_detection.explainer import explain_prediction
from src.fraud_detection.model import predict_fraud_risk, train_and_evaluate
from src.ranking.trust_ranker import rank_jobs_with_trust
from src.recommendation.embedder import recommend_jobs
from src.recommendation.pdf_parser import extract_text_from_pdf_bytes


class _MockMiniLMEncoder:
    def encode(
        self,
        sentences: list[str] | str,
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        items = [sentences] if isinstance(sentences, str) else list(sentences)
        vecs = []
        for text in items:
            low = text.lower()
            v = np.array(
                [
                    1.0 if "python" in low else 0.1,
                    1.0 if "sql" in low else 0.1,
                    1.0 if "cash" in low or "home" in low else 0.1,
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def test_end_to_end_pdf_to_trust_aware_ranking() -> None:
    # 1. Create a small PDF résumé in memory
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Python Data Engineer skilled in SQL, FastAPI, Docker, and Pytest.")
    pdf_bytes = doc.tobytes()
    doc.close()

    parsed = extract_text_from_pdf_bytes(pdf_bytes)
    assert "Python" in parsed.text

    # 2. Train fraud model on synthetic EMSCAD-like records
    rows = []
    for i in range(25):
        rows.append(
            {
                "title": f"Python Backend Engineer {i}",
                "company_profile": "Established software firm.",
                "description": f"Build Python and SQL APIs for enterprise team {i}.",
                "requirements": "Python, SQL, Docker",
                "telecommuting": 0,
                "has_company_logo": 1,
                "has_questions": 1,
                "salary_range": "100000-130000",
                "fraudulent": 0,
            }
        )
    for i in range(10):
        rows.append(
            {
                "title": f"Work From Home Python Cash Clerk {i}",
                "company_profile": "",
                "description": f"Earn weekly cash fast from home! Send bank details #{i}.",
                "requirements": "No experience needed",
                "telecommuting": 1,
                "has_company_logo": 0,
                "has_questions": 0,
                "salary_range": "",
                "fraudulent": 1,
            }
        )
    pipeline, _, _, _ = train_and_evaluate(pd.DataFrame(rows), min_df=1)

    # 3. Recommend against candidate catalog containing a safe match and a risky match
    catalog = pd.DataFrame(
        [
            {
                "job_id": 1,
                "title": "Work From Home Python Cash Clerk",
                "company_profile": "",
                "description": "Earn weekly cash fast from home with Python and SQL! Send bank details.",
                "requirements": "Python, SQL",
                "telecommuting": 1,
                "has_company_logo": 0,
                "has_questions": 0,
                "salary_range": "",
            },
            {
                "job_id": 2,
                "title": "Python Backend Engineer",
                "company_profile": "Established software firm.",
                "description": "Build Python and SQL APIs for enterprise analytics.",
                "requirements": "Python, SQL, Docker, Kubernetes",
                "telecommuting": 0,
                "has_company_logo": 1,
                "has_questions": 1,
                "salary_range": "110000-140000",
            },
        ]
    )

    recs = recommend_jobs(parsed.text, catalog, encoder=_MockMiniLMEncoder())
    recs["fraud_risk"] = predict_fraud_risk(pipeline, recs)

    ranked = rank_jobs_with_trust(recs, fraud_penalty=1.0)
    assert ranked.iloc[0]["job_id"] == 2
    risky_row = ranked[ranked["job_id"] == 1].iloc[0]
    assert risky_row["verification_flag"] == True  # noqa: E712

    explanation = explain_prediction(pipeline, risky_row, top_k=5)
    assert explanation["fraud_probability"] >= 0.60


def test_ui_modules_import_cleanly() -> None:
    import app  # noqa: F401
    from src.ui.pages import (  # noqa: F401
        manual_analysis,
        model_evaluation,
        recommendations,
        resume_upload,
        skill_gap,
    )
