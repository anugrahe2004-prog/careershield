"""Semantic embedding generation and cosine-similarity job recommendation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.config import EMBEDDING_DEVICE, SENTENCE_TRANSFORMER_MODEL
from src.recommendation.skills import compare_skills, extract_skills, load_skill_vocabulary


class EmbeddingEncoder(Protocol):
    """Protocol for SentenceTransformer-compatible encoders (eases unit testing)."""

    def encode(
        self,
        sentences: list[str] | str,
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode input text(s) into dense vector representations."""
        ...


@lru_cache(maxsize=2)
def load_embedding_model(
    model_name: str = SENTENCE_TRANSFORMER_MODEL,
    device: str = EMBEDDING_DEVICE,
) -> Any:
    """Load the pretrained Sentence Transformer model on CPU.

    Tries local Hugging Face cache first to avoid slow network retries when offline.
    """
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name, device=device)


def build_job_semantic_text(row: pd.Series | dict[str, Any]) -> str:
    """Construct a clean semantic representation of a job posting for embedding."""
    fields = [
        ("Title", "title"),
        ("Department", "department"),
        ("Industry", "industry"),
        ("Function", "function"),
        ("Description", "description"),
        ("Requirements", "requirements"),
        ("Benefits", "benefits"),
    ]
    sections: list[str] = []
    for label, col in fields:
        val = row.get(col, "") if isinstance(row, dict) else row.get(col, "")
        if val is not None and not (isinstance(val, float) and pd.isna(val)):
            text = str(val).strip()
            if text and text.lower() != "nan":
                sections.append(f"{label}: {text}")
    return "\n".join(sections)


def encode_texts(
    texts: list[str],
    encoder: EmbeddingEncoder | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Generate dense embeddings for a list of texts on CPU."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = encoder if encoder is not None else load_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


def compute_cosine_scores(
    resume_embedding: np.ndarray,
    job_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between one résumé vector and all job vectors."""
    if job_embeddings.size == 0:
        return np.array([], dtype=np.float32)

    res_2d = np.atleast_2d(resume_embedding)
    sims = cosine_similarity(res_2d, job_embeddings)[0]
    return np.asarray(sims, dtype=np.float32)


def recommend_jobs(
    resume_text: str,
    catalog_df: pd.DataFrame,
    job_embeddings: np.ndarray | None = None,
    encoder: EmbeddingEncoder | None = None,
    top_k: int | None = None,
) -> pd.DataFrame:
    """Rank jobs in catalog_df by semantic cosine similarity and compute skill gaps.

    Note: Résumé text and its embedding are kept strictly in memory.
    """
    if catalog_df.empty:
        return catalog_df.copy()

    model = encoder if encoder is not None else load_embedding_model()
    resume_emb = encode_texts([resume_text], encoder=model, normalize=True)[0]

    if job_embeddings is None:
        job_texts = [build_job_semantic_text(row) for _, row in catalog_df.iterrows()]
        job_embeddings = encode_texts(job_texts, encoder=model, normalize=True)

    similarities = compute_cosine_scores(resume_emb, job_embeddings)

    vocab = load_skill_vocabulary()
    resume_skills = extract_skills(resume_text, vocabulary=vocab)

    result = catalog_df.copy().reset_index(drop=True)
    result["cosine_similarity"] = similarities.astype(float)

    matched_list: list[list[str]] = []
    missing_list: list[list[str]] = []
    job_skills_list: list[list[str]] = []
    match_ratios: list[float | None] = []

    for _, row in result.iterrows():
        job_text = build_job_semantic_text(row)
        j_skills = extract_skills(job_text, vocabulary=vocab)
        comp = compare_skills(resume_skills, j_skills)
        job_skills_list.append(j_skills)
        matched_list.append(comp["matched_skills"])
        missing_list.append(comp["missing_skills"])
        match_ratios.append(comp["skill_match_ratio"])

    result["job_skills"] = job_skills_list
    result["matched_skills"] = matched_list
    result["missing_skills"] = missing_list
    result["skill_match_ratio"] = match_ratios

    result = result.sort_values(by="cosine_similarity", ascending=False).reset_index(
        drop=True
    )
    result["relevance_rank"] = np.arange(1, len(result) + 1)

    if top_k is not None:
        result = result.head(top_k).copy()

    return result
