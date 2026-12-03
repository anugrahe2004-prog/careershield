"""Text preprocessing, metadata extraction, and duplicate-leakage detection for EMSCAD."""

from __future__ import annotations

import hashlib
import html
import re
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

from src.config import EMSCAD_TEXT_COLUMNS

# EMSCAD masks URLs, emails, and phone numbers using #URL_<id>#, #EMAIL_<id>#, #PHONE_<id>#
_EMSCAD_URL_RE = re.compile(r"#URL_[A-Za-z0-9]+#", re.IGNORECASE)
_EMSCAD_EMAIL_RE = re.compile(r"#EMAIL_[A-Za-z0-9]+#", re.IGNORECASE)
_EMSCAD_PHONE_RE = re.compile(r"#PHONE_[A-Za-z0-9]+#", re.IGNORECASE)

_RAW_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RAW_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9_\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Columns used to detect exact/near-duplicate postings before splitting
DUPLICATE_KEY_COLUMNS: tuple[str, ...] = (
    "title",
    "company_profile",
    "description",
    "requirements",
)

METADATA_FEATURE_COLUMNS: tuple[str, ...] = (
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "missing_company_profile",
    "has_salary_range",
)


def clean_text(text: Any) -> str:
    """Clean HTML, EMSCAD masked placeholders, URLs, emails, and punctuation.

    Args:
        text: Raw input value (string, NaN, or None).

    Returns:
        Normalized lowercase ASCII-friendly text string.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    raw = str(text).strip()
    if not raw or raw.lower() == "nan":
        return ""

    # Unescape HTML entities first, then strip markup if HTML tags are present.
    unescaped = html.unescape(raw)
    if "<" in unescaped and ">" in unescaped:
        soup = BeautifulSoup(unescaped, "html.parser")
        unescaped = soup.get_text(separator=" ")
        unescaped = _HTML_TAG_RE.sub(" ", unescaped)

    # Normalize EMSCAD placeholders and raw contact links into stable tokens.
    normalized = _EMSCAD_URL_RE.sub(" url_token ", unescaped)
    normalized = _EMSCAD_EMAIL_RE.sub(" email_token ", normalized)
    normalized = _EMSCAD_PHONE_RE.sub(" phone_token ", normalized)
    normalized = _RAW_URL_RE.sub(" url_token ", normalized)
    normalized = _RAW_EMAIL_RE.sub(" email_token ", normalized)

    normalized = normalized.lower()
    normalized = _NON_ALNUM_SPACE_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def build_combined_text(row: pd.Series | dict[str, Any]) -> str:
    """Combine relevant job posting fields into a single preprocessed text document.

    Args:
        row: A pandas Series or dictionary representing one job posting.

    Returns:
        Preprocessed concatenated text suitable for TF-IDF vectorization.
    """
    extra_context_cols = (
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
    )
    parts: list[str] = []
    for col in (*EMSCAD_TEXT_COLUMNS, *extra_context_cols):
        val = row.get(col, "") if isinstance(row, dict) else row.get(col, "")
        cleaned = clean_text(val)
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts)


def compute_text_fingerprint(row: pd.Series | dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint from core job text fields.

    Used to detect identical or republished postings across different job_ids
    or locations that would cause train-test duplicate leakage.
    """
    canonical_parts = [
        clean_text(row.get(col, "") if isinstance(row, dict) else row.get(col, ""))
        for col in DUPLICATE_KEY_COLUMNS
    ]
    canonical = "||".join(canonical_parts)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _to_binary_flag(value: Any, default: int = 0) -> int:
    """Convert messy boolean/numeric values into 0 or 1."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    if isinstance(value, bool):
        return int(value)
    try:
        return 1 if int(float(value)) != 0 else 0
    except (ValueError, TypeError):
        s = str(value).strip().lower()
        if s in {"true", "yes", "1", "y"}:
            return 1
        if s in {"false", "no", "0", "n", ""}:
            return 0
        return default


def prepare_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw EMSCAD or manual posting rows into model-ready features.

    Produces:
        - ``combined_text``: Cleaned concatenated text document.
        - ``text_fingerprint``: SHA-256 hash of core text fields for deduplication.
        - Binary metadata columns in ``METADATA_FEATURE_COLUMNS``.
    """
    out = df.copy()
    out["combined_text"] = out.apply(build_combined_text, axis=1)
    out["text_fingerprint"] = out.apply(compute_text_fingerprint, axis=1)

    for col in ("telecommuting", "has_company_logo", "has_questions"):
        if col in out.columns:
            out[col] = out[col].apply(_to_binary_flag)
        else:
            out[col] = 0

    if "company_profile" in out.columns:
        out["missing_company_profile"] = (
            out["company_profile"].apply(clean_text).eq("").astype(int)
        )
    else:
        out["missing_company_profile"] = 1

    if "salary_range" in out.columns:
        out["has_salary_range"] = (
            out["salary_range"].apply(clean_text).ne("").astype(int)
        )
    else:
        out["has_salary_range"] = 0

    return out


def deduplicate_postings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove duplicate postings by ``text_fingerprint`` before splitting.

    If duplicate postings have conflicting labels, retains the row with the
    higher fraud label (conservative) or first occurrence when labels agree.

    Returns:
        Tuple of (deduplicated_df, stats_dict).
    """
    work = df.copy()
    if "text_fingerprint" not in work.columns:
        work["text_fingerprint"] = work.apply(compute_text_fingerprint, axis=1)

    total_rows = len(work)
    if "fraudulent" in work.columns:
        # Sort descending on fraudulent so if a duplicate has conflicting labels,
        # the flagged fraudulent record is preserved deterministically.
        work = work.sort_values(by=["fraudulent"], ascending=False, kind="mergesort")

    deduped = work.drop_duplicates(subset=["text_fingerprint"], keep="first").copy()
    deduped = deduped.sort_index()

    stats = {
        "original_rows": int(total_rows),
        "unique_rows": int(len(deduped)),
        "duplicates_removed": int(total_rows - len(deduped)),
    }
    return deduped, stats


def verify_no_duplicate_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fingerprint_col: str = "text_fingerprint",
) -> dict[str, int | bool]:
    """Check and enforce zero duplicate text overlap between train and test splits.

    Raises:
        ValueError: If any text fingerprint appears in both train_df and test_df.
    """
    train_fp = set(train_df[fingerprint_col].astype(str))
    test_fp = set(test_df[fingerprint_col].astype(str))
    overlap = train_fp.intersection(test_fp)

    if overlap:
        raise ValueError(
            f"Duplicate leakage detected: {len(overlap)} shared text fingerprints "
            "appear in both train and test splits."
        )

    return {
        "train_unique_fingerprints": len(train_fp),
        "test_unique_fingerprints": len(test_fp),
        "overlap_count": 0,
        "leakage_free": True,
    }
