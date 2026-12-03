"""Curated technical skill extraction and skill-gap comparison."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.config import SKILLS_VOCAB_PATH


@dataclass(frozen=True)
class SkillEntry:
    """Compiled skill matcher for one canonical technical skill."""

    canonical: str
    category: str
    patterns: tuple[re.Pattern[str], ...]


def _compile_alias_pattern(alias: str, case_sensitive: bool = False) -> re.Pattern[str]:
    """Compile a boundary-aware regex pattern handling punctuation skills like C++ or .NET."""
    escaped = re.escape(alias.strip())
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", flags)


@lru_cache(maxsize=4)
def load_skill_vocabulary(
    vocab_path: Path | str = SKILLS_VOCAB_PATH,
) -> tuple[SkillEntry, ...]:
    """Load and compile curated skill vocabulary entries from JSON."""
    path = Path(vocab_path)
    if not path.exists():
        raise FileNotFoundError(f"Skills vocabulary file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    entries: list[SkillEntry] = []
    for item in payload.get("skills", []):
        patterns: list[re.Pattern[str]] = []
        for alias in item.get("aliases", []):
            if alias and alias.strip():
                patterns.append(_compile_alias_pattern(alias, case_sensitive=False))
        for cs_alias in item.get("case_sensitive_aliases", []):
            if cs_alias and cs_alias.strip():
                patterns.append(_compile_alias_pattern(cs_alias, case_sensitive=True))

        entries.append(
            SkillEntry(
                canonical=item["canonical"],
                category=item.get("category", "General"),
                patterns=tuple(patterns),
            )
        )
    return tuple(entries)


def extract_skills(
    text: str,
    vocabulary: tuple[SkillEntry, ...] | None = None,
) -> list[str]:
    """Extract sorted canonical technical skills found in text."""
    if not text or not text.strip():
        return []

    vocab = vocabulary if vocabulary is not None else load_skill_vocabulary()
    found: list[str] = []
    for entry in vocab:
        if any(pattern.search(text) for pattern in entry.patterns):
            found.append(entry.canonical)
    return sorted(found)


def extract_skills_with_categories(
    text: str,
    vocabulary: tuple[SkillEntry, ...] | None = None,
) -> dict[str, list[str]]:
    """Extract canonical skills grouped by category."""
    vocab = vocabulary if vocabulary is not None else load_skill_vocabulary()
    grouped: dict[str, list[str]] = {}
    if not text or not text.strip():
        return grouped

    for entry in vocab:
        if any(pattern.search(text) for pattern in entry.patterns):
            grouped.setdefault(entry.category, []).append(entry.canonical)

    for cat in grouped:
        grouped[cat].sort()
    return grouped


def compare_skills(
    resume_skills: list[str] | set[str],
    job_skills: list[str] | set[str],
) -> dict[str, Any]:
    """Compare résumé skills against required/mentioned job skills.

    Returns:
        Dictionary containing matched skills, missing job skills (skill gap),
        additional résumé skills, and match ratio.
    """
    resume_set = set(resume_skills)
    job_set = set(job_skills)

    matched = sorted(resume_set.intersection(job_set))
    missing = sorted(job_set.difference(resume_set))
    additional = sorted(resume_set.difference(job_set))

    match_ratio = (
        round(len(matched) / len(job_set), 4) if job_set else None
    )

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "additional_resume_skills": additional,
        "matched_count": len(matched),
        "missing_count": len(missing),
        "job_skill_count": len(job_set),
        "resume_skill_count": len(resume_set),
        "skill_match_ratio": match_ratio,
    }
