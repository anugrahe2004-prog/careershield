"""In-memory PDF résumé extraction using PyMuPDF (fitz)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import BinaryIO

import pymupdf as fitz

_WHITESPACE_RE = re.compile(r"[ \t]+")
_NEWLINES_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ParsedResume:
    """In-memory representation of extracted résumé text without personal storage."""

    text: str
    page_count: int
    word_count: int
    char_count: int


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> ParsedResume:
    """Extract text from raw PDF bytes strictly in memory using PyMuPDF.

    Args:
        pdf_bytes: Binary contents of an uploaded PDF résumé.

    Returns:
        ParsedResume with cleaned text and non-identifying structural counts.

    Raises:
        ValueError: If input is empty, invalid, encrypted, or yields no text.
    """
    if not pdf_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Unable to open PDF document: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise ValueError(
                "PDF document is encrypted/password-protected and cannot be read."
            )

        page_count = doc.page_count
        pages_text: list[str] = []
        for page in doc:
            page_text = page.get_text("text")
            if page_text:
                pages_text.append(page_text)
    finally:
        doc.close()

    raw_combined = "\n".join(pages_text)
    cleaned = _normalize_resume_text(raw_combined)
    if not cleaned:
        raise ValueError(
            "No extractable text found in the PDF. Scanned image-only PDFs require OCR."
        )

    return ParsedResume(
        text=cleaned,
        page_count=page_count,
        word_count=len(cleaned.split()),
        char_count=len(cleaned),
    )


def extract_text_from_pdf_stream(file_obj: BinaryIO) -> ParsedResume:
    """Read a file-like binary stream and extract PDF text in memory."""
    data = file_obj.read()
    return extract_text_from_pdf_bytes(data)


def _normalize_resume_text(text: str) -> str:
    """Normalize line breaks and horizontal whitespace while preserving structure."""
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    joined = "\n".join(line for line in lines if line)
    return _NEWLINES_RE.sub("\n\n", joined).strip()
