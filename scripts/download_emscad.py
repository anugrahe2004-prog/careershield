"""Download and validate the EMSCAD Fake Job Postings dataset locally."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EMSCAD_CSV_PATH

REQUIRED_COLUMNS = {"job_id", "title", "description", "requirements", "fraudulent"}

# Candidate public raw CSV mirrors of the EMSCAD dataset
CANDIDATE_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/hoangsonww/Spot-the-Scam-AI-Job-Fraud/master/data/fake_job_postings.csv",
    "https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv",
)


def _validate_emscad_csv(path: Path) -> tuple[bool, str]:
    """Verify the CSV exists, parses cleanly, and matches the EMSCAD schema."""
    if not path.exists() or path.stat().st_size < 100_000:
        return False, "File missing or too small."
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return False, f"CSV read error: {exc}"

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        return False, f"Missing required EMSCAD columns: {sorted(missing)}"
    if len(df) < 10000:
        return False, f"Unexpectedly small row count ({len(df)}); expected ~17,880."
    return True, f"Validated EMSCAD dataset: {len(df):,} rows, {df.shape[1]} columns."


def _discover_huggingface_csv_urls() -> list[str]:
    """Query Hugging Face Hub API for public EMSCAD / fake_job_postings CSV files."""
    urls: list[str] = []
    for query in ("fake_job_postings", "emscad"):
        try:
            resp = requests.get(
                "https://huggingface.co/api/datasets",
                params={"search": query, "limit": 10},
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            for ds in resp.json():
                ds_id = ds.get("id")
                if not ds_id:
                    continue
                tree_resp = requests.get(
                    f"https://huggingface.co/api/datasets/{ds_id}/tree/main",
                    timeout=15,
                )
                if tree_resp.status_code != 200:
                    continue
                for item in tree_resp.json():
                    fpath = item.get("path", "")
                    if fpath.lower().endswith(".csv") and "job" in fpath.lower():
                        urls.append(
                            f"https://huggingface.co/datasets/{ds_id}/resolve/main/{fpath}"
                        )
        except Exception:
            continue
    return urls


def _download_file(url: str, dest: Path) -> bool:
    """Download a candidate CSV URL to dest and validate schema."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(".tmp")
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            if resp.status_code != 200:
                return False
            with tmp_dest.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        ok, msg = _validate_emscad_csv(tmp_dest)
        if ok:
            tmp_dest.replace(dest)
            print(f"[OK] Downloaded from {url}\n     {msg}")
            return True
        tmp_dest.unlink(missing_ok=True)
        return False
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download EMSCAD fake_job_postings.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=EMSCAD_CSV_PATH,
        help="Destination path for fake_job_postings.csv",
    )
    parser.add_argument(
        "--source-url",
        type=str,
        default=None,
        help="Optional explicit raw CSV URL to download from.",
    )
    args = parser.parse_args()

    ok, msg = _validate_emscad_csv(args.output)
    if ok:
        print(f"[SKIP] {msg} ({args.output})")
        return 0

    candidates = ([args.source_url] if args.source_url else []) + list(CANDIDATE_URLS)
    candidates.extend(_discover_huggingface_csv_urls())

    for url in candidates:
        print(f"[TRY] {url}")
        if _download_file(url, args.output):
            return 0

    print(
        "[ERROR] Could not automatically download fake_job_postings.csv.\n"
        "Please download the EMSCAD dataset (fake_job_postings.csv) manually "
        f"and place it at: {args.output}"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
