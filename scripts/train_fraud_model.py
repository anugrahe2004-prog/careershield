"""Train and evaluate the Module 1 TF-IDF + Logistic Regression fraud detector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EMSCAD_CSV_PATH, EVALUATION_METRICS_PATH, FRAUD_MODEL_PATH
from src.fraud_detection.eda import run_eda
from src.fraud_detection.model import save_fraud_artifacts, train_and_evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description="Train EMSCAD fraud detection pipeline")
    parser.add_argument("--data", type=Path, default=EMSCAD_CSV_PATH)
    parser.add_argument("--model-out", type=Path, default=FRAUD_MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=EVALUATION_METRICS_PATH)
    args = parser.parse_args()

    if not args.data.exists():
        print(f"[ERROR] Dataset not found at {args.data}. Run scripts/download_emscad.py first.")
        return 1

    print(f"Loading EMSCAD dataset from {args.data} ...")
    df = pd.read_csv(args.data)

    print("Running Exploratory Data Analysis (EDA) ...")
    eda_summary = run_eda(df)
    print(
        f"  Total rows: {eda_summary['total_rows']:,} | "
        f"Fraudulent: {eda_summary['fraudulent_count']:,} "
        f"({eda_summary['fraud_rate']:.2%}) | "
        f"Duplicates detected: {eda_summary['duplicate_rows_count']:,}"
    )

    print("Deduplicating, running stratified split, and training TF-IDF + LogReg ...")
    pipeline, metrics, _, _ = train_and_evaluate(df)
    metrics["eda"] = eda_summary

    save_fraud_artifacts(
        pipeline,
        metrics,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
    )

    split = metrics["split_summary"]
    cm = metrics["confusion_matrix"]
    print("\n=== Held-Out Test Evaluation ===")
    print(
        f"  Train rows: {split['train_rows']:,} | Test rows: {split['test_rows']:,} | "
        f"Leakage-free: {split['leakage_check']['leakage_free']}"
    )
    print(f"  Precision (Fraud=1): {metrics['precision']:.4f}")
    print(f"  Recall    (Fraud=1): {metrics['recall']:.4f}")
    print(f"  F1-Score  (Fraud=1): {metrics['f1_score']:.4f}")
    print(f"  PR-AUC             : {metrics['pr_auc']:.4f}")
    print(f"  ROC-AUC            : {metrics['roc_auc']:.4f}")
    print(
        f"  Confusion Matrix   : TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}"
    )
    print(f"\nSaved model   -> {args.model_out}")
    print(f"Saved metrics -> {args.metrics_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
