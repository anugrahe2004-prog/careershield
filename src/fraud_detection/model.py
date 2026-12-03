"""TF-IDF + Logistic Regression fraud detection pipeline, training, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    EVALUATION_METRICS_PATH,
    FRAUD_MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.fraud_detection.preprocessing import (
    METADATA_FEATURE_COLUMNS,
    deduplicate_postings,
    prepare_features_dataframe,
    verify_no_duplicate_leakage,
)


def build_fraud_pipeline(
    max_features: int = 30000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    c_reg: float = 1.0,
) -> Pipeline:
    """Create a scikit-learn Pipeline combining TF-IDF text features and metadata.

    Uses ``class_weight='balanced'`` in Logistic Regression to handle severe
    class imbalance in EMSCAD without synthetic oversampling.
    """
    features = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    sublinear_tf=True,
                    stop_words="english",
                ),
                "combined_text",
            ),
            ("meta", "passthrough", list(METADATA_FEATURE_COLUMNS)),
        ],
        sparse_threshold=0.8,
    )

    classifier = LogisticRegression(
        class_weight="balanced",
        C=c_reg,
        max_iter=1000,
        solver="liblinear",
        random_state=RANDOM_STATE,
    )

    return Pipeline([("features", features), ("classifier", classifier)])


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Preprocess, deduplicate, stratified-split, and verify zero duplicate leakage."""
    prepared = prepare_features_dataframe(df)
    if "fraudulent" not in prepared.columns:
        raise ValueError("Dataset must contain a 'fraudulent' target column.")
    prepared["fraudulent"] = prepared["fraudulent"].astype(int)

    if deduplicate:
        prepared, dedup_stats = deduplicate_postings(prepared)
    else:
        dedup_stats = {
            "original_rows": int(len(prepared)),
            "unique_rows": int(len(prepared)),
            "duplicates_removed": 0,
        }

    train_df, test_df = train_test_split(
        prepared,
        test_size=test_size,
        stratify=prepared["fraudulent"],
        random_state=random_state,
    )

    leakage_report = verify_no_duplicate_leakage(train_df, test_df)

    split_report = {
        "deduplication": dedup_stats,
        "leakage_check": leakage_report,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_fraud_count": int(train_df["fraudulent"].sum()),
        "test_fraud_count": int(test_df["fraudulent"].sum()),
        "train_fraud_rate": round(float(train_df["fraudulent"].mean()), 4),
        "test_fraud_rate": round(float(test_df["fraudulent"].mean()), 4),
    }
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True), split_report


def extract_global_feature_weights(
    pipeline: Pipeline, top_n: int = 20
) -> dict[str, list[dict[str, Any]]]:
    """Extract top positive (fraud-indicative) and negative (legitimate-indicative) weights."""
    features_step = pipeline.named_steps["features"]
    clf = pipeline.named_steps["classifier"]
    names = features_step.get_feature_names_out()
    coefs = clf.coef_[0]

    sorted_idx = np.argsort(coefs)
    top_legit_idx = sorted_idx[:top_n]
    top_fraud_idx = sorted_idx[-top_n:][::-1]

    def _format_entries(indices: np.ndarray) -> list[dict[str, Any]]:
        return [
            {
                "feature": str(names[i]).replace("text__", "").replace("meta__", "meta:"),
                "weight": round(float(coefs[i]), 4),
            }
            for i in indices
        ]

    return {
        "top_fraud_indicators": _format_entries(top_fraud_idx),
        "top_legitimate_indicators": _format_entries(top_legit_idx),
    }


def evaluate_model(
    pipeline: Pipeline,
    test_df: pd.DataFrame,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate trained pipeline on held-out test data with imbalance-aware metrics."""
    y_true = test_df["fraudulent"].astype(int).to_numpy()
    y_prob = pipeline.predict_proba(test_df)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    # Downsample PR curve points for compact storage while preserving endpoints
    max_points = 120
    if len(precision_curve) > max_points:
        step_idx = np.linspace(0, len(precision_curve) - 1, max_points, dtype=int)
        precision_pts = precision_curve[step_idx]
        recall_pts = recall_curve[step_idx]
    else:
        precision_pts = precision_curve
        recall_pts = recall_curve

    cls_report = classification_report(
        y_true,
        y_pred,
        target_names=["Legitimate (0)", "Fraudulent (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": float(threshold),
        "test_samples": int(len(y_true)),
        "test_fraud_positives": int(y_true.sum()),
        "baseline_fraud_prevalence": round(float(y_true.mean()), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "classification_report": cls_report,
        "pr_curve": {
            "precision": [round(float(x), 4) for x in precision_pts],
            "recall": [round(float(x), 4) for x in recall_pts],
        },
        "global_weights": extract_global_feature_weights(pipeline, top_n=20),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    max_features: int = 30000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    c_reg: float = 1.0,
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run full stratified training and evaluation workflow on EMSCAD dataframe."""
    train_df, test_df, split_report = split_dataset(df, deduplicate=True)

    pipeline = build_fraud_pipeline(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        c_reg=c_reg,
    )
    pipeline.fit(train_df, train_df["fraudulent"].astype(int))

    eval_metrics = evaluate_model(pipeline, test_df)
    eval_metrics["split_summary"] = split_report
    eval_metrics["hyperparameters"] = {
        "vectorizer": "TfidfVectorizer",
        "max_features": max_features,
        "ngram_range": list(ngram_range),
        "min_df": min_df,
        "sublinear_tf": True,
        "classifier": "LogisticRegression",
        "class_weight": "balanced",
        "C": c_reg,
        "solver": "liblinear",
    }
    return pipeline, eval_metrics, train_df, test_df


def save_fraud_artifacts(
    pipeline: Pipeline,
    metrics: dict[str, Any],
    model_path: Path = FRAUD_MODEL_PATH,
    metrics_path: Path = EVALUATION_METRICS_PATH,
) -> None:
    """Persist trained Joblib pipeline and evaluation metrics JSON."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_fraud_model(model_path: Path = FRAUD_MODEL_PATH) -> Pipeline:
    """Load a persisted Joblib fraud detection pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(f"Fraud model not found at {model_path}")
    return joblib.load(model_path)


def load_evaluation_metrics(
    metrics_path: Path = EVALUATION_METRICS_PATH,
) -> dict[str, Any]:
    """Load persisted model evaluation and EDA metrics JSON."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Evaluation metrics not found at {metrics_path}")
    with metrics_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def predict_fraud_risk(
    pipeline: Pipeline, postings: pd.DataFrame | list[dict[str, Any]] | dict[str, Any]
) -> np.ndarray:
    """Predict fraud probability in [0, 1] for one or more job postings."""
    if isinstance(postings, dict):
        df_in = pd.DataFrame([postings])
    elif isinstance(postings, list):
        df_in = pd.DataFrame(postings)
    else:
        df_in = postings.copy()

    prepared = prepare_features_dataframe(df_in)
    return pipeline.predict_proba(prepared)[:, 1]
