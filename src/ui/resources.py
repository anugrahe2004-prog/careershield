"""Centralized cached ML and catalog resource loaders for the Streamlit UI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CATALOG_EMBEDDINGS_PATH,
    EVALUATION_METRICS_PATH,
    FRAUD_MODEL_PATH,
    JOB_CATALOG_PATH,
)
from src.fraud_detection.model import load_evaluation_metrics, load_fraud_model


@st.cache_resource(show_spinner="Loading fraud detection pipeline...")
def get_fraud_model() -> Any:
    """Load and cache the Joblib TF-IDF + Logistic Regression pipeline."""
    return load_fraud_model(FRAUD_MODEL_PATH)


@st.cache_resource(show_spinner="Loading historical EMSCAD job catalog...")
def get_catalog_and_embeddings() -> tuple[pd.DataFrame, np.ndarray]:
    """Load and cache the held-out job catalog and precomputed MiniLM embeddings."""
    catalog = pd.read_csv(JOB_CATALOG_PATH)
    embeddings = np.load(CATALOG_EMBEDDINGS_PATH)
    return catalog, embeddings


@st.cache_data(show_spinner=False)
def get_evaluation_metrics() -> dict[str, Any]:
    """Load and cache persisted held-out evaluation metrics and EDA stats."""
    return load_evaluation_metrics(EVALUATION_METRICS_PATH)
