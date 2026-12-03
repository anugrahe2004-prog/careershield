"""Centralized configuration constants and file paths for the application."""

from pathlib import Path

# Project root directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data directories and files
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EMSCAD_CSV_PATH: Path = RAW_DATA_DIR / "fake_job_postings.csv"
JOB_CATALOG_PATH: Path = PROCESSED_DATA_DIR / "job_catalog.csv"
SKILLS_VOCAB_PATH: Path = DATA_DIR / "skills_vocabulary.json"

# Model artifacts
MODELS_DIR: Path = PROJECT_ROOT / "models"
FRAUD_MODEL_PATH: Path = MODELS_DIR / "fraud_detector.joblib"
EVALUATION_METRICS_PATH: Path = MODELS_DIR / "evaluation_metrics.json"
CATALOG_EMBEDDINGS_PATH: Path = MODELS_DIR / "catalog_embeddings.npy"

# Embedding model configuration (CPU-only)
SENTENCE_TRANSFORMER_MODEL: str = "all-MiniLM-L6-v2"
EMBEDDING_DEVICE: str = "cpu"

# Trust-aware ranking defaults and risk thresholds
DEFAULT_FRAUD_PENALTY: float = 0.50
MODERATE_RISK_THRESHOLD: float = 0.30
HIGH_RISK_THRESHOLD: float = 0.60

# Training configuration
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20

# EMSCAD expected schema columns
EMSCAD_TEXT_COLUMNS: tuple[str, ...] = (
    "title",
    "location",
    "department",
    "company_profile",
    "description",
    "requirements",
    "benefits",
)

EMSCAD_METADATA_COLUMNS: tuple[str, ...] = (
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "salary_range",
)
