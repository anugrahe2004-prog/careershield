# An Explainable Trust-Aware Job Recommendation System Using Machine Learning and Semantic Similarity

A modular, CPU-only, locally executable Python application that combines **explainable job-fraud detection**, **semantic résumé-to-job matching**, **curated technical skill-gap analysis**, and **trust-aware re-ranking** inside a multi-page **Streamlit** dashboard.

---

## 1. Motivation & System Architecture

Standard job recommendation engines optimize purely for textual or semantic relevance. Consequently, deceptive or fraudulent job postings written with attractive role keywords can rank near the top of candidate recommendations. This project introduces a **Trust-Aware Recommendation Pipeline** that:

1. **Predicts statistical fraud risk** from job text and structural metadata using an interpretable **TF-IDF + Logistic Regression** classifier trained on the **EMSCAD (Employment Scam Aegean Dataset)**.
2. **Generates semantic recommendations** strictly in memory from uploaded PDF résumés (**PyMuPDF**) using the CPU-compatible **`all-MiniLM-L6-v2`** Sentence Transformer and cosine similarity.
3. **Extracts and compares technical skills** via a curated, boundary-aware skill taxonomy (`data/skills_vocabulary.json`).
4. **Re-ranks recommendations** with an adjustable fraud-risk penalty ($\lambda$), keeping semantic relevance and predicted fraud risk visibly separated and flagging high-risk postings for independent verification.

```text
proj1/
├── app.py                              # Multi-page Streamlit dashboard
├── requirements.txt                    # CPU-compatible dependencies
├── pytest.ini                          # Pytest configuration
├── data/
│   ├── raw/fake_job_postings.csv       # EMSCAD dataset (downloaded via script)
│   ├── processed/job_catalog.csv       # Held-out prototype job catalog (no live scraping)
│   └── skills_vocabulary.json          # Curated technical skills & aliases
├── models/
│   ├── fraud_detector.joblib           # Serialized TF-IDF + LogisticRegression pipeline
│   ├── evaluation_metrics.json         # Real held-out test metrics & EDA statistics
│   └── catalog_embeddings.npy          # Precomputed all-MiniLM-L6-v2 catalog embeddings
├── scripts/
│   ├── download_emscad.py              # Downloads & validates EMSCAD CSV
│   ├── train_fraud_model.py            # EDA, leakage-free split, training, evaluation
│   └── build_job_catalog.py            # Builds local catalog & CPU embeddings from test split
├── src/
│   ├── config.py                       # Paths, thresholds, and constants
│   ├── fraud_detection/                # Module 1: Preprocessing, EDA, Model, Explainer
│   ├── recommendation/                 # Module 2: PyMuPDF parser, Skill matcher, MiniLM embedder
│   ├── ranking/                        # Module 3: Trust-aware ranker & verification flags
│   └── ui/                             # Module 4: Ephemeral state & 5 Streamlit pages
└── tests/                              # Independent unit & end-to-end integration tests
```

---

## 2. Module Overview & ML Methodology

### Module 1: Fraud Detection (`src/fraud_detection/`)
- **Dataset & EDA (`eda.py`)**: Uses the 17,880-row EMSCAD dataset (`17,014` legitimate vs `866` fraudulent; `4.84%` fraud rate, `19.65:1` class imbalance). EDA confirms strong structural signals: `67.78%` of fraudulent postings lack a `company_profile` (vs `15.99%` of legitimate postings), and only `32.68%` include a company logo (vs `81.91%`).
- **Text Preprocessing & Duplicate Leakage Prevention (`preprocessing.py`)**:
  - Strips HTML tags/entities and normalizes EMSCAD's masked hashes (`#URL_...#`, `#EMAIL_...#`, `#PHONE_...#`) into stable tokens (`url_token`, `email_token`, `phone_token`).
  - Computes a deterministic SHA-256 `text_fingerprint` over core text fields (`title`, `company_profile`, `description`, `requirements`) and removes `2,239` duplicate postings **prior** to splitting.
  - Performs an **80/20 stratified split** (`12,512` train / `3,129` test) and runs `verify_no_duplicate_leakage()` to assert `0` fingerprint overlap.
- **Imbalance Handling & Classifier (`model.py`)**:
  - `ColumnTransformer` combining `TfidfVectorizer` (1–2 n-grams, `sublinear_tf=True`, `max_features=30000`, `min_df=3`) with 5 binary metadata indicators (`telecommuting`, `has_company_logo`, `has_questions`, `missing_company_profile`, `has_salary_range`).
  - `LogisticRegression(class_weight="balanced", solver="liblinear")` inversely weights minority-class errors without distorting feature space via synthetic oversampling.
- **Feature-Level Explainability (`explainer.py`)**:
  - Decomposes the exact Logistic Regression log-odds $z = b + \sum_j w_j x_j$ into per-feature contributions $c_j = w_j x_j$, surfacing top fraud-increasing ($c_j > 0$) and legitimacy-supporting ($c_j < 0$) terms for every prediction.

#### Real Held-Out EMSCAD Evaluation (Threshold = 0.50)
| Metric | Value | Notes |
|---|---|---|
| **PR-AUC** | **0.8671** | Primary imbalance-aware metric (random baseline = `0.0451`) |
| **Recall (Fraud=1)** | **0.9078** | 128 of 141 test fraud postings caught (`FN = 13`) |
| **Precision (Fraud=1)** | **0.5203** | `TP = 128`, `FP = 118` |
| **F1-Score (Fraud=1)** | **0.6615** | Harmonic mean of precision and recall on minority class |
| **ROC-AUC** | **0.9903** | Overall ranking discrimination across thresholds |
| **Confusion Matrix** | `TN=2870, FP=118, FN=13, TP=128` | Evaluated on `3,129` deduplicated test postings |

### Module 2: Job Recommendation & Skill Matching (`src/recommendation/`)
- **Privacy-Preserving PDF Parsing (`pdf_parser.py`)**: Uses PyMuPDF (`fitz.open(stream=..., filetype="pdf")`) strictly in memory; résumés are never written to disk.
- **Semantic Embeddings (`embedder.py`)**: Encodes résumé text and job descriptions into 384-dimensional normalized vectors using `all-MiniLM-L6-v2` on CPU (`device="cpu"`), ranking by cosine similarity.
- **Curated Skill Taxonomy (`skills.py`)**: Boundary-aware regex matching across canonical skills and aliases (e.g., `sklearn` → `scikit-learn`, `postgres` → `PostgreSQL`, `c++` → `C++`, `.net` → `.NET`) to compute matched skills, missing skills (skill gap), and category coverage.

### Module 3: Trust-Aware Ranking (`src/ranking/trust_ranker.py`)
- Normalizes clipped cosine similarities to $\tilde{r}_i \in [0, 1]$ and computes:
  $$\text{TrustScore}_i = \tilde{r}_i - \lambda \cdot p_i$$
  where $p_i \in [0, 1]$ is the model-predicted fraud probability and $\lambda \ge 0$ is an interactive penalty weight.
- Always displays **Normalized Relevance** and **Predicted Fraud Risk** separately, tracks `rank_shift` vs pure relevance ranking, and flags postings with $p_i \ge 0.60$ for **independent verification**.

### Module 4: Streamlit Dashboard (`app.py` & `src/ui/`)
1. **Résumé Upload**: In-memory PDF upload (or anonymous sample résumé), skill extraction by category, and one-click memory wipe.
2. **Job Recommendations**: Interactive $\lambda$ penalty slider, relevance-vs-risk Plotly scatter chart, separate metric columns, rank-shift tracking, and expandable feature-level fraud explanations.
3. **Manual Job Analysis**: Paste any job posting to inspect fraud probability, risk tier, and exact log-odds feature contributions.
4. **Skill-Gap Analysis**: Compare résumé skills against catalog or custom job descriptions with category-level gap charts.
5. **Model Evaluation**: Live view of held-out EMSCAD metrics, PR curve, confusion matrix, EDA structural rates, and duplicate-leakage audit.

---

## 3. Setup & Execution (CPU-Only, Local)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU PyTorch and dependencies
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Download EMSCAD dataset (fake_job_postings.csv)
python scripts/download_emscad.py

# 4. Train fraud detection pipeline & save Joblib + evaluation JSON
python scripts/train_fraud_model.py

# 5. Build local non-scraped job catalog & CPU embeddings
python scripts/build_job_catalog.py

# 6. Run unit & integration tests
pytest

# 7. Launch Streamlit dashboard
streamlit run app.py
```

---

## 4. Ethical & Epistemic Safeguards
- **Statistical Estimates vs. Verified Fraud**: Fraud probabilities and verification flags reflect statistical patterns learned from historical EMSCAD postings. They are **not** verified fraud determinations; high-risk postings are flagged for independent human verification.
- **Privacy-by-Design**: Uploaded PDF résumés exist only in ephemeral Streamlit session state and are never saved to disk or external APIs.
- **No Live Scraping / No Paid APIs**: All components run locally on CPU using open-source models and offline artifacts.
