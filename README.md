# 🎯 AI-Powered Customer Voice Intelligence and Business Decision Platform

**MSDS – Master of Science in Data Science | Major Project**

An end-to-end **AI-Powered Customer Voice Intelligence and Business Decision Platform** built in Python, SQLite, Scikit-Learn, NLTK, Plotly, and Streamlit, implementing all 10 stages of the MSDS Recommended Technical Workflow.

---

## 🧭 Recommended Technical Workflow Implementation

1. **Ingest & Profile Customer Voice Data (`src/ingestion.py`, `src/data_generator.py`)**
   - Ingests the multi-channel customer voice dataset (`data/raw/customer_voice_supplied.csv`) and optional custom CSV uploads.
   - Generates structured profiling metrics (`artifacts/reports/data_profile.json`): missingness, duplicate detection, PII/HTML hits, text lengths, and numeric anomalies.
2. **Reproducible Cleaning & Data-Quality Controls (`src/cleaning.py`)**
   - HTML stripping, timestamp validation, exact & composite deduplication, PII redaction (emails, 10-digit phones, card-like digits, profanity), channel-median CSAT imputation, and post-cleaning quality gates (`artifacts/reports/dq_audit_report.json`).
3. **Analytical Warehouse & Feature Engineering (`src/warehouse.py`, `sql/schema.sql`)**
   - Engineers temporal, structural, engagement (`net_votes`, `approval_ratio`), SLA breach, and commercial features.
   - Populates a SQLite Star-Schema warehouse (`data/warehouse/customer_voice.db`) with `dim_customer`, `dim_channel`, `dim_product`, `dim_date`, `dim_topic`, `fact_customer_voice`, and SQL KPI views (`vw_kpi_by_channel`, `vw_kpi_by_topic`, `vw_kpi_by_segment`).
4. **Structured EDA & Business KPI Analysis (`src/eda_kpis.py`)**
   - Computes Net Sentiment Score, Avg Sentiment (0–5), CSAT, NPS proxy, SLA Breach Rate, Churn Rate, and Revenue at Risk across channels, product areas, customer tiers, and monthly cohorts.
5. **Justified Segmentation & Pattern Discovery (`src/segmentation.py`)**
   - Applies standardized K-Means clustering across `k = 2..8` with Silhouette, Calinski-Harabasz, Davies-Bouldin, and Elbow justification, assigns business personas, and mines high-lift risk/churn co-occurrence rules.
6. **NLP Pipeline (`src/nlp_pipeline.py`)**
   - Negation-preserving preprocessing & WordNet lemmatization, dual sentiment scoring (**VADER lexicon** + **TF-IDF & Logistic Regression** supervised classifier), **NMF & LDA** topic/theme modeling, and extractive executive summaries.
7. **Analytical & Model Evaluation (`src/evaluation.py`)**
   - Held-out stratified test Accuracy, Macro-F1, 5-Fold CV Macro-F1, confusion matrices, NMF reconstruction error & diversity, LDA perplexity, and clustering validity indices (`artifacts/reports/model_evaluation.json`).
8. **Text + Commercial KPI Integration (`src/integration.py`)**
   - Links NLP topics and sentiment directly to MRR Revenue at Risk, Churn Rate Lift, CSAT, and SLA breaches (`artifacts/reports/integrated_kpi_intelligence.json`).
9. **Decision Layer & Prioritised Recommendations (`src/recommendations.py`, `main.py`)**
   - Composite `0–100` Priority Scoring (`P1 Critical` → `P4 Monitor`), ranked action cards with owner teams, expected impact, and evidence quotes, plus the interactive **7-module Streamlit Decision Platform**.
10. **Documentation, Testing & Reproducibility (`notebooks/`, `tests/`, `docs/`)**
    - Completed MSDS Workbook (`notebooks/MSDS_Customer_Voice_Intelligence_Workbook.ipynb`), Assumptions/Limitations (`docs/ASSUMPTIONS_LIMITATIONS.md`), Schema Guide (`docs/DATA_DICTIONARY_AND_SCHEMA.md`), and automated `pytest` verification (`tests/test_pipeline.py`).

---

## 🗂️ Project Structure

```
├── main.py                              # 7-module Streamlit Decision Platform
├── run_pipeline.py                      # Reproducible CLI runner for Steps 1–10
├── requirements.txt                     # Pinned Python dependencies
├── pyproject.toml                       # Pytest configuration
├── sql/
│   └── schema.sql                       # Star-Schema DDL + analytical SQL views
├── src/
│   ├── config.py                        # Paths, thresholds, and random seed (42)
│   ├── data_generator.py                # Seeded multi-channel commercial dataset generator
│   ├── ingestion.py                     # Step 1: Ingestion & profiling
│   ├── cleaning.py                      # Step 2: Cleaning, PII masking & DQ gates
│   ├── warehouse.py                     # Step 3: Feature engineering & SQLite Star Schema
│   ├── eda_kpis.py                      # Step 4: Business KPIs & EDA figures
│   ├── segmentation.py                  # Step 5: K-Means personas & pattern rules
│   ├── nlp_pipeline.py                  # Step 6: Preprocessing, VADER/ML sentiment & NMF/LDA
│   ├── evaluation.py                    # Step 7: Model & clustering evaluation
│   ├── integration.py                   # Step 8: NLP x commercial KPI correlation & risk
│   ├── recommendations.py               # Step 9: Priority scoring & action playbooks
│   └── pipeline.py                      # End-to-end Steps 1–10 orchestrator
├── scripts/
│   └── build_workbook.py                # Generates completed MSDS .ipynb workbook
├── data/                                # Raw, processed & SQLite warehouse outputs
├── artifacts/                           # Reports (JSON), trained models (.joblib) & figures (.png)
├── notebooks/                           # Completed MSDS Project Workbook (.ipynb)
├── docs/                                # Assumptions, limitations & schema documentation
└── tests/                               # Automated pytest suite
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full reproducible 10-step pipeline
python run_pipeline.py

# 3. Run automated verification tests
pytest -v

# 4. Launch the interactive Streamlit platform
streamlit run main.py
```
