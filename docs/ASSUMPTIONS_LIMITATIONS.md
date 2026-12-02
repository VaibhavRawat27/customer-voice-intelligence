# Assumptions, Limitations, Testing & Reproducibility Evidence

## 1. Key Analytical & Modeling Assumptions
1. **Canonical Ingestion & Custom CSV Support:** All customer voice records—whether from `data/raw/customer_voice_supplied.csv` or user-uploaded CSVs—map to a unified canonical schema (`record_id`, `customer_id`, `timestamp`, `channel`, `product_area`, `customer_tier`, `region`, `tenure_months`, `monthly_revenue_usd`, `csat_score`, `resolution_hours`, `churned_flag`, `upvotes`, `downvotes`, `feedback_text`).
2. **Revenue-at-Risk Exposure Weights:** In `src/integration.py`, record-level `revenue_at_risk_usd` applies deterministic risk weights to account MRR (`1.0` if Negative + Churned, `0.65` if Negative + SLA Breach, `0.35` if Negative only, `0.50` if Churned without negative text). This serves as a prioritisation index rather than a formal accounting forecast.
3. **Sentiment Supervision Boundary:** Supervised ML sentiment evaluation (`TF-IDF + LogisticRegression`) trains and tests strictly on records carrying curated `reference_sentiment` labels (`80/20` stratified split, `random_state=42`) to prevent data leakage. Unlabeled custom records are scored using the trained classifier and VADER lexicon.
4. **SLA Threshold:** Service-Level Agreement (SLA) breach is defined as `resolution_hours > 24.0` (`src/config.py`).
5. **PII & Profanity Sanitization:** Regex-based masking (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_CARD]`, `***`) runs before warehouse persistence and NLP feature extraction.

## 2. Known Limitations
1. **Seeded Supplied Dataset:** `src/data_generator.py` provides a deterministic 1,800-record multi-channel customer voice dataset with controlled data-quality defects for reproducible development and evaluation. Production deployment should feed live CRM/Zendesk/Stripe extracts into `ingest_customer_voice_data()`.
2. **Bag-of-Words / TF-IDF Topic Constraints:** NMF and LDA rely on unigram TF-IDF/count statistics (`scikit-learn`), which execute rapidly on CPU without GPU dependencies but do not model deep contextual sarcasm compared to transformer embeddings.
3. **Static English Stopwords & Lexicon:** Preprocessing and VADER sentiment assume English-language customer voice inputs.
4. **Single-Node SQLite Warehouse:** SQLite (`data/warehouse/customer_voice.db`) provides zero-setup ACID Star-Schema evidence for local analytics; high-concurrency enterprise workloads should migrate `sql/schema.sql` to PostgreSQL or Snowflake.

## 3. Testing & Quality Controls
- **Data-Quality Gates (`src/cleaning.py`):**
  - Core completeness must meet or exceed `98.0%`.
  - Zero unmasked email or 10-digit phone strings allowed post-cleaning.
  - Unique primary `record_id` enforcement across all ingested records.
- **Automated Test Suite (`tests/test_pipeline.py`):** Verified via `pytest` covering PII redaction, deduplication, quality gates, custom CSV normalization, Star-Schema foreign-key integrity, NLP sentiment & topic assignment, K-Means selection metrics, KPI integration, and recommendation ranking.

## 4. Reproducibility Evidence
- **Fixed Random Seed:** `RANDOM_SEED = 42` across data generation, train/test splitting, Stratified 5-Fold CV, NMF/LDA topic modeling, and K-Means/PCA clustering.
- **Pinned Dependencies:** Listed in `requirements.txt`.
- **Single-Command Reproduction:**
  ```bash
  python run_pipeline.py
  pytest -v
  streamlit run main.py
  ```
- **Generated Evidence Artifacts (`artifacts/` & `data/warehouse/`):**
  - `data/warehouse/customer_voice.db` (Star-Schema SQLite database)
  - `artifacts/reports/data_profile.json`
  - `artifacts/reports/dq_audit_report.json`
  - `artifacts/reports/eda_kpi_summary.json`
  - `artifacts/reports/nlp_pipeline_summary.json`
  - `artifacts/reports/segmentation_summary.json`
  - `artifacts/reports/model_evaluation.json`
  - `artifacts/reports/integrated_kpi_intelligence.json`
  - `artifacts/reports/prioritised_recommendations.json`
  - `artifacts/figures/*.png`
  - `notebooks/MSDS_Customer_Voice_Intelligence_Workbook.ipynb`
