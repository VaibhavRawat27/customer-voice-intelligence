# Data Dictionary, Star Schema & Submission Evidence Guide

## 1. Analytical Warehouse Star Schema (`sql/schema.sql`)

```
                   +------------------+
                   |   dim_customer   |
                   +------------------+
                   | PK customer_key  |
                   | customer_id      |
                   | customer_tier    |
                   | region           |
                   | tenure_months    |
                   | tenure_band      |
                   | monthly_rev_usd  |
                   | revenue_tier     |
                   +--------+---------+
                            |
+---------------+  +--------v----------+  +---------------+
|  dim_channel  |  | fact_customer_    |  |  dim_product  |
+---------------+  |      voice        |  +---------------+
| PK channel_key+--> FK customer_key   <--+ PK product_key|
| channel_name  |  | FK channel_key    |  | product_area  |
| channel_group |  | FK product_key    |  +---------------+
+---------------+  | FK date_key       |
                   | FK topic_key      |  +---------------+
+---------------+  | cluster_id        |  |   dim_date    |
|   dim_topic   |  | vader_compound    <--+---------------+
+---------------+  | ml_sentiment_label|  | PK date_key   |
| PK topic_key  +--> csat_score        |  | full_date     |
| topic_label   |  | resolution_hours  |  | year, quarter |
| top_terms     |  | revenue_at_risk   |  | month, week   |
+---------------+  | churned_flag      |  | is_weekend    |
                   | priority_score    |  +---------------+
                   +-------------------+
```

## 2. Analytical Views
- `vw_kpi_by_channel`: Volume, average sentiment (0–5), average CSAT, SLA breach %, churn %, revenue at risk, and vote totals per channel.
- `vw_kpi_by_topic`: Volume, negative %, sentiment, CSAT, churn %, SLA breach %, revenue at risk, and mean priority score per NMF topic.
- `vw_kpi_by_segment`: Customer count, average MRR, average tenure, CSAT, sentiment, churn %, and revenue at risk per K-Means persona.

## 3. Submission Evidence Mapping (MSDS Major Project)
| Workflow Stage | Module / Code | Persisted Evidence |
|---|---|---|
| 1. Ingest & Profile | `src/ingestion.py` | `artifacts/reports/data_profile.json` |
| 2. Cleaning & DQ Controls | `src/cleaning.py` | `data/processed/cleaned_customer_voice.csv`, `artifacts/reports/dq_audit_report.json` |
| 3. Analytical Warehouse & Features | `src/warehouse.py`, `sql/schema.sql` | `data/warehouse/customer_voice.db`, `artifacts/reports/warehouse_summary.json` |
| 4. Structured EDA & Business KPIs | `src/eda_kpis.py` | `artifacts/reports/eda_kpi_summary.json`, `artifacts/figures/eda_*.png` |
| 5. Segmentation & Pattern Discovery | `src/segmentation.py` | `artifacts/reports/segmentation_summary.json`, `artifacts/models/segmentation_kmeans.joblib` |
| 6. NLP Pipeline | `src/nlp_pipeline.py` | `artifacts/reports/nlp_pipeline_summary.json`, `artifacts/models/*.joblib` |
| 7. Model Quality Evaluation | `src/evaluation.py` | `artifacts/reports/model_evaluation.json`, `artifacts/figures/eval_*.png` |
| 8. Text + Commercial KPI Integration | `src/integration.py` | `artifacts/reports/integrated_kpi_intelligence.json`, `artifacts/figures/integration_*.png` |
| 9. Decision Layer & Recommendations | `src/recommendations.py`, `main.py` | `artifacts/reports/prioritised_recommendations.json`, Streamlit App |
| 10. Workbook, Docs & Tests | `notebooks/`, `tests/`, `docs/` | `notebooks/MSDS_Customer_Voice_Intelligence_Workbook.ipynb`, `pytest` |
