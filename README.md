# 🎯 AI-Powered Customer Voice Intelligence & Business Decision Platform

**MSDS – Master of Science in Data Science | Major Project**

A clean, easy-to-understand Python platform implementing all **10 Recommended Technical Workflow** steps:

1. **Ingest & Profile** customer voice data (`src/data_prep.py`)
2. **Clean & Validate** text, PII (emails/phones/profanity), duplicates & CSAT (`src/data_prep.py`)
3. **Star-Schema Warehouse & Features** in SQLite (`sql/schema.sql`, `data/warehouse.db`)
4. **EDA & Business KPIs** — sentiment, CSAT, SLA breach %, churn %, revenue at risk (`src/analytics.py`)
5. **Customer Segmentation** via standardized K-Means + Silhouette selection (`src/models.py`)
6. **NLP Pipeline** — preprocessing, VADER + TF-IDF/Logistic Regression sentiment & NMF topics (`src/models.py`)
7. **Model Evaluation** — Accuracy, Macro-F1, and Silhouette Score (`src/models.py`)
8. **Text + Commercial KPI Integration** — revenue at risk & churn by topic (`src/analytics.py`)
9. **Decision Layer & Dashboard** — ranked recommendations, filterable data tables & clickable `ℹ️` plain-English popovers (`main.py`)
10. **Documentation, Workbook & Tests** — [MSDS_Customer_Voice_Intelligence_Workbook.ipynb](notebooks/MSDS_Customer_Voice_Intelligence_Workbook.ipynb) & `tests/test_pipeline.py`

---

## 📁 Project Structure

```
├── main.py                      # 4-tab Streamlit dashboard (with data tables & clickable ℹ️ glossary)
├── run_pipeline.py              # CLI runner for Steps 1–10
├── sql/schema.sql               # SQLite Star Schema (dim_customer, dim_channel, dim_topic, fact_feedback)
├── src/
│   ├── data_prep.py             # Steps 1–3: load, profile, clean, features, SQLite warehouse
│   ├── models.py                # Steps 5–7: NLP sentiment, NMF topics, K-Means segments, metrics
│   ├── analytics.py             # Steps 4, 8, 9: KPIs, revenue at risk, ranked recommendations
│   └── pipeline.py              # Runs everything end-to-end -> artifacts/summary.json
├── scripts/build_workbook.py    # Generates the completed MSDS .ipynb workbook
├── notebooks/                   # Completed MSDS Project Workbook
├── tests/test_pipeline.py       # Automated pytest checks
├── requirements.txt             # Dependencies
└── pyproject.toml               # Pytest configuration
```

---

## 🛠️ Setup Instructions

### 1. Clone the repository & open the folder
```powershell
git clone <your-repo-url>
cd customer-voice-intelligence
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK data (one-time setup)
```bash
python -c "import nltk; [nltk.download(p, quiet=True) for p in ('vader_lexicon','stopwords','wordnet','omw-1.4')]"
```

---

## 🚀 How to Run

### 1. Run the 10-step analytical pipeline (CLI)
Generates `data/customer_voice.csv`, `data/cleaned_voice.csv`, `data/warehouse.db`, and `artifacts/summary.json`:
```bash
python run_pipeline.py
```

### 2. Run automated tests
```bash
pytest -v
```

### 3. Rebuild the MSDS Project Workbook (optional)
Updates `notebooks/MSDS_Customer_Voice_Intelligence_Workbook.ipynb` with the latest pipeline outputs:
```bash
python scripts/build_workbook.py
```

### 4. Launch the Interactive Streamlit Dashboard
```bash
streamlit run main.py
```
Then open `http://localhost:8501` in your browser. Inside the dashboard you can:
- Explore KPIs, charts, ranked recommendations, and the filterable **Processed Customer Voice Data Table** (**Tab 1**).
- Test live feedback text, inspect NMF topics, K-Means segments, and model metrics (**Tab 2**).
- Compare **Raw vs. Cleaned** data tables and run SQL queries on `data/warehouse.db` (**Tab 3**).
- View the **10-step guide & plain-English glossary**, or click any **ℹ️** icon across the app (**Tab 4**).
- Optionally upload your own CSV (`feedback`, `feedback_text`, or `cleaned_feedback` column) using the uploader at the top.

---

## 📌 Assumptions & Limitations
- Uses a deterministic 1,200-row sample CSV (`RANDOM_SEED=42`) with injected duplicates/PII/missing CSAT for reproducible demonstration; live CRM/support CSVs can be uploaded directly in the dashboard.
- `revenue_at_risk_usd` uses transparent risk weights on MRR (`100%` if Negative + Churned, `65%` if Negative + SLA Breach, `35%` if Negative only).
- NLP preprocessing and VADER lexicon assume English text.
