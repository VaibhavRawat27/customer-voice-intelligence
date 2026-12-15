# AI-Powered Customer Voice Intelligence & Business Decision Platform

**MSDS – Master of Science in Data Science | Major Project**

## What problem does this solve?

Customer comments arrive through different channels. A manager needs to know which issues come up most often, see what customers actually said and decide who should follow up.

### Quick demonstration

1. Run `streamlit run main.py` after setup. The synthetic sample opens automatically.
2. Find the first topic on the dashboard. Topics with more negative comments come first. When counts tie, the higher negative percentage wins. A topic with 6 negative comments out of 20 ranks ahead of one with 3 out of 4.
3. In **Feedback explorer**, select **Negative**, choose the topic and filter by source. Read several comments to check whether the suggested action fits.
4. Download the report. After a change, compare the negative percentage for the same topic and source over similar periods. Check that the automatically generated topics still cover the same issue.

For your own CSV, `feedback_text` is enough. Add `channel` to filter by source and `csat_score` to show satisfaction. Topic averages use all valid ratings from 1 to 5 for that topic. Each comment counts once, so one customer can contribute several comments.

The dashboard and text report use complaint counts. The separate pipeline JSON retains the advanced priority score based on revenue risk, churn and sentiment. Missing commercial data can make that score misleading.

## Technical workflow

1. **Ingest & Profile** customer voice data (`src/data_prep.py`)
2. **Clean & Validate** text, PII (emails/phones/profanity), duplicates & CSAT (`src/data_prep.py`)
3. **Star-Schema Warehouse & Features** in SQLite (`sql/schema.sql`, `data/warehouse.db`)
4. **EDA & Business KPIs** — sentiment, CSAT, SLA breach %, churn %, revenue at risk (`src/analytics.py`)
5. **Customer Segmentation** via standardized K-Means + Silhouette selection (`src/models.py`)
6. **NLP Pipeline** — preprocessing, VADER + TF-IDF/Logistic Regression sentiment & NMF topics (`src/models.py`)
7. **Model Evaluation** — Accuracy, Macro-F1, and Silhouette Score (`src/models.py`)
8. **Text + Commercial KPI Integration** — revenue at risk & churn by topic (`src/analytics.py`)
9. **Decision Layer & Dashboard** — ranked recommendations, filterable data tables & hover tooltips (`main.py`)
10. **Documentation, Workbook & Tests** — [MSDS_Customer_Voice_Intelligence_Workbook.ipynb](notebooks/MSDS_Customer_Voice_Intelligence_Workbook.ipynb) & `tests/test_pipeline.py`

---

## Project Structure

```
├── main.py                      # Feedback analysis dashboard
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

## Setup Instructions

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

## How to Run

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
Then open `http://localhost:8501` in your browser.

The app is a feedback analysis tool:

- Upload a CSV in the sidebar, or select synthetic Sample data, then click **Analyse feedback**.
- **Overview** shows sentiment, topics and prioritised business recommendations with supporting comments.
- **Insights** compares monthly sentiment using valid `timestamp` dates (YYYY-MM-DD), compares sources using `channel` and shows common words in negative feedback.
- **Feedback explorer** lets you filter, search and download matching comments.
- **Analyse a comment** predicts sentiment and topic for a new sentence.
- **Download PDF report** saves a one-page summary of the active dataset. The text report includes all ranked issues. Both include example comments, so review them before sharing.
- **Data & model quality** explains row removals and compares accuracy, macro precision, recall and F1 on a held-out 20% split. Include at least 60 valid `reference_sentiment` labels across two or more of Positive, Neutral and Negative, with five or more examples per included class.
- Dashboard analysis runs in memory. Run `python run_pipeline.py` to refresh the warehouse and summary files.

Results remain attached to the active dataset until another analysis succeeds. Uploads need a `feedback_text`, `feedback` or `cleaned_feedback` column. Missing business fields use defaults, so they should not be interpreted as real commercial evidence.

The interface is in `main.py`. The pipeline calls `src/data_prep.py` for cleaning, `src/models.py` for modelling and `src/analytics.py` for business measures and recommendations.

---

## Assumptions & Limitations
- Uses a deterministic 1,200-row sample CSV (`RANDOM_SEED=42`) with injected duplicates/PII/missing CSAT for reproducible demonstration; live CRM/support CSVs can be uploaded directly in the dashboard.
- `revenue_at_risk_usd` uses transparent risk weights on MRR (`100%` if Negative + Churned, `65%` if Negative + SLA Breach, `35%` if Negative only).
- NLP preprocessing and VADER lexicon assume English text.

## CSV upload sample

Download **sample CSV** from the upload sidebar, or open [data/sample_upload.csv](data/sample_upload.csv).
The file has just one column, `feedback_text`, with 12 example comments.
Replace those comments with your own, keeping one comment per row.
In Excel, save as **CSV UTF-8**, then upload and click **Analyse feedback**.
No other columns are needed.
