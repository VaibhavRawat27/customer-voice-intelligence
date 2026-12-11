"""Simple 4-Tab Streamlit Dashboard for the Customer Voice Intelligence Platform."""

from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_prep import WAREHOUSE_DB, mask_pii_and_profanity, query_warehouse
from src.models import preprocess_text, score_vader
from src.pipeline import run_pipeline

st.set_page_config(page_title="Customer Voice Intelligence", page_icon="🎯", layout="wide")

GLOSSARY = {
    "Avg Sentiment": "Average mood of all feedback from 0 to 5 (0 = very angry, 2.5 = neutral, 5 = very happy).",
    "Avg CSAT": "Customer Satisfaction score (1 to 5) that customers gave after using the product or support.",
    "Churn Rate": "Percentage of customers who cancelled or stopped using the service.",
    "Revenue at Risk": "Monthly money (in USD) coming from unhappy or delayed customers who might leave soon.",
    "Prioritised Recommendations": "Issues ranked from most urgent (High) to least urgent (Low) using lost revenue risk, churn, and complaint count.",
    "VADER Score": "A dictionary-based mood checker that scores how positive or negative a sentence sounds from 0 to 5.",
    "ML Sentiment": "A Machine Learning model (TF-IDF + Logistic Regression) trained on past feedback to predict Positive, Neutral, or Negative mood.",
    "NMF Topics": "Non-negative Matrix Factorization — automatically finds main themes (like Billing or Support) by grouping words that appear together.",
    "ML Accuracy": "Out of 100 test messages, how many the Machine Learning model got completely right.",
    "ML Macro-F1": "A fair accuracy score (0 to 1) that treats Positive, Neutral, and Negative equally (1.0 is perfect).",
    "K-Means & Silhouette": "K-Means groups similar customers together. Silhouette (-1 to +1) shows how clearly separated those groups are (higher = clearer groups).",
    "2D PCA": "Principal Component Analysis — squashes many customer numbers into 2 coordinates (X and Y) so we can draw the customer groups on a flat chart.",
    "PII Masked": "Personally Identifiable Information (emails, phone numbers, bad words) automatically hidden to protect privacy.",
    "Completeness": "Percentage of required columns (ID, feedback text, CSAT) that are filled in and not blank.",
    "SLA Breach": "Service-Level Agreement breach — means a support ticket took longer than 24 hours to fix.",
    "Star-Schema Warehouse": "A clean database layout with one main table (`fact_feedback`) connected to lookup tables (`dim_customer`, `dim_channel`, `dim_topic`).",
    "Net Votes": "Community upvotes minus downvotes (`upvotes - downvotes`). Positive means others strongly agreed.",
}


def header_with_info(title: str, term_key: str) -> None:
    """Display a subheader with a clickable info icon explaining the term simply."""
    c_title, c_info = st.columns([0.92, 0.08])
    c_title.subheader(title)
    with c_info:
        with st.popover("ℹ️"):
            st.markdown(f"**What does '{term_key}' mean?**")
            st.write(GLOSSARY[term_key])


def metric_with_info(col, label: str, value: str | int | float, term_key: str) -> None:
    """Display a metric card with a clickable info icon right below it."""
    with col:
        st.metric(label, value, help=GLOSSARY[term_key])
        with st.popover(f"ℹ️ {label}"):
            st.write(GLOSSARY[term_key])


@st.cache_data(show_spinner="Running Customer Voice Intelligence pipeline...")
def load_results(uploaded_bytes: bytes | None = None, replace_default: bool = True):
    custom_df = pd.read_csv(io.BytesIO(uploaded_bytes)) if uploaded_bytes else None
    return run_pipeline(custom_df=custom_df, replace_default=replace_default, n_topics=5)


def main() -> None:
    st.title("Customer Voice Intelligence & Decision Platform")
    st.caption("MSDS Major Project | Click any ℹ️ icon next to a term to see what it means in simple words.")

    col_up, col_mode = st.columns([3, 2])
    with col_up:
        uploaded = st.file_uploader(
            "Optional: Upload customer voice CSV (`feedback`, `feedback_text`, or `cleaned_feedback`)",
            type=["csv"],
        )
    with col_mode:
        upload_mode = st.radio(
            "When a CSV is uploaded:",
            ["Analyze Uploaded CSV Only", "Merge with Built-in Dataset"],
            horizontal=True,
        )

    uploaded_bytes = uploaded.getvalue() if uploaded is not None else None
    replace_default = upload_mode == "Analyze Uploaded CSV Only"

    try:
        res = load_results(uploaded_bytes, replace_default)
    except Exception as exc:
        st.error(f"Could not process uploaded CSV: {exc}")
        return

    raw_df: pd.DataFrame = res["raw_df"]
    df: pd.DataFrame = res["df"]
    kpis = res["kpis"]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Overview & Recommendations",
            "🧠 Sentiment, Topics & Segments",
            "🧹 Data Quality & Warehouse",
            "📘 Project Guide",
        ]
    )

    # ── Tab 1: Overview, KPIs, Recommendations & Active Data Table ──────────
    with tab1:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Voices", f"{kpis['total_records']:,}")
        metric_with_info(c2, "Avg Sentiment", f"{kpis['avg_sentiment_5pt']} / 5", "Avg Sentiment")
        metric_with_info(c3, "Avg CSAT", f"{kpis['avg_csat']} / 5", "Avg CSAT")
        metric_with_info(c4, "Churn Rate", f"{kpis['churn_rate_pct']}%", "Churn Rate")
        metric_with_info(c5, "Revenue at Risk", f"${kpis['revenue_at_risk_usd']:,.0f}", "Revenue at Risk")

        st.info(res["ai_summary"])

        col1, col2 = st.columns(2)
        with col1:
            sent_counts = df["sentiment_label"].value_counts().reset_index()
            sent_counts.columns = ["Sentiment", "Count"]
            st.plotly_chart(
                px.pie(
                    sent_counts,
                    names="Sentiment",
                    values="Count",
                    color="Sentiment",
                    color_discrete_map={"Positive": "#2ca02c", "Neutral": "#7f7f7f", "Negative": "#d62728"},
                    title="Sentiment Distribution",
                ),
                width="stretch",
            )
        with col2:
            rec_df = pd.DataFrame(res["recommendations"])
            st.plotly_chart(
                px.bar(
                    rec_df,
                    x="revenue_at_risk_usd",
                    y="theme",
                    orientation="h",
                    color="priority_tier",
                    title="Revenue at Risk by Theme",
                ),
                width="stretch",
            )

        header_with_info("🚀 Prioritised Business Recommendations", "Prioritised Recommendations")
        st.dataframe(
            rec_df[["rank", "priority_tier", "theme", "negative_pct", "churn_pct", "revenue_at_risk_usd", "owner", "action"]],
            width="stretch",
            hide_index=True,
        )

        for rec in res["recommendations"][:3]:
            with st.expander(f"#{rec['rank']} [{rec['priority_tier']}] {rec['theme']} — ${rec['revenue_at_risk_usd']:,.0f} at risk"):
                st.write(f"**Owner:** {rec['owner']}")
                st.write(f"**Action:** {rec['action']}")
                st.caption(f"Example voice: \"{rec['sample_quote']}\"")

        st.subheader("📋 Processed Customer Voice Data Table")
        f1, f2 = st.columns(2)
        sent_filter = f1.multiselect(
            "Filter by Sentiment",
            options=["Negative", "Neutral", "Positive"],
            default=["Negative", "Neutral", "Positive"],
        )
        topic_options = sorted(df["topic_label"].unique().tolist())
        topic_filter = f2.multiselect("Filter by Topic", options=topic_options, default=topic_options)

        filtered_df = df[df["sentiment_label"].isin(sent_filter) & df["topic_label"].isin(topic_filter)]
        display_cols = [
            "record_id",
            "customer_id",
            "channel",
            "product_area",
            "cleaned_feedback",
            "vader_score_5pt",
            "sentiment_label",
            "ml_sentiment_label",
            "topic_label",
            "segment_name",
            "csat_score",
            "revenue_at_risk_usd",
            "priority_score",
        ]
        st.caption(f"Showing {len(filtered_df):,} of {len(df):,} processed records")
        st.dataframe(
            filtered_df[display_cols].sort_values("priority_score", ascending=False),
            width="stretch",
            hide_index=True,
        )

    # ── Tab 2: NLP Sentiment, Topics, Segments & Model Quality ──────────────
    with tab2:
        st.subheader("Test Live Feedback")
        user_text = st.text_input(
            "Enter any customer comment:",
            "Dashboard froze during peak hours and support ticket had no reply. Contact user@test.com",
        )
        if st.button("Analyze Comment"):
            tools = res["live_tools"]
            masked, redactions = mask_pii_and_profanity(user_text)
            _, s5, v_lbl = score_vader([masked], tools["sia"])
            ml_lbl = tools["clf"].predict([masked])[0] if tools["clf"] is not None else v_lbl[0]
            toks = preprocess_text(masked, tools["sw"], tools["lem"])
            tid = int(tools["nmf"].transform(tools["vec"].transform([toks or "feedback"])).argmax(axis=1)[0])
            topic_name = tools["topics"][tid]["topic_label"]

            m1, m2, m3, m4 = st.columns(4)
            metric_with_info(m1, "VADER Score", f"{s5[0]} / 5 ({v_lbl[0]})", "VADER Score")
            metric_with_info(m2, "ML Sentiment", str(ml_lbl), "ML Sentiment")
            metric_with_info(m3, "Topic", topic_name, "NMF Topics")
            metric_with_info(m4, "PII Masked", redactions, "PII Masked")
            st.caption(f"Cleaned text: `{masked}`")

        st.markdown("---")
        c_left, c_right = st.columns(2)
        with c_left:
            header_with_info("Discovered Topics (NMF)", "NMF Topics")
            st.dataframe(pd.DataFrame(res["topics"]), width="stretch", hide_index=True)

            st.subheader("Model Quality Metrics")
            sent_m = res["model_metrics"]["sentiment"]
            seg_m = res["model_metrics"]["segmentation"]
            q1, q2, q3 = st.columns(3)
            metric_with_info(q1, "ML Accuracy", f"{sent_m.get('ml_accuracy', 0):.3f}", "ML Accuracy")
            metric_with_info(q2, "ML Macro-F1", f"{sent_m.get('ml_macro_f1', 0):.3f}", "ML Macro-F1")
            metric_with_info(q3, f"Silhouette (k={seg_m['chosen_k']})", f"{seg_m['silhouette_score']:.3f}", "K-Means & Silhouette")

        with c_right:
            header_with_info("Customer Segments (K-Means + 2D PCA)", "2D PCA")
            st.plotly_chart(
                px.scatter(
                    df,
                    x="pca_1",
                    y="pca_2",
                    color="segment_name",
                    hover_data=["customer_tier", "csat_score", "sentiment_label"],
                    title="Customer Segments (2D PCA)",
                ),
                width="stretch",
            )
            st.dataframe(pd.DataFrame(res["by_segment"]), width="stretch", hide_index=True)

    # ── Tab 3: Data Quality, Before/After Data Tables & Warehouse ───────────
    with tab3:
        dq = res["data_quality"]
        st.subheader("Data Quality Summary (Steps 1 & 2)")
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Raw Rows", dq["raw_rows"])
        d2.metric("Clean Rows", dq["clean_rows"])
        d3.metric("Duplicates Removed", dq["duplicate_rows"])
        metric_with_info(d4, "PII Masked", dq["pii_items_masked"], "PII Masked")
        metric_with_info(d5, "Completeness", f"{dq['completeness_pct']}%", "Completeness")

        t_raw, t_clean = st.columns(2)
        with t_raw:
            st.subheader("Raw Input Data Table (Before Cleaning)")
            raw_cols = [c for c in ["record_id", "customer_id", "channel", "csat_score", "feedback_text"] if c in raw_df.columns]
            st.dataframe(raw_df[raw_cols].head(50), width="stretch", hide_index=True)
        with t_clean:
            header_with_info("Cleaned & Engineered Data Table", "SLA Breach")
            clean_cols = ["record_id", "customer_id", "csat_score", "word_count", "net_votes", "sla_breach", "cleaned_feedback"]
            st.dataframe(df[clean_cols].head(50), width="stretch", hide_index=True)
            with st.popover("ℹ️ What is `net_votes`?"):
                st.write(GLOSSARY["Net Votes"])

        header_with_info("SQLite Star-Schema Warehouse (`data/warehouse.db`)", "Star-Schema Warehouse")
        st.write("Table row counts:", res["warehouse_counts"])

        sql = st.text_input(
            "Run SQL Query:",
            "SELECT product_area, COUNT(*) AS records, ROUND(AVG(csat_score),2) AS avg_csat, ROUND(SUM(revenue_at_risk_usd),2) AS risk_usd FROM fact_feedback GROUP BY product_area ORDER BY risk_usd DESC;",
        )
        if st.button("Run Query"):
            try:
                st.dataframe(query_warehouse(sql, WAREHOUSE_DB), width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"SQL Error: {exc}")

    # ── Tab 4: Simple 10-Step Guide & Plain-English Glossary ──────────────────
    with tab4:
        st.subheader("MSDS Major Project: 10-Step Workflow")
        st.markdown(
            """
| Step | Requirement | Implemented In |
|---|---|---|
| 1 | Ingest & profile customer voice data | `src/data_prep.py` (`load_data`, `profile_and_clean`) |
| 2 | Cleaning & data-quality controls | `src/data_prep.py` (HTML strip, dedupe, PII mask, CSAT impute) |
| 3 | Analytical warehouse & features | `sql/schema.sql` + `src/data_prep.py` (`save_to_warehouse`) |
| 4 | Structured EDA & business KPIs | `src/analytics.py` (`compute_kpis_and_recommendations`) |
| 5 | Data-mining segmentation | `src/models.py` (Standardized K-Means + Silhouette selection) |
| 6 | NLP pipeline (sentiment & topics) | `src/models.py` (VADER + TF-IDF/LogReg + NMF topics) |
| 7 | Model quality evaluation | `src/models.py` (Accuracy, Macro-F1, Silhouette score) |
| 8 | Integrate text with commercial KPIs | `src/analytics.py` (Revenue at Risk, Churn, CSAT correlation) |
| 9 | Decision layer & recommendations | `src/analytics.py` + `main.py` |
| 10 | Docs, workbook & automated tests | `README.md`, `notebooks/`, `tests/test_pipeline.py` |
"""
        )

        st.subheader("📖 Simple Glossary (All Technical Terms)")
        glossary_df = pd.DataFrame(
            [{"Term": k, "Simple Meaning": v} for k, v in GLOSSARY.items()]
        )
        st.dataframe(glossary_df, width="stretch", hide_index=True)
        st.markdown("**Key Assumptions & Limitations:** Uses a seeded 1,200-row sample CSV for reproducibility (`RANDOM_SEED=42`), heuristic MRR risk weights (`35% / 65% / 100%`), and English-only VADER/NMF text modeling.")


if __name__ == "__main__":
    main()
