"""Simple 4-Tab Streamlit Dashboard for the Customer Voice Intelligence Platform."""

from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_prep import WAREHOUSE_DB, mask_pii_and_profanity, query_warehouse
from src.models import preprocess_text, score_vader
from src.pipeline import run_pipeline

st.set_page_config(page_title="Customer Voice Intelligence", layout="wide")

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
    """Display a clean subheader with native hover help tooltip."""
    st.subheader(title, help=GLOSSARY[term_key])


def metric_with_info(col, label: str, value: str | int | float, term_key: str) -> None:
    """Display a clean metric card with native hover help tooltip."""
    col.metric(label, value, help=GLOSSARY[term_key])


def _extract_selected_values(event, field_idx: int = 0) -> list[str]:
    """Read selected customdata values from a Streamlit Plotly selection event or dict."""
    if not event:
        return []
    selection = event.get("selection") if isinstance(event, dict) else getattr(event, "selection", None)
    if not selection:
        return []
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", [])
    vals: list[str] = []
    for pt in points:
        cdata = pt.get("customdata")
        if isinstance(cdata, (list, tuple)) and len(cdata) > field_idx:
            vals.append(str(cdata[field_idx]))
        elif pt.get("legendgroup"):
            vals.append(str(pt["legendgroup"]))
    return list(dict.fromkeys(vals))


@st.cache_data(show_spinner="Running Customer Voice Intelligence pipeline...")
def load_results(uploaded_bytes: bytes | None = None, replace_default: bool = True):
    custom_df = pd.read_csv(io.BytesIO(uploaded_bytes)) if uploaded_bytes else None
    return run_pipeline(custom_df=custom_df, replace_default=replace_default, n_topics=5)


def main() -> None:
    st.title("Customer Voice Intelligence & Decision Platform")
    st.caption("MSDS Major Project | Simple End-to-End Analytics, NLP, Segmentation & Recommendations")

    if "chart_reset_id" not in st.session_state:
        st.session_state.chart_reset_id = 0
    if "chart_sentiments" not in st.session_state:
        st.session_state.chart_sentiments = []
    if "chart_themes" not in st.session_state:
        st.session_state.chart_themes = []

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

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Overview & Recommendations",
            "Sentiment, Topics & Segments",
            "Data Quality & Warehouse",
            "Project Guide",
        ]
    )

    # ── Tab 1: Overview, Dynamic Linked Charts, KPIs & Data Table ───────────
    with tab1:
        rid = st.session_state.chart_reset_id
        sel_sent = st.session_state.chart_sentiments
        sel_theme = st.session_state.chart_themes

        # Each chart responds to selections made on the OTHER chart
        df_for_sent_chart = df[df["topic_label"].isin(sel_theme)] if sel_theme else df
        df_for_theme_chart = df[df["sentiment_label"].isin(sel_sent)] if sel_sent else df

        active_df = df.copy()
        if sel_sent:
            active_df = active_df[active_df["sentiment_label"].isin(sel_sent)]
        if sel_theme:
            active_df = active_df[active_df["topic_label"].isin(sel_theme)]

        total_v = len(active_df)
        avg_sent = round(float(active_df["vader_score_5pt"].mean()), 2) if total_v else 0.0
        avg_csat = round(float(active_df["csat_score"].mean()), 2) if total_v else 0.0
        churn_pct = round(float(active_df["churned_flag"].mean() * 100), 1) if total_v else 0.0
        risk_usd = float(active_df["revenue_at_risk_usd"].sum()) if total_v else 0.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Voices", f"{total_v:,}")
        metric_with_info(c2, "Avg Sentiment", f"{avg_sent} / 5", "Avg Sentiment")
        metric_with_info(c3, "Avg CSAT", f"{avg_csat} / 5", "Avg CSAT")
        metric_with_info(c4, "Churn Rate", f"{churn_pct}%", "Churn Rate")
        metric_with_info(c5, "Revenue at Risk", f"${risk_usd:,.0f}", "Revenue at Risk")

        if sel_sent or sel_theme:
            b1, b2 = st.columns([4, 1])
            parts = []
            if sel_sent:
                parts.append(f"Sentiment: {', '.join(sel_sent)}")
            if sel_theme:
                parts.append(f"Theme: {', '.join(sel_theme)}")
            b1.success(f"Active Chart Filter -> {' | '.join(parts)} ({total_v:,} records)")
            if b2.button("Reset Chart Filters", width="stretch"):
                st.session_state.chart_sentiments = []
                st.session_state.chart_themes = []
                st.session_state.chart_reset_id += 1
                st.rerun()
        else:
            st.caption("Click any bar in either chart below to dynamically update KPIs, the other chart, recommendations, and the data table.")

        st.info(res["ai_summary"])

        col1, col2 = st.columns(2)
        with col1:
            sent_order = ["Positive", "Neutral", "Negative"]
            sent_counts = (
                df_for_sent_chart["sentiment_label"]
                .value_counts()
                .reindex(sent_order, fill_value=0)
                .reset_index()
            )
            sent_counts.columns = ["Sentiment", "Count"]
            fig_sent = px.bar(
                sent_counts,
                x="Sentiment",
                y="Count",
                color="Sentiment",
                custom_data=["Sentiment"],
                color_discrete_map={"Positive": "#2ca02c", "Neutral": "#7f7f7f", "Negative": "#d62728"},
                title="Sentiment Distribution (Click a bar to filter)",
            )
            fig_sent.update_layout(clickmode="event+select", showlegend=False)
            if sel_sent:
                for tr in fig_sent.data:
                    tr.marker.opacity = 1.0 if tr.name in sel_sent else 0.35
            sent_event = st.plotly_chart(
                fig_sent,
                key=f"sent_chart_{rid}",
                on_select="rerun",
                selection_mode="points",
                width="stretch",
            )

        with col2:
            theme_agg = (
                df_for_theme_chart.groupby("topic_label")
                .agg(
                    revenue_at_risk_usd=("revenue_at_risk_usd", "sum"),
                    records=("record_id", "count"),
                    avg_csat=("csat_score", "mean"),
                )
                .round(2)
                .reset_index()
                .sort_values("revenue_at_risk_usd", ascending=True)
            )
            theme_agg["Theme"] = theme_agg["topic_label"]
            fig_theme = px.bar(
                theme_agg,
                x="revenue_at_risk_usd",
                y="Theme",
                orientation="h",
                color="avg_csat",
                custom_data=["Theme"],
                hover_data=["records", "avg_csat"],
                color_continuous_scale="RdYlGn",
                title="Revenue at Risk by Theme (Click a bar to filter)",
            )
            fig_theme.update_layout(clickmode="event+select")
            if sel_theme:
                opacities = [1.0 if t in sel_theme else 0.35 for t in theme_agg["Theme"]]
                fig_theme.update_traces(marker_opacity=opacities)
            theme_event = st.plotly_chart(
                fig_theme,
                key=f"theme_chart_{rid}",
                on_select="rerun",
                selection_mode="points",
                width="stretch",
            )

        # Sync new click selections into session state and rerun once to cross-update all views
        new_sent = _extract_selected_values(sent_event)
        new_theme = _extract_selected_values(theme_event)
        if (new_sent and new_sent != sel_sent) or (new_theme and new_theme != sel_theme):
            if new_sent:
                st.session_state.chart_sentiments = new_sent
            if new_theme:
                st.session_state.chart_themes = new_theme
            st.rerun()

        rec_df = pd.DataFrame(res["recommendations"])
        if sel_theme:
            rec_df = rec_df[rec_df["theme"].isin(sel_theme)]

        header_with_info("Prioritised Business Recommendations", "Prioritised Recommendations")
        st.dataframe(
            rec_df[["rank", "priority_tier", "theme", "negative_pct", "churn_pct", "revenue_at_risk_usd", "owner", "action"]],
            width="stretch",
            hide_index=True,
        )

        for rec in rec_df.head(3).to_dict(orient="records"):
            with st.expander(f"#{rec['rank']} [{rec['priority_tier']}] {rec['theme']} — ${rec['revenue_at_risk_usd']:,.0f} at risk"):
                st.write(f"**Owner:** {rec['owner']}")
                st.write(f"**Action:** {rec['action']}")
                st.caption(f"Example voice: \"{rec['sample_quote']}\"")

        st.subheader("Processed Customer Voice Data Table")
        f1, f2 = st.columns(2)
        sent_filter = f1.multiselect(
            "Filter by Sentiment",
            options=["Negative", "Neutral", "Positive"],
            default=sel_sent if sel_sent else ["Negative", "Neutral", "Positive"],
        )
        topic_options = sorted(df["topic_label"].unique().tolist())
        topic_filter = f2.multiselect(
            "Filter by Topic",
            options=topic_options,
            default=sel_theme if sel_theme else topic_options,
        )

        filtered_df = active_df[active_df["sentiment_label"].isin(sent_filter) & active_df["topic_label"].isin(topic_filter)]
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

    # ── Tab 2: NLP Sentiment, Topics, Dynamic Segments & Model Quality ──────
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
            header_with_info("Customer Segments (Click/Box-Select Points)", "2D PCA")
            seg_key = f"seg_pca_{rid}"
            fig_pca = px.scatter(
                df,
                x="pca_1",
                y="pca_2",
                color="segment_name",
                custom_data=["record_id", "segment_name"],
                hover_data=["customer_tier", "csat_score", "sentiment_label"],
                title="Customer Segments (2D PCA — Click or drag box to filter)",
            )
            fig_pca.update_layout(clickmode="event+select")
            seg_event = st.plotly_chart(
                fig_pca,
                key=seg_key,
                on_select="rerun",
                selection_mode=("points", "box", "lasso"),
                width="stretch",
            )
            selected_ids = _extract_selected_values(seg_event, field_idx=0)
            seg_filtered = df[df["record_id"].isin(selected_ids)] if selected_ids else df

            if selected_ids:
                st.success(f"Selected {len(seg_filtered):,} customer voices from chart")
            seg_summary_df = (
                seg_filtered.groupby("segment_name")
                .agg(
                    records=("record_id", "count"),
                    avg_mrr=("monthly_revenue_usd", "mean"),
                    avg_csat=("csat_score", "mean"),
                    churn_pct=("churned_flag", lambda s: s.mean() * 100),
                    revenue_at_risk=("revenue_at_risk_usd", "sum"),
                )
                .round(2)
                .reset_index()
            )
            st.dataframe(seg_summary_df, width="stretch", hide_index=True)
            if selected_ids:
                st.dataframe(
                    seg_filtered[["record_id", "segment_name", "customer_tier", "csat_score", "sentiment_label", "cleaned_feedback"]],
                    width="stretch",
                    hide_index=True,
                )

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

        st.subheader("Simple Glossary (All Technical Terms)")
        glossary_df = pd.DataFrame(
            [{"Term": k, "Simple Meaning": v} for k, v in GLOSSARY.items()]
        )
        st.dataframe(glossary_df, width="stretch", hide_index=True)
        st.markdown("**Key Assumptions & Limitations:** Uses a seeded 1,200-row sample CSV for reproducibility (`RANDOM_SEED=42`), heuristic MRR risk weights (`35% / 65% / 100%`), and English-only VADER/NMF text modeling.")


if __name__ == "__main__":
    main()
