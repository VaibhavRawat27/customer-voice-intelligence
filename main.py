"""AI-Powered Customer Voice Intelligence and Business Decision Platform (Streamlit App)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.cleaning import normalize_text_surface, redact_pii_and_profanity
from src.config import DOCS_DIR, FIGURES_DIR, MODELS_DIR, WAREHOUSE_DB_PATH
from src.nlp_pipeline import (
    _ensure_nltk_resources,
    _strip_topic_filler,
    preprocess_text,
    score_vader_sentiment,
)
from src.pipeline import run_full_pipeline
from src.warehouse import query_warehouse

st.set_page_config(
    page_title="AI Customer Voice Intelligence & Decision Platform",
    page_icon="🎯",
    layout="wide",
)


@st.cache_data(show_spinner="Running 10-step Customer Voice Intelligence pipeline...")
def load_or_run_pipeline(n_topics: int, custom_records_json: str | None = None):
    custom_df = pd.read_json(custom_records_json) if custom_records_json else None
    return run_full_pipeline(
        custom_df=custom_df,
        n_topics=n_topics,
        save_artifacts=True,
    )


def _render_kpi_row(kpis: dict) -> None:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Voice Records", f"{kpis.get('total_voice_records', 0):,}")
    c2.metric("Avg Sentiment", f"{kpis.get('avg_sentiment_5pt', 0):.2f} / 5")
    c3.metric("Avg CSAT", f"{kpis.get('avg_csat', 0):.2f} / 5")
    c4.metric("Net Sentiment", f"{kpis.get('net_sentiment_score', 0):+.1f}%")
    c5.metric("Churn Rate", f"{kpis.get('churn_rate_pct', 0):.1f}%")
    c6.metric("Revenue at Risk", f"${kpis.get('revenue_at_risk_usd', 0):,.0f}")


def main() -> None:
    st.sidebar.title("🎯 Customer Voice Platform")
    st.sidebar.caption("MSDS Major Project | 10-Step Analytical Workflow")

    page = st.sidebar.radio(
        "Navigate Module",
        [
            "🎯 Executive Decision Layer",
            "📥 Ingestion & Data Quality",
            "🗄️ Analytical Warehouse & SQL",
            "📊 EDA & Business KPIs",
            "🧩 Segmentation & Patterns",
            "🧠 NLP: Sentiment & Topics",
            "📏 Model Evaluation & Docs",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Pipeline Configuration")
    n_topics = st.sidebar.slider("NMF/LDA Topic Count", min_value=3, max_value=8, value=5)
    uploaded_sidebar = st.sidebar.file_uploader(
        "Optional Extra Customer Voice CSV",
        type=["csv"],
        help="Optionally append custom feedback rows (requires `feedback_text` or `feedback`).",
    )
    custom_json = None
    if uploaded_sidebar is not None:
        custom_json = pd.read_csv(uploaded_sidebar).to_json()

    if st.sidebar.button("🔄 Re-run Pipeline", width="stretch"):
        st.cache_data.clear()

    results = load_or_run_pipeline(n_topics, custom_json)
    df: pd.DataFrame = results["dataframe"]
    kpis: dict = results["eda_summary"]["overall_kpis"]

    st.title("🎯 AI-Powered Customer Voice Intelligence & Business Decision Platform")
    st.caption(
        "End-to-end ingestion, data-quality controls, Star-Schema warehouse, K-Means segmentation, "
        "NLP sentiment & topic modeling, KPI integration, and prioritised decision recommendations."
    )

    # ── 1. Executive Decision Layer ─────────────────────────────────────────
    if page == "🎯 Executive Decision Layer":
        _render_kpi_row(kpis)
        st.markdown("---")

        st.subheader("🧠 AI Executive Voice Summary")
        st.info(results["ai_executive_summary"])

        st.subheader("🚀 Prioritised Business Recommendations (Step 9)")
        recs = results["recommendations"]
        if recs:
            rec_df = pd.DataFrame(recs)
            display_cols = [
                "priority_rank",
                "priority_tier",
                "priority_index",
                "theme",
                "voice_volume",
                "negative_pct",
                "avg_csat",
                "churn_rate_pct",
                "revenue_at_risk_usd",
                "owner_team",
            ]
            st.dataframe(rec_df[display_cols], width="stretch", hide_index=True)

            st.download_button(
                "📥 Download Prioritised Recommendations (JSON)",
                data=json.dumps(recs, indent=2),
                file_name="prioritised_recommendations.json",
                mime="application/json",
            )

            for rec in recs:
                with st.expander(
                    f"#{rec['priority_rank']} [{rec['priority_tier']}] {rec['theme']} — "
                    f"Priority {rec['priority_index']}/100 | Risk ${rec['revenue_at_risk_usd']:,.0f}",
                    expanded=(rec["priority_rank"] <= 2),
                ):
                    c1, c2 = st.columns([2, 1])
                    with c1:
                        st.markdown(f"**Owner Team:** {rec['owner_team']}")
                        st.markdown(f"**Recommended Action:** {rec['recommended_action']}")
                        st.markdown(f"**Expected Business Impact:** {rec['expected_impact']}")
                    with c2:
                        st.metric("Negative Voice %", f"{rec['negative_pct']:.1f}%")
                        st.metric("Topic Churn Rate", f"{rec['churn_rate_pct']:.1f}%")
                        st.metric("SLA Breach %", f"{rec['sla_breach_pct']:.1f}%")
                    if rec["evidence_quotes"]:
                        st.markdown("**Top Priority Customer Quotes:**")
                        for q in rec["evidence_quotes"]:
                            st.markdown(f"> _{q}_")

        st.subheader("🔥 Highest-Urgency Individual Records (Triage Queue)")
        top_records = df.sort_values("priority_score", ascending=False).head(15)[
            [
                "record_id",
                "priority_tier",
                "priority_score",
                "customer_tier",
                "channel",
                "topic_label",
                "vader_label",
                "csat_score",
                "monthly_revenue_usd",
                "cleaned_feedback",
            ]
        ]
        st.dataframe(top_records, width="stretch", hide_index=True)

    # ── 2. Ingestion & Data Quality ─────────────────────────────────────────
    elif page == "📥 Ingestion & Data Quality":
        profile = results["data_profile"]
        dq = results["dq_report"]

        st.subheader("Step 1: Raw Data Profiling")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows Ingested", f"{profile['row_count']:,}")
        c2.metric("Empty Feedback Rows", profile["anomalies"]["empty_or_missing_feedback"])
        c3.metric("Exact Duplicate Rows", profile["anomalies"]["exact_duplicate_rows"])
        c4.metric(
            "PII Detections (Email/Phone)",
            profile["anomalies"]["pii_email_detections"] + profile["anomalies"]["pii_phone_detections"],
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Source & Channel Breakdown**")
            st.json({"sources": profile["sources"], "channels": profile["channels"]})
            st.markdown("**Missingness by Column**")
            miss_df = pd.DataFrame.from_dict(profile["missing_by_column"], orient="index").reset_index()
            miss_df.columns = ["column", "missing_count", "missing_pct"]
            st.dataframe(miss_df, width="stretch", hide_index=True)

        with col_b:
            st.markdown("**Step 2: Data-Quality Controls & Audit Ledger**")
            st.json(dq)
            gates = dq["post_cleaning_gates"]
            if all(
                [
                    gates["completeness_passed"],
                    gates["zero_unmasked_emails"],
                    gates["zero_unmasked_phones"],
                    gates["unique_record_ids"],
                ]
            ):
                st.success("✅ All Post-Cleaning Data-Quality Gates PASSED.")
            else:
                st.error("❌ One or more Data-Quality Gates failed.")

        st.subheader("Cleaned Dataset Preview & Export")
        st.dataframe(
            df[
                [
                    "record_id",
                    "customer_id",
                    "timestamp",
                    "channel",
                    "product_area",
                    "csat_score",
                    "dq_status",
                    "cleaned_feedback",
                ]
            ].head(25),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "📥 Download Cleaned Dataset (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_customer_voice.csv",
            mime="text/csv",
        )

    # ── 3. Analytical Warehouse & SQL ───────────────────────────────────────
    elif page == "🗄️ Analytical Warehouse & SQL":
        wh = results["warehouse_summary"]
        st.subheader("Step 3: SQLite Star-Schema Analytical Warehouse")
        c1, c2, c3 = st.columns(3)
        c1.metric("Warehouse Path", Path(wh["database_path"]).name)
        c2.metric("Fact Records", f"{wh['table_counts']['fact_customer_voice']:,}")
        c3.metric("FK Violations", wh["foreign_key_violations"])

        st.markdown("**Dimension & Fact Table Row Counts**")
        counts_df = pd.DataFrame(
            [{"table_name": k, "row_count": v} for k, v in wh["table_counts"].items()]
        )
        st.dataframe(counts_df, width="stretch", hide_index=True)

        st.subheader("Interactive Warehouse SQL Explorer")
        preset_queries = {
            "KPIs by Topic (vw_kpi_by_topic)": "SELECT * FROM vw_kpi_by_topic ORDER BY revenue_at_risk_usd DESC;",
            "KPIs by Channel (vw_kpi_by_channel)": "SELECT * FROM vw_kpi_by_channel ORDER BY total_records DESC;",
            "KPIs by Segment (vw_kpi_by_segment)": "SELECT * FROM vw_kpi_by_segment ORDER BY revenue_at_risk_usd DESC;",
            "Top 15 P1 Critical Records": (
                "SELECT f.record_id, c.customer_tier, p.product_area, t.topic_label, "
                "f.csat_score, f.revenue_at_risk_usd, f.priority_score, f.cleaned_feedback "
                "FROM fact_customer_voice f "
                "JOIN dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dim_product p ON f.product_key = p.product_key "
                "LEFT JOIN dim_topic t ON f.topic_key = t.topic_key "
                "ORDER BY f.priority_score DESC LIMIT 15;"
            ),
        }
        chosen_sql_name = st.selectbox("Select Prebuilt Analytical Query", list(preset_queries.keys()))
        sql_text = st.text_area("SQL Query (Read-Only)", value=preset_queries[chosen_sql_name], height=110)
        if st.button("Execute SQL Query"):
            try:
                qdf = query_warehouse(sql_text, WAREHOUSE_DB_PATH)
                st.dataframe(qdf, width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"SQL Error: {exc}")

    # ── 4. EDA & Business KPIs ──────────────────────────────────────────────
    elif page == "📊 EDA & Business KPIs":
        _render_kpi_row(kpis)
        st.markdown("---")
        eda = results["eda_summary"]

        col1, col2 = st.columns(2)
        with col1:
            sent_counts = df["vader_label"].value_counts().reset_index()
            sent_counts.columns = ["Sentiment", "Count"]
            fig = px.pie(
                sent_counts,
                names="Sentiment",
                values="Count",
                color="Sentiment",
                color_discrete_map={"Positive": "#2ca02c", "Neutral": "#7f7f7f", "Negative": "#d62728"},
                title="Sentiment Split",
            )
            st.plotly_chart(fig, width="stretch")

        with col2:
            prod_df = pd.DataFrame(eda["by_product_area"])
            fig2 = px.bar(
                prod_df,
                x="product_area",
                y=["avg_csat", "avg_sentiment_5pt"],
                barmode="group",
                title="Product Area: Avg CSAT vs. Avg Sentiment (0-5)",
            )
            st.plotly_chart(fig2, width="stretch")

        col3, col4 = st.columns(2)
        with col3:
            trend_df = pd.DataFrame(eda["monthly_trend"])
            fig3 = px.line(
                trend_df,
                x="month_name",
                y=["avg_sentiment_5pt", "avg_csat"],
                markers=True,
                title="Monthly Sentiment & CSAT Trend",
            )
            st.plotly_chart(fig3, width="stretch")

        with col4:
            st.markdown("**Channel Performance Breakdown**")
            st.dataframe(pd.DataFrame(eda["by_channel"]), width="stretch", hide_index=True)
            st.markdown("**Customer Tier Breakdown**")
            st.dataframe(pd.DataFrame(eda["by_customer_tier"]), width="stretch", hide_index=True)

    # ── 5. Segmentation & Patterns ──────────────────────────────────────────
    elif page == "🧩 Segmentation & Patterns":
        seg = results["segmentation_summary"]
        st.subheader("Step 5: Justified K-Means Segmentation & Pattern Discovery")
        st.info(seg["selection_justification"])

        col1, col2 = st.columns(2)
        with col1:
            k_df = pd.DataFrame(seg["k_evaluation_table"])
            fig_sil = px.line(
                k_df,
                x="k",
                y="silhouette_score",
                markers=True,
                title="Silhouette Score across k = 2..8",
            )
            st.plotly_chart(fig_sil, width="stretch")
            st.dataframe(k_df, width="stretch", hide_index=True)

        with col2:
            fig_pca = px.scatter(
                df.sample(min(1200, len(df)), random_state=42),
                x="pca_1",
                y="pca_2",
                color="cluster_persona",
                hover_data=["customer_tier", "product_area", "csat_score", "vader_label"],
                title="Customer Voice Segments (2D PCA Projection)",
            )
            st.plotly_chart(fig_pca, width="stretch")

        st.subheader("Discovered Segment Personas")
        st.dataframe(pd.DataFrame(seg["cluster_profiles"]), width="stretch", hide_index=True)

        st.subheader("High-Lift Risk & Churn Co-occurrence Patterns")
        if seg["top_risk_patterns"]:
            st.dataframe(pd.DataFrame(seg["top_risk_patterns"]), width="stretch", hide_index=True)
        else:
            st.info("No patterns exceeded the lift threshold for the current dataset.")

    # ── 6. NLP: Sentiment & Topics ──────────────────────────────────────────
    elif page == "🧠 NLP: Sentiment & Topics":
        nlp = results["nlp_summary"]
        st.subheader("Step 6: Live NLP Text Scorer (PII Masking + Sentiment + Topic)")
        sample_input = st.text_area(
            "Test any customer review or ticket:",
            value="Dashboard freezes during peak hours and support ticket sat unanswered for 3 days. Call 9876543210.",
        )
        if st.button("Analyze Feedback Text"):
            norm = normalize_text_surface(sample_input)
            masked, red_counts = redact_pii_and_profanity(norm)
            sia, sw, lem = _ensure_nltk_resources()
            tokens = preprocess_text(masked, sw, lem)
            vader_row = score_vader_sentiment([masked], sia).iloc[0]

            ml_label = vader_row["vader_label"]
            ml_conf = abs(vader_row["vader_compound"])
            clf_path = MODELS_DIR / "sentiment_classifier.joblib"
            if clf_path.exists():
                clf = joblib.load(clf_path)
                ml_label = str(clf.predict([masked])[0])
                ml_conf = float(clf.predict_proba([masked]).max())

            topic_label = "N/A"
            topic_path = MODELS_DIR / "topic_model_nmf.joblib"
            if topic_path.exists():
                bundle = joblib.load(topic_path)
                topic_tokens = _strip_topic_filler(tokens or masked)
                vec = bundle["vectorizer"].transform([topic_tokens])
                w = bundle["nmf_model"].transform(vec)
                tid = int(w.argmax(axis=1)[0])
                topic_label = bundle["topics_meta"][tid]["topic_label"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("VADER Score (0-5)", f"{vader_row['sentiment_score_5pt']}/5")
            c2.metric("ML Sentiment", f"{ml_label} ({ml_conf:.2f})")
            c3.metric("Predicted Theme", topic_label)
            c4.metric("PII Masked", sum(red_counts.values()))
            st.markdown(f"**Sanitized Text:** `{masked}`")
            st.markdown(f"**Lemmatized Tokens:** `{tokens}`")

        st.markdown("---")
        st.subheader("Step 8: Theme Intelligence x Commercial KPIs")
        topic_matrix = pd.DataFrame(results["integration_summary"]["topic_commercial_matrix"])
        st.dataframe(topic_matrix, width="stretch", hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_t = px.bar(
                topic_matrix,
                x="revenue_at_risk_usd",
                y="topic_label",
                orientation="h",
                color="churn_rate_pct",
                title="Revenue at Risk & Churn Rate by NLP Topic",
            )
            st.plotly_chart(fig_t, width="stretch")
        with col_r:
            kw_df = pd.DataFrame(nlp["top_keywords"])
            fig_kw = px.bar(
                kw_df.head(12),
                x="count",
                y="keyword",
                orientation="h",
                title="Top Preprocessed Keywords",
            )
            fig_kw.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_kw, width="stretch")

        st.markdown("**Discovered Topic Definitions (NMF)**")
        st.dataframe(pd.DataFrame(nlp["topic_evaluation"]["topics"]), width="stretch", hide_index=True)

    # ── 7. Model Evaluation & Docs ──────────────────────────────────────────
    elif page == "📏 Model Evaluation & Docs":
        ev = results["evaluation_summary"]
        integ = results["integration_summary"]
        st.subheader("Step 7: Model & Analytical Quality Evaluation")

        sent_m = ev["sentiment_modeling"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ML Test Accuracy", f"{sent_m.get('ml_classifier_accuracy', 0):.3f}")
        c2.metric("ML Test Macro-F1", f"{sent_m.get('ml_classifier_macro_f1', 0):.3f}")
        c3.metric("5-Fold CV Macro-F1", f"{sent_m.get('cv_5fold_macro_f1_mean', 0):.3f}")
        c4.metric("VADER Test Macro-F1", f"{sent_m.get('vader_baseline_macro_f1', 0):.3f}")

        col1, col2 = st.columns(2)
        with col1:
            cm_img = FIGURES_DIR / "eval_sentiment_confusion_matrices.png"
            if cm_img.exists():
                st.image(str(cm_img), caption="Held-out Test Confusion Matrices: ML Classifier vs. VADER")
        with col2:
            k_img = FIGURES_DIR / "eval_clustering_k_selection.png"
            if k_img.exists():
                st.image(str(k_img), caption="K-Means Elbow & Silhouette Evaluation")

        st.markdown("**Topic Modeling Quality (NMF vs. LDA)**")
        st.json(ev["topic_modeling"])

        st.markdown("**Step 8: Commercial Correlation with Voice Sentiment (VADER Compound)**")
        st.json(integ["correlations_with_vader_compound"])
        if integ.get("negative_vs_positive_churn_multiplier"):
            st.warning(
                f"Negative customer voices exhibit **{integ['negative_vs_positive_churn_multiplier']}x** "
                f"higher churn rate than positive voices."
            )

        st.subheader("Step 10: Assumptions, Limitations & Reproducibility Evidence")
        assumptions_path = DOCS_DIR / "ASSUMPTIONS_LIMITATIONS.md"
        if assumptions_path.exists():
            st.markdown(assumptions_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
