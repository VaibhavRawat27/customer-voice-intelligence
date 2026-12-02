"""Step 3: Feature engineering and SQLite Star-Schema analytical warehouse."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SCHEMA_SQL_PATH,
    SLA_THRESHOLD_HOURS,
    WAREHOUSE_DB_PATH,
    ensure_directories,
)


def _tenure_band(months: int) -> str:
    if months < 6:
        return "0-5m (New)"
    if months < 18:
        return "6-17m (Growing)"
    if months < 36:
        return "18-35m (Established)"
    return "36m+ (Veteran)"


def _revenue_tier(mrr: float) -> str:
    if mrr <= 0:
        return "Non-Commercial / Free"
    if mrr < 100:
        return "Low (<$100)"
    if mrr < 350:
        return "Mid ($100-$349)"
    return "High ($350+)"


def prepare_analysis_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create analysis-ready structural, engagement, temporal, and commercial features."""
    feat = df.copy()
    ts = pd.to_datetime(feat["timestamp"], errors="coerce")

    feat["date_key"] = ts.dt.strftime("%Y%m%d").astype(int)
    feat["full_date"] = ts.dt.strftime("%Y-%m-%d")
    feat["year"] = ts.dt.year
    feat["quarter"] = ts.dt.quarter
    feat["month"] = ts.dt.month
    feat["month_name"] = ts.dt.strftime("%Y-%m")
    feat["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    feat["day_of_week"] = ts.dt.day_name()
    feat["is_weekend"] = ts.dt.day_of_week.isin([5, 6]).astype(int)

    text = feat["cleaned_feedback"].fillna("").astype(str)
    feat["word_count"] = text.str.split().str.len().astype(int)
    feat["char_count"] = text.str.len().astype(int)
    feat["exclamation_count"] = text.str.count(r"!").astype(int)
    feat["question_count"] = text.str.count(r"\?").astype(int)

    feat["net_votes"] = (feat["upvotes"] - feat["downvotes"]).astype(int)
    feat["engagement_total"] = (feat["upvotes"] + feat["downvotes"]).astype(int)
    feat["approval_ratio"] = np.where(
        feat["engagement_total"] > 0,
        (feat["upvotes"] / feat["engagement_total"]).round(4),
        0.5,
    )

    feat["sla_breach_flag"] = (feat["resolution_hours"] > SLA_THRESHOLD_HOURS).astype(int)
    feat["tenure_band"] = feat["tenure_months"].astype(int).apply(_tenure_band)
    feat["revenue_tier"] = feat["monthly_revenue_usd"].astype(float).apply(_revenue_tier)

    return feat


def build_analytical_warehouse(
    df: pd.DataFrame,
    topics_meta: list[dict[str, Any]] | None = None,
    db_path: Path = WAREHOUSE_DB_PATH,
    schema_path: Path = SCHEMA_SQL_PATH,
) -> dict[str, Any]:
    """Populate the SQLite Star-Schema warehouse from enriched feature data."""
    ensure_directories()
    if db_path.exists():
        db_path.unlink()

    schema_sql = schema_path.read_text(encoding="utf-8")
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(schema_sql)

        # 1. Populate dim_customer (deduplicated by customer_id)
        cust_df = (
            df[
                [
                    "customer_id",
                    "customer_tier",
                    "region",
                    "tenure_months",
                    "tenure_band",
                    "monthly_revenue_usd",
                    "revenue_tier",
                ]
            ]
            .drop_duplicates(subset=["customer_id"], keep="first")
            .reset_index(drop=True)
        )
        cust_df.to_sql("dim_customer", conn, if_exists="append", index=False)

        # 2. Populate dim_channel
        channel_group_map = {
            "Support Ticket": "Assisted Support",
            "Account Review": "Assisted Support",
            "App Review": "Digital Self-Service",
            "Web Portal": "Digital Self-Service",
            "Live Survey": "Proactive Voice",
        }
        chan_df = (
            df[["channel"]]
            .rename(columns={"channel": "channel_name"})
            .drop_duplicates(subset=["channel_name"], keep="first")
            .reset_index(drop=True)
        )
        chan_df["channel_group"] = chan_df["channel_name"].map(
            lambda c: channel_group_map.get(c, "External / Uploaded")
        )
        chan_df.to_sql("dim_channel", conn, if_exists="append", index=False)

        # 3. Populate dim_product
        prod_df = (
            df[["product_area"]]
            .drop_duplicates(subset=["product_area"], keep="first")
            .reset_index(drop=True)
        )
        prod_df.to_sql("dim_product", conn, if_exists="append", index=False)

        # 4. Populate dim_date
        date_df = (
            df[
                [
                    "date_key",
                    "full_date",
                    "year",
                    "quarter",
                    "month",
                    "month_name",
                    "week_of_year",
                    "day_of_week",
                    "is_weekend",
                ]
            ]
            .drop_duplicates(subset=["date_key"], keep="first")
            .reset_index(drop=True)
        )
        date_df.to_sql("dim_date", conn, if_exists="append", index=False)

        # 5. Populate dim_topic
        if topics_meta:
            topic_rows = [
                {
                    "topic_key": int(t["topic_id"]),
                    "topic_label": str(t["topic_label"]),
                    "top_terms": ", ".join(t["top_terms"]),
                }
                for t in topics_meta
            ]
            pd.DataFrame(topic_rows).to_sql("dim_topic", conn, if_exists="append", index=False)

        # Fetch surrogate keys
        cust_map = dict(conn.execute("SELECT customer_id, customer_key FROM dim_customer").fetchall())
        chan_map = dict(conn.execute("SELECT channel_name, channel_key FROM dim_channel").fetchall())
        prod_map = dict(conn.execute("SELECT product_area, product_key FROM dim_product").fetchall())

        fact_df = pd.DataFrame()
        fact_df["record_id"] = df["record_id"]
        fact_df["customer_key"] = df["customer_id"].map(cust_map)
        fact_df["channel_key"] = df["channel"].map(chan_map)
        fact_df["product_key"] = df["product_area"].map(prod_map)
        fact_df["date_key"] = df["date_key"].astype(int)
        fact_df["topic_key"] = df["topic_id"].astype(int) if "topic_id" in df.columns else None
        fact_df["cluster_id"] = df["cluster_id"].astype(int) if "cluster_id" in df.columns else None
        fact_df["cluster_persona"] = df.get("cluster_persona", "Unclustered")
        fact_df["timestamp"] = df["timestamp"]
        fact_df["cleaned_feedback"] = df["cleaned_feedback"]
        fact_df["preprocessed_tokens"] = df.get("preprocessed_tokens", "")
        fact_df["word_count"] = df["word_count"].astype(int)
        fact_df["char_count"] = df["char_count"].astype(int)
        fact_df["upvotes"] = df["upvotes"].astype(int)
        fact_df["downvotes"] = df["downvotes"].astype(int)
        fact_df["net_votes"] = df["net_votes"].astype(int)
        fact_df["engagement_total"] = df["engagement_total"].astype(int)
        fact_df["approval_ratio"] = df["approval_ratio"].astype(float)
        fact_df["csat_score"] = df["csat_score"].astype(float)
        fact_df["resolution_hours"] = df["resolution_hours"].astype(float)
        fact_df["sla_breach_flag"] = df["sla_breach_flag"].astype(int)
        fact_df["revenue_at_risk_usd"] = df.get("revenue_at_risk_usd", 0.0).astype(float)
        fact_df["churned_flag"] = df["churned_flag"].astype(int)
        fact_df["vader_compound"] = df.get("vader_compound", 0.0).astype(float)
        fact_df["vader_label"] = df.get("vader_label", "Neutral")
        fact_df["sentiment_score_5pt"] = df.get("sentiment_score_5pt", 2.5).astype(float)
        fact_df["ml_sentiment_label"] = df.get("ml_sentiment_label", "Neutral")
        fact_df["ml_confidence"] = df.get("ml_confidence", 0.0).astype(float)
        fact_df["priority_score"] = df.get("priority_score", 0.0).astype(float)
        fact_df["priority_tier"] = df.get("priority_tier", "Low")
        fact_df["dq_status"] = df["dq_status"]
        fact_df["source_dataset"] = df["source_dataset"]

        fact_df.to_sql("fact_customer_voice", conn, if_exists="append", index=False)
        conn.commit()

        # Verify table counts and FK integrity
        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        tables = [
            "dim_customer",
            "dim_channel",
            "dim_product",
            "dim_date",
            "dim_topic",
            "fact_customer_voice",
        ]
        table_counts = {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in tables
        }

        summary = {
            "database_path": str(db_path),
            "table_counts": table_counts,
            "foreign_key_violations": len(fk_violations),
            "views": ["vw_kpi_by_channel", "vw_kpi_by_topic", "vw_kpi_by_segment"],
        }
    finally:
        conn.close()

    df.to_csv(PROCESSED_DATA_DIR / "analysis_ready_warehouse_export.csv", index=False)
    (REPORTS_DIR / "warehouse_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def query_warehouse(sql: str, db_path: Path = WAREHOUSE_DB_PATH) -> pd.DataFrame:
    """Execute a read-only SQL query against the analytical warehouse."""
    if not db_path.exists():
        raise FileNotFoundError(f"Warehouse database not found at {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()
