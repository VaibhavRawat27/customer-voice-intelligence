"""Step 1: Data ingestion and structured profiling for supplied and custom customer voice data."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import REPORTS_DIR, SUPPLIED_VOICE_CSV, ensure_directories
from src.data_generator import generate_supplied_customer_voice_dataset

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\d{10}\b")


def load_supplied_dataset(path: Path = SUPPLIED_VOICE_CSV) -> pd.DataFrame:
    """Load the supplied multi-channel customer voice dataset, generating it if missing."""
    if not path.exists():
        generate_supplied_customer_voice_dataset(output_path=path)
    df = pd.read_csv(path)
    df["source_dataset"] = "supplied_customer_voice"
    return df


def normalize_custom_upload(upload_df: pd.DataFrame) -> pd.DataFrame:
    """Map an arbitrary customer feedback CSV into the canonical voice schema."""
    df = upload_df.copy()
    text_col = (
        "feedback_text"
        if "feedback_text" in df.columns
        else ("feedback" if "feedback" in df.columns else None)
    )
    if text_col is None:
        raise ValueError("Uploaded CSV must contain a `feedback_text` or `feedback` column.")

    n = len(df)
    out = pd.DataFrame()
    out["record_id"] = df["record_id"] if "record_id" in df.columns else [f"UPL-{i + 1:05d}" for i in range(n)]
    out["customer_id"] = df["customer_id"] if "customer_id" in df.columns else [f"UPL-CUST-{i + 1:05d}" for i in range(n)]
    out["timestamp"] = df["timestamp"] if "timestamp" in df.columns else pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    out["channel"] = df["channel"] if "channel" in df.columns else "Uploaded CSV"
    out["product_area"] = df["product_area"] if "product_area" in df.columns else "General"
    out["customer_tier"] = df["customer_tier"] if "customer_tier" in df.columns else "Standard"
    out["region"] = df["region"] if "region" in df.columns else "General"
    out["tenure_months"] = df["tenure_months"] if "tenure_months" in df.columns else 12
    out["monthly_revenue_usd"] = df["monthly_revenue_usd"] if "monthly_revenue_usd" in df.columns else 0.0
    out["csat_score"] = df["csat_score"] if "csat_score" in df.columns else pd.NA
    out["resolution_hours"] = df["resolution_hours"] if "resolution_hours" in df.columns else 12.0
    out["churned_flag"] = df["churned_flag"] if "churned_flag" in df.columns else 0
    out["upvotes"] = df["upvotes"] if "upvotes" in df.columns else 0
    out["downvotes"] = df["downvotes"] if "downvotes" in df.columns else 0
    out["feedback_text"] = df[text_col]
    out["reference_sentiment"] = df["reference_sentiment"] if "reference_sentiment" in df.columns else pd.NA
    out["source_dataset"] = "custom_upload"
    return out


def ingest_customer_voice_data(
    supplied_path: Path = SUPPLIED_VOICE_CSV,
    custom_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Ingest supplied customer voice data and optionally merge custom uploaded records."""
    frames = [load_supplied_dataset(supplied_path)]
    if custom_df is not None and not custom_df.empty:
        frames.append(normalize_custom_upload(custom_df))
    return pd.concat(frames, ignore_index=True)


def profile_dataframe(df: pd.DataFrame, save_report: bool = True) -> dict[str, Any]:
    """Generate a comprehensive data-profiling summary for ingested raw records."""
    ensure_directories()
    text_series = df["feedback_text"].fillna("").astype(str)
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    csat_numeric = pd.to_numeric(df["csat_score"], errors="coerce")

    email_hits = int(text_series.apply(lambda s: bool(EMAIL_RE.search(s))).sum())
    phone_hits = int(text_series.apply(lambda s: bool(PHONE_RE.search(s))).sum())
    html_hits = int(text_series.apply(lambda s: bool(re.search(r"<[^>]+>", s))).sum())

    empty_text_count = int((text_series.str.strip() == "").sum())
    exact_dup_rows = int(df.duplicated().sum())
    dup_by_record_id = int(df["record_id"].duplicated().sum()) if "record_id" in df.columns else 0
    dup_text_in_source = int(
        df.assign(_norm_text=text_series.str.strip().str.lower())
        .duplicated(subset=["customer_id", "timestamp", "_norm_text"])
        .sum()
    )

    out_of_range_csat = int(((csat_numeric < 1.0) | (csat_numeric > 5.0)).sum())
    invalid_ts = int(parsed_ts.isna().sum())

    char_lengths = text_series.str.len()
    word_lengths = text_series.str.split().str.len()

    missing_summary = {
        col: {
            "missing_count": int(df[col].isna().sum()),
            "missing_pct": round(float(df[col].isna().mean() * 100), 2),
        }
        for col in df.columns
    }

    profile: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "sources": {str(k): int(v) for k, v in df["source_dataset"].value_counts().items()},
        "channels": {str(k): int(v) for k, v in df["channel"].value_counts().items()},
        "date_range": {
            "min_timestamp": str(parsed_ts.min()) if parsed_ts.notna().any() else None,
            "max_timestamp": str(parsed_ts.max()) if parsed_ts.notna().any() else None,
            "invalid_timestamps": invalid_ts,
        },
        "anomalies": {
            "empty_or_missing_feedback": empty_text_count,
            "exact_duplicate_rows": exact_dup_rows,
            "duplicate_record_ids": dup_by_record_id,
            "duplicate_customer_ts_text": dup_text_in_source,
            "pii_email_detections": email_hits,
            "pii_phone_detections": phone_hits,
            "html_tag_detections": html_hits,
            "out_of_range_csat": out_of_range_csat,
        },
        "text_statistics": {
            "min_chars": int(char_lengths.min()) if len(df) else 0,
            "median_chars": float(char_lengths.median()) if len(df) else 0.0,
            "p95_chars": float(char_lengths.quantile(0.95)) if len(df) else 0.0,
            "max_chars": int(char_lengths.max()) if len(df) else 0,
            "avg_words": round(float(word_lengths.mean()), 2) if len(df) else 0.0,
        },
        "missing_by_column": missing_summary,
    }

    if save_report:
        report_path = REPORTS_DIR / "data_profile.json"
        report_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    return profile
