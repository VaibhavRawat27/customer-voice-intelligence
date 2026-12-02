"""Step 2: Reproducible data cleaning, PII/profanity redaction, and data-quality controls."""

from __future__ import annotations

import html
import json
import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    COMPLETENESS_THRESHOLD_PCT,
    PROCESSED_DATA_DIR,
    PROFANITY_LIST,
    REPORTS_DIR,
    ensure_directories,
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\d{10}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


def redact_pii_and_profanity(text: str) -> tuple[str, dict[str, int]]:
    """Mask emails, phone numbers, card-like digits, and profanity while tracking counts."""
    counts = {"emails": 0, "phones": 0, "cards": 0, "profanity": 0}
    if not isinstance(text, str):
        return "", counts

    text, counts["emails"] = EMAIL_RE.subn("[REDACTED_EMAIL]", text)
    text, counts["phones"] = PHONE_RE.subn("[REDACTED_PHONE]", text)
    text, counts["cards"] = CARD_RE.subn("[REDACTED_CARD]", text)

    for word in PROFANITY_LIST:
        pattern = re.compile(rf"\b{re.escape(word)}\b", flags=re.IGNORECASE)
        text, n = pattern.subn("***", text)
        counts["profanity"] += n

    return text, counts


def normalize_text_surface(text: str) -> str:
    """Unescape HTML entities, strip HTML tags, and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_and_validate(
    raw_df: pd.DataFrame,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run deterministic cleaning, transformation, and data-quality control gates."""
    ensure_directories()
    df = raw_df.copy()
    initial_rows = len(df)

    # 1. Strip HTML and normalize text before deduplication
    df["feedback_text"] = df["feedback_text"].fillna("").astype(str).apply(normalize_text_surface)

    # 2. Quarantine empty / whitespace-only feedback rows
    non_empty_mask = df["feedback_text"].str.strip().str.len() > 0
    quarantined_empty = int((~non_empty_mask).sum())
    df = df[non_empty_mask].copy()

    # 3. Parse timestamps and handle invalid timestamps deterministically
    df["timestamp_parsed"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts_count = int(df["timestamp_parsed"].isna().sum())
    if invalid_ts_count > 0:
        fallback_ts = df["timestamp_parsed"].median()
        if pd.isna(fallback_ts):
            fallback_ts = pd.Timestamp("2026-01-01 00:00:00")
        df["timestamp_parsed"] = df["timestamp_parsed"].fillna(fallback_ts)
    df["timestamp"] = df["timestamp_parsed"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # 4. Deduplicate exact duplicate records and duplicate (customer_id, timestamp, text)
    before_dedup = len(df)
    df["_norm_key"] = df["feedback_text"].str.lower().str.strip()
    df = df.drop_duplicates(subset=["record_id"], keep="first")
    df = df.drop_duplicates(subset=["customer_id", "timestamp", "_norm_key"], keep="first")
    df = df.drop(columns=["_norm_key"])
    duplicates_removed = int(before_dedup - len(df))

    # 5. PII & profanity redaction with audit counters
    pii_totals = {"emails": 0, "phones": 0, "cards": 0, "profanity": 0}
    cleaned_texts: list[str] = []
    pii_flags: list[str] = []

    for txt in df["feedback_text"]:
        masked, counts = redact_pii_and_profanity(txt)
        cleaned_texts.append(masked)
        for k, v in counts.items():
            pii_totals[k] += v
        pii_flags.append("PII_MASKED" if sum(counts.values()) > 0 else "CLEAN")

    df["cleaned_feedback"] = cleaned_texts
    df["dq_status"] = pii_flags

    # 6. Numeric validation and deterministic imputation
    for col in ["upvotes", "downvotes", "tenure_months", "churned_flag"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["churned_flag"] = df["churned_flag"].clip(upper=1)

    df["monthly_revenue_usd"] = (
        pd.to_numeric(df["monthly_revenue_usd"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    df["resolution_hours"] = (
        pd.to_numeric(df["resolution_hours"], errors="coerce").fillna(12.0).clip(lower=0.1, upper=720.0)
    )

    # CSAT validation: mark out-of-range (<1 or >5) as NaN then impute via channel median (fallback 3.0)
    raw_csat = pd.to_numeric(df["csat_score"], errors="coerce")
    out_of_range_mask = (raw_csat < 1.0) | (raw_csat > 5.0)
    out_of_range_csat_count = int(out_of_range_mask.sum())
    raw_csat = raw_csat.mask(out_of_range_mask)

    missing_csat_before_impute = int(raw_csat.isna().sum())
    channel_medians = raw_csat.groupby(df["channel"]).transform("median")
    global_median = float(raw_csat.median()) if raw_csat.notna().any() else 3.0
    df["csat_score"] = raw_csat.fillna(channel_medians).fillna(global_median).round(2)

    # Fill categorical defaults
    for col, default in [
        ("channel", "Unknown"),
        ("product_area", "General"),
        ("customer_tier", "Standard"),
        ("region", "General"),
        ("source_dataset", "supplied_customer_voice"),
    ]:
        df[col] = df[col].fillna(default).astype(str).str.strip().replace("", default)

    # Ensure unique record_ids across merged sources
    df["record_id"] = df["record_id"].astype(str)
    df = df.reset_index(drop=True)

    # 7. Quality Gate checks
    post_email_leaks = int(df["cleaned_feedback"].apply(lambda s: bool(EMAIL_RE.search(s))).sum())
    post_phone_leaks = int(df["cleaned_feedback"].apply(lambda s: bool(PHONE_RE.search(s))).sum())
    core_cols = [
        "record_id",
        "customer_id",
        "timestamp",
        "channel",
        "product_area",
        "cleaned_feedback",
        "csat_score",
    ]
    completeness_pct = round(float(df[core_cols].notna().mean().mean() * 100), 2)

    dq_report: dict[str, Any] = {
        "initial_row_count": int(initial_rows),
        "final_row_count": int(len(df)),
        "quarantined_empty_feedback": quarantined_empty,
        "duplicates_removed": duplicates_removed,
        "invalid_timestamps_fixed": invalid_ts_count,
        "out_of_range_csat_fixed": out_of_range_csat_count,
        "csat_values_imputed": missing_csat_before_impute,
        "redactions": pii_totals,
        "post_cleaning_gates": {
            "core_completeness_pct": completeness_pct,
            "completeness_threshold_pct": COMPLETENESS_THRESHOLD_PCT,
            "completeness_passed": bool(completeness_pct >= COMPLETENESS_THRESHOLD_PCT),
            "zero_unmasked_emails": post_email_leaks == 0,
            "zero_unmasked_phones": post_phone_leaks == 0,
            "unique_record_ids": bool(df["record_id"].is_unique),
        },
    }

    if save_outputs:
        df.to_csv(PROCESSED_DATA_DIR / "cleaned_customer_voice.csv", index=False)
        (REPORTS_DIR / "dq_audit_report.json").write_text(
            json.dumps(dq_report, indent=2), encoding="utf-8"
        )

    return df, dq_report
