"""Steps 1-3: Data generation, ingestion, profiling, cleaning, features, and SQLite warehouse."""

from __future__ import annotations

import html
import random
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_CSV = DATA_DIR / "customer_voice.csv"
CLEAN_CSV = DATA_DIR / "cleaned_voice.csv"
WAREHOUSE_DB = DATA_DIR / "warehouse.db"
SCHEMA_SQL = BASE_DIR / "sql" / "schema.sql"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

RANDOM_SEED = 42
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\d{10}\b")
HTML_RE = re.compile(r"<[^>]+>")
BAD_WORDS = ("fuck", "bastard", "asshole", "idiot", "shit", "crap")

THEMES = {
    "Billing & Pricing": {
        "subjects": ["monthly invoice", "billing portal", "subscription renewal", "refund request", "pricing tier"],
        "Negative": ["had duplicate charges", "billed an unexpected price hike", "stalled for weeks without updates", "added hidden overage fees"],
        "Neutral": ["arrived on schedule with brief details", "matches standard market pricing"],
        "Positive": ["had transparent itemized billing", "applied prorated credits within minutes", "made annual renewal easy"],
    },
    "Platform Reliability": {
        "subjects": ["analytics dashboard", "API endpoint", "mobile app", "warehouse sync", "CSV export"],
        "Negative": ["froze during peak hours", "timed out with 502 errors", "crashed after the update", "lagged behind live data"],
        "Neutral": ["was mostly stable except brief maintenance", "loaded at average speed"],
        "Positive": ["maintained rock-solid uptime", "loaded large views in under a second", "processed bulk imports smoothly"],
    },
    "Support & SLA": {
        "subjects": ["support ticket", "live chat", "escalation engineer", "helpdesk agent"],
        "Negative": ["went unanswered for four days", "sent generic replies without reading logs", "missed the 24-hour SLA target"],
        "Neutral": ["replied within a day with basic docs", "queued the issue for engineering review"],
        "Positive": ["solved our issue in ten minutes", "followed up proactively until fixed", "beat the SLA deadline"],
    },
    "UX & Onboarding": {
        "subjects": ["onboarding wizard", "navigation menu", "filter toolbar", "dashboard layout"],
        "Negative": ["felt confusing for new analysts", "reset saved filters on tab switch", "broke CSV download on Safari"],
        "Neutral": ["looked clean though menus take practice", "covered baseline setup adequately"],
        "Positive": ["helped our team launch on day one", "made reporting effortless with smart filters"],
    },
    "Account & Security": {
        "subjects": ["SSO login", "role permissions", "audit log export", "API key rotation"],
        "Negative": ["locked out admins after certificate update", "lacked granular role permissions", "delayed security audit logs"],
        "Neutral": ["enforced standard MFA across users", "delivered routine quarterly metrics"],
        "Positive": ["streamlined enterprise SSO setup", "provided instant audit trail exports"],
    },
}


def generate_sample_data(path: Path = RAW_CSV, n_rows: int = 1200, seed: int = RANDOM_SEED) -> Path:
    """Create a realistic, reproducible customer voice CSV with minor DQ defects to test cleaning."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    tiers = ["Enterprise", "Pro", "Standard", "Free"]
    mrr_ranges = {"Enterprise": (450, 1100), "Pro": (120, 340), "Standard": (35, 110), "Free": (0, 15)}
    channels = ["Support Ticket", "App Review", "Web Portal", "Live Survey"]
    regions = ["North", "South", "East", "West"]

    customers = [
        {
            "customer_id": f"CUST-{i:04d}",
            "customer_tier": (tier := rng.choices(tiers, weights=[0.18, 0.34, 0.33, 0.15])[0]),
            "region": rng.choice(regions),
            "tenure_months": int(np_rng.integers(1, 48)),
            "monthly_revenue_usd": round(float(np_rng.uniform(*mrr_ranges[tier])), 2),
        }
        for i in range(1, 401)
    ]

    end_dt = datetime(2026, 11, 30, 18, 0, 0)
    areas = list(THEMES.keys())
    rows = []

    for i in range(1, n_rows + 1):
        cust = rng.choice(customers)
        area = rng.choice(areas)
        sent = rng.choices(["Negative", "Neutral", "Positive"], weights=[0.42, 0.20, 0.38])[0]
        subj = rng.choice(THEMES[area]["subjects"])
        pred = rng.choice(THEMES[area][sent])
        text = f"Our team saw the {subj} {pred}."

        if sent == "Negative":
            csat = round(float(np.clip(np_rng.normal(1.9, 0.6), 1.0, 3.5)), 1)
            res_hrs = round(float(np.clip(np_rng.normal(34, 12), 4, 80)), 1)
            churned = int(rng.random() < (0.40 if res_hrs > 24 else 0.22))
            up, down = int(np_rng.integers(1, 15)), int(np_rng.integers(0, 5))
        elif sent == "Neutral":
            csat = round(float(np.clip(np_rng.normal(3.2, 0.5), 2.0, 4.2)), 1)
            res_hrs = round(float(np.clip(np_rng.normal(18, 6), 2, 40)), 1)
            churned = int(rng.random() < 0.10)
            up, down = int(np_rng.integers(0, 6)), int(np_rng.integers(0, 3))
        else:
            csat = round(float(np.clip(np_rng.normal(4.5, 0.4), 3.5, 5.0)), 1)
            res_hrs = round(float(np.clip(np_rng.normal(8, 4), 1, 22)), 1)
            churned = int(rng.random() < 0.03)
            up, down = int(np_rng.integers(3, 20)), int(np_rng.integers(0, 2))

        ref_sent = rng.choice(["Negative", "Neutral", "Positive"]) if rng.random() < 0.04 else sent
        ts = end_dt - timedelta(days=rng.randint(0, 180), hours=rng.randint(0, 23))

        rows.append(
            {
                "record_id": f"CV-{i:05d}",
                "customer_id": cust["customer_id"],
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "channel": rng.choice(channels),
                "product_area": area,
                "customer_tier": cust["customer_tier"],
                "region": cust["region"],
                "tenure_months": cust["tenure_months"],
                "monthly_revenue_usd": cust["monthly_revenue_usd"],
                "csat_score": csat,
                "resolution_hours": res_hrs,
                "churned_flag": churned,
                "upvotes": up,
                "downvotes": down,
                "feedback_text": text,
                "reference_sentiment": ref_sent,
            }
        )

    df = pd.DataFrame(rows)
    # Inject small realistic defects for profiling & cleaning demonstration
    for idx in rng.sample(range(len(df)), 15):
        df.at[idx, "feedback_text"] += f" Email me at user{idx}@example.com or 9876543210."
    for idx in rng.sample(range(len(df)), 15):
        df.at[idx, "feedback_text"] = f" <p>{df.at[idx, 'feedback_text']}</p> "
    df.loc[rng.sample(range(len(df)), 20), "csat_score"] = np.nan
    df.loc[rng.sample(range(len(df)), 8), "csat_score"] = 9.0
    df.loc[rng.sample(range(len(df)), 10), "feedback_text"] = ""
    df = pd.concat([df, df.sample(n=25, random_state=seed)], ignore_index=True)

    df.to_csv(path, index=False)
    return path


def _normalize_uploaded_df(custom_df: pd.DataFrame) -> pd.DataFrame:
    """Map any uploaded CSV (feedback, feedback_text, or cleaned_feedback) into standard columns."""
    text_col = next(
        (c for c in ("feedback_text", "feedback", "cleaned_feedback") if c in custom_df.columns),
        None,
    )
    if text_col is None:
        raise ValueError("Uploaded CSV must contain a `feedback_text`, `feedback`, or `cleaned_feedback` column.")

    n = len(custom_df)
    return pd.DataFrame(
        {
            "record_id": custom_df["record_id"] if "record_id" in custom_df.columns else [f"UPL-{i+1:04d}" for i in range(n)],
            "customer_id": custom_df["customer_id"] if "customer_id" in custom_df.columns else [f"UPL-C-{i+1:04d}" for i in range(n)],
            "timestamp": custom_df["timestamp"] if "timestamp" in custom_df.columns else None,
            "channel": custom_df["channel"] if "channel" in custom_df.columns else "Uploaded CSV",
            "product_area": custom_df["product_area"] if "product_area" in custom_df.columns else "General",
            "customer_tier": custom_df["customer_tier"] if "customer_tier" in custom_df.columns else "Standard",
            "region": custom_df["region"] if "region" in custom_df.columns else "General",
            "tenure_months": custom_df["tenure_months"] if "tenure_months" in custom_df.columns else 12,
            "monthly_revenue_usd": custom_df["monthly_revenue_usd"] if "monthly_revenue_usd" in custom_df.columns else 0.0,
            "csat_score": custom_df["csat_score"] if "csat_score" in custom_df.columns else np.nan,
            "resolution_hours": custom_df["resolution_hours"] if "resolution_hours" in custom_df.columns else 12.0,
            "churned_flag": custom_df["churned_flag"] if "churned_flag" in custom_df.columns else 0,
            "upvotes": custom_df["upvotes"] if "upvotes" in custom_df.columns else 0,
            "downvotes": custom_df["downvotes"] if "downvotes" in custom_df.columns else 0,
            "feedback_text": custom_df[text_col],
            "reference_sentiment": custom_df["reference_sentiment"] if "reference_sentiment" in custom_df.columns else np.nan,
        }
    )


def load_data(custom_df: pd.DataFrame | None = None, replace_default: bool = False) -> pd.DataFrame:
    """Step 1: Load supplied CSV and optionally replace with or append an uploaded CSV."""
    if custom_df is not None and not custom_df.empty:
        extra = _normalize_uploaded_df(custom_df)
        if replace_default:
            return extra
        if not RAW_CSV.exists():
            generate_sample_data()
        base_df = pd.read_csv(RAW_CSV)
        return pd.concat([base_df, extra], ignore_index=True)

    if not RAW_CSV.exists():
        generate_sample_data()
    return pd.read_csv(RAW_CSV)


def mask_pii_and_profanity(text: str) -> tuple[str, int]:
    """Mask emails, 10-digit phones, and profanity; return (cleaned_text, mask_count)."""
    if not isinstance(text, str):
        return "", 0
    cleaned = re.sub(r"\s+", " ", HTML_RE.sub(" ", html.unescape(text))).strip()
    count = 0
    cleaned, n1 = EMAIL_RE.subn("[REDACTED_EMAIL]", cleaned)
    cleaned, n2 = PHONE_RE.subn("[REDACTED_PHONE]", cleaned)
    count += n1 + n2
    for word in BAD_WORDS:
        cleaned, nw = re.subn(rf"\b{word}\b", "***", cleaned, flags=re.IGNORECASE)
        count += nw
    return cleaned, count


def profile_and_clean(raw_df: pd.DataFrame, *, persist: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Steps 1-3: Profile raw data, clean anomalies, mask PII, and engineer features."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = raw_df.copy()
    texts = df["feedback_text"].fillna("").astype(str)
    csat_raw = pd.to_numeric(df["csat_score"], errors="coerce")

    profile = {
        "raw_rows": int(len(df)),
        "empty_feedback": int((texts.str.strip() == "").sum()),
        "duplicate_rows": int(df.duplicated(subset=["record_id"]).sum()),
        "emails_detected": int(texts.apply(lambda s: bool(EMAIL_RE.search(s))).sum()),
        "phones_detected": int(texts.apply(lambda s: bool(PHONE_RE.search(s))).sum()),
        "out_of_range_csat": int(((csat_raw < 1) | (csat_raw > 5)).sum()),
        "missing_csat": int(csat_raw.isna().sum()),
    }

    # Clean text & drop empty/duplicate rows
    masked_pairs = [mask_pii_and_profanity(t) for t in texts]
    df["cleaned_feedback"] = [p[0] for p in masked_pairs]
    pii_masked_total = int(sum(p[1] for p in masked_pairs))

    df = df[df["cleaned_feedback"].str.len() > 0].copy()
    profile["empty_removed"] = len(raw_df) - len(df)
    profile["duplicates_removed"] = int(df.duplicated("record_id").sum())
    df = df.drop_duplicates(subset=["record_id"], keep="first").reset_index(drop=True)

    # Fix timestamps and numerics
    dates = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce", utc=True)
    df["submitted_month"] = dates.dt.strftime("%Y-%m")
    ts = dates.fillna(pd.Timestamp("2026-06-01", tz="UTC"))
    df["timestamp"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["month"] = ts.dt.strftime("%Y-%m")

    csat = pd.to_numeric(df["csat_score"], errors="coerce")
    csat = csat.mask((csat < 1.0) | (csat > 5.0))
    # Keep submitted ratings separate from the filled values used for modelling.
    df["submitted_rating"] = csat
    df["channel"] = df["channel"].fillna("").astype(str).str.strip().replace("", "Unknown")
    df["csat_score"] = csat.fillna(csat.median() if csat.notna().any() else 3.0).round(2)

    df["monthly_revenue_usd"] = pd.to_numeric(df["monthly_revenue_usd"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce").fillna(12.0).clip(lower=0.1)
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce").fillna(12).astype(int)
    df["churned_flag"] = pd.to_numeric(df["churned_flag"], errors="coerce").fillna(0).clip(0, 1).astype(int)
    df["upvotes"] = pd.to_numeric(df["upvotes"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["downvotes"] = pd.to_numeric(df["downvotes"], errors="coerce").fillna(0).clip(lower=0).astype(int)

    # Simple engineered features (Step 3)
    df["word_count"] = df["cleaned_feedback"].str.split().str.len().astype(int)
    df["net_votes"] = (df["upvotes"] - df["downvotes"]).astype(int)
    df["sla_breach"] = (df["resolution_hours"] > 24.0).astype(int)

    dq_summary = {
        **profile,
        "clean_rows": int(len(df)),
        "pii_items_masked": pii_masked_total,
        "zero_email_leaks": bool(df["cleaned_feedback"].apply(lambda s: not EMAIL_RE.search(s)).all()),
        "zero_phone_leaks": bool(df["cleaned_feedback"].apply(lambda s: not PHONE_RE.search(s)).all()),
        "completeness_pct": round(float(df[["record_id", "cleaned_feedback", "csat_score"]].notna().mean().mean() * 100), 2),
    }

    if persist:
        df.to_csv(CLEAN_CSV, index=False)
    return df, dq_summary


def save_to_warehouse(df: pd.DataFrame, topics: list[dict[str, Any]], db_path: Path = WAREHOUSE_DB) -> dict[str, int]:
    """Step 3: Load cleaned & scored records into the SQLite Star-Schema warehouse."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL.read_text(encoding="utf-8"))

        dim_cust = df[["customer_id", "customer_tier", "region", "tenure_months", "monthly_revenue_usd"]].drop_duplicates("customer_id")
        dim_cust.to_sql("dim_customer", conn, if_exists="append", index=False)

        dim_chan = df[["channel"]].rename(columns={"channel": "channel_name"}).drop_duplicates("channel_name")
        dim_chan.to_sql("dim_channel", conn, if_exists="append", index=False)

        dim_top = pd.DataFrame(
            [{"topic_id": t["topic_id"], "topic_label": t["topic_label"], "top_terms": ", ".join(t["top_terms"])} for t in topics]
        )
        dim_top.to_sql("dim_topic", conn, if_exists="append", index=False)

        chan_map = dict(conn.execute("SELECT channel_name, channel_id FROM dim_channel").fetchall())
        fact = pd.DataFrame(
            {
                "record_id": df["record_id"],
                "customer_id": df["customer_id"],
                "channel_id": df["channel"].map(chan_map),
                "topic_id": df["topic_id"],
                "timestamp": df["timestamp"],
                "product_area": df["product_area"],
                "cleaned_feedback": df["cleaned_feedback"],
                "csat_score": df["csat_score"],
                "resolution_hours": df["resolution_hours"],
                "sla_breach": df["sla_breach"],
                "churned_flag": df["churned_flag"],
                "upvotes": df["upvotes"],
                "downvotes": df["downvotes"],
                "net_votes": df["net_votes"],
                "vader_score_5pt": df["vader_score_5pt"],
                "sentiment_label": df["sentiment_label"],
                "ml_sentiment_label": df["ml_sentiment_label"],
                "cluster_id": df["cluster_id"],
                "segment_name": df["segment_name"],
                "revenue_at_risk_usd": df["revenue_at_risk_usd"],
                "priority_score": df["priority_score"],
            }
        )
        fact.to_sql("fact_feedback", conn, if_exists="append", index=False)
        conn.commit()

        counts = {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in ("dim_customer", "dim_channel", "dim_topic", "fact_feedback")
        }
        counts["fk_violations"] = len(conn.execute("PRAGMA foreign_key_check").fetchall())
        return counts
    finally:
        conn.close()


def query_warehouse(sql: str, db_path: Path = WAREHOUSE_DB) -> pd.DataFrame:
    """Run a read-only SQL query against the SQLite warehouse."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()
