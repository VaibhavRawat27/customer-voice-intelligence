"""Simple unit & end-to-end tests for the Customer Voice Intelligence platform."""

from __future__ import annotations

import pandas as pd

from src.data_prep import load_data, mask_pii_and_profanity, profile_and_clean, query_warehouse
from src.pipeline import run_pipeline


def test_pii_masking():
    cleaned, count = mask_pii_and_profanity("Email alice@test.com or call 9876543210, crap!")
    assert "alice@test.com" not in cleaned
    assert "9876543210" not in cleaned
    assert "crap" not in cleaned.lower()
    assert count == 3


def test_cleaning_and_custom_upload():
    custom = pd.DataFrame([{"feedback": "<b>Great support!</b>", "upvotes": 2, "downvotes": 0}])
    raw = load_data(custom_df=custom)
    clean, dq = profile_and_clean(raw)
    assert dq["zero_email_leaks"] is True
    assert dq["zero_phone_leaks"] is True
    assert dq["completeness_pct"] == 100.0
    assert (clean["csat_score"] >= 1.0).all() and (clean["csat_score"] <= 5.0).all()


def test_small_uploaded_csv_replace_mode():
    small_csv = pd.DataFrame(
        [
            {"feedback": "Billing invoice had duplicate charges."},
            {"feedback": "Dashboard froze during peak traffic."},
            {"feedback": "Support solved our ticket quickly!"},
            {"feedback": "Onboarding wizard worked great."},
            {"feedback": "SSO login locked out admins."},
        ]
    )
    res = run_pipeline(custom_df=small_csv, replace_default=True, n_topics=3)
    assert res["data_quality"]["clean_rows"] == 5
    assert res["warehouse_counts"]["fact_feedback"] == 5
    assert len(res["df"]) == 5


def test_full_pipeline_and_warehouse():
    res = run_pipeline(n_topics=5)
    assert res["warehouse_counts"]["fk_violations"] == 0
    assert res["warehouse_counts"]["fact_feedback"] == res["data_quality"]["clean_rows"]
    assert res["model_metrics"]["sentiment"]["ml_macro_f1"] >= 0.80
    assert res["model_metrics"]["segmentation"]["silhouette_score"] > 0.20
    assert len(res["recommendations"]) == 5
    assert res["recommendations"][0]["rank"] == 1

    sql_df = query_warehouse("SELECT COUNT(*) AS cnt FROM fact_feedback;")
    assert int(sql_df.iloc[0]["cnt"]) == res["data_quality"]["clean_rows"]
