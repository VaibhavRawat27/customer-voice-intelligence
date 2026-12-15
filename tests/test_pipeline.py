"""Simple unit & end-to-end tests for the Customer Voice Intelligence platform."""

from __future__ import annotations

import pandas as pd

from src.analytics import complaint_summary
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
    assert pd.isna(clean.loc[clean.record_id == "UPL-0001", "submitted_rating"].item())


def test_complaints_use_counts_then_share_and_only_submitted_ratings():
    upload = pd.DataFrame({
        "feedback_text": ["Bad", "Good", "Terrible", "Poor", "Awful", "Great", "Fine"],
        "csat_score": [1, 5, 9, None, 2, None, 4],
        "channel": [" Chat ", None, "Email", "Chat", "Chat", "Chat", "Email"],
    })
    df, _ = profile_and_clean(load_data(upload, replace_default=True))
    assert df.channel.tolist()[:2] == ["Chat", "Unknown"]
    df["topic_label"] = ["A", "A", "B", "C", "C", "C", "D"]
    df["sentiment_label"] = ["Negative", "Positive", "Negative", "Negative",
                             "Negative", "Positive", "Neutral"]
    issues = complaint_summary(df)
    assert [i["topic"] for i in issues] == ["C", "B", "A"]
    assert issues[0]["rating"] == 2 and issues[0]["rating_count"] == 1
    assert issues[1]["rating"] is None
    assert issues[2]["share"] == 0.5 and issues[2]["rating"] == 3
    assert complaint_summary(df.assign(sentiment_label="Positive")) == []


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


def test_trends_exclude_invalid_dates_and_count_channels():
    from src.analytics import sentiment_breakdown

    raw = load_data(pd.DataFrame({
        "feedback": ["Good", "Bad", "Fine", "Great"],
        "timestamp": ["2026-02-01", "2026-01-01", "invalid", None],
        "channel": ["Email", "Email", "Chat", "Chat"],
    }), replace_default=True)
    clean, _ = profile_and_clean(raw, persist=False)
    clean["sentiment_label"] = ["Positive", "Negative", "Neutral", "Positive"]
    trend = sentiment_breakdown(clean, "submitted_month")
    assert trend.index.tolist() == ["2026-01", "2026-02"]
    assert trend.loc["2026-01", "Negative"] == 100
    channels = sentiment_breakdown(clean, "channel")
    assert channels.loc["Email", "Negative"] == 50
    assert channels.loc["Chat", "Negative count"] == 0


def test_pdf_for_unlabelled_upload():
    from src.analytics import complaint_summary
    from src.report import pdf_report

    result = run_pipeline(pd.DataFrame({"feedback": ["Excellent service!", "Great help!"]}),
                          replace_default=True, persist=False)
    result["issues"] = complaint_summary(result["df"])
    assert not result["issues"]
    assert result["df"].submitted_month.isna().all()
    assert not result["model_metrics"]["sentiment"]
    assert pdf_report(result, "sample.csv").startswith(b"%PDF-")
