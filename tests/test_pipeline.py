"""Unit and integration tests for the 10-step Customer Voice Intelligence Platform."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.cleaning import clean_and_validate, redact_pii_and_profanity
from src.data_generator import generate_supplied_customer_voice_dataset
from src.ingestion import normalize_custom_upload, profile_dataframe
from src.pipeline import run_full_pipeline
from src.warehouse import query_warehouse


def test_pii_and_profanity_redaction():
    raw = "Contact me at alice@example.com or 9876543210, this is crap!"
    masked, counts = redact_pii_and_profanity(raw)
    assert "alice@example.com" not in masked
    assert "9876543210" not in masked
    assert "crap" not in masked.lower()
    assert counts["emails"] == 1
    assert counts["phones"] == 1
    assert counts["profanity"] == 1


def test_cleaning_removes_duplicates_and_passes_quality_gates(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    generate_supplied_customer_voice_dataset(output_path=csv_path, n_records=120, seed=42)
    raw = pd.read_csv(csv_path)
    raw["source_dataset"] = "test"

    profile = profile_dataframe(raw, save_report=False)
    assert profile["row_count"] > 120

    cleaned, dq = clean_and_validate(raw, save_outputs=False)
    gates = dq["post_cleaning_gates"]
    assert gates["completeness_passed"] is True
    assert gates["zero_unmasked_emails"] is True
    assert gates["zero_unmasked_phones"] is True
    assert gates["unique_record_ids"] is True
    assert dq["duplicates_removed"] > 0
    assert (cleaned["csat_score"] >= 1.0).all() and (cleaned["csat_score"] <= 5.0).all()


def test_custom_upload_normalization():
    raw_upload = pd.DataFrame(
        [{"feedback": "Great support experience!", "upvotes": 4, "downvotes": 0}]
    )
    norm = normalize_custom_upload(raw_upload)
    assert len(norm) == 1
    assert norm.iloc[0]["feedback_text"] == "Great support experience!"
    assert norm.iloc[0]["source_dataset"] == "custom_upload"


def test_end_to_end_pipeline_and_warehouse():
    result = run_full_pipeline(n_topics=5, save_artifacts=True)
    wh = result["warehouse_summary"]
    assert wh["foreign_key_violations"] == 0
    assert wh["table_counts"]["fact_customer_voice"] == result["dq_report"]["final_row_count"]

    ev = result["evaluation_summary"]
    assert ev["sentiment_modeling"]["ml_classifier_macro_f1"] >= 0.80
    assert ev["clustering_segmentation"]["silhouette_score"] > 0.20

    recs = result["recommendations"]
    assert len(recs) >= 3
    assert recs[0]["priority_rank"] == 1
    assert recs[0]["priority_index"] >= recs[-1]["priority_index"]

    sql_df = query_warehouse("SELECT COUNT(*) AS cnt FROM vw_kpi_by_topic;")
    assert int(sql_df.iloc[0]["cnt"]) >= 3
