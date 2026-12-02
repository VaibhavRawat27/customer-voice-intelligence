"""End-to-end orchestrator implementing the 10-step Customer Voice Intelligence workflow."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.cleaning import clean_and_validate
from src.config import REPORTS_DIR, ensure_directories
from src.eda_kpis import generate_eda_tables_and_figures
from src.evaluation import evaluate_all_models
from src.ingestion import ingest_customer_voice_data, profile_dataframe
from src.integration import integrate_text_and_commercial_kpis
from src.nlp_pipeline import generate_ai_executive_summary, run_nlp_pipeline
from src.recommendations import (
    compute_record_priority_scores,
    generate_prioritised_recommendations,
)
from src.segmentation import run_segmentation
from src.warehouse import build_analytical_warehouse, prepare_analysis_features


def run_full_pipeline(
    custom_df: pd.DataFrame | None = None,
    n_topics: int = 5,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Execute Steps 1-10 reproducibly and return structured pipeline results."""
    ensure_directories()

    # Step 1: Ingest & Profile
    raw_df = ingest_customer_voice_data(custom_df=custom_df)
    data_profile = profile_dataframe(raw_df, save_report=save_artifacts)

    # Step 2: Reproducible Cleaning & Data-Quality Controls
    cleaned_df, dq_report = clean_and_validate(raw_df, save_outputs=save_artifacts)

    # Step 3a: Prepare Analysis-Ready Features
    featured_df = prepare_analysis_features(cleaned_df)

    # Step 6: NLP Pipeline (Preprocessing, Dual Sentiment, Topic/Theme Modeling)
    nlp_df, nlp_summary = run_nlp_pipeline(
        featured_df, n_topics=n_topics, save_artifacts=save_artifacts
    )

    # Step 5: Justified Data-Mining Method for Segmentation & Pattern Discovery
    seg_df, seg_summary = run_segmentation(nlp_df, save_artifacts=save_artifacts)

    # Step 8: Integrate Text Intelligence with Commercial/Customer KPIs
    integrated_df, integration_summary = integrate_text_and_commercial_kpis(
        seg_df, save_artifacts=save_artifacts
    )

    # Step 9: Priority Scoring & Prioritised Recommendations
    scored_df = compute_record_priority_scores(integrated_df)
    recommendations = generate_prioritised_recommendations(
        scored_df, integration_summary, save_artifacts=save_artifacts
    )

    # Step 3b: Persist complete Star-Schema Analytical Warehouse (SQLite)
    topics_meta = nlp_summary.get("topic_evaluation", {}).get("topics", [])
    warehouse_summary = build_analytical_warehouse(scored_df, topics_meta=topics_meta)

    # Step 4: Structured EDA & Business KPIs
    eda_summary = generate_eda_tables_and_figures(scored_df, save_artifacts=save_artifacts)

    # Step 7: Comprehensive Model & Analytical Quality Evaluation
    evaluation_summary = evaluate_all_models(
        dq_report=dq_report,
        nlp_summary=nlp_summary,
        seg_summary=seg_summary,
        save_artifacts=save_artifacts,
    )

    ai_summary = generate_ai_executive_summary(scored_df)

    manifest = {
        "data_profile": data_profile,
        "dq_report": dq_report,
        "warehouse_summary": warehouse_summary,
        "eda_summary": eda_summary,
        "segmentation_summary": seg_summary,
        "nlp_summary": nlp_summary,
        "evaluation_summary": evaluation_summary,
        "integration_summary": integration_summary,
        "recommendations": recommendations,
        "ai_executive_summary": ai_summary,
    }

    if save_artifacts:
        (REPORTS_DIR / "pipeline_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    return {"dataframe": scored_df, "raw_dataframe": raw_df, **manifest}
