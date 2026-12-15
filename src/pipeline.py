"""Simple end-to-end orchestrator running all 10 MSDS workflow steps."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.analytics import compute_kpis_and_recommendations
from src.data_prep import ARTIFACTS_DIR, load_data, profile_and_clean, save_to_warehouse
from src.models import run_nlp_and_segmentation


def run_pipeline(
    custom_df: pd.DataFrame | None = None,
    replace_default: bool = False,
    n_topics: int = 5,
    persist: bool = True,
) -> dict[str, Any]:
    """Run Steps 1-10 in one clean flow and save warehouse + summary JSON."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Steps 1-3: Ingest, profile, clean, and engineer features
    raw_df = load_data(custom_df=custom_df, replace_default=replace_default)
    clean_df, dq_summary = profile_and_clean(raw_df, persist=persist)

    # Steps 5-7: NLP (VADER + ML sentiment + NMF topics), K-Means segmentation, and metrics
    model_df, model_info = run_nlp_and_segmentation(clean_df, n_topics=n_topics)

    # Steps 4, 8, 9: Business KPIs, Revenue at Risk integration, and prioritised recommendations
    final_df, analytics_summary = compute_kpis_and_recommendations(model_df)

    # Step 3 (persist): Save to SQLite Star-Schema warehouse
    warehouse_counts = save_to_warehouse(final_df, model_info["topics"]) if persist else {}

    export_summary = {
        "data_quality": dq_summary,
        "warehouse_counts": warehouse_counts,
        "kpis": analytics_summary["kpis"],
        "sentiment_csat_correlation": analytics_summary["sentiment_csat_correlation"],
        "by_channel": analytics_summary["by_channel"],
        "by_segment": analytics_summary["by_segment"],
        "model_metrics": {
            "sentiment": model_info["sentiment_metrics"],
            "nmf_error": model_info["nmf_error"],
            "segmentation": model_info["segmentation"],
        },
        "topics": model_info["topics"],
        "recommendations": analytics_summary["recommendations"],
        "ai_summary": analytics_summary["ai_summary"],
    }
    if persist:
        (ARTIFACTS_DIR / "summary.json").write_text(json.dumps(export_summary, indent=2), encoding="utf-8")

    return {
        "raw_df": raw_df,
        "df": final_df,
        "live_tools": model_info["live_tools"],
        **export_summary,
    }
