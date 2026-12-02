"""CLI runner to execute the full 10-step Customer Voice Intelligence pipeline."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from src.pipeline import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the AI-Powered Customer Voice Intelligence & Business Decision Pipeline."
    )
    parser.add_argument(
        "--custom-csv",
        type=str,
        default=None,
        help="Optional path to an additional customer voice CSV to merge into ingestion.",
    )
    parser.add_argument(
        "--topics",
        type=int,
        default=5,
        help="Number of NMF/LDA topics to extract (default: 5).",
    )
    args = parser.parse_args()

    custom_df = pd.read_csv(args.custom_csv) if args.custom_csv else None
    result = run_full_pipeline(
        custom_df=custom_df,
        n_topics=args.topics,
        save_artifacts=True,
    )

    kpis = result["eda_summary"]["overall_kpis"]
    eval_sent = result["evaluation_summary"]["sentiment_modeling"]
    eval_clust = result["evaluation_summary"]["clustering_segmentation"]

    print("=== Pipeline Execution Complete ===")
    print(f"Raw records ingested : {result['data_profile']['row_count']}")
    print(f"Clean records stored : {result['dq_report']['final_row_count']}")
    print(f"Warehouse tables     : {json.dumps(result['warehouse_summary']['table_counts'])}")
    print(f"Avg Sentiment (0-5)  : {kpis['avg_sentiment_5pt']} | Avg CSAT: {kpis['avg_csat']}")
    print(f"Revenue at Risk (USD): ${kpis['revenue_at_risk_usd']:,.2f}")
    print(
        f"ML Sentiment Test F1 : {eval_sent.get('ml_classifier_macro_f1')} "
        f"(vs VADER F1: {eval_sent.get('vader_baseline_macro_f1')})"
    )
    print(
        f"Clustering (k={eval_clust.get('chosen_k')})  : "
        f"Silhouette={eval_clust.get('silhouette_score')}"
    )
    print(
        f"Top Recommendation   : {result['recommendations'][0]['theme']} "
        f"(Priority={result['recommendations'][0]['priority_index']})"
    )


if __name__ == "__main__":
    main()
