"""Simple CLI entry point to run the full 10-step Customer Voice pipeline."""

from __future__ import annotations

import json

from src.pipeline import run_pipeline


def main() -> None:
    res = run_pipeline(n_topics=5)
    kpis = res["kpis"]
    sent = res["model_metrics"]["sentiment"]
    seg = res["model_metrics"]["segmentation"]

    print("=== Customer Voice Intelligence Pipeline Complete ===")
    print(f"Rows: {res['data_quality']['raw_rows']} raw -> {res['data_quality']['clean_rows']} clean")
    print(f"Warehouse: {json.dumps(res['warehouse_counts'])}")
    print(f"Avg Sentiment: {kpis['avg_sentiment_5pt']}/5 | Avg CSAT: {kpis['avg_csat']}/5")
    print(f"Churn Rate: {kpis['churn_rate_pct']}% | Revenue at Risk: ${kpis['revenue_at_risk_usd']:,.2f}")
    print(f"ML Sentiment F1: {sent.get('ml_macro_f1')} (VADER F1: {sent.get('vader_macro_f1')})")
    print(f"K-Means (k={seg['chosen_k']}) Silhouette: {seg['silhouette_score']}")
    print(f"Top Action: #{res['recommendations'][0]['rank']} {res['recommendations'][0]['theme']}")


if __name__ == "__main__":
    main()
