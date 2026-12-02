"""Step 8: Integrate unstructured NLP intelligence with structured commercial & customer KPIs."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, REPORTS_DIR, ensure_directories


def integrate_text_and_commercial_kpis(
    df: pd.DataFrame,
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Link sentiment, topic themes, and engagement to churn, CSAT, SLA, and revenue at risk."""
    ensure_directories()
    out = df.copy()

    # Record-level revenue at risk calculation:
    # Full MRR exposure if negative & churned, 65% MRR exposure if negative + SLA breach, 35% if negative alone
    neg_mask = out["vader_label"] == "Negative"
    sla_mask = out["sla_breach_flag"] == 1
    churn_mask = out["churned_flag"] == 1

    exposure_weight = np.where(
        neg_mask & churn_mask,
        1.0,
        np.where(
            neg_mask & sla_mask,
            0.65,
            np.where(neg_mask, 0.35, np.where(churn_mask, 0.50, 0.0)),
        ),
    )
    out["revenue_at_risk_usd"] = (out["monthly_revenue_usd"] * exposure_weight).round(2)

    # 1. Topic x Commercial KPI Matrix
    topic_kpi = (
        out.groupby(["topic_id", "topic_label"], dropna=False)
        .agg(
            voice_volume=("record_id", "count"),
            negative_volume=("vader_label", lambda s: int((s == "Negative").sum())),
            negative_pct=("vader_label", lambda s: round(float((s == "Negative").mean() * 100), 2)),
            avg_sentiment_5pt=("sentiment_score_5pt", lambda s: round(float(s.mean()), 2)),
            avg_csat=("csat_score", lambda s: round(float(s.mean()), 2)),
            avg_resolution_hours=("resolution_hours", lambda s: round(float(s.mean()), 2)),
            sla_breach_pct=("sla_breach_flag", lambda s: round(float(s.mean() * 100), 2)),
            churn_rate_pct=("churned_flag", lambda s: round(float(s.mean() * 100), 2)),
            revenue_at_risk_usd=("revenue_at_risk_usd", lambda s: round(float(s.sum()), 2)),
            net_votes_sum=("net_votes", "sum"),
        )
        .reset_index()
        .sort_values("revenue_at_risk_usd", ascending=False)
    )

    # 2. Sentiment Band x Commercial KPI Impact
    sentiment_kpi = (
        out.groupby("vader_label")
        .agg(
            records=("record_id", "count"),
            avg_csat=("csat_score", "mean"),
            avg_resolution_hours=("resolution_hours", "mean"),
            sla_breach_pct=("sla_breach_flag", lambda s: s.mean() * 100),
            churn_rate_pct=("churned_flag", lambda s: s.mean() * 100),
            avg_mrr_usd=("monthly_revenue_usd", "mean"),
            total_revenue_at_risk_usd=("revenue_at_risk_usd", "sum"),
        )
        .round(2)
        .reset_index()
    )

    # 3. Statistical Correlations between NLP Signals and Commercial Metrics
    corr_cols = [
        "vader_compound",
        "word_count",
        "net_votes",
        "csat_score",
        "resolution_hours",
        "churned_flag",
        "monthly_revenue_usd",
        "revenue_at_risk_usd",
    ]
    corr_matrix = out[corr_cols].corr(numeric_only=True).round(4)

    # Churn lift of negative vs positive sentiment
    neg_churn = float(out.loc[out["vader_label"] == "Negative", "churned_flag"].mean()) if (out["vader_label"] == "Negative").any() else 0.0
    pos_churn = float(out.loc[out["vader_label"] == "Positive", "churned_flag"].mean()) if (out["vader_label"] == "Positive").any() else 0.0
    churn_risk_multiplier = round(neg_churn / pos_churn, 2) if pos_churn > 0 else None

    integration_summary = {
        "correlations_with_vader_compound": {
            "csat_score": float(corr_matrix.loc["vader_compound", "csat_score"]),
            "churned_flag": float(corr_matrix.loc["vader_compound", "churned_flag"]),
            "resolution_hours": float(corr_matrix.loc["vader_compound", "resolution_hours"]),
            "net_votes": float(corr_matrix.loc["vader_compound", "net_votes"]),
            "revenue_at_risk_usd": float(corr_matrix.loc["vader_compound", "revenue_at_risk_usd"]),
        },
        "negative_vs_positive_churn_multiplier": churn_risk_multiplier,
        "topic_commercial_matrix": topic_kpi.to_dict(orient="records"),
        "sentiment_commercial_breakdown": sentiment_kpi.to_dict(orient="records"),
        "correlation_matrix": corr_matrix.to_dict(),
    }

    if save_artifacts and not topic_kpi.empty:
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        bars = ax.barh(topic_kpi["topic_label"], topic_kpi["revenue_at_risk_usd"], color="#d62728")
        ax.invert_yaxis()
        ax.set_xlabel("Estimated Revenue at Risk (USD)")
        ax.set_title("Revenue at Risk by Discovered Customer Voice Theme")
        for bar, churn in zip(bars, topic_kpi["churn_rate_pct"]):
            ax.text(
                bar.get_width() + max(topic_kpi["revenue_at_risk_usd"].max() * 0.01, 5),
                bar.get_y() + bar.get_height() / 2,
                f"Churn: {churn:.1f}%",
                va="center",
                fontsize=9,
            )
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "integration_topic_revenue_at_risk.png", dpi=150)
        plt.close(fig)

        (REPORTS_DIR / "integrated_kpi_intelligence.json").write_text(
            json.dumps(integration_summary, indent=2), encoding="utf-8"
        )

    return out, integration_summary
