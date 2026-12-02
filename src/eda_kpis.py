"""Step 4: Structured Exploratory Data Analysis (EDA) and Business KPI analysis."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_DIR, REPORTS_DIR, ensure_directories


def compute_business_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core customer voice and commercial business KPIs."""
    n = len(df)
    if n == 0:
        return {}

    pos_pct = float((df["vader_label"] == "Positive").mean() * 100)
    neu_pct = float((df["vader_label"] == "Neutral").mean() * 100)
    neg_pct = float((df["vader_label"] == "Negative").mean() * 100)
    net_sentiment_score = round(pos_pct - neg_pct, 2)

    # NPS Proxy: Promoters (CSAT >= 4.2) minus Detractors (CSAT <= 2.5)
    promoters_pct = float((df["csat_score"] >= 4.2).mean() * 100)
    detractors_pct = float((df["csat_score"] <= 2.5).mean() * 100)
    nps_proxy = round(promoters_pct - detractors_pct, 2)

    # Revenue at Risk: MRR of accounts expressing negative sentiment OR SLA breach + churn flag
    neg_or_churn = (df["vader_label"] == "Negative") | (df["churned_flag"] == 1)
    unique_acct_mrr = df.groupby("customer_id")["monthly_revenue_usd"].first().sum()
    risk_acct_mrr = df[neg_or_churn].groupby("customer_id")["monthly_revenue_usd"].first().sum()

    kpis = {
        "total_voice_records": int(n),
        "unique_customers": int(df["customer_id"].nunique()),
        "active_channels": int(df["channel"].nunique()),
        "avg_sentiment_5pt": round(float(df["sentiment_score_5pt"].mean()), 2),
        "positive_pct": round(pos_pct, 2),
        "neutral_pct": round(neu_pct, 2),
        "negative_pct": round(neg_pct, 2),
        "net_sentiment_score": net_sentiment_score,
        "avg_csat": round(float(df["csat_score"].mean()), 2),
        "nps_proxy": nps_proxy,
        "avg_resolution_hours": round(float(df["resolution_hours"].mean()), 2),
        "sla_breach_rate_pct": round(float(df["sla_breach_flag"].mean() * 100), 2),
        "churn_rate_pct": round(float(df["churned_flag"].mean() * 100), 2),
        "total_mrr_portfolio_usd": round(float(unique_acct_mrr), 2),
        "revenue_at_risk_usd": round(float(risk_acct_mrr), 2),
        "total_upvotes": int(df["upvotes"].sum()),
        "total_downvotes": int(df["downvotes"].sum()),
    }
    return kpis


def generate_eda_tables_and_figures(df: pd.DataFrame, save_artifacts: bool = True) -> dict[str, Any]:
    """Produce structured KPI breakdowns and save static EDA charts for submission evidence."""
    ensure_directories()
    overall = compute_business_kpis(df)

    by_channel = (
        df.groupby("channel")
        .agg(
            records=("record_id", "count"),
            avg_sentiment_5pt=("sentiment_score_5pt", "mean"),
            avg_csat=("csat_score", "mean"),
            sla_breach_pct=("sla_breach_flag", lambda s: s.mean() * 100),
            churn_rate_pct=("churned_flag", lambda s: s.mean() * 100),
            negative_pct=("vader_label", lambda s: (s == "Negative").mean() * 100),
        )
        .round(2)
        .reset_index()
    )

    by_product = (
        df.groupby("product_area")
        .agg(
            records=("record_id", "count"),
            avg_sentiment_5pt=("sentiment_score_5pt", "mean"),
            avg_csat=("csat_score", "mean"),
            avg_resolution_hours=("resolution_hours", "mean"),
            sla_breach_pct=("sla_breach_flag", lambda s: s.mean() * 100),
            negative_pct=("vader_label", lambda s: (s == "Negative").mean() * 100),
            churn_rate_pct=("churned_flag", lambda s: s.mean() * 100),
        )
        .round(2)
        .reset_index()
    )

    by_tier = (
        df.groupby("customer_tier")
        .agg(
            records=("record_id", "count"),
            unique_customers=("customer_id", "nunique"),
            avg_mrr_usd=("monthly_revenue_usd", "mean"),
            avg_csat=("csat_score", "mean"),
            churn_rate_pct=("churned_flag", lambda s: s.mean() * 100),
            negative_pct=("vader_label", lambda s: (s == "Negative").mean() * 100),
        )
        .round(2)
        .reset_index()
    )

    monthly_trend = (
        df.groupby("month_name")
        .agg(
            records=("record_id", "count"),
            avg_sentiment_5pt=("sentiment_score_5pt", "mean"),
            avg_csat=("csat_score", "mean"),
            negative_pct=("vader_label", lambda s: (s == "Negative").mean() * 100),
            churn_rate_pct=("churned_flag", lambda s: s.mean() * 100),
        )
        .round(2)
        .reset_index()
        .sort_values("month_name")
    )

    if save_artifacts and not df.empty:
        # Figure 1: Sentiment & CSAT distribution
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        sent_counts = df["vader_label"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
        axes[0].bar(sent_counts.index, sent_counts.values, color=["#2ca02c", "#7f7f7f", "#d62728"])
        axes[0].set_title("Customer Voice Sentiment Distribution")
        axes[0].set_ylabel("Records")

        axes[1].hist(df["csat_score"], bins=12, color="#1f77b4", edgecolor="white")
        axes[1].set_title("CSAT Score Distribution (1-5)")
        axes[1].set_xlabel("CSAT Score")
        axes[1].set_ylabel("Records")
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "eda_sentiment_csat_distribution.png", dpi=150)
        plt.close(fig)

        # Figure 2: Product Area Negative % vs Churn %
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = range(len(by_product))
        width = 0.35
        ax.bar([i - width / 2 for i in x], by_product["negative_pct"], width=width, label="Negative Voice %", color="#e15759")
        ax.bar([i + width / 2 for i in x], by_product["churn_rate_pct"], width=width, label="Churn Rate %", color="#4e79a7")
        ax.set_xticks(list(x))
        ax.set_xticklabels(by_product["product_area"], rotation=20, ha="right")
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Product Area Pain vs. Churn Rate")
        ax.legend()
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "eda_product_pain_vs_churn.png", dpi=150)
        plt.close(fig)

        # Figure 3: Monthly Sentiment & CSAT Trend
        if len(monthly_trend) > 1:
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.plot(monthly_trend["month_name"], monthly_trend["avg_sentiment_5pt"], marker="o", label="Avg Sentiment (0-5)", color="#2ca02c")
            ax.plot(monthly_trend["month_name"], monthly_trend["avg_csat"], marker="s", label="Avg CSAT (1-5)", color="#1f77b4")
            ax.set_title("Monthly Sentiment & CSAT Trend")
            ax.set_ylabel("Score")
            ax.tick_params(axis="x", rotation=30)
            ax.legend()
            plt.tight_layout()
            fig.savefig(FIGURES_DIR / "eda_monthly_trend.png", dpi=150)
            plt.close(fig)

    summary = {
        "overall_kpis": overall,
        "by_channel": by_channel.to_dict(orient="records"),
        "by_product_area": by_product.to_dict(orient="records"),
        "by_customer_tier": by_tier.to_dict(orient="records"),
        "monthly_trend": monthly_trend.to_dict(orient="records"),
    }

    if save_artifacts:
        (REPORTS_DIR / "eda_kpi_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return summary
