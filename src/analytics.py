"""Steps 4, 8 & 9: Business KPIs, text-to-KPI integration, recommendations, and AI summary."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ACTION_PLAYBOOK = {
    "Billing & Pricing": ("Billing", "Compare reported charges with invoices and check for duplicate payments."),
    "Platform Reliability": ("Engineering", "Reproduce the reported failures and check the error logs."),
    "Support & SLA": ("Customer Support", "Review delayed replies and follow up on unresolved tickets."),
    "UX & Onboarding": ("Product & Design", "Walk through the steps customers found confusing and simplify them."),
    "Account & Security": ("Account Support", "Check reported sign-in and account access problems."),
}


def complaint_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Rank topics by negative comment count, breaking ties by negative share."""
    issues = []
    for topic, group in df.groupby("topic_label"):
        negative = group[group["sentiment_label"] == "Negative"]
        if negative.empty:
            continue
        ratings = group["submitted_rating"].dropna()
        team, action = ACTION_PLAYBOOK.get(
            topic.split(" (")[0], ("Customer Support", "Read the comments and check which problem keeps recurring.")
        )
        issues.append({
            "topic": topic,
            "negative": len(negative),
            "total": len(group),
            "share": len(negative) / len(group),
            "rating": float(ratings.mean()) if len(ratings) else None,
            "rating_count": len(ratings),
            "example": negative["cleaned_feedback"].iloc[0],
            "team": team,
            "action": action,
        })
    return sorted(issues, key=lambda issue: (-issue["negative"], -issue["share"]))


def compute_kpis_and_recommendations(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute overall KPIs, revenue at risk, topic impact, and ranked recommendations."""
    out = df.copy()

    # Revenue at risk per record: negative + churn = 100% MRR, negative + SLA breach = 65%, negative = 35%
    neg = out["sentiment_label"] == "Negative"
    sla = out["sla_breach"] == 1
    churn = out["churned_flag"] == 1
    risk_weight = np.where(neg & churn, 1.0, np.where(neg & sla, 0.65, np.where(neg, 0.35, 0.0)))
    out["revenue_at_risk_usd"] = (out["monthly_revenue_usd"] * risk_weight).round(2)

    # Record-level priority score (0-100)
    neg_part = np.clip((0.5 - out["vader_compound"]) / 1.5, 0.0, 1.0)
    mrr_part = np.clip(out["monthly_revenue_usd"] / max(float(out["monthly_revenue_usd"].max()), 1.0), 0.0, 1.0)
    sla_part = np.clip(out["resolution_hours"] / 48.0, 0.0, 1.0)
    out["priority_score"] = ((0.45 * neg_part + 0.30 * mrr_part + 0.25 * sla_part) * 100).round(1)

    # Overall Business KPIs (Step 4)
    pos_pct = round(float((out["sentiment_label"] == "Positive").mean() * 100), 1)
    neg_pct = round(float((out["sentiment_label"] == "Negative").mean() * 100), 1)
    kpis = {
        "total_records": int(len(out)),
        "unique_customers": int(out["customer_id"].nunique()),
        "avg_sentiment_5pt": round(float(out["vader_score_5pt"].mean()), 2),
        "avg_csat": round(float(out["csat_score"].mean()), 2),
        "net_sentiment_pct": round(pos_pct - neg_pct, 1),
        "positive_pct": pos_pct,
        "negative_pct": neg_pct,
        "sla_breach_pct": round(float(out["sla_breach"].mean() * 100), 1),
        "churn_rate_pct": round(float(out["churned_flag"].mean() * 100), 1),
        "revenue_at_risk_usd": round(float(out["revenue_at_risk_usd"].sum()), 2),
    }

    # Breakdowns for EDA
    by_channel = (
        out.groupby("channel")
        .agg(
            records=("record_id", "count"),
            avg_sentiment=("vader_score_5pt", "mean"),
            avg_csat=("csat_score", "mean"),
            churn_pct=("churned_flag", lambda s: s.mean() * 100),
        )
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    by_segment = (
        out.groupby("segment_name")
        .agg(
            records=("record_id", "count"),
            avg_mrr=("monthly_revenue_usd", "mean"),
            avg_csat=("csat_score", "mean"),
            churn_pct=("churned_flag", lambda s: s.mean() * 100),
            revenue_at_risk=("revenue_at_risk_usd", "sum"),
        )
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    # Step 8 & 9: Topic x Commercial Integration + Ranked Recommendations
    topic_stats = (
        out.groupby(["topic_id", "topic_label"])
        .agg(
            volume=("record_id", "count"),
            negative_pct=("sentiment_label", lambda s: round(float((s == "Negative").mean() * 100), 1)),
            avg_csat=("csat_score", lambda s: round(float(s.mean()), 2)),
            churn_pct=("churned_flag", lambda s: round(float(s.mean() * 100), 1)),
            revenue_at_risk=("revenue_at_risk_usd", lambda s: round(float(s.sum()), 2)),
        )
        .reset_index()
        .sort_values("revenue_at_risk", ascending=False)
    )

    max_risk = max(float(topic_stats["revenue_at_risk"].max()), 1.0)
    recommendations = []
    for _, row in topic_stats.iterrows():
        theme = str(row["topic_label"])
        priority = round(
            0.50 * (row["revenue_at_risk"] / max_risk) * 100
            + 0.30 * min(row["churn_pct"] * 2, 100)
            + 0.20 * row["negative_pct"],
            1,
        )
        owner, action = ACTION_PLAYBOOK.get(
            theme,
            ("Operations Team", f"Review negative feedback in {theme} and close open SLA gaps."),
        )
        quotes = (
            out[(out["topic_id"] == row["topic_id"]) & (out["sentiment_label"] == "Negative")]
            .sort_values("priority_score", ascending=False)["cleaned_feedback"]
            .head(2)
            .tolist()
        )
        recommendations.append(
            {
                "priority_score": priority,
                "priority_tier": "High" if priority >= 60 else ("Medium" if priority >= 40 else "Low"),
                "theme": theme,
                "volume": int(row["volume"]),
                "negative_pct": float(row["negative_pct"]),
                "avg_csat": float(row["avg_csat"]),
                "churn_pct": float(row["churn_pct"]),
                "revenue_at_risk_usd": float(row["revenue_at_risk"]),
                "owner": owner,
                "action": action,
                "sample_quote": quotes[0] if quotes else "No negative quotes.",
            }
        )

    recommendations.sort(key=lambda r: r["priority_score"], reverse=True)
    for idx, rec in enumerate(recommendations, 1):
        rec["rank"] = idx

    # Simple readable AI executive summary
    top = recommendations[0] if recommendations else None
    corr_csat = round(float(out["vader_compound"].corr(out["csat_score"])), 3)
    ai_summary = (
        f"Analyzed **{kpis['total_records']}** customer voices (**{kpis['positive_pct']}%** positive, "
        f"**{kpis['negative_pct']}%** negative, avg CSAT **{kpis['avg_csat']}/5**). "
        f"Sentiment correlates strongly with CSAT (**r = {corr_csat}**). "
    )
    if top:
        ai_summary += (
            f"Top priority area is **{top['theme']}** with **${top['revenue_at_risk_usd']:,.2f}** "
            f"revenue at risk and **{top['churn_pct']}%** churn — recommended owner: **{top['owner']}**."
        )

    summary = {
        "kpis": kpis,
        "by_channel": by_channel,
        "by_segment": by_segment,
        "recommendations": recommendations,
        "sentiment_csat_correlation": corr_csat,
        "ai_summary": ai_summary,
    }
    return out, summary


def sentiment_breakdown(df: pd.DataFrame, column: str) -> pd.DataFrame:
    counts = pd.crosstab(df[column], df["sentiment_label"]).reindex(
        columns=["Positive", "Neutral", "Negative"], fill_value=0
    )
    totals = counts.sum(axis=1)
    rates = counts.div(totals, axis=0).mul(100).round(1)
    rates["Comments"] = totals
    rates["Negative count"] = counts["Negative"]
    return rates
