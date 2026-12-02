"""Step 9: Decision layer scoring and prioritised business recommendations engine."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, ensure_directories

PLAYBOOK_BY_THEME = {
    "Billing & Pricing Transparency": {
        "owner": "Finance Operations & Billing Product",
        "action": "Audit invoice reconciliation logic, automate duplicate-charge detection, and simplify tier overage alerts.",
        "expected_impact": "Reduce billing-related churn by 25-35% and accelerate refund turnaround.",
    },
    "Platform Reliability & Latency": {
        "owner": "Site Reliability & Core Platform Engineering",
        "action": "Enforce query caching/timeouts during peak hours, stabilize mobile release gating, and add automated 502 circuit breakers.",
        "expected_impact": "Improve Enterprise CSAT by +0.6 pts and cut peak-hour outage tickets by 40%.",
    },
    "Customer Support & SLA": {
        "owner": "Customer Support Leadership & Escalation Ops",
        "action": "Implement priority SLA routing (<4h for Enterprise/Pro), auto-escalate stalled tickets at 18h, and mandate fix verification before closure.",
        "expected_impact": "Lower SLA breach rate below 10% and prevent repeat ticket escalations.",
    },
    "UX, Onboarding & Exports": {
        "owner": "Product Design & Frontend Engineering",
        "action": "Fix cross-browser CSV export regressions, preserve workspace filter state across tabs, and deploy interactive setup checklists.",
        "expected_impact": "Shorten analyst time-to-value and lift Day-30 product adoption.",
    },
    "Account Management & Security": {
        "owner": "Enterprise Security & Account Success",
        "action": "Automate SSO certificate expiry alerts, add granular regional RBAC presets, and streamline SOC2 audit log exports.",
        "expected_impact": "Eliminate admin lockouts and raise Enterprise renewal confidence.",
    },
}


def compute_record_priority_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Assign a transparent 0-100 urgency/priority score and tier to every voice record."""
    out = df.copy()

    # Normalized components in [0, 1]
    neg_component = np.clip((0.5 - out["vader_compound"]) / 1.5, 0.0, 1.0)
    max_mrr = max(float(out["monthly_revenue_usd"].max()), 1.0)
    mrr_component = np.clip(out["monthly_revenue_usd"] / max_mrr, 0.0, 1.0)
    sla_component = np.clip(out["resolution_hours"] / 48.0, 0.0, 1.0)
    churn_component = out["churned_flag"].astype(float)
    upvote_amp = np.clip(out["upvotes"] / max(float(out["upvotes"].max()), 1.0), 0.0, 1.0)

    raw_score = (
        0.35 * neg_component
        + 0.25 * mrr_component
        + 0.15 * sla_component
        + 0.15 * churn_component
        + 0.10 * upvote_amp
    ) * 100.0

    out["priority_score"] = raw_score.round(2)
    out["priority_tier"] = np.where(
        out["priority_score"] >= 65.0,
        "P1 - Critical",
        np.where(
            out["priority_score"] >= 45.0,
            "P2 - High",
            np.where(out["priority_score"] >= 25.0, "P3 - Medium", "P4 - Monitor"),
        ),
    )
    return out


def generate_prioritised_recommendations(
    df: pd.DataFrame,
    integration_summary: dict[str, Any],
    save_artifacts: bool = True,
) -> list[dict[str, Any]]:
    """Build ranked, evidence-backed business recommendations from integrated KPIs."""
    ensure_directories()
    topic_rows = integration_summary.get("topic_commercial_matrix", [])
    if not topic_rows:
        return []

    max_risk = max((r["revenue_at_risk_usd"] for r in topic_rows), default=1.0) or 1.0
    max_neg = max((r["negative_volume"] for r in topic_rows), default=1) or 1

    recommendations: list[dict[str, Any]] = []
    for row in topic_rows:
        tid = row["topic_id"]
        label = row["topic_label"]

        # Composite Theme Priority Index (0-100)
        risk_norm = row["revenue_at_risk_usd"] / max_risk
        neg_norm = row["negative_volume"] / max_neg
        churn_norm = min(row["churn_rate_pct"] / 50.0, 1.0)
        sla_norm = min(row["sla_breach_pct"] / 100.0, 1.0)

        theme_priority = round(
            (0.35 * risk_norm + 0.30 * churn_norm + 0.20 * neg_norm + 0.15 * sla_norm) * 100,
            1,
        )

        # Pick matching playbook or build dynamic fallback
        playbook = None
        for key, pb in PLAYBOOK_BY_THEME.items():
            if key.lower() in label.lower() or label.lower() in key.lower():
                playbook = pb
                break
        if playbook is None:
            playbook = {
                "owner": "Cross-Functional Operations & Product Lead",
                "action": f"Conduct root-cause triage on top recurring complaints in '{label}' and close open SLA gaps.",
                "expected_impact": "Reduce negative voice share and improve customer retention.",
            }

        # Top 2 evidence quotes (highest priority negative voices for this topic)
        sub = df[(df["topic_id"] == tid) & (df["vader_label"] == "Negative")].sort_values(
            "priority_score", ascending=False
        )
        if sub.empty:
            sub = df[df["topic_id"] == tid].sort_values("priority_score", ascending=False)
        evidence_quotes = sub["cleaned_feedback"].head(2).tolist()

        tier = (
            "P1 - Immediate Action"
            if theme_priority >= 65
            else ("P2 - High Priority" if theme_priority >= 45 else "P3 - Planned Optimization")
        )

        recommendations.append(
            {
                "priority_rank": 0,
                "priority_tier": tier,
                "priority_index": theme_priority,
                "topic_id": int(tid),
                "theme": label,
                "voice_volume": int(row["voice_volume"]),
                "negative_pct": float(row["negative_pct"]),
                "avg_csat": float(row["avg_csat"]),
                "churn_rate_pct": float(row["churn_rate_pct"]),
                "sla_breach_pct": float(row["sla_breach_pct"]),
                "revenue_at_risk_usd": float(row["revenue_at_risk_usd"]),
                "owner_team": playbook["owner"],
                "recommended_action": playbook["action"],
                "expected_impact": playbook["expected_impact"],
                "evidence_quotes": evidence_quotes,
            }
        )

    recommendations.sort(key=lambda r: r["priority_index"], reverse=True)
    for idx, rec in enumerate(recommendations, start=1):
        rec["priority_rank"] = idx

    if save_artifacts:
        (REPORTS_DIR / "prioritised_recommendations.json").write_text(
            json.dumps(recommendations, indent=2), encoding="utf-8"
        )

    return recommendations
