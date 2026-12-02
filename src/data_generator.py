"""Deterministic generator for the supplied multi-channel customer voice dataset."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, SUPPLIED_VOICE_CSV, ensure_directories

COMPOSITIONAL_PARTS = {
    "Billing & Pricing": {
        "subjects": [
            "monthly invoice", "billing portal", "subscription renewal", "annual pricing tier",
            "seat overage charge", "refund request", "procurement receipt", "enterprise contract",
        ],
        "Negative": [
            "contained unexpected duplicate charges", "billed an unannounced price hike",
            "stalled for three weeks without credit updates", "added confusing hidden overage fees",
            "failed to apply our approved discount", "generated an inaccurate tax calculation",
        ],
        "Neutral": [
            "arrived on schedule though line-item details were brief",
            "matches market pricing with standard invoice terms",
            "is under finance review with minor formatting questions",
        ],
        "Positive": [
            "delivered transparent itemized billing right away",
            "applied prorated credits accurately within minutes",
            "simplified annual renewal and saved procurement hours",
        ],
    },
    "Platform Reliability": {
        "subjects": [
            "analytics dashboard", "REST API endpoint", "mobile companion app", "warehouse sync job",
            "CSV export worker", "reporting server", "realtime alert stream",
        ],
        "Negative": [
            "froze repeatedly during peak morning traffic", "timed out with 502 gateway errors",
            "crashed immediately after the latest update", "lagged over two hours behind live data",
            "dropped scheduled exports without warning", "experienced frequent unplanned downtime",
        ],
        "Neutral": [
            "remained mostly stable aside from brief maintenance",
            "loaded at average speed on larger queries",
            "completed synchronization after a minor delay",
        ],
        "Positive": [
            "maintained rock-solid uptime across heavy workloads",
            "rendered large analytical views in under a second",
            "processed bulk imports smoothly with zero errors",
        ],
    },
    "Support & SLA": {
        "subjects": [
            "priority support ticket", "live chat queue", "escalation engineer", "helpdesk agent",
            "SLA response desk", "onboarding specialist", "technical troubleshooting case",
        ],
        "Negative": [
            "went unanswered for four business days", "sent generic scripted replies without reading logs",
            "closed our urgent ticket before verifying the fix", "missed the contracted 24-hour SLA target",
            "forced us to repeat context across three handoffs", "offered no clear timeline for resolution",
        ],
        "Neutral": [
            "replied within one day with standard knowledge-base links",
            "acknowledged the bug and queued it for engineering review",
            "provided a temporary workaround while investigating",
        ],
        "Positive": [
            "diagnosed our SSO configuration in ten minutes",
            "followed through proactively until production stabilized",
            "resolved our escalation well ahead of SLA deadlines",
        ],
    },
    "UX & Onboarding": {
        "subjects": [
            "onboarding wizard", "workspace navigation", "filter toolbar", "role permission screen",
            "setup documentation", "executive summary view", "dashboard layout",
        ],
        "Negative": [
            "felt cluttered and confusing for new analysts", "reset saved filters every time we switched tabs",
            "broke CSV download controls on Safari browsers", "stalled mid-setup with cryptic error codes",
            "lacked clear step-by-step configuration examples", "required too many manual clicks for basic tasks",
        ],
        "Neutral": [
            "looked clean overall though advanced menus take practice",
            "covered baseline setup while leaving edge cases sparse",
            "worked fine once our team learned the shortcuts",
        ],
        "Positive": [
            "guided our entire analytics team to launch on day one",
            "made executive reporting effortless with smart filters",
            "streamlined daily workflows with clean visual hierarchy",
        ],
    },
    "Account & Security": {
        "subjects": [
            "SSO authentication flow", "role-based access control", "audit log export",
            "account manager review", "API token rotation", "compliance security portal",
        ],
        "Negative": [
            "locked out enterprise admins after SSO certificate rotation",
            "lacked granular permission scoping for regional analysts",
            "delayed quarterly security audit logs by several days",
            "failed to notify account owners before API key expiry",
            "omitted mandatory SOC2 compliance evidence attachments",
        ],
        "Neutral": [
            "enforced standard MFA policies across workspace users",
            "delivered routine quarterly account health metrics",
            "supported basic SAML authentication with manual mapping",
        ],
        "Positive": [
            "streamlined enterprise SSO provisioning across all teams",
            "provided instant tamper-proof audit trail exports",
            "delivered proactive quarterly account optimization reviews",
        ],
    },
}

OPENERS = ["Our team noticed the", "Recently the", "During this cycle the", "In daily operations the", "Overall the"]
CLOSERS_NEG = [
    "This disrupted our workflow significantly.",
    "Urgent remediation is needed before renewal.",
    "Multiple stakeholders raised frustration over this.",
    "We are evaluating alternatives if unresolved.",
    "",
]
CLOSERS_POS = [
    "Really impressed with the reliability.",
    "Keep up the strong execution.",
    "Exceeded expectations across our department.",
    "Highly recommend this capability.",
    "",
]
CLOSERS_NEU = [
    "Room for minor polish in future updates.",
    "Adequate for routine operations.",
    "",
]

CHANNELS = ["Support Ticket", "App Review", "Web Portal", "Live Survey", "Account Review"]
TIERS = ["Enterprise", "Pro", "Standard", "Free"]
TIER_MRR = {
    "Enterprise": (450.0, 1200.0),
    "Pro": (120.0, 350.0),
    "Standard": (35.0, 110.0),
    "Free": (0.0, 15.0),
}
REGIONS = ["North", "South", "East", "West"]


def generate_supplied_customer_voice_dataset(
    output_path: Path = SUPPLIED_VOICE_CSV,
    n_records: int = 1800,
    seed: int = RANDOM_SEED,
) -> Path:
    """Create a reproducible raw customer voice CSV with commercial KPIs and realistic DQ anomalies."""
    ensure_directories()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    n_customers = 600
    customers = []
    for idx in range(1, n_customers + 1):
        tier = rng.choices(TIERS, weights=[0.18, 0.34, 0.33, 0.15], k=1)[0]
        low_mrr, high_mrr = TIER_MRR[tier]
        mrr = round(float(np_rng.uniform(low_mrr, high_mrr)), 2)
        customers.append(
            {
                "customer_id": f"CUST-{idx:04d}",
                "customer_tier": tier,
                "region": rng.choice(REGIONS),
                "tenure_months": int(np_rng.integers(1, 49)),
                "monthly_revenue_usd": mrr,
            }
        )

    end_dt = datetime(2026, 11, 30, 18, 0, 0)
    start_dt = end_dt - timedelta(days=180)
    product_areas = list(COMPOSITIONAL_PARTS.keys())

    rows = []
    for i in range(1, n_records + 1):
        cust = rng.choice(customers)
        area = rng.choices(product_areas, weights=[0.22, 0.24, 0.22, 0.17, 0.15], k=1)[0]
        channel = rng.choice(CHANNELS)

        if area in ("Platform Reliability", "Support & SLA"):
            sentiment = rng.choices(["Negative", "Neutral", "Positive"], weights=[0.52, 0.20, 0.28])[0]
        elif area == "Billing & Pricing" and cust["customer_tier"] == "Enterprise":
            sentiment = rng.choices(["Negative", "Neutral", "Positive"], weights=[0.48, 0.22, 0.30])[0]
        else:
            sentiment = rng.choices(["Negative", "Neutral", "Positive"], weights=[0.36, 0.22, 0.42])[0]

        parts = COMPOSITIONAL_PARTS[area]
        opener = rng.choice(OPENERS)
        subj = rng.choice(parts["subjects"])
        pred = rng.choice(parts[sentiment])

        if sentiment == "Negative":
            closer = rng.choice(CLOSERS_NEG)
            csat = round(float(np.clip(np_rng.normal(1.9, 0.65), 1.0, 3.5)), 1)
            res_hours = round(float(np.clip(np_rng.normal(34.0, 14.0), 4.0, 96.0)), 1)
            churn_prob = 0.42 if res_hours > 24 else 0.24
            upvotes = int(np_rng.integers(1, 18))
            downvotes = int(np_rng.integers(0, 6))
        elif sentiment == "Neutral":
            closer = rng.choice(CLOSERS_NEU)
            csat = round(float(np.clip(np_rng.normal(3.2, 0.5), 2.0, 4.2)), 1)
            res_hours = round(float(np.clip(np_rng.normal(18.0, 7.0), 2.0, 48.0)), 1)
            churn_prob = 0.10
            upvotes = int(np_rng.integers(0, 7))
            downvotes = int(np_rng.integers(0, 4))
        else:
            closer = rng.choice(CLOSERS_POS)
            csat = round(float(np.clip(np_rng.normal(4.5, 0.4), 3.5, 5.0)), 1)
            res_hours = round(float(np.clip(np_rng.normal(8.5, 4.5), 0.5, 24.0)), 1)
            churn_prob = 0.03
            upvotes = int(np_rng.integers(3, 25))
            downvotes = int(np_rng.integers(0, 2))

        text = f"{opener} {subj} {pred}. {closer}".strip()
        ref_sentiment = sentiment
        if rng.random() < 0.04:
            ref_sentiment = rng.choice([s for s in ("Negative", "Neutral", "Positive") if s != sentiment])

        churned = int(rng.random() < churn_prob)
        ts = start_dt + timedelta(seconds=rng.randint(0, int((end_dt - start_dt).total_seconds())))

        rows.append(
            {
                "record_id": f"CV-{i:05d}",
                "customer_id": cust["customer_id"],
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "channel": channel,
                "product_area": area,
                "customer_tier": cust["customer_tier"],
                "region": cust["region"],
                "tenure_months": cust["tenure_months"],
                "monthly_revenue_usd": cust["monthly_revenue_usd"],
                "csat_score": csat,
                "resolution_hours": res_hours,
                "churned_flag": churned,
                "upvotes": upvotes,
                "downvotes": downvotes,
                "feedback_text": text,
                "reference_sentiment": ref_sentiment,
            }
        )

    df = pd.DataFrame(rows)

    # Inject controlled real-world DQ anomalies for Step 1 profiling & Step 2 cleaning controls
    pii_indices = rng.sample(range(len(df)), 25)
    for idx in pii_indices[:13]:
        df.at[idx, "feedback_text"] += f" Reach me at user{idx}@example.com for follow-up."
    for idx in pii_indices[13:]:
        df.at[idx, "feedback_text"] += " Call back on 9876543210 asap."

    html_indices = rng.sample(range(len(df)), 24)
    for idx in html_indices:
        df.at[idx, "feedback_text"] = f"  <p>{df.at[idx, 'feedback_text']}</p>   "

    missing_csat_idx = rng.sample(range(len(df)), 28)
    df.loc[missing_csat_idx, "csat_score"] = np.nan
    bad_csat_idx = rng.sample(range(len(df)), 12)
    df.loc[bad_csat_idx[:6], "csat_score"] = 9.0
    df.loc[bad_csat_idx[6:], "csat_score"] = -1.0

    empty_fb_idx = rng.sample(range(len(df)), 14)
    df.loc[empty_fb_idx, "feedback_text"] = ""

    dup_sample = df.sample(n=40, random_state=seed)
    df = pd.concat([df, dup_sample], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = generate_supplied_customer_voice_dataset()
    print(f"Generated supplied dataset at {path}")
