"""Step 5: Justified K-Means customer/voice segmentation and co-occurrence pattern discovery."""

from __future__ import annotations

import json
from itertools import combinations
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories

SEGMENT_FEATURES = [
    "monthly_revenue_usd",
    "csat_score",
    "resolution_hours",
    "vader_compound",
    "engagement_total",
]


def _assign_persona_name(row: pd.Series, mrr_median: float, res_median: float) -> str:
    high_mrr = row["avg_mrr"] >= max(mrr_median, 150.0)
    negative = row["avg_vader"] < 0.0 or row["avg_csat"] < 3.0
    sla_heavy = row["avg_resolution_hours"] > max(res_median, 24.0)
    high_eng = row["avg_engagement"] >= 8.0

    if high_mrr and negative:
        return "High-Value At-Risk Accounts"
    if high_mrr and not negative:
        return "Loyal Enterprise Advocates"
    if negative and sla_heavy:
        return "SLA-Impacted Detractors"
    if negative:
        return "Vocal Friction Voices"
    if high_eng:
        return "Engaged Community Champions"
    return "Steady Core Customers"


def discover_risk_patterns(df: pd.DataFrame, min_support: float = 0.03) -> list[dict[str, Any]]:
    """Discover frequent attribute combinations associated with negative/churn outcomes."""
    n = len(df)
    if n == 0:
        return []

    work = pd.DataFrame(
        {
            "product": df["product_area"].astype(str),
            "channel": df["channel"].astype(str),
            "tier": df["customer_tier"].astype(str),
            "sla_status": np.where(df["sla_breach_flag"] == 1, "SLA_Breach", "Within_SLA"),
        }
    )
    target_neg = (df["vader_label"] == "Negative").astype(int).values
    base_neg_rate = float(target_neg.mean())
    target_churn = df["churned_flag"].astype(int).values
    base_churn_rate = float(target_churn.mean())

    rules: list[dict[str, Any]] = []
    cols = list(work.columns)

    for r in (1, 2):
        for col_pair in combinations(cols, r):
            group_key = col_pair[0] if len(col_pair) == 1 else list(col_pair)
            grouped = work.groupby(group_key).groups
            for key_vals, indices in grouped.items():
                idx_arr = np.array(list(indices))
                support = len(idx_arr) / n
                if support < min_support:
                    continue
                neg_conf = float(target_neg[idx_arr].mean())
                churn_conf = float(target_churn[idx_arr].mean())
                neg_lift = neg_conf / base_neg_rate if base_neg_rate > 0 else 1.0
                churn_lift = churn_conf / base_churn_rate if base_churn_rate > 0 else 1.0

                if neg_lift >= 1.15 or churn_lift >= 1.25:
                    cond_str = " & ".join(
                        f"{c}={v}" for c, v in zip(col_pair, key_vals if isinstance(key_vals, tuple) else (key_vals,))
                    )
                    rules.append(
                        {
                            "pattern": cond_str,
                            "record_count": int(len(idx_arr)),
                            "support_pct": round(support * 100, 2),
                            "negative_rate_pct": round(neg_conf * 100, 2),
                            "negative_lift": round(neg_lift, 2),
                            "churn_rate_pct": round(churn_conf * 100, 2),
                            "churn_lift": round(churn_lift, 2),
                        }
                    )

    rules.sort(key=lambda x: (x["churn_lift"], x["negative_lift"], x["support_pct"]), reverse=True)
    return rules[:12]


def run_segmentation(
    df: pd.DataFrame,
    k_range: range = range(2, 9),
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply K-Means clustering with k-selection justification and pattern mining."""
    ensure_directories()
    out = df.copy()

    X_raw = out[SEGMENT_FEATURES].fillna(0.0).astype(float).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    k_candidates: list[dict[str, Any]] = []
    max_k = min(max(k_range), len(out) - 1)
    valid_ks = [k for k in k_range if 2 <= k <= max_k]
    if not valid_ks:
        valid_ks = [2]

    models_by_k: dict[int, tuple[KMeans, np.ndarray]] = {}
    for k in valid_ks:
        km = KMeans(n_clusters=k, n_init=15, random_state=RANDOM_SEED)
        labels = km.fit_predict(X_scaled)
        models_by_k[k] = (km, labels)
        sil = float(silhouette_score(X_scaled, labels))
        ch = float(calinski_harabasz_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        k_candidates.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
                "calinski_harabasz_index": round(ch, 2),
                "davies_bouldin_index": round(db, 4),
            }
        )

    # Justified selection: highest silhouette among practical business segment counts (3..6), else overall best
    actionable = [c for c in k_candidates if 3 <= c["k"] <= 6]
    chosen_entry = max(actionable or k_candidates, key=lambda c: c["silhouette_score"])
    best_k = chosen_entry["k"]
    best_model, cluster_labels = models_by_k[best_k]

    out["cluster_id"] = cluster_labels.astype(int)

    # 2D PCA coordinates for dashboard visualization
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    coords = pca.fit_transform(X_scaled)
    out["pca_1"] = coords[:, 0].round(4)
    out["pca_2"] = coords[:, 1].round(4)

    # Profile clusters and assign distinct persona labels
    cluster_summary = (
        out.groupby("cluster_id")
        .agg(
            record_count=("record_id", "count"),
            unique_customers=("customer_id", "nunique"),
            avg_mrr=("monthly_revenue_usd", "mean"),
            avg_tenure=("tenure_months", "mean"),
            avg_csat=("csat_score", "mean"),
            avg_resolution_hours=("resolution_hours", "mean"),
            avg_vader=("vader_compound", "mean"),
            avg_engagement=("engagement_total", "mean"),
            churn_rate_pct=("churned_flag", lambda s: s.mean() * 100),
            negative_pct=("vader_label", lambda s: (s == "Negative").mean() * 100),
        )
        .reset_index()
    )

    mrr_med = float(out["monthly_revenue_usd"].median())
    res_med = float(out["resolution_hours"].median())

    persona_map: dict[int, str] = {}
    used_names: dict[str, int] = {}
    for _, row in cluster_summary.iterrows():
        cid = int(row["cluster_id"])
        base_name = _assign_persona_name(row, mrr_med, res_med)
        cnt = used_names.get(base_name, 0) + 1
        used_names[base_name] = cnt
        persona = base_name if cnt == 1 else f"{base_name} #{cnt}"
        persona_map[cid] = persona

    cluster_summary["cluster_persona"] = cluster_summary["cluster_id"].map(persona_map)
    out["cluster_persona"] = out["cluster_id"].map(persona_map)

    patterns = discover_risk_patterns(out)

    seg_summary = {
        "method": "Standardized K-Means Clustering + Co-occurrence Pattern Mining",
        "features_used": SEGMENT_FEATURES,
        "chosen_k": int(best_k),
        "selection_justification": (
            f"Selected k={best_k} maximizing Silhouette Score ({chosen_entry['silhouette_score']:.4f}) "
            f"within the actionable 3-6 segment range while maintaining low Davies-Bouldin ({chosen_entry['davies_bouldin_index']:.4f})."
        ),
        "k_evaluation_table": k_candidates,
        "pca_explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "cluster_profiles": cluster_summary.round(2).to_dict(orient="records"),
        "top_risk_patterns": patterns,
    }

    if save_artifacts:
        joblib.dump({"scaler": scaler, "kmeans": best_model, "persona_map": persona_map}, MODELS_DIR / "segmentation_kmeans.joblib")
        (REPORTS_DIR / "segmentation_summary.json").write_text(
            json.dumps(seg_summary, indent=2), encoding="utf-8"
        )

    return out, seg_summary
