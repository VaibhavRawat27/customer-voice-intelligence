"""Step 7: Analytical and ML model quality evaluation with diagnostic plots."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, REPORTS_DIR, ensure_directories


def evaluate_all_models(
    dq_report: dict[str, Any],
    nlp_summary: dict[str, Any],
    seg_summary: dict[str, Any],
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Consolidate and visualize data-quality, NLP, topic, and clustering metrics."""
    ensure_directories()

    sent_eval = nlp_summary.get("sentiment_evaluation", {})
    topic_eval = nlp_summary.get("topic_evaluation", {})
    k_table = seg_summary.get("k_evaluation_table", [])
    chosen_k = seg_summary.get("chosen_k")
    chosen_cluster_metrics = next(
        (row for row in k_table if row["k"] == chosen_k),
        {},
    )

    evaluation_report = {
        "data_quality_gates": dq_report.get("post_cleaning_gates", {}),
        "sentiment_modeling": {
            "ml_classifier_accuracy": sent_eval.get("ml_test_accuracy"),
            "ml_classifier_macro_f1": sent_eval.get("ml_test_macro_f1"),
            "ml_classifier_weighted_f1": sent_eval.get("ml_test_weighted_f1"),
            "cv_5fold_macro_f1_mean": sent_eval.get("cv_5fold_macro_f1_mean"),
            "cv_5fold_macro_f1_std": sent_eval.get("cv_5fold_macro_f1_std"),
            "vader_baseline_accuracy": sent_eval.get("vader_test_accuracy"),
            "vader_baseline_macro_f1": sent_eval.get("vader_test_macro_f1"),
            "classes": sent_eval.get("classes", []),
            "ml_confusion_matrix": sent_eval.get("ml_confusion_matrix", []),
            "vader_confusion_matrix": sent_eval.get("vader_confusion_matrix", []),
        },
        "topic_modeling": {
            "n_topics": topic_eval.get("n_topics"),
            "nmf_reconstruction_error": topic_eval.get("nmf_reconstruction_error"),
            "nmf_topic_diversity": topic_eval.get("nmf_topic_diversity"),
            "nmf_mean_assignment_confidence": topic_eval.get("nmf_mean_assignment_confidence"),
            "lda_perplexity": topic_eval.get("lda_perplexity"),
            "lda_topic_diversity": topic_eval.get("lda_topic_diversity"),
        },
        "clustering_segmentation": {
            "chosen_k": chosen_k,
            "silhouette_score": chosen_cluster_metrics.get("silhouette_score"),
            "calinski_harabasz_index": chosen_cluster_metrics.get("calinski_harabasz_index"),
            "davies_bouldin_index": chosen_cluster_metrics.get("davies_bouldin_index"),
            "k_sweep": k_table,
        },
    }

    if save_artifacts:
        # Plot 1: Confusion Matrix comparison (ML vs VADER)
        if sent_eval.get("ml_confusion_matrix"):
            classes = sent_eval["classes"]
            cm_ml = np.array(sent_eval["ml_confusion_matrix"])
            cm_vader = np.array(sent_eval["vader_confusion_matrix"])

            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
            for ax, cm, title in [
                (axes[0], cm_ml, f"TF-IDF + LogReg (F1={sent_eval['ml_test_macro_f1']:.3f})"),
                (axes[1], cm_vader, f"VADER Lexicon (F1={sent_eval['vader_test_macro_f1']:.3f})"),
            ]:
                im = ax.imshow(cm, cmap="Blues")
                ax.set_xticks(range(len(classes)))
                ax.set_yticks(range(len(classes)))
                ax.set_xticklabels(classes)
                ax.set_yticklabels(classes)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                ax.set_title(title)
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(
                            j,
                            i,
                            str(cm[i, j]),
                            ha="center",
                            va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black",
                        )
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            fig.savefig(FIGURES_DIR / "eval_sentiment_confusion_matrices.png", dpi=150)
            plt.close(fig)

        # Plot 2: K-Means Elbow + Silhouette Score sweep
        if k_table:
            kdf = pd.DataFrame(k_table)
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
            axes[0].plot(kdf["k"], kdf["inertia"], marker="o", color="#1f77b4")
            axes[0].set_title("K-Means Elbow Curve (Inertia)")
            axes[0].set_xlabel("Number of Clusters (k)")
            axes[0].set_ylabel("Inertia")

            axes[1].plot(kdf["k"], kdf["silhouette_score"], marker="s", color="#2ca02c")
            if chosen_k:
                axes[1].axvline(chosen_k, color="#d62728", linestyle="--", label=f"Chosen k={chosen_k}")
                axes[1].legend()
            axes[1].set_title("Silhouette Score vs k")
            axes[1].set_xlabel("Number of Clusters (k)")
            axes[1].set_ylabel("Silhouette Score")
            plt.tight_layout()
            fig.savefig(FIGURES_DIR / "eval_clustering_k_selection.png", dpi=150)
            plt.close(fig)

        (REPORTS_DIR / "model_evaluation.json").write_text(
            json.dumps(evaluation_report, indent=2), encoding="utf-8"
        )

    return evaluation_report
