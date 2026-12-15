"""Steps 5-7: NLP pipeline (preprocessing, sentiment, topics), K-Means segmentation, and evaluation."""

from __future__ import annotations

import re
from typing import Any

import nltk
import numpy as np
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import RANDOM_SEED

FALLBACK_STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "for", "from", "has", "have", "in", "is", "it", "my", "of", "on", "or", "our", "saw", "team", "that", "the", "this", "to", "was", "with"}

TOPIC_KEYWORDS = {
    "Billing & Pricing": {"invoice", "billing", "charge", "price", "refund", "renewal", "fee", "overage", "pricing"},
    "Platform Reliability": {"dashboard", "uptime", "api", "timeout", "timed", "crash", "crashed", "lagged", "sync", "froze", "error"},
    "Support & SLA": {"support", "ticket", "chat", "sla", "escalation", "engineer", "helpdesk", "unanswered", "reply"},
    "UX & Onboarding": {"onboarding", "wizard", "navigation", "menu", "filter", "layout", "safari", "setup"},
    "Account & Security": {"sso", "login", "permission", "audit", "security", "mfa", "role", "key", "admin"},
}


def load_nlp_tools() -> tuple[SentimentIntensityAnalyzer, set[str], WordNetLemmatizer | None]:
    """Load NLTK VADER, stopwords, and WordNet lemmatizer safely."""
    try:
        sia = SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()

    try:
        sw = set(nltk.corpus.stopwords.words("english")) - {"not", "no", "never"}
    except LookupError:
        sw = FALLBACK_STOPWORDS

    try:
        lem = WordNetLemmatizer()
        lem.lemmatize("test")
    except Exception:
        lem = None

    return sia, sw, lem


def preprocess_text(text: str, stopwords_set: set[str], lemmatizer: WordNetLemmatizer | None) -> str:
    """Lowercase, tokenize alphabetic words, remove stopwords, and lemmatize."""
    tokens = re.findall(r"[a-zA-Z]{2,}", str(text).lower())
    out = []
    for tok in tokens:
        if tok in stopwords_set or tok in {"team", "saw"}:
            continue
        if lemmatizer is not None:
            tok = lemmatizer.lemmatize(tok)
        out.append(tok)
    return " ".join(out)


def score_vader(texts: list[str], sia: SentimentIntensityAnalyzer) -> tuple[list[float], list[float], list[str]]:
    """Return VADER compound (-1..1), 5-point score (0..5), and Positive/Neutral/Negative labels."""
    compounds, scores_5pt, labels = [], [], []
    for t in texts:
        comp = round(float(sia.polarity_scores(str(t))["compound"]), 4)
        compounds.append(comp)
        scores_5pt.append(round(((comp + 1.0) / 2.0) * 5.0, 2))
        labels.append("Positive" if comp > 0.05 else ("Negative" if comp < -0.05 else "Neutral"))
    return compounds, scores_5pt, labels


def _label_topic(terms: list[str], idx: int) -> str:
    term_set = set(terms)
    best_name, best_hits = None, 0
    for name, kws in TOPIC_KEYWORDS.items():
        hits = len(term_set & kws)
        if hits > best_hits:
            best_name, best_hits = name, hits
    return best_name if best_name else f"Theme {idx + 1}: {', '.join(terms[:2]).title()}"


def run_nlp_and_segmentation(df: pd.DataFrame, n_topics: int = 5) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Steps 5-7: Run sentiment classification, NMF topic discovery, K-Means segmentation, and evaluation."""
    out = df.copy()
    sia, sw, lem = load_nlp_tools()

    # 1. Text preprocessing & VADER lexicon scoring
    out["tokens"] = out["cleaned_feedback"].apply(lambda t: preprocess_text(t, sw, lem))
    comp, s5, vader_lbl = score_vader(out["cleaned_feedback"].tolist(), sia)
    out["vader_compound"] = comp
    out["vader_score_5pt"] = s5
    out["sentiment_label"] = vader_lbl

    # 2. Supervised ML Sentiment Classifier (TF-IDF + LogisticRegression)
    sentiment_metrics: dict[str, Any] = {}
    labels = out.get("reference_sentiment", pd.Series(index=out.index, dtype=str))
    labeled = out[labels.isin(["Positive", "Neutral", "Negative"])]
    sizes = labeled["reference_sentiment"].value_counts() if len(labeled) else {}
    if len(labeled) >= 60 and len(sizes) >= 2 and min(sizes.values) >= 5:
        X_tr, X_te, y_tr, y_te, _, idx_te = train_test_split(
            labeled["cleaned_feedback"],
            labeled["reference_sentiment"],
            labeled.index,
            test_size=0.20,
            stratify=labeled["reference_sentiment"],
            random_state=RANDOM_SEED,
        )
        clf = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)),
                ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
            ]
        )
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        vader_te = out.loc[idx_te, "sentiment_label"]

        sentiment_metrics["test_rows"] = len(y_te)
        for key, predictions in (("ml", y_pred), ("vader", vader_te)):
            sentiment_metrics[f"{key}_accuracy"] = round(float(accuracy_score(y_te, predictions)), 4)
            for metric, fn in (("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
                value = fn(y_te, predictions, average="macro", zero_division=0)
                sentiment_metrics[f"{key}_macro_{metric}"] = round(float(value), 4)
        out["ml_sentiment_label"] = clf.predict(out["cleaned_feedback"])
    else:
        clf = None
        out["ml_sentiment_label"] = out["sentiment_label"]

    # 3. Topic Modeling (NMF)
    corpus = out["tokens"].replace("", "feedback").tolist()
    effective_min_df = 1 if len(corpus) < 20 else 2
    effective_max_df = 1.0 if len(corpus) < 10 else 0.80
    vec = TfidfVectorizer(max_features=1000, min_df=effective_min_df, max_df=effective_max_df, sublinear_tf=True)
    try:
        tfidf_mat = vec.fit_transform(corpus)
    except ValueError:
        # Small or repetitive uploads can lose every word to frequency limits.
        vec.set_params(min_df=1, max_df=1.0)
        tfidf_mat = vec.fit_transform(corpus)
    feat_names = np.array(vec.get_feature_names_out())

    k_topics = max(1, min(n_topics, tfidf_mat.shape[0], tfidf_mat.shape[1]))
    nmf = NMF(n_components=k_topics, init="nndsvda" if k_topics <= min(tfidf_mat.shape) else "random", random_state=RANDOM_SEED, max_iter=300)
    doc_topics = nmf.fit_transform(tfidf_mat)

    topics_list: list[dict[str, Any]] = []
    used: set[str] = set()
    for i, comp_vec in enumerate(nmf.components_):
        top_terms = [str(feat_names[j]) for j in comp_vec.argsort()[-6:][::-1]]
        label = _label_topic(top_terms, i)
        if label in used:
            label = f"{label} ({i + 1})"
        used.add(label)
        topics_list.append({"topic_id": i, "topic_label": label, "top_terms": top_terms})

    out["topic_id"] = doc_topics.argmax(axis=1).astype(int)
    topic_map = {t["topic_id"]: t["topic_label"] for t in topics_list}
    out["topic_label"] = out["topic_id"].map(topic_map)

    # 4. Customer Segmentation (Standardized K-Means with Silhouette check across k=2..6)
    seg_cols = ["monthly_revenue_usd", "csat_score", "resolution_hours", "vader_compound", "upvotes"]
    X_scaled = StandardScaler().fit_transform(out[seg_cols].fillna(0.0).values)

    k_scores = []
    best_k, best_sil, best_labels = 1, 0.0, np.zeros(len(out), dtype=int)
    if len(out) >= 4:
        best_sil = -1.0
        best_labels = None
        for k in range(2, min(7, len(out))):
            km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
            lbls = km.fit_predict(X_scaled)
            if len(set(lbls)) < 2:
                continue
            sil = float(silhouette_score(X_scaled, lbls))
            k_scores.append({"k": k, "silhouette": round(sil, 4), "inertia": round(float(km.inertia_), 1)})
            if (3 <= k <= 5 or len(out) < 6) and sil > best_sil:
                best_k, best_sil, best_labels = k, sil, lbls
        if best_labels is None:
            km = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_SEED)
            best_labels = km.fit_predict(X_scaled)
            best_k = 2
            best_sil = float(silhouette_score(X_scaled, best_labels)) if len(set(best_labels)) > 1 else 0.0

    out["cluster_id"] = best_labels.astype(int)
    if min(X_scaled.shape) >= 2:
        coords = PCA(n_components=2, random_state=RANDOM_SEED).fit_transform(X_scaled)
        out["pca_1"] = coords[:, 0].round(3)
        out["pca_2"] = coords[:, 1].round(3)
    else:
        out["pca_1"] = 0.0
        out["pca_2"] = 0.0

    # Assign clear segment names from cluster averages
    seg_stats = out.groupby("cluster_id").agg(
        avg_mrr=("monthly_revenue_usd", "mean"),
        avg_csat=("csat_score", "mean"),
        avg_res=("resolution_hours", "mean"),
    )
    mrr_med = float(out["monthly_revenue_usd"].median())
    seg_names: dict[int, str] = {}
    used_names: dict[str, int] = {}
    for cid, row in seg_stats.iterrows():
        if row["avg_mrr"] >= mrr_med and row["avg_csat"] < 3.1:
            base = "High-Value At-Risk"
        elif row["avg_mrr"] >= mrr_med:
            base = "Loyal High-Value"
        elif row["avg_res"] > 24:
            base = "SLA-Impacted Detractors"
        else:
            base = "Standard Core Customers"
        cnt = used_names.get(base, 0) + 1
        used_names[base] = cnt
        seg_names[int(cid)] = base if cnt == 1 else f"{base} #{cnt}"

    out["segment_name"] = out["cluster_id"].map(seg_names)

    model_info = {
        "sentiment_metrics": sentiment_metrics,
        "topics": topics_list,
        "nmf_error": round(float(nmf.reconstruction_err_), 2),
        "segmentation": {"chosen_k": best_k, "silhouette_score": round(best_sil, 4), "k_sweep": k_scores},
        "live_tools": {"clf": clf, "nmf": nmf, "vec": vec, "topics": topics_list, "sia": sia, "sw": sw, "lem": lem},
    }
    return out, model_info
