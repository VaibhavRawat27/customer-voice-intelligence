"""Step 6: NLP pipeline for preprocessing, dual sentiment analysis, topic modeling, and AI summary."""

from __future__ import annotations

import json
import re
from collections import Counter
from heapq import nlargest
from typing import Any

import joblib
import nltk
import numpy as np
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR, ensure_directories

NEGATION_WORDS = {"no", "not", "nor", "never", "neither", "nothing", "nowhere", "hardly"}

FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has",
    "have", "he", "her", "his", "i", "in", "is", "it", "its", "my", "of", "on", "or",
    "our", "she", "that", "the", "their", "them", "they", "this", "to", "was", "we",
    "were", "will", "with", "you", "your", "very", "too", "can", "could", "would",
    "should", "there", "here", "all", "just", "than", "then", "into", "about", "also",
}

TOPIC_LABEL_KEYWORDS = {
    "Billing & Pricing Transparency": {"invoice", "billing", "charge", "charged", "price", "pricing", "refund", "renewal", "fee", "overage", "annual", "tax", "discount", "procurement"},
    "Platform Reliability & Latency": {"dashboard", "uptime", "outage", "api", "timeout", "timed", "crash", "crashed", "latency", "sync", "server", "gateway", "froze", "downtime", "endpoint"},
    "Customer Support & SLA": {"support", "ticket", "agent", "sla", "escalation", "escalated", "response", "chat", "unanswered", "troubleshooting", "specialist", "helpdesk", "handoff"},
    "UX, Onboarding & Exports": {"onboarding", "workflow", "interface", "wizard", "export", "navigation", "filter", "filters", "settings", "documentation", "safari", "layout", "permission"},
    "Account Management & Security": {"sso", "authentication", "security", "audit", "compliance", "role", "token", "rotation", "admin", "mfa", "saml", "portal", "quarterly"},
}


def _ensure_nltk_resources() -> tuple[SentimentIntensityAnalyzer, set[str], WordNetLemmatizer | None]:
    """Load NLTK VADER, stopwords, and WordNet lemmatizer with graceful fallback."""
    try:
        sia = SentimentIntensityAnalyzer()
    except LookupError:
        try:
            nltk.download("vader_lexicon", quiet=True)
        except Exception:
            pass
        sia = SentimentIntensityAnalyzer()

    try:
        sw = set(nltk.corpus.stopwords.words("english")) - NEGATION_WORDS
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            sw = set(nltk.corpus.stopwords.words("english")) - NEGATION_WORDS
        except Exception:
            sw = FALLBACK_STOPWORDS

    lemmatizer: WordNetLemmatizer | None = None
    try:
        lem = WordNetLemmatizer()
        lem.lemmatize("testing")
        lemmatizer = lem
    except LookupError:
        try:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            lem = WordNetLemmatizer()
            lem.lemmatize("testing")
            lemmatizer = lem
        except Exception:
            lemmatizer = None

    return sia, sw, lemmatizer


def preprocess_text(
    text: str,
    stopwords_set: set[str],
    lemmatizer: WordNetLemmatizer | None,
) -> str:
    """Normalize, tokenize, preserve negations, remove stopwords, and lemmatize."""
    if not isinstance(text, str):
        return ""
    tokens = re.findall(r"[a-zA-Z]{2,}", text.lower())
    cleaned_tokens: list[str] = []
    for tok in tokens:
        if tok in stopwords_set:
            continue
        if lemmatizer is not None:
            try:
                tok = lemmatizer.lemmatize(tok)
            except Exception:
                pass
        cleaned_tokens.append(tok)
    return " ".join(cleaned_tokens)


def score_vader_sentiment(texts: list[str], sia: SentimentIntensityAnalyzer) -> pd.DataFrame:
    """Compute VADER compound scores, 3-class labels, and 0-5 scale scores."""
    compounds = []
    labels = []
    scores_5pt = []
    for t in texts:
        comp = float(sia.polarity_scores(str(t))["compound"])
        compounds.append(round(comp, 4))
        if comp > 0.05:
            labels.append("Positive")
        elif comp < -0.05:
            labels.append("Negative")
        else:
            labels.append("Neutral")
        scores_5pt.append(round(((comp + 1.0) / 2.0) * 5.0, 2))
    return pd.DataFrame(
        {
            "vader_compound": compounds,
            "vader_label": labels,
            "sentiment_score_5pt": scores_5pt,
        }
    )


TOPIC_FILLER_WORDS = {
    "team", "noticed", "recently", "cycle", "daily", "operation", "overall", "disrupted",
    "significantly", "urgent", "remediation", "needed", "before", "multiple", "stakeholder",
    "raised", "frustration", "evaluating", "alternative", "unresolved", "really", "impressed",
    "keep", "strong", "execution", "exceeded", "expectation", "across", "department",
    "highly", "recommend", "capability", "minor", "polish", "future", "update", "adequate",
    "routine", "not", "no", "nor", "never", "neither", "nothing", "nowhere", "hardly",
    "feedback", "delivered", "remained", "worked", "looked", "felt", "made",
}


def _strip_topic_filler(token_str: str) -> str:
    tokens = [t for t in str(token_str).split() if t not in TOPIC_FILLER_WORDS]
    return " ".join(tokens) if tokens else "general"


def _infer_topic_label(top_terms: list[str], topic_idx: int) -> str:
    term_set = set(top_terms)
    best_label = None
    best_overlap = 0
    for label, keywords in TOPIC_LABEL_KEYWORDS.items():
        overlap = len(term_set & keywords)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label
    if best_label and best_overlap >= 1:
        return best_label
    return f"Theme {topic_idx + 1}: {', '.join(top_terms[:3]).title()}"


def _topic_diversity(topics_terms: list[list[str]]) -> float:
    all_terms = [t for terms in topics_terms for t in terms]
    return round(len(set(all_terms)) / len(all_terms), 4) if all_terms else 0.0


def run_nlp_pipeline(
    df: pd.DataFrame,
    n_topics: int = 5,
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run text preprocessing, VADER + ML sentiment modeling, and NMF/LDA topic discovery."""
    ensure_directories()
    out = df.copy()
    sia, stopwords_set, lemmatizer = _ensure_nltk_resources()

    # 1. Text preprocessing
    out["preprocessed_tokens"] = (
        out["cleaned_feedback"]
        .fillna("")
        .astype(str)
        .apply(lambda t: preprocess_text(t, stopwords_set, lemmatizer))
    )

    # 2. VADER lexicon sentiment (compatible with 0-5 star scale)
    vader_df = score_vader_sentiment(out["cleaned_feedback"].tolist(), sia)
    out["vader_compound"] = vader_df["vader_compound"].values
    out["vader_label"] = vader_df["vader_label"].values
    out["sentiment_score_5pt"] = vader_df["sentiment_score_5pt"].values

    # 3. Supervised ML Sentiment Classifier (TF-IDF + LogisticRegression)
    has_ref = "reference_sentiment" in out.columns and out["reference_sentiment"].notna().sum() >= 100
    sentiment_eval: dict[str, Any] = {}

    if has_ref:
        labeled_mask = out["reference_sentiment"].isin(["Positive", "Neutral", "Negative"])
        labeled_df = out[labeled_mask].copy()
        X_text = labeled_df["cleaned_feedback"].astype(str)
        y_true = labeled_df["reference_sentiment"].astype(str)

        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X_text,
            y_true,
            labeled_df.index,
            test_size=0.20,
            stratify=y_true,
            random_state=RANDOM_SEED,
        )

        clf_pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=4000,
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        cv_scores = cross_val_score(clf_pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        clf_pipeline.fit(X_train, y_train)

        y_pred_test = clf_pipeline.predict(X_test)
        vader_pred_test = out.loc[idx_test, "vader_label"].values

        classes = ["Negative", "Neutral", "Positive"]
        cm_ml = confusion_matrix(y_test, y_pred_test, labels=classes).tolist()
        cm_vader = confusion_matrix(y_test, vader_pred_test, labels=classes).tolist()

        sentiment_eval = {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "cv_5fold_macro_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_5fold_macro_f1_std": round(float(cv_scores.std()), 4),
            "ml_test_accuracy": round(float(accuracy_score(y_test, y_pred_test)), 4),
            "ml_test_macro_f1": round(float(f1_score(y_test, y_pred_test, average="macro")), 4),
            "ml_test_weighted_f1": round(float(f1_score(y_test, y_pred_test, average="weighted")), 4),
            "vader_test_accuracy": round(float(accuracy_score(y_test, vader_pred_test)), 4),
            "vader_test_macro_f1": round(float(f1_score(y_test, vader_pred_test, average="macro")), 4),
            "classes": classes,
            "ml_confusion_matrix": cm_ml,
            "vader_confusion_matrix": cm_vader,
            "classification_report": classification_report(
                y_test, y_pred_test, labels=classes, output_dict=True, zero_division=0
            ),
        }

        # Score entire corpus with trained classifier
        all_texts = out["cleaned_feedback"].astype(str)
        out["ml_sentiment_label"] = clf_pipeline.predict(all_texts)
        out["ml_confidence"] = np.max(clf_pipeline.predict_proba(all_texts), axis=1).round(4)

        if save_artifacts:
            joblib.dump(clf_pipeline, MODELS_DIR / "sentiment_classifier.joblib")
    else:
        out["ml_sentiment_label"] = out["vader_label"]
        out["ml_confidence"] = out["vader_compound"].abs().clip(lower=0.5, upper=1.0).round(4)
        sentiment_eval = {"note": "No ground-truth reference labels present; defaulted to VADER."}

    # 4. Topic / Theme Discovery (NMF primary + LDA benchmark)
    # Strip generic conversational filler and fit on deduplicated texts so domain themes emerge clearly.
    corpus = out["preprocessed_tokens"].apply(_strip_topic_filler).tolist()
    unique_corpus = list(dict.fromkeys(corpus))
    effective_min_df = 2 if len(unique_corpus) >= 20 else 1
    tfidf_vec = TfidfVectorizer(
        max_features=1500,
        min_df=effective_min_df,
        max_df=0.70,
        sublinear_tf=True,
        ngram_range=(1, 1),
    )
    tfidf_fit_matrix = tfidf_vec.fit_transform(unique_corpus)
    tfidf_matrix = tfidf_vec.transform(corpus)
    feature_names = np.array(tfidf_vec.get_feature_names_out())

    actual_topics = min(n_topics, max(2, tfidf_matrix.shape[1] // 2), len(unique_corpus))
    nmf_model = NMF(
        n_components=actual_topics,
        init="nndsvda",
        random_state=RANDOM_SEED,
        max_iter=400,
    )
    nmf_model.fit(tfidf_fit_matrix)
    doc_topic_w = nmf_model.transform(tfidf_matrix)

    # Secondary LDA comparison
    count_vec = CountVectorizer(
        max_features=1500,
        min_df=effective_min_df,
        max_df=0.70,
    )
    count_fit_matrix = count_vec.fit_transform(unique_corpus)
    count_matrix = count_vec.transform(corpus)
    count_features = np.array(count_vec.get_feature_names_out())
    lda_model = LatentDirichletAllocation(
        n_components=actual_topics,
        random_state=RANDOM_SEED,
        max_iter=20,
    )
    lda_model.fit(count_fit_matrix)

    topics_meta: list[dict[str, Any]] = []
    used_labels: set[str] = set()
    nmf_terms_all: list[list[str]] = []
    lda_terms_all: list[list[str]] = []

    for idx, comp in enumerate(nmf_model.components_):
        top_idx = comp.argsort()[-8:][::-1]
        terms = [str(feature_names[i]) for i in top_idx]
        nmf_terms_all.append(terms)
        label = _infer_topic_label(terms, idx)
        if label in used_labels:
            label = f"{label} ({idx + 1})"
        used_labels.add(label)
        topics_meta.append(
            {
                "topic_id": idx,
                "topic_label": label,
                "top_terms": terms,
            }
        )

    for comp in lda_model.components_:
        top_idx = comp.argsort()[-8:][::-1]
        lda_terms_all.append([str(count_features[i]) for i in top_idx])

    assigned_topics = np.argmax(doc_topic_w, axis=1)
    row_sums = doc_topic_w.sum(axis=1)
    topic_conf = np.divide(
        doc_topic_w.max(axis=1),
        row_sums,
        out=np.zeros_like(row_sums, dtype=float),
        where=row_sums > 0,
    )

    label_lookup = {t["topic_id"]: t["topic_label"] for t in topics_meta}
    out["topic_id"] = assigned_topics.astype(int)
    out["topic_label"] = out["topic_id"].map(label_lookup)
    out["topic_confidence"] = topic_conf.round(4)

    # Top global keywords
    all_tokens = " ".join(out["preprocessed_tokens"].tolist()).split()
    top_keywords = [
        {"keyword": kw, "count": int(cnt)}
        for kw, cnt in Counter(all_tokens).most_common(15)
    ]

    topic_eval = {
        "n_topics": int(actual_topics),
        "nmf_reconstruction_error": round(float(nmf_model.reconstruction_err_), 4),
        "nmf_topic_diversity": _topic_diversity(nmf_terms_all),
        "nmf_mean_assignment_confidence": round(float(topic_conf.mean()), 4),
        "lda_perplexity": round(float(lda_model.perplexity(count_matrix)), 2),
        "lda_topic_diversity": _topic_diversity(lda_terms_all),
        "topics": topics_meta,
    }

    nlp_summary = {
        "sentiment_evaluation": sentiment_eval,
        "topic_evaluation": topic_eval,
        "top_keywords": top_keywords,
    }

    if save_artifacts:
        joblib.dump(
            {"vectorizer": tfidf_vec, "nmf_model": nmf_model, "topics_meta": topics_meta},
            MODELS_DIR / "topic_model_nmf.joblib",
        )
        (REPORTS_DIR / "nlp_pipeline_summary.json").write_text(
            json.dumps(nlp_summary, indent=2), encoding="utf-8"
        )

    return out, nlp_summary


def extract_key_sentences(texts: list[str], num_sentences: int = 2) -> str:
    """Extract representative key sentences weighted by informative term frequencies."""
    if not texts:
        return ""
    combined = " ".join(str(t) for t in texts)
    sentences = re.split(r"(?<=[.!?])\s+", combined)
    words = re.findall(r"\b[a-zA-Z]{4,}\b", combined.lower())
    freq = Counter(w for w in words if w not in FALLBACK_STOPWORDS)
    sentence_scores = {
        s: sum(freq[w] for w in freq if w in s.lower())
        for s in sentences
        if len(s.split()) > 3
    }
    if not sentence_scores:
        return texts[0] if texts else ""
    top_sents = nlargest(num_sentences, sentence_scores, key=sentence_scores.get)
    return " ".join(top_sents)


def generate_ai_executive_summary(df: pd.DataFrame) -> str:
    """Generate a structured positive/negative/theme extractive summary."""
    if df.empty:
        return "No feedback records available to summarize."

    pos_texts = df[df["vader_label"] == "Positive"]["cleaned_feedback"].tolist()
    neg_texts = df[df["vader_label"] == "Negative"]["cleaned_feedback"].tolist()
    neu_texts = df[df["vader_label"] == "Neutral"]["cleaned_feedback"].tolist()

    parts: list[str] = []
    if pos_texts:
        ps = extract_key_sentences(pos_texts, 2)
        parts.append(f"**Positive Drivers ({len(pos_texts)} voices):** {ps}")
    if neg_texts:
        ns = extract_key_sentences(neg_texts, 2)
        parts.append(f"**Critical Pain Points ({len(neg_texts)} voices):** {ns}")
    if neu_texts and not parts:
        parts.append(f"**Neutral Observations ({len(neu_texts)} voices):** {extract_key_sentences(neu_texts, 1)}")
    return "\n\n".join(parts) if parts else "Summary could not be generated."
