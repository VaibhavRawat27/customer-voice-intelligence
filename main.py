"""A guided semester-project dashboard. Analysis lives in src/."""
from __future__ import annotations

import io
from collections import Counter
from wordcloud import WordCloud
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import complaint_summary, sentiment_breakdown
from src.data_prep import mask_pii_and_profanity
from src.models import preprocess_text, score_vader
from src.pipeline import run_pipeline
from src.report import COLORS, pdf_report

st.set_page_config(page_title="Customer Voice", page_icon="💬", layout="wide")

FEELINGS = list(COLORS)


@st.cache_resource(show_spinner="Reading feedback and preparing the analysis...")
def load_results(uploaded_bytes: bytes | None = None):
    custom = pd.read_csv(io.BytesIO(uploaded_bytes)) if uploaded_bytes is not None else None
    if custom is not None:
        columns = [c for c in ("feedback_text", "feedback", "cleaned_feedback") if c in custom]
        if not columns:
            raise ValueError("Add a column named feedback_text (or feedback) to your CSV.")
        if custom.empty or not custom[columns[0]].fillna("").astype(str).str.strip().any():
            raise ValueError("Your CSV needs non-empty customer comments.")
    result = run_pipeline(custom_df=custom, replace_default=True, n_topics=5, persist=False)
    result["issues"] = complaint_summary(result["df"])
    df = result["df"]
    result["months"] = sentiment_breakdown(df, "submitted_month")
    result["channels"] = sentiment_breakdown(df, "channel").sort_values("Negative count", ascending=False)
    return result


def issue_evidence(issue):
    evidence = f"{issue['negative']} of {issue['total']} comments were negative ({issue['share']:.1%})."
    if issue["rating"] is not None:
        evidence += f" Average topic rating was {issue['rating']:.1f}/5 (based on {issue['rating_count']} responses)."
    return evidence


def summary(res):
    df = res["df"]
    counts = df.sentiment_label.value_counts().reindex(FEELINGS, fill_value=0)
    with st.container(key="sentiment"):
        metrics = st.columns(4)
        metrics[0].metric("Total comments", f"{len(df):,}")
        strips = []
        for col, label in zip(metrics[1:], FEELINGS):
            share = counts[label] / len(df)
            col.metric(label, f"{share:.1%}", help=f"{counts[label]:,} comments")
            strips.append(f'<div style="width:{share:.6%};background:{COLORS[label]}"></div>')
        st.html('<div class="strip">' + "".join(strips) + '</div>')

    evaluation = res["model_metrics"]["sentiment"]
    if evaluation:
        st.caption(f"VADER matched {evaluation['vader_accuracy']:.1%} of {evaluation['test_rows']} held-out labels. "
                   "Check the comments before acting on these estimates.")
    else:
        st.caption("VADER estimates sentiment. There are too few reference labels to check accuracy.")
    st.subheader("Feedback by topic")
    topics = pd.crosstab(df.topic_label, df.sentiment_label).reindex(columns=FEELINGS, fill_value=0)
    topics = topics.loc[topics.sum(axis=1).sort_values().index]
    chart = px.bar(topics, x=FEELINGS, y=topics.index, orientation="h",
                   color_discrete_map=COLORS, labels={"value":"Comments","topic_label":"Topic"})
    chart.update_layout(height=65 + len(topics)*46, margin=dict(t=4,l=0,r=12,b=0),
                        showlegend=False, bargap=.45, xaxis_title=None, yaxis_title=None,
                        yaxis_tickmode="linear", xaxis_gridcolor="#E8EDF6")
    chart.update_traces(hovertemplate="%{y}<br>%{fullData.name} · %{x} comments<extra></extra>")
    st.plotly_chart(chart, width="stretch", config={"displayModeBar":False})
    st.subheader("Which topics need attention first?")
    st.caption("Top three by number of negative comments. A higher negative percentage breaks ties. Check the examples before acting on a suggestion.")
    if not res["issues"]:
        st.info("No comments were classified as negative.")
    for rank, issue in enumerate(res["issues"][:3], 1):
        with st.container(key=f"issue_{rank}"):
            st.markdown(f"**{rank}. {issue['topic']}**")
            st.write(issue_evidence(issue))

            st.text(issue["example"])
            st.write(f"**{issue['team']}** · {issue['action']}")
    if df.submitted_rating.isna().all():
        st.caption("No valid ratings available. Include a csat_score column with ratings from 1 to 5 to compare satisfaction by topic.")
    else:
        st.caption(f"Overall satisfaction averaged {df.submitted_rating.mean():.1f}/5 across {df.submitted_rating.count():,} valid ratings.")
    if df.monthly_revenue_usd.gt(0).any():
        with st.expander("Estimated revenue at risk"):
            st.metric("Combined estimate across comments", f"${df.revenue_at_risk_usd.sum():,.2f}")
            st.write("Each negative comment counts 35% of monthly revenue, rising to 65% for resolution over 24 hours or 100% if the customer left. Repeat comments can count the same customer more than once.")

def insights(res):
    st.subheader("Monthly sentiment")
    months = res["months"]
    if len(months) < 2:
        st.info("Include a timestamp column with dates in at least two months to see a trend.")
    else:
        trend = px.line(months.reset_index(), x="submitted_month", y=FEELINGS,
                        markers=True, color_discrete_map=COLORS, custom_data=["Comments"])
        trend.update_traces(hovertemplate="%{x}<br>%{y:.1f}% of %{customdata[0]} comments")
        trend.update_layout(xaxis_title=None, xaxis_type="category", yaxis_title=None,
                            yaxis_ticksuffix="%", yaxis_range=[0, 100], height=320,
                            legend_title=None, legend_orientation="h", margin=dict(t=10,b=0))
        st.plotly_chart(trend, width="stretch")
        st.caption(f"Based on {months.Comments.sum():,} dated comments. Months without comments are skipped.")

    st.subheader("Feedback by channel")
    channels = res["channels"]
    if len(channels) < 2:
        st.info("Include at least two different sources in the channel column to compare them.")
    else:
        st.caption("Sorted by negative comment count. Check the percentages to compare channels of different sizes.")
        st.dataframe(channels[["Comments", "Negative count", *FEELINGS]].rename_axis("Source"),
                     column_config={key: st.column_config.NumberColumn(format="%.1f%%") for key in FEELINGS},
                     width="stretch")

    st.subheader("Words in negative comments")
    df = res["df"]
    tokens = df.loc[df.sentiment_label.eq("Negative"), "tokens"]
    words = Counter(word for row in tokens for word in row.split() if len(word) > 2)
    if not words:
        st.info("No negative comments with usable words were found.")
    else:
        st.caption("Larger words appear more frequently. Read the full comments for context.")
        st.image(word_cloud(tuple(words.most_common(65))), width="stretch")
        st.text("   ·   ".join(f"{word} ({count})" for word, count in words.most_common(6)))


@st.cache_data(max_entries=10)
def word_cloud(frequencies):
    cloud = WordCloud(width=1300, height=350, background_color="white", colormap="winter",
                      random_state=42, prefer_horizontal=1, max_font_size=105)
    return cloud.generate_from_frequencies(dict(frequencies)).to_array()


def quality(res):
    dq = res["data_quality"]
    st.subheader("How much feedback was usable?")
    a, b, c = st.columns(3)
    a.metric("Rows received", f"{dq['raw_rows']:,}")
    b.metric("Rows removed", f"{dq['raw_rows'] - dq['clean_rows']:,}")
    c.metric("Comments analysed", f"{dq['clean_rows']:,}")
    st.write(f"Removed {dq['empty_removed']} empty comments and {dq['duplicates_removed']} repeated record IDs. "
             f"The cleaner masked {dq['pii_items_masked']} items such as email addresses, phone numbers and profanity.")
    st.caption(f"Valid ratings were available for {res['df'].submitted_rating.count():,} analysed comments. "
               "Missing or invalid ratings are excluded from displayed averages.")

    st.subheader("How accurate are the sentiment labels?")
    scores = res["model_metrics"]["sentiment"]
    if scores:
        st.write(f"The overview uses VADER. Both methods were tested on the same {scores['test_rows']} "
                 "labelled comments held out from training.")
        rows = []
        for key, name in (("vader", "VADER"), ("ml", "Logistic regression")):
            rows.append([name] + [f"{scores[key + '_' + metric]:.1%}" for metric in
                                  ("accuracy", "macro_precision", "macro_recall", "macro_f1")])
        st.dataframe(pd.DataFrame(rows, columns=["Method", "Accuracy", "Precision", "Recall", "F1"]),
                     hide_index=True, width="stretch")
        st.caption("Accuracy counts correct predictions. Precision asks how often a predicted label was right. "
                   "Recall measures how many examples of each label were found. F1 balances both. "
                   "The last three scores give equal weight to each class. Sample scores apply only to synthetic data.")
    else:
        st.info("To evaluate accuracy, add reference_sentiment with at least 60 labelled comments. "
                "Use Positive, Neutral or Negative, with at least two classes and five examples per included class.")
    with st.expander("Technical details"):
        st.json(res["model_metrics"])
        st.json(dq)


def feedback(res):
    st.header("Read customer feedback")
    st.write("Filter comments by feeling, topic or source.")
    df = res["df"]
    a, b, c = st.columns(3)
    feeling = a.selectbox("Feeling", ["All feelings", "Positive", "Neutral", "Negative"])
    topic = b.selectbox("Topic", ["All topics"] + sorted(df.topic_label.unique().tolist()))
    channel = c.selectbox("Source", [None] + sorted(df.channel.unique()), format_func=lambda value: value or "All sources")
    search = st.text_input("Search comments", placeholder="For example: billing or support")
    selected = df.copy()
    if feeling != "All feelings":
        selected = selected[selected.sentiment_label.eq(feeling)]
    if topic != "All topics":
        selected = selected[selected.topic_label.eq(topic)]
    if channel is not None:
        selected = selected[selected.channel.eq(channel)]
    if search:
        selected = selected[selected.cleaned_feedback.str.contains(search, case=False, regex=False, na=False)]
    display = selected[["cleaned_feedback", "sentiment_label", "topic_label", "channel"]].rename(columns={
        "cleaned_feedback": "Customer comment", "sentiment_label": "Feeling", "topic_label": "Topic", "channel": "Source"})
    st.caption(f"{len(display):,} of {len(df):,} comments")
    if display.empty:
        st.info("No matching comments. Choose All feelings / All topics or clear your search.")
    else:
        st.dataframe(display, hide_index=True, width="stretch")
        st.download_button("Download these results", display.to_csv(index=False).encode("utf-8"), "feedback_results.csv", "text/csv")

def try_comment(res):
    st.header("Try your own comment")
    st.write("Enter an English customer comment to see its feeling and likely topic.")
    with st.form("comment"):
        comment = st.text_area("Customer comment", placeholder="The support team solved my problem quickly.")
        submitted = st.form_submit_button("Analyse comment")
    if submitted:
        if not comment.strip():
            st.warning("Enter a comment first.")
            return
        tools = res["live_tools"]
        masked, redactions = mask_pii_and_profanity(comment)
        _, scores, labels = score_vader([masked], tools["sia"])
        tokens = preprocess_text(masked, tools["sw"], tools["lem"])
        vector = tools["vec"].transform([tokens or "feedback"])
        topic = "No matching topic"
        if vector.nnz:
            idx = int(tools["nmf"].transform(vector).argmax(axis=1)[0])
            topic = tools["topics"][idx]["topic_label"]
        a, b = st.columns(2)
        a.metric("Feeling", labels[0])
        b.metric("Likely topic", topic)
        st.write("**Comment after cleaning:**", masked)
        st.caption("These are automated estimates. Sarcasm, mixed opinions and unfamiliar words can produce mistakes.")
        with st.expander("How this result was calculated"):
            st.write(f"VADER checks positive and negative words. Its score, converted to a 0–5 scale, is {scores[0]}. NMF matches words to topics learned from this dataset.")
            st.write(f"Items hidden by the text cleaner: {redactions}")
            if tools["clf"] is not None:
                st.write("The separate trained classifier predicts:", str(tools["clf"].predict([masked])[0]))

def report_text(res, name):
    df = res["df"]
    lines = [
        "Customer Voice - Analysis report",
        f"Dataset: {name}",
        f"Comments analysed: {len(df)}",
        f"Positive: {df.sentiment_label.eq('Positive').sum()}",
        f"Neutral: {df.sentiment_label.eq('Neutral').sum()}",
        f"Negative: {df.sentiment_label.eq('Negative').sum()}",
        "",
        "Topics ranked by negative comment count, then negative percentage",
    ]
    if not res["issues"]:
        lines.append("No comments were classified as negative.")
    for rank, issue in enumerate(res["issues"], 1):
        lines.extend([f"{rank}. {issue['topic']}", issue_evidence(issue),
                      f"Example: {issue['example']}",
                      f"Suggested next step for {issue['team']}: {issue['action']}", ""])
    lines.append("Automated sentiment and topic estimates can be incorrect. Check the comments before acting.")
    return "\n".join(lines)


def main():
    st.html(Path(__file__).with_name("dashboard.css"))
    st.html('<h1 class="voice"><span aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>Customer Voice</h1>')
    with st.sidebar:
        st.header("Feedback data")
        source = st.radio("Data source", ["Sample data", "Upload CSV"])
        uploaded = None
        if source == "Upload CSV":
            uploaded = st.file_uploader("Upload feedback", type=["csv"])
            st.caption("Required: feedback_text column, with one English comment per row.")
            st.download_button("Download sample CSV",
                               (Path(__file__).parent / "data" / "sample_upload.csv").read_bytes(),
                               "sample_feedback.csv", "text/csv")
            with st.expander("CSV format"):
                st.write("In Excel, type feedback_text in cell A1. Below it, put one customer comment in each row. Save as CSV UTF-8 and upload the file.")
                st.caption("Add timestamp (YYYY-MM-DD) for trends, channel for source comparisons, csat_score for ratings from 1 to 5 and reference_sentiment for model evaluation.")
                st.caption("The sample has one column and 12 example comments. Replace the comments with your own.")
        else:
            st.caption("Synthetic data for demonstration.")
        run = st.button("Analyse feedback", type="primary",
                        disabled=source == "Upload CSV" and uploaded is None,
                        width="stretch")
        if run or ("analysis" not in st.session_state and source == "Sample data"):
            try:
                result = load_results(uploaded.getvalue() if uploaded is not None else None)
                st.session_state.analysis = result
                st.session_state.dataset_name = uploaded.name if uploaded is not None else "Synthetic sample data"
                st.session_state.source_bytes = uploaded.getvalue() if uploaded is not None else None
            except Exception as exc:
                st.error("Could not analyse this file. Check the column name and use non-empty English comments.")
                with st.expander("Details"):
                    st.code(str(exc))
        if "analysis" in st.session_state:
            st.divider()
            st.caption("Active dataset")
            st.write(st.session_state.dataset_name)
            res = st.session_state.analysis
            st.download_button("Download PDF report", pdf_report(res, st.session_state.dataset_name),
                               "customer_voice_report.pdf", "application/pdf", width="stretch")
            st.download_button("Download text report", report_text(res, st.session_state.dataset_name),
                               "customer_voice_report.txt", "text/plain", width="stretch")
    if "analysis" not in st.session_state:
        st.header("Find out what your customers need")
        st.write("Upload customer feedback to identify common complaints, inspect customer sentiment and prioritise improvements.")
        st.info("Upload a CSV in the sidebar, or choose Sample data, then click Analyse feedback.")
        st.subheader("Accepted CSV format")
        st.dataframe(pd.DataFrame({"feedback_text": [
            "The support team resolved my issue quickly.",
            "The app crashes when I try to pay.",
            "Please add an option to export reports.",
        ]}), hide_index=True, width="stretch")
        st.caption("Only this one column is needed. Download the sample CSV to get started.")
        return
    res = st.session_state.analysis
    active_bytes = uploaded.getvalue() if uploaded is not None else None
    if (source == "Upload CSV" and uploaded is None) or active_bytes != st.session_state.source_bytes:
        st.info("Showing the last analysed dataset. Click Analyse feedback to apply your new selection.")
    st.caption(f"Results for {st.session_state.dataset_name}")
    overview, trends, comments, live, checks = st.tabs(["Overview", "Insights", "Feedback explorer", "Analyse a comment", "Data & model quality"])
    with overview:
        summary(res)
    with trends:
        insights(res)
    with comments:
        feedback(res)
    with live:
        try_comment(res)
    with checks:
        quality(res)

if __name__ == "__main__":
    main()
