"""A guided semester-project dashboard. Analysis lives in src/."""
from __future__ import annotations

import io
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_prep import mask_pii_and_profanity
from src.models import preprocess_text, score_vader
from src.pipeline import run_pipeline

st.set_page_config(page_title="Customer Voice", page_icon="💬", layout="wide")

@st.cache_resource(show_spinner="Reading feedback and preparing the analysis...")
def load_results(uploaded_bytes: bytes | None = None):
    custom = pd.read_csv(io.BytesIO(uploaded_bytes)) if uploaded_bytes is not None else None
    if custom is not None:
        columns = [c for c in ("feedback_text", "feedback", "cleaned_feedback") if c in custom]
        if not columns:
            raise ValueError("Add a column named feedback_text (or feedback) to your CSV.")
        if custom.empty or not custom[columns[0]].fillna("").astype(str).str.strip().any():
            raise ValueError("Your CSV needs non-empty customer comments.")
    return run_pipeline(custom_df=custom, replace_default=True, n_topics=5)

def summary(res):
    df = res["df"]
    st.header("What are customers telling us?")
    st.caption("Results across the active dataset. Open Feedback explorer to inspect individual comments.")
    a, b, c = st.columns(3)
    a.metric("Comments analysed", f"{len(df):,}")
    b.metric("Positive comments", f"{df.sentiment_label.eq('Positive').mean():.0%}")
    c.metric("Negative comments", f"{df.sentiment_label.eq('Negative').mean():.0%}")
    left, right = st.columns(2)
    with left:
        st.subheader("How customers feel")
        counts = df.sentiment_label.value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
        chart = px.bar(x=counts.index, y=counts.values, color=counts.index,
                       labels={"x": "Feeling", "y": "Comments"},
                       color_discrete_map={"Positive": "#18856b", "Neutral": "#68778d", "Negative": "#bf4955"})
        chart.update_layout(showlegend=False)
        st.plotly_chart(chart, use_container_width=True)
    with right:
        st.subheader("What customers talk about")
        counts = df.topic_label.value_counts().sort_values()
        chart = px.bar(x=counts.values, y=counts.index, orientation="h",
                       labels={"x": "Comments", "y": "Topic"}, color_discrete_sequence=["#3167ad"])
        st.plotly_chart(chart, use_container_width=True)
    st.subheader("What should the business do next?")
    st.caption("Suggested actions ranked using complaints, customer loss and estimated revenue risk.")
    for rec in res["recommendations"][:3]:
        with st.container(border=True):
            st.markdown(f"**{rec['rank']}. {rec['theme']}** · {rec['priority_tier']} priority")
            st.write(rec["action"])
            st.caption(f"Responsible team: {rec['owner']} · Negative feedback: {rec['negative_pct']:.1f}%")
            with st.expander("See supporting feedback"):
                st.write(rec["sample_quote"])
    with st.expander("Business measures explained"):
        st.write("Satisfaction is the customer rating out of 5. Customer loss is the percentage marked as having left. Revenue at risk is an estimate, not a prediction of actual losses.")
        a, b, c = st.columns(3)
        a.metric("Average satisfaction", f"{df.csat_score.mean():.1f} / 5")
        b.metric("Customer loss", f"{df.churned_flag.mean():.1%}")
        c.metric("Estimated revenue at risk", f"${df.revenue_at_risk_usd.sum():,.0f}")
        st.caption("Missing upload fields use defaults or imputed values. These measures are only meaningful with real customer ratings and commercial data.")

def feedback(res):
    st.header("Read customer feedback")
    st.write("Choose a feeling or topic, then read the matching comments.")
    df = res["df"]
    a, b = st.columns(2)
    feeling = a.selectbox("Feeling", ["All feelings", "Positive", "Neutral", "Negative"])
    topic = b.selectbox("Topic", ["All topics"] + sorted(df.topic_label.unique().tolist()))
    search = st.text_input("Search comments", placeholder="For example: billing or support")
    selected = df.copy()
    if feeling != "All feelings":
        selected = selected[selected.sentiment_label.eq(feeling)]
    if topic != "All topics":
        selected = selected[selected.topic_label.eq(topic)]
    if search:
        selected = selected[selected.cleaned_feedback.str.contains(search, case=False, regex=False, na=False)]
    display = selected[["cleaned_feedback", "sentiment_label", "topic_label", "channel"]].rename(columns={
        "cleaned_feedback": "Customer comment", "sentiment_label": "Feeling", "topic_label": "Topic", "channel": "Source"})
    st.caption(f"{len(display):,} of {len(df):,} comments")
    if display.empty:
        st.info("No matching comments. Choose All feelings / All topics or clear your search.")
    else:
        st.dataframe(display, hide_index=True, use_container_width=True)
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
        "Recommended actions",
    ]
    for rec in res["recommendations"]:
        lines.extend([f"{rec['rank']}. {rec['theme']} ({rec['priority_tier']})",
                      str(rec["action"]), f"Responsible team: {rec['owner']}", ""])
    lines.extend(["Limitations: Automated sentiment and topic estimates can be incorrect.",
                  "Sample data is synthetic. Missing commercial fields use defaults.",
                  "Revenue risk is a rule-based estimate, not a prediction."])
    return "\n".join(lines)


def main():
    st.title("Customer Voice")
    st.caption("Feedback analysis and business recommendations")
    with st.sidebar:
        st.header("Feedback data")
        source = st.radio("Data source", ["Upload CSV", "Sample data"])
        uploaded = None
        if source == "Upload CSV":
            uploaded = st.file_uploader("Upload feedback", type=["csv"])
            st.caption("Required: feedback_text column, with one English comment per row.")
            st.download_button("Download sample CSV",
                               (Path(__file__).parent / "data" / "sample_upload.csv").read_bytes(),
                               "sample_feedback.csv", "text/csv")
            with st.expander("CSV format"):
                st.write("In Excel, type feedback_text in cell A1. Below it, put one customer comment in each row. Save as CSV UTF-8 and upload the file.")
                st.caption("The sample has one column and 12 example comments. Replace the comments with your own.")
        else:
            st.caption("Synthetic data for demonstration.")
        run = st.button("Analyse feedback", type="primary",
                        disabled=source == "Upload CSV" and uploaded is None,
                        use_container_width=True)
        if run:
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
            st.download_button("Download report", report_text(res, st.session_state.dataset_name),
                               "customer_voice_report.txt", "text/plain", use_container_width=True)
            with st.expander("Analysis details"):
                st.write("Sentiment: VADER. Topics: NMF. Groups: K-Means. Actions: business rules.")
                st.caption("Model evaluation")
                st.json(res["model_metrics"])
                st.caption("Data quality")
                st.json(res["data_quality"])
    if "analysis" not in st.session_state:
        st.header("Find out what your customers need")
        st.write("Upload customer feedback to identify common complaints, inspect customer sentiment and prioritise improvements.")
        st.info("Upload a CSV in the sidebar, or choose Sample data, then click Analyse feedback.")
        st.subheader("Accepted CSV format")
        st.dataframe(pd.DataFrame({"feedback_text": [
            "The support team resolved my issue quickly.",
            "The app crashes when I try to pay.",
            "Please add an option to export reports.",
        ]}), hide_index=True, use_container_width=True)
        st.caption("Only this one column is needed. Download the sample CSV to get started.")
        return
    res = st.session_state.analysis
    active_bytes = uploaded.getvalue() if uploaded is not None else None
    if (source == "Upload CSV" and uploaded is None) or active_bytes != st.session_state.source_bytes:
        st.info("Showing the last analysed dataset. Click Analyse feedback to apply your new selection.")
    st.caption(f"Results for {st.session_state.dataset_name}")
    overview, comments, live = st.tabs(["Dashboard", "Feedback explorer", "Analyse a comment"])
    with overview:
        summary(res)
    with comments:
        feedback(res)
    with live:
        try_comment(res)

if __name__ == "__main__":
    main()
