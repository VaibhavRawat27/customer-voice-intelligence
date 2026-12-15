"""One-page executive summary for the active dashboard dataset."""
from datetime import date
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

COLORS = {"Positive": "#087F75", "Neutral": "#7791B7", "Negative": "#D24D50"}
INK, MUTED, BLUE = "#162A49", "#486080", "#2852C5"


def pdf_report(result, name):
    stream = BytesIO()
    page = Canvas(stream, pagesize=A4)
    page.setTitle("Customer Voice | Feedback report")
    page.setAuthor("Customer Voice")
    width, height = A4
    span = width - 88

    def text(y, value, size=11, color=INK, bold=False, x=44, limit=span):
        font = "Helvetica-Bold" if bold else "Helvetica"
        value = " ".join(str(value).split()).encode("cp1252", "replace").decode("cp1252")
        # Keep long uploaded names and quotes inside the page.
        if page.stringWidth(value, font, size) > limit:
            value = value[:200]
            while page.stringWidth(value + "...", font, size) > limit:
                value = value[:-1]
            value += "..."
        page.setFillColor(color)
        page.setFont(font, size)
        page.drawString(x, height - y, value)

    def bar(y, x, length, depth, color):
        page.setFillColor(color)
        page.rect(x, height - y - depth, length, depth, stroke=0, fill=1)

    df = result["df"]
    dq = result["data_quality"]
    text(48, "Customer Voice", 13, BLUE, True)
    text(48, date.today().strftime("%d %b %Y"), 10, MUTED, x=486)
    text(87, "Customer feedback report", 27, bold=True)
    text(110, name, 11, MUTED)
    counts = df.sentiment_label.value_counts()
    text(153, f"{len(df):,} comments analysed", 17, bold=True)
    start = 44
    for i, (label, color) in enumerate(COLORS.items()):
        count = counts.get(label, 0)
        share = count / len(df)
        bar(171, start, span * share, 10, color)
        start += span * share
        x = 44 + i * 171
        bar(201, x, 8, 8, color)
        text(209, f"{label}   {count:,}  ({share:.1%})", 10, x=x+14, limit=155)

    text(254, "Where to focus", 17, bold=True)
    text(275, "Topics ranked by negative comment count, with negative percentage breaking ties.", 10, MUTED)
    if not result["issues"]:
        text(315, "No comments were classified as negative. Review a sample to check the labels.")
    for index, issue in enumerate(result["issues"][:3]):
        y = 295 + 116 * index
        bar(y, 44, span, 1, "#DBE4F1")
        text(y+23, f"{index+1}.  {issue['topic']}", 13, BLUE, True)
        evidence = f"{issue['negative']:,} of {issue['total']:,} negative ({issue['share']:.1%})"
        if issue["rating"] is not None:
            evidence += f"     Average rating {issue['rating']:.1f}/5 across {issue['rating_count']:,} ratings"
        text(y+43, evidence, 10, MUTED)
        text(y+64, "“" + issue["example"] + "”", 11)
        text(y+86, f"{issue['team']}  /  {issue['action']}", 10, bold=True)

    bar(655, 44, span, 104, "#F1F5FC")
    text(680, "Analysis notes", 12, bold=True, x=58)
    text(701, f"Of {dq['raw_rows']:,} rows, {dq['empty_removed']:,} empty comments and {dq['duplicates_removed']:,} duplicate IDs were removed.", 10, x=58)
    metrics = result["model_metrics"]["sentiment"]
    evaluation = (f"VADER accuracy was {metrics['vader_accuracy']:.1%} on {metrics['test_rows']:,} held-out comments."
                  if metrics else "Insufficient labelled comments to measure sentiment accuracy.")
    text(721, evaluation, 10, x=58)
    text(741, "Check the original feedback before acting. Automated labels and topics can be wrong.", 10, x=58)
    text(798, "Customer Voice   /   Feedback analysis", 9, MUTED)
    text(798, "1 / 1", 9, MUTED, x=529)
    page.save()
    return stream.getvalue()
