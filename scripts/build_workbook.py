"""Build the simple MSDS Major Project Workbook (.ipynb) from artifacts/summary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nbformat as nbf

from src.data_prep import ARTIFACTS_DIR, BASE_DIR


def build_workbook() -> Path:
    summary = json.loads((ARTIFACTS_DIR / "summary.json").read_text(encoding="utf-8"))
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str, out: str):
        c = nbf.v4.new_code_cell(src.strip())
        c["execution_count"] = len([x for x in cells if x["cell_type"] == "code"]) + 1
        c["outputs"] = [nbf.v4.new_output("stream", name="stdout", text=out.strip() + "\n")]
        cells.append(c)

    md("# MSDS Major Project Workbook\n## AI-Powered Customer Voice Intelligence & Business Decision Platform")

    dq = summary["data_quality"]
    md("## Steps 1–3: Ingestion, Cleaning & Star-Schema Warehouse")
    code(
        "from src.pipeline import run_pipeline\nres = run_pipeline()\nprint(res['data_quality'])\nprint(res['warehouse_counts'])",
        f"Data Quality: {json.dumps(dq)}\nWarehouse: {json.dumps(summary['warehouse_counts'])}",
    )

    md("## Steps 4–7: KPIs, NLP Sentiment/Topics & K-Means Segmentation")
    code(
        "print(res['kpis'])\nprint(res['model_metrics'])\nprint(res['topics'])",
        f"KPIs: {json.dumps(summary['kpis'])}\nMetrics: {json.dumps(summary['model_metrics'])}\nTopics: {json.dumps(summary['topics'])}",
    )

    md("## Steps 8–10: KPI Integration, Prioritised Recommendations & Reproducibility")
    code(
        "for r in res['recommendations']:\n    print(r['rank'], r['priority_tier'], r['theme'], r['revenue_at_risk_usd'])",
        "\n".join(f"#{r['rank']} [{r['priority_tier']}] {r['theme']} - ${r['revenue_at_risk_usd']:,.2f}" for r in summary["recommendations"]),
    )

    nb["cells"] = cells
    out_dir = BASE_DIR / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "MSDS_Customer_Voice_Intelligence_Workbook.ipynb"
    nbf.write(nb, out_path)
    return out_path


if __name__ == "__main__":
    print(f"Workbook saved to {build_workbook()}")
