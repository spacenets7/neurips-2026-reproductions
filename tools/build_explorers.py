"""Regenerate the four comparison explorers from the repository evidence."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPERS = ROOT / "papers"

TITLES = {
    "2603.16849": (
        "GIST kernel convergence", "Figure 3 · Inconclusive",
        "Projection error falls with width for the arc-cosine estimator. Our closest runs still exceed the paper’s 2–3% range at width 256.",
    ),
    "2610.03939": (
        "TreeWalker grouped inference", "Table 10 · Verified for correctness and the group-size trend",
        "Explore 16 matched LightGBM cases. Larger groups improved per-group speedup at every feature count on the local Windows host.",
    ),
    "2510.26401": (
        "Robust multi-output Gaussian processes", "Table 2 · Verified outlier advantage · Clean result inconclusive",
        "Compare test errors under clean and contaminated training. The robust model substantially reduced error in both contamination scenarios.",
    ),
    "2605.15470": (
        "Njord ocean temperature forecasts", "Table 11 · Verified under the pinned observation selector",
        "Compare the reproduced Njord surface-temperature errors with published values. Leads 1 and 3 use only the first initialization.",
    ),
}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(label, columns, rows, bars, note):
    if not rows or any(len(row) != len(columns) for row in rows):
        raise ValueError(f"Incomplete comparison for {label}")
    return {"label": label, "columns": columns, "rows": rows, "bars": bars, "note": note}


def gist(paper):
    groups = defaultdict(list)
    for row in records(paper / "lor/followup/errors_followup.csv"):
        groups[int(row["r"]), row["scope"], row["pipeline"], row["estimator"], row["projection"]].append(
            float(row["rel_frobenius_error"])
        )
    views = []
    columns = ["Preprocessing", "Estimator", "Gaussian error (%)", "Sparse error (%)"]
    for scope, label in (("full", "Full Cora"), ("lcc", "Largest component")):
        for width in (256, 64, 1024):
            values = []
            for pipeline, preparation in (("P0", "Paper reconstruction"), ("REPO", "Repository-style")):
                for estimator, scoring in (("relu", "ReLU features"), ("arccos", "Closed-form arc-cosine")):
                    samples = [groups[width, scope, pipeline, estimator, name] for name in ("gaussian", "sparse")]
                    if not all(len(sample) == 10 for sample in samples):
                        raise ValueError("Expected ten GIST seeds for each comparison")
                    values.append([preparation, scoring, *(round(100 * mean(sample), 2) for sample in samples)])
            note = "Means over ten Lor seeds. The largest-component view is a diagnostic."
            if width == 256:
                note += " The paper reports about 2–3% at this width."
            views.append(panel(f"{label} · width {width}", columns, values, [2, 3], note))
    return views


def treewalker(paper):
    source = records(paper / "outputs/table10.csv")
    columns = ["Group size", "Paper Arm (×)", "Paper Intel (×)", "Local Windows (×)"]
    return [
        panel(
            f"{k} varying feature{'s' if k != 1 else ''}", columns,
            [[int(row["G"]), *(round(float(row[key]), 2) for key in (
                "paper_arm_speedup", "paper_intel_speedup", "local_speedup"
            ))] for row in source if int(row["k"]) == k],
            [1, 2, 3],
            "Ratio of full-walk to grouped per-group latency. Local large-group timings were noisy. See the notes for the distributions and skipped drift check.",
        )
        for k in (1, 2, 4, 8)
    ]


def rmogp(paper):
    saved = json.loads((paper / "local/results/comparison.json").read_bytes())
    followup = json.loads((paper / "verification.json").read_bytes())
    comparisons = []
    for scenario, label in (("none", "Clean"), ("uniform", "Uniform outliers"), ("asymmetric", "Asymmetric outliers")):
        comparisons.append([label, *(round(saved[key][scenario][method]["mean"], 3)
            for key in ("paper_rmse", "local_rmse") for method in ("MOGP", "R-MOGP"))])
    return [
        panel("Default splits · seeds 0–9",
              ["Training data", "Paper MOGP", "Paper R-MOGP", "Local MOGP", "Local R-MOGP"],
              comparisons, [1, 2, 3, 4],
              "Pooled test RMSE across both standardized outputs. Lower is better."),
        panel("Fresh clean splits · seeds 10–39", ["Method", "Mean pooled test RMSE"],
              [["MOGP", round(followup["mogp_mean"], 5)], ["R-MOGP", round(followup["rmogp_mean"], 5)]],
              [1], "The paired mean gap was −0.00064 RMSE with an approximate 95% interval of −0.00702 to +0.00574."),
    ]


def njord(paper):
    source = records(paper / "vm-run/outputs/full/table11.csv")
    columns = ["Lead (days)", "Recomputed Njord (°C)", "Paper Njord (°C)", "Paper GLO12 (°C)", "Valid observations"]
    values = [[int(row["lead_day"]), round(float(row["reproduced_njord_c"]), 5),
               float(row["paper_njord_c"]), float(row["paper_glo12_c"]), int(row["valid_observations"])] for row in source]
    return [
        panel("All Table 11 leads", columns, values, [1, 2, 3],
              "The full evaluation processed 52 initializations. Leads 1 and 3 get observations only from January 3."),
        panel("First initialization only", columns, [row for row in values if row[0] in (1, 3)],
              [1, 2, 3], "Overlapping dates go to the earliest eligible forecast."),
        panel("52-initialization evaluation", columns, [row for row in values if row[0] >= 4],
              [1, 2, 3], "These leads use observations throughout the evaluation, at roughly one assigned day per lead per week."),
    ]


VIEWS = {"2603.16849": gist, "2610.03939": treewalker, "2510.26401": rmogp, "2605.15470": njord}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for regenerated explorers")
    args = parser.parse_args()
    template = (HERE / "submission_space.html").read_text(encoding="utf-8-sig")
    for paper_id, build_views in VIEWS.items():
        source = PAPERS / paper_id
        title, label, summary = TITLES[paper_id]
        space_url = f"https://huggingface.co/spaces/spacenets/{paper_id}"
        trace_url = f"https://huggingface.co/datasets/spacenets/{paper_id}-repro-trace"
        payload = json.dumps({"paper": paper_id, "views": build_views(source)}, ensure_ascii=False).replace("<", "\\u003c")
        replacements = {
            "__TITLE__": escape(title), "__LABEL__": escape(label), "__SUMMARY__": escape(summary),
            "__NOTES__": space_url + "/blob/main/README.md", "__PAPER__": f"https://arxiv.org/abs/{paper_id}",
            "__TRACE_LINK__": f'<a href="{trace_url}">Agent trace</a>',
            "__DATA__": payload,
        }
        page = template
        for placeholder, value in replacements.items():
            page = page.replace(placeholder, value)
        folder = args.output / paper_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "index.html").write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
