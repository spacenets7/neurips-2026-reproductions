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
FOLLOWUP = ROOT / "followup"
REPO_BLOB_MAIN = "https://github.com/spacenets7/neurips-2026-reproductions/blob/main/followup"

TITLES = {
    "2603.16849": (
        "GIST kernel convergence",
        "Figure 3 · Inconclusive",
        "The exact Cora scoring protocol remains unresolved. The follow-up shows that the released sparse sampler gives different attention weights for two query pairs with identical Gram matrices.",
    ),
    "2610.03939": (
        "TreeWalker grouped inference",
        "Table 10 · Correctness and both trends verified on quiet Linux",
        "All 16 workloads passed the correctness oracle in five rounds. The grouped kernel ran 1.31×–21.50× faster, with larger gains at larger group sizes and smaller gains as more features varied.",
    ),
    "2510.26401": (
        "Robust multi-output Gaussian processes",
        "Table 2 · Outlier advantage reproduced",
        "R-MOGP won every fresh split in both outlier scenarios. Clean-data mean RMSE was equivalent within ±0.01 on those splits. The exact clean Table 2 figures remain inconclusive.",
    ),
    "2605.15470": (
        "Njord ocean temperature forecasts",
        "Table 11 · Verified under the pinned selector",
        "The published lead-1 and lead-3 scores match one January initialization. Across 52 initializations, those errors were higher, and Njord still led GLO12 on matched observations.",
    ),
}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(label, columns, rows, bars, note):
    if not rows or any(len(row) != len(columns) for row in rows):
        raise ValueError(f"Incomplete comparison for {label}")
    return {"label": label, "columns": columns, "rows": rows, "bars": bars, "note": note}


def gist(paper, followup):
    _ = followup
    groups = defaultdict(list)
    for row in records(paper / "lor/followup/errors_followup.csv"):
        groups[int(row["r"]), row["scope"], row["pipeline"], row["estimator"], row["projection"]].append(
            float(row["rel_frobenius_error"])
        )
    views = [
        panel(
            "Equal-Gram query test",
            ["Projection", "Coordinate pair", "Rotated pair"],
            [
                ["Released sparse", "1/23 ≈ 0.04348", "5/16 = 0.31250"],
                ["Gaussian", "1/(π + 1) ≈ 0.24145", "1/(π + 1) ≈ 0.24145"],
            ],
            [],
            "The values are population cross weights before the implementation’s denominator epsilon. The two query pairs have the same Gram matrix. Figure 3 remains inconclusive.",
        )
    ]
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


def treewalker(paper, followup):
    linux_rows = [
        [
            int(row["k"]),
            int(row["G"]),
            round(float(row["speedup_geo_mean"]), 3),
            f"{float(row['speedup_lo']):.3f}–{float(row['speedup_hi']):.3f}",
        ]
        for row in records(followup / "main/main_cells.csv")
    ]
    views = [
        panel(
            "Quiet Linux benchmark",
            ["Varying features", "Group size", "Speedup (×)", "95% interval (×)"],
            linux_rows,
            [2],
            "Geometric mean over five quiet Linux rounds, using Table 10’s per-group latency statistic. Every cell passed the correctness oracle in every round.",
        )
    ]
    source = records(paper / "outputs/table10.csv")
    columns = ["Group size", "Paper Arm (×)", "Paper Intel (×)", "Local Windows (×)"]
    views.extend(
        panel(
            f"{k} varying feature{'s' if k != 1 else ''}",
            columns,
            [
                [
                    int(row["G"]),
                    *(round(float(row[key]), 2) for key in ("paper_arm_speedup", "paper_intel_speedup", "local_speedup")),
                ]
                for row in source
                if int(row["k"]) == k
            ],
            [1, 2, 3],
            "Ratio of full-walk to grouped per-group latency. Local large-group timings were noisy. See the notes for the distributions and skipped drift check.",
        )
        for k in (1, 2, 4, 8)
    )
    return views


def rmogp(paper, followup):
    scenarios = json.loads((followup / "out/summary/summary.json").read_bytes())["scenarios"]
    fresh_rows = []
    for key, label in (("none", "Clean"), ("uniform", "Uniform outliers"), ("asymmetric", "Asymmetric outliers")):
        scenario = scenarios[key]
        means = scenario["mean_rmse"]
        fresh_rows.append([label, round(means["MOGP"], 4), round(means["R-MOGP"], 4), round(scenario["primary"]["mean_gap"], 4)])

    saved = json.loads((paper / "local/results/comparison.json").read_bytes())
    clean_10_39 = json.loads((paper / "verification.json").read_bytes())
    comparisons = [
        [
            label,
            *(round(saved[key][scenario][method]["mean"], 3) for key in ("paper_rmse", "local_rmse") for method in ("MOGP", "R-MOGP")),
        ]
        for scenario, label in (("none", "Clean"), ("uniform", "Uniform outliers"), ("asymmetric", "Asymmetric outliers"))
    ]
    return [
        panel(
            "Fresh splits 40–69",
            ["Scenario", "MOGP RMSE", "R-MOGP RMSE", "Paired gap"],
            fresh_rows,
            [1, 2],
            "Thirty paired splits per scenario. Negative gaps favor R-MOGP. On clean data, the 90% paired interval was [−0.0083, +0.0071], within the ±0.01 equivalence margin.",
        ),
        panel(
            "Default splits · seeds 0–9",
            ["Training data", "Paper MOGP", "Paper R-MOGP", "Local MOGP", "Local R-MOGP"],
            comparisons,
            [1, 2, 3, 4],
            "Pooled test RMSE across both standardized outputs. Lower is better.",
        ),
        panel(
            "Fresh clean splits · seeds 10–39",
            ["Method", "Mean pooled test RMSE"],
            [["MOGP", round(clean_10_39["mogp_mean"], 5)], ["R-MOGP", round(clean_10_39["rmogp_mean"], 5)]],
            [1],
            "The paired mean gap was −0.00064 RMSE with an approximate 95% interval of −0.00702 to +0.00574.",
        ),
    ]


def njord(paper, followup):
    summary = json.loads((followup / "results/main/summary_0-5m.json").read_bytes())
    followup_rows = [
        [
            int(lead),
            summary["leads"][lead]["paper_njord"],
            round(row["rmse_njord"], 4),
            round(row["rmse_glo12"], 4),
            int(row["matched_obs"]),
        ]
        for lead, row in summary["glo12_matched_glo12_value"].items()
    ]
    source = records(paper / "vm-run/outputs/full/table11.csv")
    columns = ["Lead (days)", "Recomputed Njord (°C)", "Paper Njord (°C)", "Paper GLO12 (°C)", "Valid observations"]
    values = [
        [
            int(row["lead_day"]),
            round(float(row["reproduced_njord_c"]), 5),
            float(row["paper_njord_c"]),
            float(row["paper_glo12_c"]),
            int(row["valid_observations"]),
        ]
        for row in source
    ]
    return [
        panel(
            "Leads 1 and 3 across all 52 initializations",
            ["Lead (days)", "Paper Njord (°C)", "52-week Njord (°C)", "52-week GLO12 (°C)", "Matched observations"],
            followup_rows,
            [1, 2, 3],
            "The published Njord values match the January 3 initialization. The 52-week values use the same valid observations for both models.",
        ),
        panel(
            "All Table 11 leads",
            columns,
            values,
            [1, 2, 3],
            "The full evaluation processed 52 initializations. Leads 1 and 3 get observations only from January 3.",
        ),
        panel(
            "First initialization only",
            columns,
            [row for row in values if row[0] in (1, 3)],
            [1, 2, 3],
            "Overlapping dates go to the earliest eligible forecast.",
        ),
        panel(
            "52-initialization evaluation",
            columns,
            [row for row in values if row[0] >= 4],
            [1, 2, 3],
            "These leads use observations throughout the evaluation, at roughly one assigned day per lead per week.",
        ),
    ]


VIEWS = {"2603.16849": gist, "2610.03939": treewalker, "2510.26401": rmogp, "2605.15470": njord}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for regenerated explorers")
    args = parser.parse_args()
    template = (HERE / "submission_space.html").read_text(encoding="utf-8-sig")
    for paper_id, build_views in VIEWS.items():
        source = PAPERS / paper_id
        followup_dir = FOLLOWUP / paper_id
        title, label, summary = TITLES[paper_id]
        space_url = f"https://huggingface.co/spaces/spacenets/{paper_id}"
        trace_url = f"https://huggingface.co/datasets/spacenets/{paper_id}-repro-trace"
        followup_url = f"{REPO_BLOB_MAIN}/{paper_id}/README.md"
        payload = json.dumps(
            {"paper": paper_id, "views": build_views(source, followup_dir)},
            ensure_ascii=False,
            separators=(",", ":"),
        ).replace("<", "\\u003c")
        replacements = {
            "__TITLE__": escape(title),
            "__LABEL__": escape(label),
            "__SUMMARY__": escape(summary),
            "__NOTES__": space_url + "/blob/main/README.md",
            "__PAPER__": f"https://arxiv.org/abs/{paper_id}",
            "__TRACE_LINK__": f'<a href="{trace_url}">Agent trace</a>',
            "__DATA__": payload,
        }
        page = template
        for placeholder, value in replacements.items():
            page = page.replace(placeholder, value)
        page = page.replace(
            '  <nav aria-label="Paper and evidence">',
            f'  <nav aria-label="Paper and evidence">\n    <a href="{followup_url}">Full follow-up evidence</a>',
            1,
        )
        folder = args.output / paper_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "index.html").write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
