"""Pilot parity: earliest-init replay (overlap_scorer.py --policy earliest) vs saved published checkpoints.

Pre-stated tolerance (written before the pilot results were inspected):
  * counts: exact equality for every (date batch, depth_bin, lead_day) cell, and the same set of cells;
  * squared_error_sum: relative difference <= 1e-9 (or absolute <= 1e-9 for zero sums).
The published checkpoints aggregate 4-day observation batches starting 2024-01-03. Under the earliest
policy the four dates in one batch have four distinct leads, so each (batch, lead) cell is exactly one
(observation date, initialization) cell; the script asserts that before comparing.

Compared against: vm-run/outputs/pilot-2/batches (2 inits, all 5 batches) and vm-run/outputs/full/batches
(52 inits; batches 20240103-20240106 .. 20240115-20240118, the ones that need only the first two inits).
Writes results/pilot/parity.json, results/pilot/mapping_earliest.csv.
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1] / "papers" / "2605.15470" / "vm-run" / "outputs"
RTOL = 1e-9


def load_cells(root, policy):
    rows, mapping = [], []
    for path in sorted((root / "cells" / policy).glob("*.json")):
        d = json.loads(path.read_text())
        mapping.append({"obs_date": d["obs_date"], "init": d["init"], "lead": d["lead"],
                        "lead_day_index": d["lead_day_index"], "selected_observations": d["selected_observations"],
                        "valid_0_5m": sum(r["count"] for r in d["records"] if r["depth_bin"] == "0-5m"),
                        "valid_all_bins": sum(r["count"] for r in d["records"])})
        for r in d["records"]:
            rows.append({"obs_date": d["obs_date"], "init": d["init"], **r})
    return pd.DataFrame(rows), pd.DataFrame(mapping)


def batch_label(date, start="2024-01-03", size=4):
    offset = (pd.Timestamp(date) - pd.Timestamp(start)).days // size
    first = pd.Timestamp(start) + pd.Timedelta(days=offset * size)
    return first.strftime("%Y%m%d"), offset


def compare(mine, published_dir, batches):
    report = []
    ok = True
    for label in batches:
        pub = pd.DataFrame(json.loads((published_dir / f"{label}.json").read_text()))
        sub = mine[mine["batch"] == label.split("-")[0]]
        if sub.groupby(["depth_bin", "lead_day"])["obs_date"].nunique().max() > 1:
            raise AssertionError(f"{label}: a lead has >1 observation date in a batch")
        m = sub.groupby(["depth_bin", "lead_day"], as_index=False)[["count", "squared_error_sum"]].sum()
        j = pub.merge(m, on=["depth_bin", "lead_day"], how="outer", suffixes=("_pub", "_mine"), indicator=True)
        same_cells = bool((j["_merge"] == "both").all())
        counts_equal = same_cells and bool((j["count_pub"] == j["count_mine"]).all())
        rel = ((j["squared_error_sum_mine"] - j["squared_error_sum_pub"]).abs()
               / j["squared_error_sum_pub"].abs().clip(lower=1e-300))
        max_rel = float(rel.max()) if same_cells else float("nan")
        passed = same_cells and counts_equal and max_rel <= RTOL
        ok &= passed
        report.append({"batch": label, "cells": int(len(j)), "same_cells": same_cells,
                       "counts_equal": counts_equal, "max_rel_sse_diff": max_rel,
                       "count_total_pub": int(pub["count"].sum()), "count_total_mine": int(m["count"].sum()),
                       "passed": passed})
    return ok, report


def main():
    root = HERE / "results" / "pilot"
    mine, mapping = load_cells(root, "earliest")
    mine["batch"] = [batch_label(d)[0] for d in mine["obs_date"]]
    mapping.sort_values(["obs_date", "init"]).to_csv(root / "mapping_earliest.csv", index=False)
    p2 = ["20240103-20240106", "20240107-20240110", "20240111-20240114", "20240115-20240118", "20240119-20240120"]
    full = p2[:4]
    ok2, rep2 = compare(mine, PUB / "pilot-2" / "batches", p2)
    okf, repf = compare(mine, PUB / "full" / "batches", full)
    out = {"tolerance": {"counts": "exact", "squared_error_sum_rtol": RTOL},
           "pilot2_passed": ok2, "full_prefix_passed": okf, "pilot2": rep2, "full_prefix": repf}
    (root / "parity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(mapping.to_string(index=False))
    sys.exit(0 if ok2 and okf else 1)


if __name__ == "__main__":
    main()
