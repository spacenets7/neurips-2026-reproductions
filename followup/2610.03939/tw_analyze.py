"""Analyze independent TreeWalker Table 10 rounds with upstream's own speedup statistic.

Usage (run with the pinned repo's venv, from anywhere):
  python tw_analyze.py --repo <treewalker checkout> --runs tw-main-r1 ... --out <dir> [--label main]
Per round: treewalker_exp.results.speedups_one(run_dir, "local") filtered to treewalker_fullwalk (the same call as the
published reproduce.py). Across rounds: geometric mean and a 95% t interval on log speedup (df = rounds - 1).
Rules are fixed in PROTOCOL.md.
"""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
PAPER = {  # (k, G): (Arm, Intel) from the pinned reproduce.py's transcription of Table 10
    (k, g): v for k, row in {
        1: [(1.77, 1.96), (4.46, 5.16), (7.74, 11.79), (9.21, 15.15)],
        2: [(1.47, 1.60), (3.72, 4.16), (6.90, 10.00), (8.38, 12.82)],
        4: [(1.21, 1.29), (2.93, 3.21), (5.97, 8.01), (7.37, 10.32)],
        8: [(1.04, 1.08), (2.40, 2.57), (4.97, 6.17), (6.22, 8.12)]}.items()
    for g, v in zip((4, 16, 64, 128), row)}
KS, GS = (1, 2, 4, 8), (4, 16, 64, 128)


def ci_log(values):
    logs = [math.log(v) for v in values]
    n = len(logs)
    m = statistics.fmean(logs)
    sd = statistics.stdev(logs) if n > 1 else float("nan")
    h = T975.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else float("nan")
    return dict(n=n, geo_mean=math.exp(m), lo=math.exp(m - h), hi=math.exp(m + h), sd_log=sd,
                min=min(values), max=max(values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="main")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo / "experiments"))
    from treewalker_exp import results

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_round = []
    for rid in a.runs:
        df = results.rows(results.speedups_one(repo / "experiments/data/runs" / rid, "local"), "treewalker_fullwalk")
        for r in df.iter_rows(named=True):
            per_round.append(dict(round=rid, k=r["k"], G=r["G"], cell=r["cell"], speedup=r["speedup"], lo=r["lo"],
                                  hi=r["hi"], speedup_rw=r["speedup_rw"], lo_rw=r["lo_rw"], hi_rw=r["hi_rw"],
                                  fullwalk_latency_us=r["latency_us"], blocks=r["blocks"], rounds=r.get("rounds")))
    with open(out / f"{a.label}_per_round.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_round[0]))
        w.writeheader()
        w.writerows(per_round)

    S = {(r["round"], r["k"], r["G"]): r["speedup"] for r in per_round}
    RW = {(r["round"], r["k"], r["G"]): r["speedup_rw"] for r in per_round}
    rounds = a.runs
    cells = []
    for k in KS:
        for g in GS:
            c = ci_log([S[(rd, k, g)] for rd in rounds])
            rw = ci_log([RW[(rd, k, g)] for rd in rounds])
            cells.append(dict(k=k, G=g, **{f"speedup_{x}": v for x, v in c.items()},
                              rowweighted_geo_mean=rw["geo_mean"], rowweighted_lo=rw["lo"], rowweighted_hi=rw["hi"],
                              paper_arm=PAPER[(k, g)][0], paper_intel=PAPER[(k, g)][1],
                              ratio_to_paper_intel=c["geo_mean"] / PAPER[(k, g)][1],
                              ratio_to_paper_arm=c["geo_mean"] / PAPER[(k, g)][0]))
    gm = {(c["k"], c["G"]): c["speedup_geo_mean"] for c in cells}

    def paired(k1, g1, k2, g2):  # ratio S(k2,g2)/S(k1,g1), paired by round
        return ci_log([S[(rd, k2, g2)] / S[(rd, k1, g1)] for rd in rounds])

    trends = {"group_size": {}, "varying_features": {}}
    for k in KS:
        seq = [gm[(k, g)] for g in GS]
        p = paired(k, 4, k, 128)
        mono_rounds = sum(all(S[(rd, k, GS[i])] < S[(rd, k, GS[i + 1])] for i in range(3)) for rd in rounds)
        trends["group_size"][k] = dict(geo_means=seq, strictly_increasing=all(x < y for x, y in zip(seq, seq[1:])),
                                       ratio_G128_over_G4=p, ci_above_1=p["lo"] > 1, rounds_monotone=mono_rounds,
                                       rises=all(x < y for x, y in zip(seq, seq[1:])) and p["lo"] > 1)
    for g in GS:
        seq = [gm[(k, g)] for k in KS]
        p = paired(1, g, 8, g)
        steps = [paired(KS[i], g, KS[i + 1], g) for i in range(3)]
        mono_rounds = sum(all(S[(rd, KS[i], g)] > S[(rd, KS[i + 1], g)] for i in range(3)) for rd in rounds)
        trends["varying_features"][g] = dict(
            geo_means=seq, strictly_decreasing=all(x > y for x, y in zip(seq, seq[1:])),
            ratio_k8_over_k1=p, ci_below_1=p["hi"] < 1, rounds_monotone=mono_rounds,
            adjacent_step_ratios=steps,
            significant_reversals=[f"k{KS[i]}->k{KS[i+1]}" for i, s in enumerate(steps) if s["lo"] > 1],
            declines=all(x > y for x, y in zip(seq, seq[1:])) and p["hi"] < 1)
    # Anomaly rule (PROTOCOL.md): large cells (G >= 64) with sd_log > 0.25, or a significant adjacent-k reversal.
    anomalies = []
    for c in cells:
        if c["G"] >= 64 and c["speedup_sd_log"] > 0.25:
            anomalies.append(dict(k=c["k"], G=c["G"], reason=f"sd_log {c['speedup_sd_log']:.3f} > 0.25"))
    for g in (64, 128):
        for i, s in enumerate(trends["varying_features"][g]["adjacent_step_ratios"]):
            if s["lo"] > 1:
                anomalies.append(dict(k=KS[i + 1], G=g, reason=f"speedup rises from k={KS[i]} to k={KS[i+1]}, "
                                      f"paired ratio CI [{s['lo']:.3f}, {s['hi']:.3f}] > 1"))
    summary = dict(label=a.label, rounds=rounds, cells=cells, trends=trends, anomalies=anomalies,
                   group_size_rises_for_all_k=all(v["rises"] for v in trends["group_size"].values()),
                   declines_with_k_for_all_G=all(v["declines"] for v in trends["varying_features"].values()))
    (out / f"{a.label}_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    with open(out / f"{a.label}_cells.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0]))
        w.writeheader()
        w.writerows(cells)
    print(f"{'k':>2} {'G':>4} {'speedup (95% CI over rounds)':>32} {'row-wtd':>8} {'Arm':>6} {'Intel':>6}")
    for c in cells:
        print(f"{c['k']:>2} {c['G']:>4} {c['speedup_geo_mean']:>9.3f} [{c['speedup_lo']:.3f}, {c['speedup_hi']:.3f}]"
              f"{'':>4} {c['rowweighted_geo_mean']:>8.3f} {c['paper_arm']:>6} {c['paper_intel']:>6}")
    print("group size rises (all k):", summary["group_size_rises_for_all_k"],
          {k: v["rises"] for k, v in trends["group_size"].items()})
    print("declines with k (all G):", summary["declines_with_k_for_all_G"],
          {g: (v["declines"], v["significant_reversals"]) for g, v in trends["varying_features"].items()})
    print("anomalies:", anomalies)


if __name__ == "__main__":
    main()
