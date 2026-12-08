"""Aggregate overlap-aware cells: per-initialization SSE/counts, aggregate RMSE, uncertainty across weeks,
coverage comparison and (if available) matched GLO12 comparison. See PROTOCOL.md for the frozen rules.

Usage: python analyze.py --run results/main [--glo12-dir <dir with glo12 rows>] [--depth-bin 0-5m]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PUB_FULL = HERE.parents[1] / "papers" / "2605.15470" / "vm-run" / "outputs" / "full"
SEED = 260515470
B = 10000
BLOCK = 4
PAPER_NJORD = {1: 0.470, 3: 0.519, 5: 0.844, 7: 0.836, 10: 0.912}
PAPER_GLO12 = {1: 0.491, 3: 0.570, 5: 0.865, 7: 0.881, 10: 0.961}


def load(run, policy):
    rows = []
    for path in sorted((run / "cells" / policy).glob("*.json")):
        d = json.loads(path.read_text())
        for r in d["records"]:
            rows.append({"obs_date": d["obs_date"], "init": d["init"], "lead": d["lead"],
                         "selected_observations": d["selected_observations"], **r})
    return pd.DataFrame(rows)


def boot_indices(n, rng, kind):
    if kind == "iid":
        return rng.integers(0, n, size=(B, n))
    starts = rng.integers(0, n, size=(B, int(np.ceil(n / BLOCK))))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % n  # circular moving blocks
    return idx.reshape(B, -1)[:, :n]


def ratio_ci(sse, cnt, kind, rng):
    idx = boot_indices(len(sse), rng, kind)
    reps = np.sqrt(sse[idx].sum(1) / cnt[idx].sum(1))
    return np.percentile(reps, [2.5, 97.5]).tolist(), float(reps.std(ddof=1))


def summarize_lead(cells, lead, rng):
    sub = cells[cells["lead"] == lead].sort_values("init")
    sse, cnt = sub["squared_error_sum"].to_numpy(), sub["count"].to_numpy().astype(float)
    weekly = np.sqrt(sse / cnt)
    ci_iid, se_iid = ratio_ci(sse, cnt, "iid", rng)
    ci_blk, se_blk = ratio_ci(sse, cnt, "block", rng)
    first = sub.iloc[0]
    rank = int((weekly < weekly[0]).sum()) + 1
    return {
        "lead": lead, "n_inits": int(len(sub)), "n_obs": int(cnt.sum()),
        "rmse": float(np.sqrt(sse.sum() / cnt.sum())),
        "ci95_iid_bootstrap_over_inits": ci_iid, "se_iid": se_iid,
        f"ci95_circular_block{BLOCK}_bootstrap": ci_blk, "se_block": se_blk,
        "weekly_rmse_median": float(np.median(weekly)),
        "weekly_rmse_iqr": np.percentile(weekly, [25, 75]).tolist(),
        "weekly_rmse_min_max": [float(weekly.min()), float(weekly.max())],
        "first_init": first["init"], "first_init_rmse": float(weekly[0]), "first_init_count": int(cnt[0]),
        "first_init_rank_among_weeks_low_is_best": rank,
        "paper_njord": PAPER_NJORD.get(lead), "paper_glo12": PAPER_GLO12.get(lead),
    }


def glo12_compare(glo_dir, leads, rng, column):
    out = {}
    per_init = []
    for path in sorted(glo_dir.glob("*.csv.gz")):
        f = pd.read_csv(path)
        if f.empty:
            continue
        lead = int(f["lead_day"].iloc[0]) + 1
        m = f.dropna(subset=["observation_value", "njord_value", column])
        per_init.append({"file": path.name, "init": str(f["first_day"].iloc[0])[:10], "lead": lead,
                         "n_rows": len(f), "njord_valid": int(f["njord_value"].notna().sum()),
                         "glo12_valid": int(f[column].notna().sum()), "matched": len(m),
                         "sse_njord": float(((m["njord_value"] - m["observation_value"]) ** 2).sum()),
                         "sse_glo12": float(((m[column] - m["observation_value"]) ** 2).sum())})
    table = pd.DataFrame(per_init)
    if table.empty:
        return {}, table
    for lead in leads:
        sub = table[(table["lead"] == lead) & (table["matched"] > 0)].sort_values("init")
        if sub.empty:
            continue
        n = sub["matched"].to_numpy(float)
        sn, sg = sub["sse_njord"].to_numpy(), sub["sse_glo12"].to_numpy()
        res = {"n_inits": int(len(sub)), "matched_obs": int(n.sum()),
               "rmse_njord": float(np.sqrt(sn.sum() / n.sum())), "rmse_glo12": float(np.sqrt(sg.sum() / n.sum()))}
        res["delta_glo12_minus_njord"] = res["rmse_glo12"] - res["rmse_njord"]
        for kind in ("iid", "block"):
            idx = boot_indices(len(sub), rng, kind)
            d = np.sqrt(sg[idx].sum(1) / n[idx].sum(1)) - np.sqrt(sn[idx].sum(1) / n[idx].sum(1))
            res[f"delta_ci95_{kind}"] = np.percentile(d, [2.5, 97.5]).tolist()
        res["weeks_njord_lower"] = int((sn / n < sg / n).sum())
        lo, hi = res[f"delta_ci95_block"]
        res["verdict_block_ci"] = "Njord lower" if lo > 0 else ("GLO12 lower" if hi < 0 else "inconclusive")
        out[lead] = res
    return out, table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--glo12-dir", type=Path, default=None)
    p.add_argument("--depth-bin", default="0-5m")
    p.add_argument("--leads", type=int, nargs="+", default=[1, 3])
    args = p.parse_args()
    rng = np.random.default_rng(SEED)
    cells = load(args.run, "all")
    cells_bin = cells[cells["depth_bin"] == args.depth_bin]
    per_init = cells_bin[["init", "obs_date", "lead", "selected_observations", "count", "squared_error_sum"]] \
        .sort_values(["lead", "init"]).reset_index(drop=True)
    per_init["rmse"] = np.sqrt(per_init["squared_error_sum"] / per_init["count"])
    per_init.to_csv(args.run / f"per_init_{args.depth_bin}.csv", index=False)
    # all depth bins too (raw)
    cells.sort_values(["lead", "init", "depth_bin"]).to_csv(args.run / "cells_all_bins.csv", index=False)
    summary = {"depth_bin": args.depth_bin, "seed": SEED, "bootstrap_reps": B, "block_length": BLOCK, "leads": {}}
    pub = pd.read_csv(PUB_FULL / "class4_temperature_counts.csv")
    pub = pub[pub["depth_bin"] == args.depth_bin].set_index("lead_day")
    for lead in args.leads:
        s = summarize_lead(cells_bin, lead, rng)
        s["original_policy"] = {"n_inits": 1, "obs_dates": 1, "n_obs": int(pub.loc[lead - 1, "count"]),
                                "rmse": float(np.sqrt(pub.loc[lead - 1, "squared_error_sum"] / pub.loc[lead - 1, "count"]))}
        s["coverage_ratio_obs"] = s["n_obs"] / s["original_policy"]["n_obs"]
        summary["leads"][lead] = s
    if args.glo12_dir is not None:
        for column in ("glo12_value", "glo12_value_shift1"):
            res, table = glo12_compare(args.glo12_dir, args.leads, rng, column)
            summary[f"glo12_matched_{column}"] = res
            table.to_csv(args.run / f"glo12_matched_per_init_{column}.csv", index=False)
    (args.run / f"summary_{args.depth_bin}.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
