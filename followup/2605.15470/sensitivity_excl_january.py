"""Descriptive sensitivity check (POST HOC, not part of the frozen PROTOCOL.md): Njord short-lead RMSE excluding
January 2024 observation dates.

Motivation: valid 0-5 m observations per day fall from about 3,500-4,200 in January to about 1,000-1,500 afterwards,
and the published Table 11 lead-1/lead-3 values come from one January week. This asks how much January drives the
52-initialization aggregate. It does not replace the primary result in results/main/summary_0-5m.json.

Rule: drop every (init, lead) cell whose observation date falls in January 2024 (lead 1: Jan 4, 11, 18, 25;
lead 3: Jan 6, 13, 20, 27). The 2024-01-31 init is kept (its lead 1/3 observations are in February).
Uncertainty: same bootstrap as analyze.py (seed, 10,000 replicates, circular blocks of 4 weeks, percentile 95%),
applied to the remaining weeks. Inputs are the saved tables only; no data is re-scored.

Usage: python sensitivity_excl_january.py   (writes results/sensitivity_excl_january/)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import BLOCK, B, SEED, boot_indices

HERE = Path(__file__).resolve().parent
MAIN = HERE / "results" / "main"
OUT = HERE / "results" / "sensitivity_excl_january"


def rmse_block(sse, cnt, rng):
    idx = boot_indices(len(sse), rng, "block")
    reps = np.sqrt(sse[idx].sum(1) / cnt[idx].sum(1))
    return float(np.sqrt(sse.sum() / cnt.sum())), np.percentile(reps, [2.5, 97.5]).tolist()


def delta_block(sn, sg, n, rng):
    idx = boot_indices(len(n), rng, "block")
    d = np.sqrt(sg[idx].sum(1) / n[idx].sum(1)) - np.sqrt(sn[idx].sum(1) / n[idx].sum(1))
    return np.percentile(d, [2.5, 97.5]).tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cells = pd.read_csv(MAIN / "per_init_0-5m.csv")
    glo = pd.read_csv(MAIN / "glo12_matched_per_init_glo12_value.csv")
    glo = glo.merge(cells[["init", "lead", "obs_date"]], on=["init", "lead"], how="left", validate="one_to_one")
    assert glo["obs_date"].notna().all()
    cells["month"] = cells["obs_date"].str[:7]
    glo["month"] = glo["obs_date"].str[:7]

    monthly = (cells.groupby(["lead", "month"])
               .agg(cells=("count", "size"), valid_obs=("count", "sum"), sse=("squared_error_sum", "sum"))
               .reset_index())
    monthly["rmse"] = np.sqrt(monthly["sse"] / monthly["valid_obs"])
    monthly["valid_obs_per_cell"] = monthly["valid_obs"] / monthly["cells"]
    monthly.to_csv(OUT / "monthly_0-5m.csv", index=False)

    summary = {"status": "descriptive post-hoc sensitivity; not pre-registered; does not replace the primary result",
               "rule": "exclude observation dates in 2024-01", "seed": SEED, "bootstrap_reps": B,
               "block_length": BLOCK, "leads": {}}
    for lead in (1, 3):
        res = {}
        for name, keep in (("all_52", lambda m: m == m), ("excl_january", lambda m: m != "2024-01"),
                           ("january_only", lambda m: m == "2024-01")):
            c = cells[(cells["lead"] == lead) & keep(cells["month"])].sort_values("init")
            r, ci = rmse_block(c["squared_error_sum"].to_numpy(), c["count"].to_numpy(float), rng)
            g = glo[(glo["lead"] == lead) & keep(glo["month"]) & (glo["matched"] > 0)].sort_values("init")
            n, sn, sg = g["matched"].to_numpy(float), g["sse_njord"].to_numpy(), g["sse_glo12"].to_numpy()
            rn, rg = float(np.sqrt(sn.sum() / n.sum())), float(np.sqrt(sg.sum() / n.sum()))
            entry = {"n_inits": int(len(c)), "obs_dates": sorted(c["obs_date"])[0] + " .. " + sorted(c["obs_date"])[-1],
                     "valid_obs": int(c["count"].sum()), "njord_rmse": r,
                     "glo12_matched": {"matched_obs": int(n.sum()), "rmse_njord": rn, "rmse_glo12": rg,
                                       "delta_glo12_minus_njord": rg - rn,
                                       "weeks_njord_lower": int((sn / n < sg / n).sum()), "weeks": int(len(g))}}
            if name != "january_only":  # 4 weeks is too few for a block bootstrap; report point values only
                entry["njord_rmse_ci95_block"] = ci
                entry["glo12_matched"]["delta_ci95_block"] = delta_block(sn, sg, n, rng)
            res[name] = entry
        summary["leads"][lead] = res
    (OUT / "summary_0-5m.json").write_text(json.dumps(summary, indent=1))
    for lead, res in summary["leads"].items():
        for name, e in res.items():
            gm = e["glo12_matched"]
            print(f"lead {lead} {name:13s} inits={e['n_inits']:2d} obs={e['valid_obs']:6d} "
                  f"njord={e['njord_rmse']:.3f} {e.get('njord_rmse_ci95_block', '')} "
                  f"GLO12-Njord={gm['delta_glo12_minus_njord']:+.4f} {gm.get('delta_ci95_block', '')} "
                  f"njord lower {gm['weeks_njord_lower']}/{gm['weeks']}")


if __name__ == "__main__":
    main()
