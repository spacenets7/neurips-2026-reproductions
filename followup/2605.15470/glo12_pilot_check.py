"""GLO12 pipeline check: earliest-policy GLO12 0-5 m RMSE per pilot cell, on GLO12's own valid rows (as OceanBench
scores a challenger) and on rows matched with Njord. Leads 1 and 3 of the 2024-01-03 init are the whole Table 11
lead-1/lead-3 GLO12 sample under the earliest selector, so they can be compared to the paper (0.491, 0.570).
Usage: python glo12_pilot_check.py <glo12 rows dir> <out csv>
"""

import glob
import sys

import numpy as np
import pandas as pd


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean())) if len(a) else float("nan")


rows = []
for f in sorted(glob.glob(f"{sys.argv[1]}/*.csv.gz")):
    d = pd.read_csv(f)
    g = d.dropna(subset=["glo12_value"])
    m = d.dropna(subset=["glo12_value", "njord_value"])
    s = d.dropna(subset=["glo12_value_shift1"])
    rows.append({"obs_date": str(d["time"].iloc[0])[:10], "init": str(d["first_day"].iloc[0])[:10],
                 "lead": int(d["lead_day"].iloc[0]) + 1,
                 "glo12_own_n": len(g), "glo12_own_rmse": rmse(g.glo12_value, g.observation_value),
                 "matched_n": len(m), "matched_njord_rmse": rmse(m.njord_value, m.observation_value),
                 "matched_glo12_rmse": rmse(m.glo12_value, m.observation_value),
                 "glo12_shift1_own_rmse": rmse(s.glo12_value_shift1, s.observation_value)})
out = pd.DataFrame(rows)
paper = {1: 0.491, 3: 0.570}
out["paper_glo12"] = [paper.get(l) if i == "2024-01-03" else None for i, l in zip(out.init, out.lead)]
out.to_csv(sys.argv[2], index=False)
print(out.to_string(index=False))
