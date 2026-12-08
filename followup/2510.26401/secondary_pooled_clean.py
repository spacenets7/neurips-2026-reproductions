"""SECONDARY (descriptive, PROTOCOL.md): clean paired gap pooling published splits 10-39 (read-only CSV)
with this study's 40-69. Does not replace the primary 40-69 result. Thread settings differed between runs.

Usage: python secondary_pooled_clean.py ../../papers/2510.26401/lor/out/sweep_10_39.csv out/main/main_40_69.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

parts = []
for p in sys.argv[1:]:
    d = pd.read_csv(p, float_precision="round_trip")
    d = d[(d.scenario == "none") & (d.tol_setting == "repo")]
    w = d.pivot(index="split", columns="method", values="rmse").dropna()
    parts.append((p, w["R-MOGP"] - w["MOGP"]))
gap = pd.concat([g for _, g in parts])
assert not gap.index.duplicated().any()
n, m, se = len(gap), gap.mean(), gap.std(ddof=1) / np.sqrt(len(gap))
for p, g in parts:
    print(f"{p}: n={len(g)} splits {g.index.min()}-{g.index.max()} mean gap={g.mean():+.5f}")
for lvl in (0.95, 0.90):
    t = stats.t.ppf(1 - (1 - lvl) / 2, n - 1)
    print(f"pooled n={n} mean gap={m:+.5f} paired-t {lvl:.0%} CI=[{m - t * se:+.5f}, {m + t * se:+.5f}]")
print(f"wins MOGP/R-MOGP = {(gap > 0).sum()}/{(gap < 0).sum()}  sd={gap.std(ddof=1):.5f}")
