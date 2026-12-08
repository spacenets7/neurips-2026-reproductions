"""Summarise paired R-MOGP minus MOGP pooled test RMSE from a run_paired.py CSV."""

import sys

import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "repro/out/sweep_10_39.csv"
d = pd.read_csv(path, float_precision="round_trip")
d = d[d.tol_setting == "repo"]

# Pairing checks: one row per (split, method), both methods on identical data.
assert not d.duplicated(["split", "method"]).any()
h = d.groupby("split")[["x_train_sha", "y_train_sha", "x_test_sha", "y_test_sha"]].nunique()
assert (h == 1).all().all(), "methods saw different splits"

w = d.pivot(index="split", columns="method", values="rmse").dropna()
gap = w["R-MOGP"] - w["MOGP"]
print(f"file={path}  complete pairs={len(w)}  splits={w.index.min()}-{w.index.max()}")
print(f"mean gap (R-MOGP - MOGP)   = {gap.mean()!r}")
print(f"median gap                 = {gap.median()!r}")
print(f"90th percentile gap        = {np.percentile(gap, 90)!r}  (numpy linear interpolation)")
print(f"sd gap = {gap.std(ddof=1)!r}  min = {gap.min()!r}  max = {gap.max()!r}")
print(f"wins: MOGP lower RMSE = {(gap > 0).sum()}, R-MOGP lower = {(gap < 0).sum()}, ties = {(gap == 0).sum()}")
print(f"mean RMSE: MOGP = {w['MOGP'].mean()!r} (sd {w['MOGP'].std(ddof=0):.4f}), "
      f"R-MOGP = {w['R-MOGP'].mean()!r} (sd {w['R-MOGP'].std(ddof=0):.4f})")
print("\noptimiser status counts:\n" + d.groupby(["method", "status", "message"]).size().to_string())
print("\nnfev / runtime_s / grad_inf_norm by method:\n"
      + d.groupby("method")[["nfev", "runtime_s", "grad_inf_norm"]].describe().T.to_string())
print("\nper split:\n" + pd.concat([w, gap.rename("gap")], axis=1).to_string(float_format=repr))
