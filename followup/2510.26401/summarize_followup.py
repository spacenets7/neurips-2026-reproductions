"""Summarise the 2510.26401 follow-up (splits 40-69) as frozen in PROTOCOL.md.

Usage: python summarize_followup.py --csv out/main/*.csv --tight out/tight/*.csv --out out/summary
Reads one or more run_followup.py CSVs (rows are de-duplicated on (scenario, split, method, tol_setting);
duplicates abort). Writes summary.json and summary.txt.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MARGIN = 0.01            # clean-gap equivalence margin (PROTOCOL.md, frozen before the main run)
BOOT_N, BOOT_SEED = 10000, 20261208
MAIN_SPLITS = list(range(40, 70))
TIGHT_SPLITS = [40, 46, 52, 58, 64]
SCEN = ["none", "uniform", "asymmetric"]
HASHES = ["x_train_sha", "y_train_sha", "x_test_sha", "y_test_sha"]


def load(paths):
    d = pd.concat([pd.read_csv(p, float_precision="round_trip") for p in paths], ignore_index=True)
    key = ["scenario", "split", "method", "tol_setting"]
    dup = d.duplicated(key, keep=False)
    assert not dup.any(), f"duplicate fits: {d.loc[dup, key].values.tolist()}"
    d["ok"] = (d.status != -1) & np.isfinite(pd.to_numeric(d.rmse, errors="coerce"))
    d["rmse"] = pd.to_numeric(d.rmse, errors="coerce")
    return d


def pairing_checks(d):
    h = d.groupby(["scenario", "split"])[HASHES + ["contam_sha"]].nunique()
    bad = h[(h > 1).any(axis=1)]
    assert bad.empty, f"methods/tolerances saw different data: {bad}"
    c = d.groupby("scenario").n_contaminated_rows.agg(["min", "max"]).to_dict("index")
    return {"identical_data_within_scenario_split": True, "contaminated_rows_by_scenario": c}


def paired_stats(gap, rng):
    n = len(gap)
    m, sd = float(gap.mean()), float(gap.std(ddof=1))
    se = sd / np.sqrt(n)
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    boot = rng.choice(gap.values, size=(BOOT_N, n), replace=True).mean(axis=1)
    out = dict(n_pairs=n, mean_gap=m, median_gap=float(gap.median()), sd_gap=sd, se=se,
               t_ci95=[m - t95 * se, m + t95 * se], t_ci90=[m - t90 * se, m + t90 * se],
               boot_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               paired_t_p=float(stats.ttest_1samp(gap, 0).pvalue),
               wilcoxon_p=float(stats.wilcoxon(gap).pvalue) if n > 0 else None,
               wins_mogp=int((gap > 0).sum()), wins_rmogp=int((gap < 0).sum()), ties=int((gap == 0).sum()),
               min_gap=float(gap.min()), max_gap=float(gap.max()))
    return out


def tost(s, margin):
    lo, hi = s["t_ci90"]
    n, m, se = s["n_pairs"], s["mean_gap"], s["se"]
    p_lower = 1 - stats.t.cdf((m + margin) / se, n - 1)   # H0: gap <= -margin
    p_upper = stats.t.cdf((m - margin) / se, n - 1)       # H0: gap >= +margin
    equiv = bool(lo > -margin and hi < margin)
    ci95_excl0 = s["t_ci95"][0] > 0 or s["t_ci95"][1] < 0
    verdict = ("equivalent within ±%g" % margin if equiv and not ci95_excl0 else
               "equivalent within ±%g but nonzero" % margin if equiv else
               "different (95% CI excludes 0, not equivalent)" if ci95_excl0 else "inconclusive")
    return dict(margin=margin, ci90=[lo, hi], p_lower=float(p_lower), p_upper=float(p_upper),
                p_tost=float(max(p_lower, p_upper)), equivalent=equiv, verdict=verdict)


def scenario_block(d, scenario, splits, rng):
    s = d[(d.scenario == scenario) & (d.tol_setting == "repo") & d.split.isin(splits)]
    w = s[s.ok].pivot(index="split", columns="method", values="rmse")
    complete = w.dropna()
    gap = complete["R-MOGP"] - complete["MOGP"]
    st = s.pivot(index="split", columns="method", values="status")
    pen = s.pivot(index="split", columns="method", values="final_is_penalty")
    clean_ok = [i for i in complete.index if (st.loc[i] == 0).all() and not pen.loc[i].astype(str).eq("True").any()]
    out = dict(scenario=scenario, fits=len(s), fits_ok=int(s.ok.sum()), complete_pairs=len(complete),
               mean_rmse={m: float(complete[m].mean()) for m in ["MOGP", "R-MOGP"]},
               popsd_rmse={m: float(complete[m].std(ddof=0)) for m in ["MOGP", "R-MOGP"]},
               primary=paired_stats(gap, rng),
               sensitivity_status0_pairs=paired_stats(gap.loc[clean_ok], rng) if len(clean_ok) > 2 else None,
               rel_mean_gap_vs_mogp=float(gap.mean() / complete["MOGP"].mean()),
               per_split={int(k): dict(MOGP=float(complete.loc[k, "MOGP"]), RMOGP=float(complete.loc[k, "R-MOGP"]),
                                       gap=float(gap.loc[k])) for k in complete.index})
    if scenario == "none":
        out["tost"] = tost(out["primary"], MARGIN)
    return out


def diagnostics(d):
    g = d.groupby(["scenario", "tol_setting", "method"])
    diag = g.agg(fits=("status", "size"), ok=("ok", "sum"), status0=("status", lambda v: int((v == 0).sum())),
                 exceptions=("status", lambda v: int((v == -1).sum())),
                 penalty_evals_total=("n_penalty_evals", "sum"),
                 fits_with_penalty=("n_penalty_evals", lambda v: int((v > 0).sum())),
                 final_penalty=("final_is_penalty", lambda v: int(v.astype(str).eq("True").sum())),
                 nfev_med=("nfev", "median"), nfev_max=("nfev", "max"), nit_med=("nit", "median"),
                 grad_inf_med=("grad_inf_norm", "median"), grad_inf_max=("grad_inf_norm", "max"),
                 grad_l2_med=("grad_l2_norm", "median"),
                 runtime_med=("runtime_s", "median"), runtime_sum=("runtime_s", "sum"))
    msgs = d.groupby(["scenario", "tol_setting", "method", "status", "message"]).size()
    return diag, msgs


def tight_block(d):
    s = d[(d.scenario == "none") & d.split.isin(TIGHT_SPLITS) & d.ok]
    w = s.pivot_table(index="split", columns=["tol_setting", "method"], values="rmse")
    rows = {}
    for sp in w.index:
        r = {}
        for t in w.columns.get_level_values(0).unique():
            try:
                r[f"gap_{t}"] = float(w.loc[sp, (t, "R-MOGP")] - w.loc[sp, (t, "MOGP")])
                for m in ["MOGP", "R-MOGP"]:
                    r[f"{m}_{t}"] = float(w.loc[sp, (t, m)])
            except KeyError:
                pass
        if "gap_repo" in r and "gap_1e-09" in r:
            r["delta_gap"] = r["gap_1e-09"] - r["gap_repo"]
        rows[int(sp)] = r
    st = s.groupby(["tol_setting", "method"])[["nfev", "nit", "grad_inf_norm", "runtime_s"]].median()
    deltas = [r["delta_gap"] for r in rows.values() if "delta_gap" in r]
    return dict(per_split=rows, n=len(deltas),
                mean_delta_gap=float(np.mean(deltas)) if deltas else None,
                max_abs_delta_gap=float(np.max(np.abs(deltas))) if deltas else None,
                medians=st.reset_index().to_dict("records"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--tight", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOT_SEED)
    d = load(a.csv + a.tight)
    res = {"checks": pairing_checks(d), "margin": MARGIN, "bootstrap": dict(n=BOOT_N, seed=BOOT_SEED)}
    res["scenarios"] = {sc: scenario_block(d, sc, MAIN_SPLITS, rng) for sc in SCEN if (d.scenario == sc).any()}
    if a.tight:
        res["tight_tolerance"] = tight_block(d)
    fails = d[(d.status != 0) | (~d.ok) | (d.n_penalty_evals > 0)]
    res["non_clean_fits"] = fails[["scenario", "split", "method", "tol_setting", "status", "message",
                                   "n_penalty_evals", "final_is_penalty", "error"]].to_dict("records")
    diag, msgs = diagnostics(d)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    lines = ["2510.26401 follow-up summary (splits 40-69, repo tolerance unless stated)", ""]
    for sc, b in res["scenarios"].items():
        p = b["primary"]
        lines += [f"[{sc}] fits={b['fits']} ok={b['fits_ok']} complete pairs={b['complete_pairs']}",
                  f"  mean RMSE MOGP={b['mean_rmse']['MOGP']:.5f} (pop sd {b['popsd_rmse']['MOGP']:.4f})  "
                  f"R-MOGP={b['mean_rmse']['R-MOGP']:.5f} (pop sd {b['popsd_rmse']['R-MOGP']:.4f})",
                  f"  gap R-MOGP-MOGP mean={p['mean_gap']:+.5f} median={p['median_gap']:+.5f} sd={p['sd_gap']:.5f} "
                  f"t95=[{p['t_ci95'][0]:+.5f},{p['t_ci95'][1]:+.5f}] boot95=[{p['boot_ci95'][0]:+.5f},"
                  f"{p['boot_ci95'][1]:+.5f}] t_p={p['paired_t_p']:.3g} wilcoxon_p={p['wilcoxon_p']:.3g} "
                  f"wins MOGP/R-MOGP={p['wins_mogp']}/{p['wins_rmogp']}"]
        if b.get("sensitivity_status0_pairs"):
            q = b["sensitivity_status0_pairs"]
            lines.append(f"  sensitivity (status-0 pairs only, n={q['n_pairs']}): mean={q['mean_gap']:+.5f} "
                         f"t95=[{q['t_ci95'][0]:+.5f},{q['t_ci95'][1]:+.5f}]")
        if "tost" in b:
            t = b["tost"]
            lines.append(f"  TOST margin ±{t['margin']}: 90% CI=[{t['ci90'][0]:+.5f},{t['ci90'][1]:+.5f}] "
                         f"p_tost={t['p_tost']:.3g} -> {t['verdict']}")
        lines.append("")
    if "tight_tolerance" in res:
        tt = res["tight_tolerance"]
        lines.append(f"[tight tolerance 1e-9, clean, splits {TIGHT_SPLITS}] n={tt['n']} "
                     f"mean delta gap={tt['mean_delta_gap']} max |delta gap|={tt['max_abs_delta_gap']}")
        for sp, r in tt["per_split"].items():
            lines.append(f"  split {sp}: " + " ".join(f"{k}={v:+.5f}" for k, v in r.items()))
        lines.append("")
    lines += ["Diagnostics:", diag.to_string(), "", "Stopping messages:", msgs.to_string(), "",
              f"Fits with status!=0, exception or any penalty evaluation: {len(fails)}"]
    lines += [f"  {r}" for r in res["non_clean_fits"]]
    (a.out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
