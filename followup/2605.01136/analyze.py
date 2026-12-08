#!/usr/bin/env python3
"""Analyze the frozen sweep from unit directories or the supplement manifest."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "main"
UNITS = ROOT / "units"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
# optional JSON list of [family, graph] to analyse (Supplement S1)
SUBSET = __import__("json").loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None
TARGETS = [0.18, 0.26, 0.36, 0.48, 0.60, 0.72]
FAMS = ["SBM", "Geometric"]
MODELS = ["one-layer", "two-layer"]


def tci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = x.mean() if n else np.nan
    if n < 2:
        return m, np.nan, np.nan, n
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h, n


def load():
    fin, diag, traj, sel, meta = [], [], [], [], []
    manifest = ROOT / "units_manifest.json"
    if manifest.is_file():
        directories = [ROOT / path for path in json.loads(manifest.read_text(encoding="utf-8"))]
    else:
        directories = [path for path in sorted(UNITS.iterdir()) if (path / "meta.json").is_file()]

    for d in directories:
        meta.append(json.loads((d / "meta.json").read_text(encoding="utf-8")))
        fin.append(pd.read_csv(d / "final.csv"))
        diag.append(pd.read_csv(d / "diag.csv"))
        traj.append(pd.read_csv(d / "traj.csv.gz"))
        sel.append(pd.read_csv(d / "selected.csv"))
    return (pd.concat(fin), pd.concat(diag), pd.concat(traj), pd.concat(sel), meta)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fin, diag, traj, sel, meta = load()
    failures = sorted(p.name for p in UNITS.glob("FAILED_*.json"))
    # Amendment 1: graphs whose dense graph is disconnected are invalid (also if the code did not raise).
    bad = diag[diag.ncomp_dense > 1][["family", "graph"]].drop_duplicates()
    invalid_completed = [f"{r.family}_g{int(r.graph):02d}" for r in bad.itertuples()]
    keep = lambda df: df.merge(bad.assign(_bad=1), on=["family", "graph"], how="left").query("_bad != 1").drop(columns="_bad")
    fin, diag, traj, sel = keep(fin), keep(diag), keep(traj), keep(sel)
    if SUBSET is not None:
        sub_keys = pd.DataFrame(SUBSET, columns=["family", "graph"])
        fin, diag, traj, sel = (df.merge(sub_keys, on=["family", "graph"]) for df in (fin, diag, traj, sel))
    # pair table: one row per (family, graph, target, model)
    pairs = fin.merge(diag.drop(columns=["eps_emp", "q", "master_seed"]), on=["family", "graph", "target_eps", "repeat"])
    pairs["final_rel_gap_finite"] = np.isfinite(pairs.final_rel_gap)
    pairs.to_csv(OUT / "pairs.csv", index=False)

    # ---------- cell summaries (target grid) ----------
    rows = []
    for (f, m, t), g in pairs.groupby(["family", "model", "target_eps"]):
        gm, glo, ghi, n = tci(g.final_rel_gap)
        em, elo, ehi, _ = tci(g.eps_emp)
        rows.append(dict(family=f, model=m, target_eps=t, n_graphs=n,
                         final_gap_mean=gm, final_gap_ci_lo=glo, final_gap_ci_hi=ghi,
                         final_gap_sd=g.final_rel_gap.std(ddof=1), final_gap_min=g.final_rel_gap.min(), final_gap_max=g.final_rel_gap.max(),
                         eps_emp_mean=em, eps_emp_ci_lo=elo, eps_emp_ci_hi=ehi,
                         eps_emp_p05=g.eps_emp.quantile(.05), eps_emp_p95=g.eps_emp.quantile(.95),
                         c_selected_mean=g.c_selected.mean(), q_mean=g.q.mean(),
                         m_dense_mean=g.m_dense.mean(), m_sparse_mean=g.m_sparse.mean(), edge_frac_mean=g.edge_frac.mean(),
                         frac_saturated_c_max=g.saturated_c_max.mean(), frac_saturated_c_min=g.saturated_c_min.mean(),
                         frac_target_miss_gt_0p05=(g.selection_abs_miss > 0.05).mean(),
                         n_er_fallback=int(g.er_uniform_fallback.sum()), n_disconnected_sparse=int((g.ncomp_sparse > 1).sum()),
                         max_initial_gap=g.max_initial_gap.max()))
    cells = pd.DataFrame(rows)
    cells.to_csv(OUT / "cell_summary_target_grid.csv", index=False)

    # ---------- A. target-grid inference ----------
    A = {}
    for f in FAMS:
        for m in MODELS:
            sub = pairs[(pairs.family == f) & (pairs.model == m)]
            wide = sub.pivot(index="graph", columns="target_eps", values="final_rel_gap").reindex(columns=TARGETS)
            wide = wide.dropna()
            rhos = [stats.spearmanr(TARGETS, wide.loc[i].values).statistic for i in wide.index]
            r = tci(rhos)
            d = tci(wide[0.72] - wide[0.18])
            adj = {}
            for a, b in zip(TARGETS[:-1], TARGETS[1:]):
                x = tci(wide[b] - wide[a])
                adj[f"{b:.2f}-{a:.2f}"] = dict(mean=x[0], ci=[x[1], x[2]], significant_reversal=bool(x[2] < 0), significant_rise=bool(x[1] > 0))
            if r[1] > 0 and d[1] > 0:
                verdict = "supported"
            elif r[2] < 0 or d[2] < 0:
                verdict = "contradicted"
            else:
                verdict = "inconclusive"
            A[f"{f}/{m}"] = dict(n_graphs=len(wide), spearman_mean=r[0], spearman_ci=[r[1], r[2]],
                                 n_graphs_rho_pos=int(np.sum(np.array(rhos) > 0)),
                                 d_072_minus_018_mean=d[0], d_ci=[d[1], d[2]],
                                 d_rel_to_018=d[0] / wide[0.18].mean(),
                                 adjacent=adj, verdict=verdict)

    # ---------- B. collapse ----------
    B = {}
    for f in FAMS:
        sub = pairs[(pairs.family == f) & (pairs.model == "one-layer")]
        we = sub.pivot(index="graph", columns="target_eps", values="eps_emp").reindex(columns=TARGETS).dropna()
        coll = []
        for i, a in enumerate(TARGETS):
            for b in TARGETS[i + 1:]:
                x = tci(we[b] - we[a])
                coll.append(dict(lo=a, hi=b, d_eps_mean=x[0], ci=[x[1], x[2]],
                                 collapsed=bool((x[1] <= 0 <= x[2]) or x[0] < 0.05)))
        collapsed_targets = sorted({t for c in coll if c["collapsed"] for t in (c["lo"], c["hi"])})
        cs = sub[sub.target_eps.isin(collapsed_targets)]
        B[f] = dict(pairs=coll, collapsed_targets=collapsed_targets,
                    eps_of_collapsed_pairs_min=float(cs.eps_emp.min()) if len(cs) else None,
                    eps_of_collapsed_pairs_p05=float(cs.eps_emp.quantile(.05)) if len(cs) else None,
                    eps_of_collapsed_pairs_p95=float(cs.eps_emp.quantile(.95)) if len(cs) else None,
                    eps_of_collapsed_pairs_max=float(cs.eps_emp.max()) if len(cs) else None,
                    cell_mean_eps={str(t): float(we[t].mean()) for t in TARGETS},
                    saturation_c_max_by_target={str(t): float(sub[sub.target_eps == t].saturated_c_max.mean()) for t in TARGETS},
                    min_eps_any_pair=float(sub.eps_emp.min()))

    # ---------- C. measured distortion (pre-specified secondary) ----------
    C = {}
    for f in FAMS:
        for m in MODELS:
            sub = pairs[(pairs.family == f) & (pairs.model == m)]
            slopes = [np.polyfit(g.eps_emp, g.final_rel_gap, 1)[0] for _, g in sub.groupby("graph") if len(g) >= 3]
            s = tci(slopes)
            C[f"{f}/{m}"] = dict(label="secondary (pre-specified), measured distortion", per_graph_ols_slope_mean=s[0],
                                 ci=[s[1], s[2]], n_graphs=s[3], n_graphs_slope_pos=int(np.sum(np.array(slopes) > 0)))

    integrity = dict(
        units_done=len(meta), failures_raised=failures, invalid_dense_disconnected_completed=invalid_completed,
        graphs_analysed={f: int(diag[diag.family == f].graph.nunique()) for f in FAMS},
        pairs=int(len(pairs)), sparsifiers=int(len(diag)),
        nonfinite_gap_values=int(sum(mm["nonfinite_gap_values"] for mm in meta)),
        max_initial_gap=float(diag.max_initial_gap.max()),
        all_eps_recheck_equal=bool(diag.eps_recheck_equal.all()), all_q_match=bool(diag.q_matches_final_csv.all()),
        n_er_fallback_graphs=int(diag.groupby(["family", "graph"]).er_uniform_fallback.first().sum()),
        n_disconnected_sparsifiers=int((diag.ncomp_sparse > 1).sum()), n_disconnected_dense=int((diag.ncomp_dense > 1).sum()),
        n_saturated_c_max=int(diag.saturated_c_max.sum()), n_saturated_c_min=int(diag.saturated_c_min.sum()),
        n_target_miss_gt_0p05=int((diag.selection_abs_miss > 0.05).sum()),
        unit_seconds_total=float(sum(mm["seconds_total"] for mm in meta)),
    )
    n_sup = sum(v["verdict"] == "supported" for v in A.values())
    out = dict(integrity=integrity, A_target_grid_primary=A, B_collapse=B, C_measured_distortion_secondary=C,
               overall=("replicated (all 4 supported)" if n_sup == 4 else f"partial ({n_sup}/4 supported)"))
    (OUT / "analysis.json").write_text(json.dumps(out, indent=2, default=float) + "\n")

    # ---------- figures ----------
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(TARGETS)))
    for r, f in enumerate(FAMS):
        ax = axes[r, 0]
        for m, mk in zip(MODELS, ["o", "s"]):
            c = cells[(cells.family == f) & (cells.model == m)]
            ax.errorbar(c.target_eps, c.final_gap_mean, yerr=[c.final_gap_mean - c.final_gap_ci_lo, c.final_gap_ci_hi - c.final_gap_mean],
                        fmt=mk + "-", capsize=3, label=m)
        ax.set_title(f"{f}: PRIMARY target grid\nmean final gap ±95% CI over graphs (n in cell_summary)")
        ax.set_xlabel("target distortion"); ax.set_ylabel("final relative parameter gap"); ax.legend(); ax.grid(alpha=.3)
        for k, m in enumerate(MODELS):
            ax = axes[r, 1 + k]
            sub = pairs[(pairs.family == f) & (pairs.model == m)]
            for t, col in zip(TARGETS, cols):
                s = sub[sub.target_eps == t]
                ax.scatter(s.eps_emp, s.final_rel_gap, s=12, color=col, alpha=.6, label=f"target {t:.2f}")
                c = cells[(cells.family == f) & (cells.model == m) & (cells.target_eps == t)].iloc[0]
                ax.errorbar(c.eps_emp_mean, c.final_gap_mean,
                            xerr=[[c.eps_emp_mean - c.eps_emp_ci_lo], [c.eps_emp_ci_hi - c.eps_emp_mean]],
                            yerr=[[c.final_gap_mean - c.final_gap_ci_lo], [c.final_gap_ci_hi - c.final_gap_mean]],
                            fmt="D", color=col, mec="k", ms=7, capsize=3)
            if B[f]["collapsed_targets"]:
                ax.axvspan(B[f]["eps_of_collapsed_pairs_p05"], B[f]["eps_of_collapsed_pairs_p95"], color="grey", alpha=.15,
                           label="collapsed lower targets (5-95%)")
            ax.set_title(f"{f} {m}: SECONDARY vs achieved distortion\n(dots = pairs, diamonds = cell mean ±95% CI)")
            ax.set_xlabel("achieved distortion eps_emp"); ax.set_ylabel("final relative parameter gap"); ax.grid(alpha=.3)
            if r == 0 and k == 0:
                ax.legend(fontsize=7)
    fig.suptitle(f"2605.01136 Fig. 2 follow-up: fresh graphs (SBM n={diag[diag.family=='SBM'].graph.nunique()}, Geometric n={diag[diag.family=='Geometric'].graph.nunique()} connected), 1 sparsifier draw/target/graph, {len(pairs)} matched pairs analysed")
    fig.tight_layout()
    fig.savefig(OUT / "figure2_followup.png", dpi=130)
    print(json.dumps(dict(integrity=integrity, overall=out["overall"],
                          verdicts={k: v["verdict"] for k, v in A.items()}), indent=2))


if __name__ == "__main__":
    sys.exit(main())
