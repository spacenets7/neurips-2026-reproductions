#!/usr/bin/env python3
"""Follow-up runner for arXiv 2605.01136 Figure 2 (spectral sparsification vs. training gap).

Every numerical step calls the authors' pinned, SHA-256-checked `synthetic_final.py`
(chimeraki/Spectral-Sparsification-Preserves-Representation-Geometry @ 06032f75...).
The only thing this script varies is `Config.master_seed` (one master seed = one fresh SBM
graph + one fresh geometric graph, built with the authors' own seed offsets) and
`Config.repeats_per_target` (1 in the main sweep = one preassigned sparsifier draw per target).

Subcommands
  parity  : re-run the published configuration (master_seed=0) for repeat 0 (or more) of
            both families and compare with the saved CSVs in papers/2605.01136/.
  run     : run (family, graph) units of the frozen main design; resumable.
  (benchmark = `run --bench-seeds --workers {1,2}` on throwaway seeds, never analysed)
"""

import os

# Bound BLAS threads per worker BEFORE numpy is imported. Caller env wins (used by `bench`).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent.parent / "papers" / "2605.01136"
WORK = Path.home() / "campaign" / "work" / "2605.01136"
AUTHOR_SRC = WORK / "synthetic_final.py"
COMMIT = "06032f75ce27a69efe48d44fb87df185a781a9a5"
SHA256 = "5b640f27a7d4560b7ff6c4d1e8aac8ede3d0a5898932ae6d568f7863a6c358a9"

# Frozen main design (see PROTOCOL.md). master seed of graph index g (0..19).
N_GRAPHS = 20
FAMILIES = ("SBM", "Geometric")


def master_seed_for(g: int, bench: bool = False) -> int:
    # bench=True: throwaway seeds for timing only (never analysed), disjoint from main and published.
    return (900_000_000 if bench else 0) + 1_000_000 * (g + 1)


_AUTHOR = None


def author():
    global _AUTHOR
    if _AUTHOR is None:
        src = AUTHOR_SRC.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(src).hexdigest() != SHA256:
            raise ValueError("author source does not match pinned SHA-256")
        spec = importlib.util.spec_from_file_location("_author_synthetic_final", AUTHOR_SRC)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _AUTHOR = mod
    return _AUTHOR


def env_info():
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "author_commit": COMMIT,
        "author_sha256": SHA256,
        "blas_threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }


def build_graph(family, cfg):
    """Exactly the authors' main() graph/feature construction for one family."""
    au = author()
    M = cfg.master_seed
    if family == "SBM":
        A, lab = au.make_weighted_sbm(cfg.n_per_sbm, cfg.p_in, cfg.p_out, cfg.weight_low, cfg.weight_high, seed=M + 1)
        X = au.make_class_structured_features(lab, cfg.feature_dim_sbm, cfg.feature_noise_std, seed=M + 2)
        return A, X, M + 70, M + 80
    A, lab = au.make_geometric_graph(cfg.n_per_geo, cfg.geo_dim, cfg.geo_k, seed=M + 3)
    X = au.make_class_structured_features(lab, cfg.feature_dim_geo, cfg.feature_noise_std, seed=M + 4)
    return A, X, M + 90, M + 100


def run_unit(family, master_seed, repeats, out_dir, graph_index=None):
    """One family x one graph: the authors' run_fig2_family + recorded diagnostics."""
    au = author()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = au.Config(master_seed=master_seed, repeats_per_target=repeats)
    A, X, search_seed, repeat_base = build_graph(family, cfg)
    n = A.shape[0]
    m_dense = int(np.count_nonzero(np.triu(A, 1)))
    ncomp_dense = int(connected_components(A != 0, directed=False)[0])

    # Fallback detection for the ER sampler (authors' code silently uses uniform probs if sum(scores)<=0).
    L = au.combinatorial_laplacian(A)
    Lp = np.linalg.pinv(L)
    ii, jj = np.nonzero(np.triu(A, 1))
    scores = np.maximum(A[ii, jj] * (Lp[ii, ii] + Lp[jj, jj] - 2 * Lp[ii, jj]), 0.0)
    er_uniform_fallback = bool(scores.sum() <= 0)
    t_graph = time.time() - t0

    sel, traj, fin = au.run_fig2_family(family, A, X, cfg, search_seed=search_seed, repeat_seed_base=repeat_base)
    t_fig2 = time.time() - t0 - t_graph

    edges, probs = au.precompute_er_sampler(A, family_name=f"{family} diag")
    c_grid = np.linspace(cfg.c_grid_min, cfg.c_grid_max, cfg.c_grid_num)
    diag = []
    for _, s in sel.iterrows():
        target = float(s["target_eps"])
        for r in range(repeats):
            seed = repeat_base + 10000 * int(round(100 * target)) + r
            q = int(max(1, int(np.floor(float(s["c"]) * n * np.log(n)))))
            As = au.sample_er_sparsifier_from_precomputed(A.shape, edges, probs, q=q, seed=seed)
            eps, lmin, lmax = au.empirical_epsilon_exact(L, au.combinatorial_laplacian(As))
            row_f = fin[(fin.target_eps == target) & (fin.repeat == r) & (fin.model == "one-layer")].iloc[0]
            gi = traj[(traj.target_eps == target) & (traj.repeat == r) & (traj.epoch == 0)]
            diag.append({
                "family": family, "graph": graph_index, "master_seed": master_seed,
                "target_eps": target, "repeat": r,
                "sparsifier_seed": seed, "one_layer_init_seed": seed + 100, "two_layer_init_seed": seed + 200,
                "teacher_seed": master_seed + 4242, "search_seed_base": search_seed + 1000 * int(np.where(np.isclose(cfg.target_eps_list_fig2, target))[0][0]),
                "c_selected": float(s["c"]), "q": q, "q_matches_final_csv": bool(int(row_f.q) == q),
                "selection_eps": float(s["eps_emp"]), "selection_abs_miss": float(s["gap"]),
                "saturated_c_max": bool(np.isclose(s["c"], c_grid[-1])),
                "saturated_c_min": bool(np.isclose(s["c"], c_grid[0])),
                "er_uniform_fallback": er_uniform_fallback,
                "eps_emp": float(eps), "eps_recheck_equal": bool(eps == float(row_f.eps_emp)),
                "lam_min": float(lmin), "lam_max": float(lmax),
                "n_nodes": n, "m_dense": m_dense, "m_sparse": int(np.count_nonzero(np.triu(As, 1))),
                "edge_frac": float(np.count_nonzero(np.triu(As, 1)) / m_dense),
                "ncomp_dense": ncomp_dense, "ncomp_sparse": int(connected_components(As != 0, directed=False)[0]),
                "max_initial_gap": float(gi.rel_gap.abs().max()),
            })
    diag = pd.DataFrame(diag)
    fin = fin.assign(graph=graph_index, master_seed=master_seed)
    traj = traj.assign(graph=graph_index, master_seed=master_seed)
    sel = sel.assign(graph=graph_index, master_seed=master_seed)
    nonfinite = int((~np.isfinite(traj.rel_gap)).sum())
    sel.to_csv(out_dir / "selected.csv", index=False)
    fin.to_csv(out_dir / "final.csv", index=False)
    traj.to_csv(out_dir / "traj.csv.gz", index=False)
    diag.to_csv(out_dir / "diag.csv", index=False)
    meta = {
        "family": family, "graph": graph_index, "master_seed": master_seed, "repeats": repeats,
        "seconds_total": time.time() - t0, "seconds_graph_and_fallback_check": t_graph,
        "seconds_author_fig2": t_fig2, "nonfinite_gap_values": nonfinite,
        "pid": os.getpid(), "env": env_info(), "status": "done",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _unit_job(args):
    family, g, out_root, repeats, bench = args
    d = Path(out_root) / f"{family}_g{g:02d}"
    if (d / "meta.json").exists():
        return {"family": family, "graph": g, "status": "skipped (exists)"}
    log = d.with_suffix(".log")
    d.parent.mkdir(parents=True, exist_ok=True)
    so, se = sys.stdout, sys.stderr
    with open(log, "w") as fh:
        sys.stdout = sys.stderr = fh
        try:
            return run_unit(family, master_seed_for(g, bench), repeats, d, graph_index=g)
        except Exception as exc:  # recorded, never retried with other seeds
            fh.write(traceback.format_exc())
            err = {"family": family, "graph": g, "master_seed": master_seed_for(g, bench), "status": "failed", "error": repr(exc)}
            (Path(out_root) / f"FAILED_{family}_g{g:02d}.json").write_text(json.dumps(err, indent=2))
            return err
        finally:
            sys.stdout, sys.stderr = so, se


def cmd_run(a):
    graphs = range(a.g0, a.g1)
    jobs = [(f, g, a.out, 1, a.bench_seeds) for g in graphs for f in a.families]
    t0 = time.time()
    if a.workers == 1:
        res = [_unit_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(_unit_job, jobs))
    wall = time.time() - t0
    for r in res:
        print(json.dumps({k: r.get(k) for k in ("family", "graph", "status", "seconds_total", "error")}), flush=True)
    print(json.dumps({"units": len(jobs), "workers": a.workers, "wall_seconds": wall, "env": env_info()}), flush=True)


def cmd_parity(a):
    out = Path(a.out)
    pub_f = pd.read_csv(PAPER / "fig2_final_data.csv")
    pub_t = pd.read_csv(PAPER / "fig2_traj_data.csv")
    report = {"tolerance": {"rtol": a.rtol, "atol": a.atol, "integers": "exact"}, "env": env_info(), "families": {}}
    ok_all = True
    for fam in a.families:
        t0 = time.time()
        meta = run_unit(fam, 0, a.repeats, out / fam, graph_index=None)
        fin = pd.read_csv(out / fam / "final.csv")
        trj = pd.read_csv(out / fam / "traj.csv.gz")
        key = ["family", "target_eps", "repeat", "model"]
        pf = pub_f[(pub_f.family == fam) & (pub_f.repeat < a.repeats)]
        mf = pf.merge(fin, on=key, suffixes=("_pub", "_new"), how="outer", indicator=True)
        pt = pub_t[(pub_t.family == fam) & (pub_t.repeat < a.repeats)]
        mt = pt.merge(trj, on=key + ["epoch"], suffixes=("_pub", "_new"), how="outer", indicator=True)
        res = {
            "rows_final": int(len(mf)), "rows_final_unmatched": int((mf._merge != "both").sum()),
            "rows_traj": int(len(mt)), "rows_traj_unmatched": int((mt._merge != "both").sum()),
            "q_exact": bool((mf.q_pub == mf.q_new).all()),
            "eps_emp_max_abs_diff": float((mf.eps_emp_pub - mf.eps_emp_new).abs().max()),
            "eps_emp_bitwise_equal": bool((mf.eps_emp_pub == mf.eps_emp_new).all()),
            "final_gap_max_abs_diff": float((mf.final_rel_gap_pub - mf.final_rel_gap_new).abs().max()),
            "final_gap_max_rel_diff": float(((mf.final_rel_gap_pub - mf.final_rel_gap_new).abs() / mf.final_rel_gap_pub).max()),
            "final_gap_bitwise_equal": bool((mf.final_rel_gap_pub == mf.final_rel_gap_new).all()),
            "traj_gap_max_abs_diff": float((mt.rel_gap_pub - mt.rel_gap_new).abs().max()),
            "traj_gap_bitwise_equal": bool((mt.rel_gap_pub == mt.rel_gap_new).all()),
            "seconds": time.time() - t0, "unit_meta_seconds": meta["seconds_total"],
        }
        res["within_tolerance"] = bool(
            res["rows_final_unmatched"] == 0 and res["rows_traj_unmatched"] == 0 and res["q_exact"]
            and np.allclose(mf.eps_emp_new, mf.eps_emp_pub, rtol=a.rtol, atol=a.atol)
            and np.allclose(mf.final_rel_gap_new, mf.final_rel_gap_pub, rtol=a.rtol, atol=a.atol)
            and np.allclose(mt.rel_gap_new, mt.rel_gap_pub, rtol=a.rtol, atol=a.atol)
        )
        ok_all &= res["within_tolerance"]
        report["families"][fam] = res
    report["PASS"] = bool(ok_all)
    (out / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    pp = sp.add_parser("parity")
    pp.add_argument("--out", required=True)
    pp.add_argument("--repeats", type=int, default=1)
    pp.add_argument("--families", nargs="+", default=list(FAMILIES))
    pp.add_argument("--rtol", type=float, default=1e-9)
    pp.add_argument("--atol", type=float, default=1e-12)
    pr = sp.add_parser("run")
    pr.add_argument("--out", required=True)
    pr.add_argument("--g0", type=int, default=0)
    pr.add_argument("--g1", type=int, default=N_GRAPHS)
    pr.add_argument("--families", nargs="+", default=list(FAMILIES))
    pr.add_argument("--workers", type=int, default=1)
    pr.add_argument("--bench-seeds", action="store_true", help="timing-only throwaway seeds (900e6 + 1e6*(g+1))")
    a = p.parse_args()
    {"parity": cmd_parity, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
