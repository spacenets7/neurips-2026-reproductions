"""GIST Figure 3 follow-up: 10 paired seeds, pipelines {P0, REPO} x estimators {relu, arccos} x
scopes {full, lcc}. Reuses the frozen pilot module unchanged. See FOLLOWUP_PROTOCOL.md.

Subcommands
  preflight  tiny-graph checks for the new estimator/scope code + Cora repo-pipeline equivalence
  run        sweep; writes per-seed CSV
  summarize  mean/std at r=256, slopes, paired attribution differences
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import sys
import time

import numpy as np
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fig3_kernel_convergence as pilot  # noqa: E402  (frozen pilot module)

PIPELINES = ["P0", "REPO"]
ESTIMATORS = ["relu", "arccos"]
SCOPES = ["full", "lcc"]
log = pilot.log


def build(a, f, pipeline: str):
    """Return (linear map L, rownorm flag, active mask, exact row-normalized reference A)."""
    if pipeline == "P0":
        lin, rownorm = f, False
    elif pipeline == "REPO":
        d = np.asarray(a.sum(axis=1)).ravel()
        lin = pilot.component_centering(a, f * (1 / np.sqrt(d))[None, :])  # C f(P) D^-1/2 (no isolated nodes)
        rownorm = True
    else:
        raise ValueError(pipeline)
    norms = np.linalg.norm(lin, axis=1)
    active = norms > 1e-10 * norms.max()
    rows = lin / np.where(norms > 0, norms, 1)[:, None] if rownorm else lin
    return lin, rownorm, active, pilot.row_normalize(pilot.arccos1_gram(rows), active)


def embed(lin, rownorm, r_mat):
    phi = lin @ r_mat
    if rownorm:
        nr = np.linalg.norm(phi, axis=1)
        phi = phi / np.where(nr > 0, nr, 1)[:, None]
    return phi


def estimators(phi, active):
    return {"relu": pilot.row_normalize(pilot.relu_gram(phi), active),
            "arccos": pilot.row_normalize(pilot.arccos1_gram(phi), active)}


def lcc_renorm(w, idx):
    sub = w[np.ix_(idx, idx)]
    z = sub.sum(axis=1, keepdims=True)
    return np.where(z > 0, sub / np.where(z > 0, z, 1), 0.0)


def scores(w_hat, w_ref, lcc_idx, ref_lcc=None):
    ref_lcc = lcc_renorm(w_ref, lcc_idx) if ref_lcc is None else ref_lcc
    return {"full": pilot.rel_fro(w_hat, w_ref), "lcc": pilot.rel_fro(lcc_renorm(w_hat, lcc_idx), ref_lcc)}


def largest_component(a):
    _, lab = connected_components(a, directed=False)
    big = np.bincount(lab).argmax()
    return np.flatnonzero(lab == big)


# ------------------------------------------------------------------ preflight
def cmd_preflight(args) -> int:
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        log(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")

    # tiny graph (same as pilot validation): 6-node non-bipartite + 3-path + 2-edge
    ei = np.array([[0, 0, 1, 1, 2, 3, 4, 0, 6, 7, 9, 0], [1, 2, 2, 3, 4, 4, 5, 1, 7, 8, 10, 1]])
    n, k = 11, 5  # odd k so the small components are not degenerate after centering
    a = pilot.adjacency_from_edge_index(ei, n)
    f = pilot.fastrp_filter(pilot.operator(a, "rw"), k)
    lcc = largest_component(a)
    check("tiny LCC", lcc.tolist() == [0, 1, 2, 3, 4, 5], f"{lcc.tolist()}")

    # lcc renormalization == restricting the raw kernel then row-normalizing
    lin, rn, act, A = build(a, f, "P0")
    k1 = pilot.arccos1_gram(f)
    direct = pilot.row_normalize(k1[np.ix_(lcc, lcc)], np.ones(lcc.size, bool))
    check("lcc_renorm(rownorm(K)) == rownorm(K[lcc,lcc])", np.allclose(lcc_renorm(A, lcc), direct, atol=1e-15),
          f"max|diff|={np.abs(lcc_renorm(A, lcc) - direct).max():.1e}")

    # REPO pipeline: Phi from build/embed == pilot.our_repo_pipeline (validated against gist.fastrp) up to sqrt(r)
    for seed in (0, 3):
        lin, rn, act, A = build(a, f, "REPO")
        phi = embed(lin, rn, pilot.repo_sparse_projection(n, 64, seed))
        ref, pre = pilot.our_repo_pipeline(ei, n, 64, k, seed, f_rw=f, return_prenorm=True)
        good = pre > 1e-9 * pre.max()
        check(f"tiny REPO embed == pilot repo pipeline (seed {seed})",
              np.allclose(phi[good] * 8.0, ref[good], atol=1e-12), f"max|diff|={np.abs(phi[good] * 8 - ref[good]).max():.1e}")
        # exact REPO reference == arc-cos of explicitly normalized C f D^-1/2 rows, computed by a per-pair loop
        d = ad = a.toarray().sum(1)
        m = f / np.sqrt(d)[None, :]
        m = m - np.vstack([m[[i for i in range(n) if _comp(a)[i] == _comp(a)[j]]].mean(0) for j in range(n)])
        nn_ = np.linalg.norm(m, axis=1)
        u = m / np.where(nn_ > 1e-12, nn_, 1)[:, None]
        loop = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if nn_[i] <= 1e-12 or nn_[j] <= 1e-12:
                    continue
                t = math.acos(max(-1.0, min(1.0, float(u[i] @ u[j]))))
                loop[i, j] = (math.sin(t) + (math.pi - t) * math.cos(t)) / math.pi
        z = loop.sum(1, keepdims=True)
        loop = np.where(z > 0, loop / np.where(z > 0, z, 1), 0)
        check("tiny REPO exact reference == per-pair loop", np.allclose(A, loop, atol=1e-13), f"max|diff|={np.abs(A - loop).max():.1e}")

    # both finite-r estimators -> exact reference as r grows (Gaussian), both pipelines
    for pipe in PIPELINES:
        lin, rn, act, A = build(a, f, pipe)
        errs = {e: [] for e in ESTIMATORS}
        rs = [1000, 10000, 100000, 1000000]
        for r in rs:
            phi = embed(lin, rn, pilot.gaussian_projection(n, r, 7))
            for e, w in estimators(phi, act).items():
                errs[e].append(pilot.rel_fro(w, A))
        for e in ESTIMATORS:
            sl = np.polyfit(np.log(rs), np.log(errs[e]), 1)[0]
            check(f"tiny {pipe} {e} -> exact", errs[e][-1] < 5e-3,
                  "errors " + ", ".join(f"{x:.1e}" for x in errs[e]) + f"; slope {sl:.2f}")
        # estimators exact when Phi has the exact geometry: arccos estimator on exact rows == A
        rows = lin / np.linalg.norm(lin, axis=1).clip(1e-300)[:, None] if rn else lin
        check(f"tiny {pipe} arccos estimator on exact rows == A",
              np.allclose(estimators(rows, act)["arccos"], A, atol=1e-15), "identity")

    # Cora: REPO embedding == gist.fastrp.fastrp (r=64, seeds 0,1)
    sys.path.insert(0, args.repo)
    ei_c, n_c = pilot.load_cora(args.data)
    a_c = pilot.adjacency_from_edge_index(ei_c, n_c)
    f_c = pilot.fastrp_filter(pilot.operator(a_c, "rw"), 128)
    lin, rn, act, A = build(a_c, f_c, "REPO")
    lcc = largest_component(a_c)
    log(f"Cora: N={n_c}, LCC={lcc.size}, REPO inactive nodes={int((~act).sum())}, inactive in LCC={int((~act[lcc]).sum())}")
    for seed in (0, 1):
        phi = embed(lin, rn, pilot.repo_sparse_projection(n_c, 64, seed)) * 8.0
        theirs = pilot.repo_fastrp(ei_c, n_c, 64, 128, seed)
        g = act
        cos = np.sum(phi[g] * theirs[g], 1) / (np.linalg.norm(phi[g], axis=1) * np.linalg.norm(theirs[g], axis=1))
        check(f"Cora REPO embed == gist.fastrp (seed {seed})", cos.min() > 1 - 1e-6 and np.abs(phi[g] - theirs[g]).max() < 1e-2,
              f"min cos={cos.min():.8f}, max|diff|={np.abs(phi[g] - theirs[g]).max():.1e}, inactive rows repo norm max={np.linalg.norm(theirs[~g], axis=1).max():.1e}")
    log("PREFLIGHT " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


_COMP = {}


def _comp(a):
    key = id(a)
    if key not in _COMP:
        _COMP[key] = connected_components(a, directed=False)[1]
    return _COMP[key]


# ------------------------------------------------------------------ run
def cmd_run(args) -> int:
    ei, n = pilot.load_cora(args.data)
    a = pilot.adjacency_from_edge_index(ei, n)
    lcc = largest_component(a)
    t0 = time.time()
    f = pilot.fastrp_filter(pilot.operator(a, "rw"), args.k)
    setups = {p: build(a, f, p) for p in PIPELINES}
    ref_lcc = {p: lcc_renorm(setups[p][3], lcc) for p in PIPELINES}
    log(f"Cora N={n} LCC={lcc.size}; filter+references built in {time.time()-t0:.1f}s; "
        + "; ".join(f"{p}: active {int(s[2].sum())}" for p, s in setups.items()))
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pipeline", "projection", "r", "seed", "estimator", "scope", "rel_frobenius_error", "seconds_draw"])
        for proj in args.projections:
            for r in args.dims:
                for seed in args.seeds:
                    t = time.time()
                    r_mat = pilot.projection(proj, "P0", n, r, seed)  # same generators as pilot P0
                    rows = []
                    for p in PIPELINES:
                        lin, rn, act, A = setups[p]
                        for e, wh in estimators(embed(lin, rn, r_mat), act).items():
                            for sc, v in scores(wh, A, lcc, ref_lcc[p]).items():
                                rows.append([p, proj, r, seed, e, sc, v])
                    dt = time.time() - t
                    for row in rows:
                        w.writerow(row[:6] + [f"{row[6]:.8e}", f"{dt:.2f}"])
                    fh.flush()
                    log(f"{proj} r={r} seed={seed}: " + " ".join(f"{p}/{e}/{sc}={v:.4f}" for p, _, _, _, e, sc, v in rows) + f" ({dt:.1f}s)")
    return 0


# ------------------------------------------------------------------ summarize
def cmd_summarize(args) -> int:
    rows = list(csv.DictReader(open(args.csv)))
    D = {}
    for x in rows:
        D[(x["pipeline"], x["projection"], x["estimator"], x["scope"], int(x["r"]), int(x["seed"]))] = float(x["rel_frobenius_error"])
    seeds = sorted({int(x["seed"]) for x in rows})
    dims = sorted({int(x["r"]) for x in rows})
    out = []
    pr = lambda s="": (out.append(s), print(s))
    pr(f"# rows={len(rows)} seeds={seeds} dims={dims}")
    pr("## Conditions: mean ± sd (ddof=1) at r=256; OLS slope of log(mean) vs log r; per-seed slopes mean ± sd; pilot rule verdict")
    pr("| pipeline | projection | estimator | scope | r=64 mean | r=256 mean ± sd | r=1024 mean | slope(log mean) | per-seed slope | verdict@256 |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    for p in PIPELINES:
        for pj in ["gaussian", "sparse"]:
            for e in ESTIMATORS:
                for sc in SCOPES:
                    v = {r: np.array([D[(p, pj, e, sc, r, s)] for s in seeds]) for r in dims}
                    m = [v[r].mean() for r in dims]
                    sl = np.polyfit(np.log(dims), np.log(m), 1)[0]
                    ps = np.array([np.polyfit(np.log(dims), np.log([D[(p, pj, e, sc, r, s)] for r in dims]), 1)[0] for s in seeds])
                    x = v[256].mean()
                    verdict = "matches" if .02 <= x <= .03 else ("near" if 0.0133 <= x <= 0.045 else "not near")
                    tag = " (primary)" if (p, e, sc) == ("P0", "relu", "full") else (" (diagnostic)" if sc == "lcc" else "")
                    pr(f"| {p} | {pj} | {e} | {sc}{tag} | {m[0]*100:.2f}% | {x*100:.2f} ± {v[256].std(ddof=1)*100:.2f}% | {m[-1]*100:.2f}% | {sl:.3f} | {ps.mean():.3f} ± {ps.std(ddof=1):.3f} | {verdict} |")
    pr("")
    pr("## Paired differences at r=256 (percentage points; mean ± sd over seeds), one factor changed")
    def diff(k1, k2):
        d = np.array([D[k1 + (256, s)] - D[k2 + (256, s)] for s in seeds]) * 100
        return f"{d.mean():+.2f} ± {d.std(ddof=1):.2f}"
    pr("| factor | held fixed | difference |")
    pr("|---|---|---|")
    for p in PIPELINES:
        for pj in ["gaussian", "sparse"]:
            for sc in SCOPES:
                pr(f"| estimator: arccos − relu | {p}, {pj}, {sc} | {diff((p, pj, 'arccos', sc), (p, pj, 'relu', sc))} |")
    for pj in ["gaussian", "sparse"]:
        for e in ESTIMATORS:
            for sc in SCOPES:
                pr(f"| preprocessing: REPO − P0 | {pj}, {e}, {sc} | {diff(('REPO', pj, e, sc), ('P0', pj, e, sc))} |")
    for p in PIPELINES:
        for pj in ["gaussian", "sparse"]:
            for e in ESTIMATORS:
                pr(f"| scope: lcc − full | {p}, {pj}, {e} | {diff((p, pj, e, 'lcc'), (p, pj, e, 'full'))} |")
    with open(args.out, "w") as fh:
        fh.write("\n".join(out) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--repo", required=True)
    p.add_argument("--data", default="../data/Cora")
    r = sub.add_parser("run")
    r.add_argument("--data", default="../data/Cora")
    r.add_argument("--k", type=int, default=128)
    r.add_argument("--dims", type=int, nargs="+", default=[64, 256, 1024])
    r.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    r.add_argument("--projections", nargs="+", default=["gaussian", "sparse"])
    r.add_argument("--out", default="errors_followup.csv")
    s = sub.add_parser("summarize")
    s.add_argument("--csv", default="errors_followup.csv")
    s.add_argument("--out", default="summary_followup.md")
    args = ap.parse_args()
    sha = hashlib.sha256(open(pilot.__file__, "rb").read()).hexdigest()
    log(f"pilot module {pilot.__file__} sha256={sha}")
    return {"preflight": cmd_preflight, "run": cmd_run, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
