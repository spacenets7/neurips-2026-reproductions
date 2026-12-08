"""Diagnostic: is the sparse-projection ReLU error on Cora (P0, full scoring) a persistent bias?

Two independent streams of repo-sparse projection batches; each stream accumulates the unnormalized ReLU
Gram matrix and is row-normalized only at snapshots (r = 1024, 4096, 8192). Reports stream errors vs the
closed-form arc-cos reference, the inter-stream distance, a bias estimate, and a block partition of the
squared residual. See DIAG_PROTOCOL.md.

  python fig3_sparse_bias_diag.py validate
  python fig3_sparse_bias_diag.py run --out diag_sparse_bias.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time

import numpy as np
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fig3_kernel_convergence as pilot  # noqa: E402  (frozen pilot module, unchanged)

log = pilot.log
BLOCKS = ["within_lcc", "cross_component", "outside_component"]


def stream_seed(stream: int, batch: int) -> int:
    return 10_000_000 * (stream + 1) + batch


def block_masks(a):
    _, lab = connected_components(a, directed=False)
    big = np.bincount(lab).argmax()
    same = lab[:, None] == lab[None, :]
    in_big = lab == big
    within = same & in_big[:, None] & in_big[None, :]
    return {"within_lcc": within, "cross_component": ~same, "outside_component": same & ~within}, int(in_big.sum())


def rownorm(g):
    return pilot.row_normalize(g, np.ones(g.shape[0], bool))


def block_sq(res, masks, denom_sq):
    return {b: float((res[m] ** 2).sum()) / denom_sq for b, m in masks.items()}


def cmd_validate(_args) -> int:
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        log(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")

    ei = np.array([[0, 0, 1, 1, 2, 3, 4, 0, 6, 7, 9, 0], [1, 2, 2, 3, 4, 4, 5, 1, 7, 8, 10, 1]])
    n = 11
    a = pilot.adjacency_from_edge_index(ei, n)
    f = pilot.fastrp_filter(pilot.operator(a, "rw"), 5)
    batches = [pilot.repo_sparse_projection(n, 16, stream_seed(0, b)) for b in range(4)]
    g = np.zeros((n, n))
    for rb in batches:
        g += pilot.relu_gram(f @ rb)
    g_cat = pilot.relu_gram(f @ np.hstack(batches))
    check("batched accumulation == Gram of concatenated R", np.allclose(g, g_cat, rtol=1e-12, atol=1e-12),
          f"max|diff|={np.abs(g - g_cat).max():.1e}")
    masks, nl = block_masks(a)
    cover = sum(m.astype(int) for m in masks.values())
    check("blocks partition all pairs exactly once", np.all(cover == 1), f"LCC size {nl}; block sizes {[int(m.sum()) for m in masks.values()]}")
    A = pilot.row_normalize(pilot.arccos1_gram(f), np.ones(n, bool))
    res = rownorm(g) - A
    parts = block_sq(res, masks, float((A ** 2).sum()))
    tot = pilot.rel_fro(rownorm(g), A) ** 2
    check("block squared errors sum to total squared rel. error", abs(sum(parts.values()) - tot) < 1e-12 * max(tot, 1),
          f"sum={sum(parts.values()):.6e} total={tot:.6e}")
    s0 = {stream_seed(0, b) for b in range(16)}
    s1 = {stream_seed(1, b) for b in range(16)}
    check("stream seeds disjoint from each other and from 0..9", not (s0 & s1) and not ((s0 | s1) & set(range(10))), f"S0 {min(s0)}.., S1 {min(s1)}..")
    log("VALIDATION " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def cmd_run(args) -> int:
    ei, n = pilot.load_cora(args.data)
    a = pilot.adjacency_from_edge_index(ei, n)
    t0 = time.time()
    f = pilot.fastrp_filter(pilot.operator(a, "rw"), args.k)
    A = pilot.row_normalize(pilot.arccos1_gram(f), np.ones(n, bool))
    a_sq = float((A ** 2).sum())
    masks, nl = block_masks(a)
    log(f"Cora N={n}, LCC={nl}; filter + reference built in {time.time()-t0:.1f}s; batch={args.batch}, snapshots={args.snapshots}")
    ref_parts = block_sq(A, masks, a_sq)
    rows = [["reference_mass", "-", 0, b, v, v] for b, v in ref_parts.items()]
    G = [np.zeros((n, n)), np.zeros((n, n))]
    nb_total = max(args.snapshots) // args.batch
    for b in range(nb_total):
        t = time.time()
        for s in (0, 1):
            phi = f @ pilot.repo_sparse_projection(n, args.batch, stream_seed(s, b))
            G[s] += pilot.relu_gram(phi)
        r = (b + 1) * args.batch
        log(f"batch {b+1}/{nb_total} (r={r}) accumulated in {time.time()-t:.1f}s")
        if r in args.snapshots:
            W = [rownorm(G[0]), rownorm(G[1])]
            res = {"S0_vs_ref": W[0] - A, "S1_vs_ref": W[1] - A, "S0_vs_S1": W[0] - W[1], "mean2_vs_ref": (W[0] + W[1]) / 2 - A}
            tot = {}
            for name, R in res.items():
                parts = block_sq(R, masks, a_sq)
                total = sum(parts.values())
                tot[name] = total
                rows.append([name, "rel_frobenius", r, "all", float(np.sqrt(total)), total])
                for bl, v in parts.items():
                    rows.append([name, "block_sq_over_refsq", r, bl, v / total if total > 0 else 0.0, v])
            bias_sq = (tot["S0_vs_ref"] + tot["S1_vs_ref"]) / 2 - tot["S0_vs_S1"] / 2
            mean_err_sq = (tot["S0_vs_ref"] + tot["S1_vs_ref"]) / 2
            rows.append(["bias_estimate", "rel_frobenius", r, "all", float(np.sqrt(max(bias_sq, 0))), bias_sq])
            rows.append(["bias_share_of_mean_err_sq", "fraction", r, "all", bias_sq / mean_err_sq, bias_sq])
            for bl in BLOCKS:
                e0 = [x for x in rows if x[0] == "S0_vs_ref" and x[2] == r and x[3] == bl][0][5]
                e1 = [x for x in rows if x[0] == "S1_vs_ref" and x[2] == r and x[3] == bl][0][5]
                d = [x for x in rows if x[0] == "S0_vs_S1" and x[2] == r and x[3] == bl][0][5]
                bb = (e0 + e1) / 2 - d / 2
                rows.append(["bias_estimate", "block_sq_over_refsq", r, bl, bb / bias_sq if bias_sq > 0 else float("nan"), bb])
            log(f"snapshot r={r}: err S0={np.sqrt(tot['S0_vs_ref']):.4f} S1={np.sqrt(tot['S1_vs_ref']):.4f} "
                f"d01={np.sqrt(tot['S0_vs_S1']):.4f} mean2={np.sqrt(tot['mean2_vs_ref']):.4f} "
                f"bias~{np.sqrt(max(bias_sq, 0)):.4f} (share {bias_sq/mean_err_sq:.3f})")
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "measure", "r", "block", "value", "sq_over_refsq"])
        for x in rows:
            w.writerow([x[0], x[1], x[2], x[3], f"{x[4]:.8e}", f"{x[5]:.8e}"])
    # decision rule
    get = lambda q, r: [x for x in rows if x[0] == q and x[1] == "rel_frobenius" and x[2] == r and x[3] == "all"][0][4]
    lo, hi = min(args.snapshots), max(args.snapshots)
    ca = get("S0_vs_S1", hi) / get("S0_vs_S1", lo) <= 0.5
    cb = all(get(s, hi) / get(s, lo) >= 0.75 for s in ("S0_vs_ref", "S1_vs_ref"))
    share = [x for x in rows if x[0] == "bias_share_of_mean_err_sq" and x[2] == hi][0][4]
    cc = share >= 0.5
    verdict = "supported" if ca and cb and cc else ("partly supported (failed: " + ",".join(k for k, v in (("b", cb), ("c", cc)) if not v) + ")" if ca else "not supported")
    log(f"decision: (a) d01 ratio {get('S0_vs_S1', hi)/get('S0_vs_S1', lo):.3f} ≤ 0.5: {ca}; "
        f"(b) err ratios S0 {get('S0_vs_ref', hi)/get('S0_vs_ref', lo):.3f}, S1 {get('S1_vs_ref', hi)/get('S1_vs_ref', lo):.3f} ≥ 0.75: {cb}; "
        f"(c) bias share {share:.3f} ≥ 0.5: {cc} → persistent bias {verdict}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    r = sub.add_parser("run")
    r.add_argument("--data", default="../data/Cora")
    r.add_argument("--k", type=int, default=128)
    r.add_argument("--batch", type=int, default=512)
    r.add_argument("--snapshots", type=int, nargs="+", default=[1024, 4096, 8192])
    r.add_argument("--out", default="diag_sparse_bias.csv")
    args = ap.parse_args()
    log(f"pilot module sha256={hashlib.sha256(open(pilot.__file__, 'rb').read()).hexdigest()}")
    return {"validate": cmd_validate, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
