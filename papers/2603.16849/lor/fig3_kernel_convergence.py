"""Reconstruction of GIST (arXiv 2603.16849v4) Figure 3: convergence of finite-r
arc-cosine attention weights to their exact (r -> inf) limit on Cora.

Subcommands
  validate    tiny-graph checks against direct dense calculations (+ repo fastrp equivalence)
  repo-check  Cora: our graph/filter/sparse generator reproduce gist.fastrp.fastrp exactly
  run         compute relative Frobenius errors for one protocol variant; appends to CSV

See PROTOCOL.md for the frozen choices. Variants: P0, A1-P_sym, A2-R_degscale,
A3-center, A4-rownorm, A5-sparse_li (each differs from P0 in one choice).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import connected_components

VARIANTS = ["P0", "A1-P_sym", "A2-R_degscale", "A3-center", "A4-rownorm", "A5-sparse_li"]


# --------------------------------------------------------------------------- graph
def adjacency_from_edge_index(edge_index: np.ndarray, n: int) -> sp.csr_matrix:
    """Symmetrize and binarize exactly like gist/fastrp.py (cat both directions, clamp to 1)."""
    rows = np.concatenate([edge_index[0], edge_index[1]])
    cols = np.concatenate([edge_index[1], edge_index[0]])
    a = sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsr()
    a.sum_duplicates()
    a.data = np.minimum(a.data, 1.0)
    return a


def load_cora(root: str) -> tuple[np.ndarray, int]:
    from torch_geometric.datasets import Planetoid

    g = Planetoid(root=root, name="Cora", split="public")[0]
    return g.edge_index.numpy(), int(g.num_nodes)


# --------------------------------------------------------------------------- filter
def operator(a: sp.csr_matrix, kind: str) -> sp.csr_matrix:
    d = np.asarray(a.sum(axis=1)).ravel()
    if kind == "rw":
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0.0)
        return sp.diags(inv) @ a
    if kind == "sym":
        isq = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1)), 0.0)
        return sp.diags(isq) @ a @ sp.diags(isq)
    raise ValueError(kind)


def fastrp_filter(p: sp.csr_matrix, k: int) -> np.ndarray:
    """Dense f(P) = sum_{i=1..k} P^i via k sparse-dense products (float64)."""
    n = p.shape[0]
    cur = p.toarray()
    total = cur.copy()
    for _ in range(1, k):
        cur = p @ cur
        total += cur
    return np.ascontiguousarray(total)


def component_centering(a: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    _, lab = connected_components(a, directed=False)
    out = x.copy()
    for c in np.unique(lab):
        idx = lab == c
        out[idx] -= x[idx].mean(axis=0, keepdims=True)
    return out


# --------------------------------------------------------------------------- projections
def gaussian_projection(n: int, r: int, seed: int) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, r, generator=g, dtype=torch.float64).numpy()


def repo_sparse_projection(n: int, r: int, seed: int) -> np.ndarray:
    """Same draws, same order, same values as gist/fastrp.py (without the deg^-1/2 row scaling)."""
    g = torch.Generator().manual_seed(seed)
    s = math.sqrt(n)
    nnz = int(n / s) if n else 0
    rows = torch.cat([torch.randperm(n, device="cpu", generator=g)[:nnz].clone() for _ in range(r)])
    cols = torch.arange(r).repeat_interleave(nnz)
    signs = 2 * torch.randint(0, 2, (rows.numel(),), device="cpu", generator=g) - 1
    out = np.zeros((n, r))
    out[rows.numpy(), cols.numpy()] = signs.numpy().astype(np.float64) * math.sqrt(s)
    return out


def li_sparse_projection(n: int, r: int, seed: int) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    s = math.sqrt(n)
    u = torch.rand(n, r, generator=g, dtype=torch.float64).numpy()
    return math.sqrt(s) * ((u < 1 / (2 * s)).astype(np.float64) - (u > 1 - 1 / (2 * s)).astype(np.float64))


# --------------------------------------------------------------------------- kernels / weights
def arccos1_gram(x: np.ndarray) -> np.ndarray:
    """k1(x_i, x_j) = (1/pi)|x_i||x_j|[sin t + (pi - t) cos t] for all pairs (rows of x)."""
    g = x @ x.T
    nrm = np.sqrt(np.clip(np.diag(g), 0, None))
    denom = np.outer(nrm, nrm)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(denom > 0, g / np.where(denom > 0, denom, 1), 0.0)
    cos = np.clip(cos, -1.0, 1.0)
    t = np.arccos(cos)
    return denom * (np.sin(t) + (math.pi - t) * cos) / math.pi


def relu_gram(phi: np.ndarray) -> np.ndarray:
    f = np.maximum(phi, 0.0)
    return f @ f.T


def row_normalize(e: np.ndarray, active: np.ndarray) -> np.ndarray:
    e = e.copy()
    e[~active, :] = 0.0
    e[:, ~active] = 0.0
    z = e.sum(axis=1, keepdims=True)
    return np.where(z > 0, e / np.where(z > 0, z, 1), 0.0)


def rel_fro(est: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(est - ref) / np.linalg.norm(ref))


# --------------------------------------------------------------------------- variant plumbing
@dataclass
class Setup:
    variant: str
    exact_rows: np.ndarray  # N x N rows whose arc-cos kernel is the r->inf target (before row-norm option)
    linear_map: np.ndarray  # Phi = linear_map @ R
    rownorm: bool
    active: np.ndarray
    a_exact: np.ndarray  # exact row-normalized weights


def build_setup(a: sp.csr_matrix, k: int, variant: str, cache: dict) -> Setup:
    if variant not in VARIANTS:
        raise ValueError(variant)
    kind = "sym" if variant == "A1-P_sym" else "rw"
    if kind not in cache:
        cache[kind] = fastrp_filter(operator(a, kind), k)
    f = cache[kind]
    lin = f
    if variant == "A2-R_degscale":
        d = np.asarray(a.sum(axis=1)).ravel()
        lin = f * np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.0)[None, :]
    if variant == "A3-center":
        lin = component_centering(a, f)
    rownorm = variant == "A4-rownorm"
    norms = np.linalg.norm(lin, axis=1)
    active = norms > 1e-10 * norms.max()
    rows = lin / np.where(norms > 0, norms, 1)[:, None] if rownorm else lin
    a_exact = row_normalize(arccos1_gram(rows), active)
    return Setup(variant, rows, lin, rownorm, active, a_exact)


def estimate(setup: Setup, r_mat: np.ndarray) -> np.ndarray:
    phi = setup.linear_map @ r_mat
    if setup.rownorm:
        nr = np.linalg.norm(phi, axis=1)
        phi = phi / np.where(nr > 0, nr, 1)[:, None]
    return row_normalize(relu_gram(phi), setup.active)


def projection(kind: str, variant: str, n: int, r: int, seed: int) -> np.ndarray:
    if kind == "gaussian":
        return gaussian_projection(n, r, seed)
    if kind == "sparse":
        return li_sparse_projection(n, r, seed) if variant == "A5-sparse_li" else repo_sparse_projection(n, r, seed)
    raise ValueError(kind)


# --------------------------------------------------------------------------- repo equivalence
def our_repo_pipeline(edge_index: np.ndarray, n: int, r: int, k: int, seed: int, f_rw: np.ndarray | None = None,
                      return_prenorm: bool = False):
    """Full repo pipeline (A2+A3+A4 combined) rebuilt from our pieces; only for equivalence checks."""
    a = adjacency_from_edge_index(edge_index, n)
    f = fastrp_filter(operator(a, "rw"), k) if f_rw is None else f_rw
    d = np.asarray(a.sum(axis=1)).ravel()
    lin = f * np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.0)[None, :]
    phi = lin @ repo_sparse_projection(n, r, seed)
    phi = component_centering(a, phi)
    nr = np.linalg.norm(phi, axis=1)
    out = phi / np.maximum(nr, 1e-12)[:, None] * math.sqrt(r)
    return (out, nr) if return_prenorm else out


def repo_fastrp(edge_index: np.ndarray, n: int, r: int, k: int, seed: int) -> np.ndarray:
    from gist.fastrp import fastrp

    return fastrp(torch.as_tensor(edge_index, dtype=torch.long), n, r, k, seed).double().numpy()


# --------------------------------------------------------------------------- commands
def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {msg}", flush=True)


def cmd_validate(args: argparse.Namespace) -> int:
    from scipy.integrate import dblquad

    ok = True

    def check(name: str, cond: bool, detail: str) -> None:
        nonlocal ok
        ok &= bool(cond)
        log(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")

    # 11 nodes: 6-node non-bipartite component, 3-node path, 2-node edge; duplicate edge on purpose.
    ei = np.array(
        [[0, 0, 1, 1, 2, 3, 4, 0, 6, 7, 9, 0], [1, 2, 2, 3, 4, 4, 5, 1, 7, 8, 10, 1]], dtype=np.int64
    )
    n, k = 11, 6
    a = adjacency_from_edge_index(ei, n)
    ad = a.toarray()
    check("adjacency", np.array_equal(ad, ad.T) and ad.max() == 1 and np.trace(ad) == 0, "symmetric, binary, no self-loops")
    deg = ad.sum(1)

    for kind in ("rw", "sym"):
        p = operator(a, kind).toarray()
        p_direct = (ad / deg[:, None]) if kind == "rw" else ad / np.sqrt(np.outer(deg, deg))
        f_dense = sum(np.linalg.matrix_power(p_direct, i) for i in range(1, k + 1))
        f_iter = fastrp_filter(operator(a, kind), k)
        check(f"filter[{kind}] iterate==matrix_power", np.allclose(f_iter, f_dense, atol=1e-12) and np.allclose(p, p_direct),
              f"max|diff|={np.abs(f_iter - f_dense).max():.2e}")
        if kind == "sym":
            lam, u = np.linalg.eigh(p_direct)
            f_eig = (u * sum(lam**i for i in range(1, k + 1))) @ u.T
            check("filter[sym] == U f(Λ) U^T", np.allclose(f_eig, f_dense, atol=1e-10), f"max|diff|={np.abs(f_eig - f_dense).max():.2e}")
        if kind == "rw":
            # identity used to relate repo (rw + deg^-1/2 on R) and Algorithm 1 (sym)
            f_sym = sum(np.linalg.matrix_power(ad / np.sqrt(np.outer(deg, deg)), i) for i in range(1, k + 1))
            check("f(D^-1A) D^-1/2 == D^-1/2 f(D^-1/2AD^-1/2)",
                  np.allclose(f_dense / np.sqrt(deg)[None, :], f_sym / np.sqrt(deg)[:, None], atol=1e-12), "identity holds")

    f = fastrp_filter(operator(a, "rw"), k)
    k1 = arccos1_gram(f)
    loop = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ni, nj = math.sqrt(f[i] @ f[i]), math.sqrt(f[j] @ f[j])
            c = max(-1.0, min(1.0, (f[i] @ f[j]) / (ni * nj)))
            t = math.acos(c)
            loop[i, j] = ni * nj * (math.sin(t) + (math.pi - t) * math.cos(t)) / math.pi
    check("k1 vectorized == per-pair loop", np.allclose(k1, loop, rtol=1e-12, atol=1e-12), f"max|diff|={np.abs(k1 - loop).max():.2e}")

    # k1 == 2 E[ReLU(w.a) ReLU(w.b)] for w ~ N(0, I) via 2-D quadrature over (x, y) jointly Gaussian
    for (i, j) in [(0, 3), (0, 7), (6, 8)]:
        sa, sb = math.sqrt(f[i] @ f[i]), math.sqrt(f[j] @ f[j])
        rho = (f[i] @ f[j]) / (sa * sb)
        if abs(rho) > 0.999999:
            continue
        def dens(y, x):
            q = (x * x - 2 * rho * x * y + y * y) / (1 - rho * rho)
            return x * y * math.exp(-q / 2) / (2 * math.pi * math.sqrt(1 - rho * rho))
        val, _ = dblquad(dens, 0, 12, 0, 12, epsabs=1e-12, epsrel=1e-10)
        quad = 2 * sa * sb * val
        check(f"k1 == 2·E[ReLU·ReLU] quadrature ({i},{j}) rho={rho:+.3f}", abs(quad - k1[i, j]) <= 1e-7 * abs(k1[i, j]),
              f"quad={quad:.10g} closed={k1[i, j]:.10g}")

    act = np.ones(n, bool)
    a_ex = row_normalize(k1, act)
    check("rows sum to 1", np.allclose(a_ex.sum(1), 1, atol=1e-14), f"max|rowsum-1|={np.abs(a_ex.sum(1) - 1).max():.1e}")
    r0 = gaussian_projection(n, 512, 0)
    e1 = row_normalize(relu_gram(f @ r0), act)
    e2 = row_normalize(relu_gram(f @ (7.3 * r0)), act)
    check("Â invariant to scaling R", np.allclose(e1, e2, atol=1e-14), f"max|diff|={np.abs(e1 - e2).max():.1e}")
    a_ex_scaled = row_normalize(arccos1_gram(3.0 * f), act)
    check("A invariant to scaling rows globally", np.allclose(a_ex, a_ex_scaled, atol=1e-14), "ok")

    # Monte-Carlo Gaussian estimate converges to exact (tiny graph only)
    rs, errs = [1000, 10000, 100000, 1000000], []
    for r in rs:
        e = []
        for seed in range(3):
            e.append(rel_fro(row_normalize(relu_gram(f @ gaussian_projection(n, r, 100 + seed)), act), a_ex))
        errs.append(float(np.mean(e)))
    slope = np.polyfit(np.log(rs), np.log(errs), 1)[0]
    log("tiny-graph Gaussian MC rel. Frobenius error: " + ", ".join(f"r={r}: {x:.2e}" for r, x in zip(rs, errs)))
    check("MC error -> 0 at rate ~ r^-1/2", errs[-1] < 5e-3 and -0.65 < slope < -0.35, f"slope={slope:.3f}")

    # sparse generator count/values
    rsp = repo_sparse_projection(2708, 4, 0)
    check("repo sparse R: 52 nonzeros/column, values ±2708^(1/4)",
          all((rsp[:, c] != 0).sum() == 52 for c in range(4)) and np.allclose(np.abs(rsp[rsp != 0]), 2708 ** 0.25),
          f"nnz/col={[(rsp[:, c] != 0).sum() for c in range(4)]}")

    # repo equivalence on the tiny graph
    if args.repo:
        sys.path.insert(0, args.repo)
        for seed in (0, 5):
            ours, pre = our_repo_pipeline(ei, n, 64, k, seed, return_prenorm=True)
            theirs = repo_fastrp(ei, n, 64, k, seed)
            # rows whose centered embedding is exactly 0 in exact arithmetic: repo (float32) may
            # normalize rounding residue to full norm; excluded and reported.
            degen = pre < 1e-9 * pre.max()
            good = np.allclose(ours[~degen], theirs[~degen], atol=1e-5)
            check(f"tiny: our A2+A3+A4 pipeline == gist.fastrp.fastrp (seed {seed}, r=64)", good,
                  f"max|diff| non-degenerate rows={np.abs(ours[~degen] - theirs[~degen]).max():.2e}; "
                  f"degenerate rows {np.flatnonzero(degen).tolist()} (repo row norms {np.linalg.norm(theirs[degen], axis=1).round(3).tolist()})")
    log("VALIDATION " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def cmd_repo_check(args: argparse.Namespace) -> int:
    sys.path.insert(0, args.repo)
    ei, n = load_cora(args.data)
    ok = True
    for seed in (0, 1):
        t = time.time()
        theirs = repo_fastrp(ei, n, args.r, args.k, seed)
        ours, pre = our_repo_pipeline(ei, n, args.r, args.k, seed, return_prenorm=True)
        degen = pre < 1e-9 * pre.max()
        o, th = ours[~degen], theirs[~degen]
        d = np.abs(o - th).max()
        cos = np.sum(o * th, 1) / (np.linalg.norm(o, axis=1) * np.linalg.norm(th, axis=1))
        # repo runs in float32 over 128 powers; criterion: row cosine > 1-1e-6 and max|diff| < 1e-2 (entries have row norm sqrt(r))
        good = cos.min() > 1 - 1e-6 and d < 1e-2
        ok &= good
        log(f"{'PASS' if good else 'FAIL'}  Cora r={args.r} k={args.k} seed={seed}: max|ours-repo|={d:.2e}, min row cosine={cos.min():.8f}, "
            f"degenerate rows excluded={int(degen.sum())} (repo norms of those: {np.unique(np.linalg.norm(theirs[degen], axis=1).round(2)).tolist()}) ({time.time()-t:.1f}s)")
    return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    torch.set_num_threads(os.cpu_count() or 1)
    ei, n = load_cora(args.data)
    a = adjacency_from_edge_index(ei, n)
    log(f"Cora: N={n}, directed edges={a.nnz}, components={connected_components(a, directed=False)[0]}")
    cache: dict = {}
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["variant", "projection", "r", "seed", "k", "rel_frobenius_error", "n_active", "seconds"])
        for variant in args.variants:
            t0 = time.time()
            s = build_setup(a, args.k, variant, cache)
            log(f"{variant}: exact weights built in {time.time()-t0:.1f}s; active nodes {int(s.active.sum())}/{n}")
            projs = ["sparse"] if variant == "A5-sparse_li" else args.projections
            for proj in projs:
                for r in args.dims:
                    for seed in args.seeds:
                        t = time.time()
                        err = rel_fro(estimate(s, projection(proj, variant, n, r, seed)), s.a_exact)
                        w.writerow([variant, proj, r, seed, args.k, f"{err:.8e}", int(s.active.sum()), f"{time.time()-t:.2f}"])
                        fh.flush()
                        if args.print_errors:
                            log(f"{variant} {proj} r={r} seed={seed}: {err:.6f}")
                        else:
                            log(f"{variant} {proj} r={r} seed={seed}: done ({time.time()-t:.1f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--repo", default=None, help="path to the pinned gist repo (enables fastrp equivalence)")
    c = sub.add_parser("repo-check")
    c.add_argument("--repo", required=True)
    c.add_argument("--data", default="data/Cora")
    c.add_argument("--r", type=int, default=64)
    c.add_argument("--k", type=int, default=128)
    r = sub.add_parser("run")
    r.add_argument("--data", default="data/Cora")
    r.add_argument("--k", type=int, default=128)
    r.add_argument("--dims", type=int, nargs="+", default=[64, 256, 1024])
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    r.add_argument("--projections", nargs="+", default=["gaussian", "sparse"])
    r.add_argument("--variants", nargs="+", default=["P0"], choices=VARIANTS)
    r.add_argument("--out", default="errors.csv")
    r.add_argument("--print-errors", action="store_true")
    args = ap.parse_args()
    return {"validate": cmd_validate, "repo-check": cmd_repo_check, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
