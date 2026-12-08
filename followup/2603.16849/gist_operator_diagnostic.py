"""GIST 2603.16849 follow-up: controlled-input diagnostic of the released gauge-invariant attention operator.

Protocol: PROTOCOL.md (frozen, git ca84f91, before this script was run).
  E1s  exact population weights for the i.i.d. Li law (supplementary to the attached script)
  E2   exact-quadrature inputs through the released operator (sparse fixed-support, i.i.d. Li, Gaussian)
  E3   Monte Carlo projection streams (released sparse sampler vs Gaussian), seeds 8101-8140

Usage: python gist_operator_diagnostic.py --repo <pinned gist checkout> --out results
"""

import argparse
import csv
import json
import math
import platform
import sys
import time
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import torch

N, S = 100, 10
EPS = 1e-6
WIDTHS = (256, 1024, 4096, 16384)
SEEDS = tuple(range(8101, 8141))
PAIRS = {
    "coord": np.eye(2, N),
    "rot": np.vstack((np.eye(1, N, 0) + np.eye(1, N, 1), np.eye(1, N, 0) - np.eye(1, N, 1))) / math.sqrt(2),
}
BASIS2 = {"coord": ((1, 0), (0, 1)), "rot": ((1, 1), (1, -1))}  # rot scaled by 1/sqrt2 -> squared scale 1/2
SQSCALE = {"coord": Fraction(1), "rot": Fraction(1, 2)}


# ---------------------------------------------------------------- exact laws on the two relevant coordinates
def fixed_support_law():
    """(c1, c2) in {-1,0,1}^2 with exact probabilities for the released sampler (s of n rows, random signs)."""
    law = {}
    for col in product((-1, 0, 1), repeat=2):
        hits = sum(c != 0 for c in col)
        outside = S - hits
        if not 0 <= outside <= N - 2:
            continue
        law[col] = Fraction(comb(N - 2, outside), comb(N, S) * 2 ** hits)
    assert sum(law.values()) == 1
    return law


def iid_li_law():
    """Each entry independently +-1 w.p. 1/(2s), 0 w.p. 1 - 1/s (times sqrt(s))."""
    p1 = {-1: Fraction(1, 2 * S), 0: 1 - Fraction(1, S), 1: Fraction(1, 2 * S)}
    law = {(a, b): p1[a] * p1[b] for a in (-1, 0, 1) for b in (-1, 0, 1)}
    assert sum(law.values()) == 1
    return law


def exact_gram(law, pair, magnitude_sq):
    """Population Gram E[relu(a_i.r) relu(a_j.r)] in exact rationals; magnitude_sq = squared entry magnitude."""
    basis, sq = BASIS2[pair], SQSCALE[pair]
    g = [[Fraction(0)] * 2 for _ in range(2)]
    for col, p in law.items():
        f = [max(0, sum(a * b for a, b in zip(row, col))) for row in basis]
        for i in range(2):
            for j in range(2):
                g[i][j] += p * sq * magnitude_sq * f[i] * f[j]
    return g


def weights_from_gram(g, eps=0.0):
    g = np.array([[float(x) for x in row] for row in g])
    return g / (g.sum(1)[:, None] + eps)


# ---------------------------------------------------------------- operators
def released_W(module_cls, phi32):
    m = module_cls(2, 1, 0.0)
    with torch.no_grad():
        m.vw.weight.copy_(torch.eye(2))
        m.proj.weight.copy_(torch.eye(2))
        m.proj.bias.zero_()
        out = m(phi32, torch.eye(2), None, 1)
        q = torch.relu(phi32 - m.threshold.repeat_interleave(phi32.shape[-1]))
        denom = q.float() @ q.float().sum(0)  # attention.py:41 with one head
    return out.double().numpy(), denom.double().numpy()


def numpy_W(phi):
    f = np.maximum(phi, 0.0)
    g = f @ f.T
    rs = g.sum(1)
    return g / (rs[:, None] + EPS), rs


def capture_released_projection(fastrp, seed, width):
    """Released fastrp() on a 100-node cycle; capture `projection` at fastrp.py:88 and undo deg^-1/2 (deg = 2)."""
    src = torch.arange(N)
    edge_index = torch.stack((src, (src + 1) % N))
    captured, original = {}, torch.sparse.mm

    def spy(a, b):
        if "projection" not in captured:
            captured["projection"] = b.to_dense().clone()
        return original(a, b)

    torch.sparse.mm = spy
    try:
        fastrp(edge_index, N, width, 1, seed)
    finally:
        torch.sparse.mm = original
    return captured["projection"].double() * math.sqrt(2.0)


def transcribed_sampler(seed, width):
    g = torch.Generator().manual_seed(seed)
    s = int(N / math.sqrt(N))
    rows = torch.cat([torch.randperm(N, generator=g)[:s] for _ in range(width)])
    cols = torch.arange(width).repeat_interleave(s)
    signs = 2 * torch.randint(0, 2, (rows.numel(),), generator=g) - 1
    dense = torch.zeros(N, width, dtype=torch.float64)
    dense[rows, cols] = signs.double() * math.sqrt(N / s)
    return dense


# ---------------------------------------------------------------- experiments
def e1_supplement():
    out = {}
    for lawname, law, msq in (("fixed_support", fixed_support_law(), Fraction(N, S)),
                              ("iid_li", iid_li_law(), Fraction(S))):
        for pair in PAIRS:
            g = exact_gram(law, pair, msq)
            w = [[g[i][j] / (g[i][0] + g[i][1]) for j in range(2)] for i in range(2)]
            out[f"{lawname}/{pair}"] = {"gram": [[str(x) for x in r] for r in g],
                                        "cross_weight": str(w[0][1]), "cross_weight_float": float(w[0][1])}
    out["gaussian/either"] = {"gram": [["1/2", "1/(2 pi)"], ["1/(2 pi)", "1/2"]], "cross_weight": "1/(pi+1)",
                              "cross_weight_float": 1 / (math.pi + 1)}
    assert out["fixed_support/coord"]["cross_weight"] == "1/23"
    assert out["fixed_support/rot"]["cross_weight"] == "5/16"
    return out


def e2(module_cls):
    rows = []
    laws = {"fixed_support": (fixed_support_law(), 2e-6), "iid_li": (iid_li_law(), 2e-6)}
    for lawname, (law, tol) in laws.items():
        cols = np.array([[math.sqrt(float(p)) * c for c in col] for col, p in law.items()]).T  # 2 x 9 on coords 0,1
        for pair in PAIRS:
            r_w = np.zeros((N, cols.shape[1]))
            r_w[:2] = cols
            phi = PAIRS[pair] @ r_w
            g_star = exact_gram(law, pair, Fraction(1))
            w_star = weights_from_gram(g_star, EPS)
            w_rel, den = released_W(module_cls, torch.from_numpy(phi).float())
            w_np, rs = numpy_W(phi.astype(np.float32).astype(np.float64))
            rows.append(dict(experiment="E2", law=lawname, pair=pair, columns=cols.shape[1],
                             released_cross=float(w_rel[0, 1]), exact_cross=float(w_star[0, 1]),
                             max_abs_released_vs_exact=float(np.abs(w_rel - w_star).max()),
                             max_abs_released_vs_numpy=float(np.abs(w_rel - w_np).max()),
                             min_released_denominator=float(den.min()), min_numpy_rowsum=float(rs.min()),
                             tol_vs_exact=tol))
    M = 65536
    t = 2 * math.pi * (np.arange(M) + 0.5) / M
    cols = math.sqrt(2.0 / M) * np.vstack((np.cos(t), np.sin(t)))
    for pair in PAIRS:
        r_w = np.zeros((N, M))
        r_w[:2] = cols
        phi = PAIRS[pair] @ r_w
        g_star = np.array([[0.5, 1 / (2 * math.pi)], [1 / (2 * math.pi), 0.5]])
        w_star = g_star / (g_star.sum(1)[:, None] + EPS)
        w_rel, den = released_W(module_cls, torch.from_numpy(phi).float())
        w_np, rs = numpy_W(phi.astype(np.float32).astype(np.float64))
        rows.append(dict(experiment="E2", law="gaussian_angular_quadrature", pair=pair, columns=M,
                         released_cross=float(w_rel[0, 1]), exact_cross=float(w_star[0, 1]),
                         max_abs_released_vs_exact=float(np.abs(w_rel - w_star).max()),
                         max_abs_released_vs_numpy=float(np.abs(w_rel - w_np).max()),
                         min_released_denominator=float(den.min()), min_numpy_rowsum=float(rs.min()),
                         tol_vs_exact=1e-5))
    for r in rows:
        r["pass"] = bool(r["max_abs_released_vs_exact"] <= r["tol_vs_exact"]
                         and r["max_abs_released_vs_numpy"] <= 1e-6
                         and r["min_released_denominator"] > 0 and r["min_numpy_rowsum"] > 0)
    return rows


def limits():
    fs = e1_supplement()
    lim = {}
    for pair in PAIRS:
        g = exact_gram(fixed_support_law(), pair, Fraction(N, S))
        lim[("sparse", pair)] = float(weights_from_gram(g, EPS)[0, 1])
        lim[("gaussian", pair)] = (1 / (2 * math.pi)) / (0.5 + 1 / (2 * math.pi) + EPS)
    return lim, fs


def e3(module_cls, fastrp, out):
    lim, _ = limits()
    raw, checks = [], []
    rmax = max(WIDTHS)
    for seed in SEEDS:
        r_sparse = capture_released_projection(fastrp, seed, rmax)
        r_tr = transcribed_sampler(seed, rmax)
        nnz = (r_sparse != 0).sum(0)
        checks.append(dict(seed=seed, nnz_min=int(nnz.min()), nnz_max=int(nnz.max()),
                           max_abs_value_dev=float((r_sparse[r_sparse != 0].abs() - math.sqrt(10)).abs().max()),
                           support_equal=bool(torch.equal(r_sparse != 0, r_tr != 0)),
                           signs_equal=bool(torch.equal(torch.sign(r_sparse), torch.sign(r_tr)))))
        r_gauss = torch.randn(N, rmax, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        streams = [("sparse", "nested", r_sparse.numpy()), ("gaussian", "nested", r_gauss.numpy())]
        for law, mode, rmat in streams:
            for pname, a in PAIRS.items():
                for r in WIDTHS:
                    phi32 = torch.from_numpy(a @ rmat[:, :r] / math.sqrt(r)).float()
                    w_rel, den = released_W(module_cls, phi32)
                    w_np, rs = numpy_W(phi32.double().numpy())
                    raw.append(dict(experiment="E3", law=law, stream=mode, pair=pname, seed=seed, r=r,
                                    c_r=float((w_rel[0, 1] + w_rel[1, 0]) / 2), w01=float(w_rel[0, 1]),
                                    w10=float(w_rel[1, 0]), parity=float(np.abs(w_rel - w_np).max()),
                                    min_denominator=float(den.min()), min_rowsum=float(rs.min())))
        for r in WIDTHS:  # secondary: direct released call at width r (independent draw per r)
            rd = capture_released_projection(fastrp, seed, r).numpy()
            for pname, a in PAIRS.items():
                phi32 = torch.from_numpy(a @ rd / math.sqrt(r)).float()
                w_rel, den = released_W(module_cls, phi32)
                w_np, rs = numpy_W(phi32.double().numpy())
                raw.append(dict(experiment="E3", law="sparse", stream="direct", pair=pname, seed=seed, r=r,
                                c_r=float((w_rel[0, 1] + w_rel[1, 0]) / 2), w01=float(w_rel[0, 1]),
                                w10=float(w_rel[1, 0]), parity=float(np.abs(w_rel - w_np).max()),
                                min_denominator=float(den.min()), min_rowsum=float(rs.min())))
    with open(out / "e3_seed_level.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(raw[0]))
        w.writeheader()
        w.writerows(raw)
    summary = {}
    for law, mode in (("sparse", "nested"), ("gaussian", "nested"), ("sparse", "direct")):
        for pname in PAIRS:
            own = lim[(law, pname)]
            other = lim[("gaussian", pname)] if law == "sparse" else lim[("sparse", pname)]
            per_r = {}
            for r in WIDTHS:
                cs = np.array([x["c_r"] for x in raw if (x["law"], x["stream"], x["pair"], x["r"]) == (law, mode, pname, r)])
                sd = float(cs.std(ddof=1))
                per_r[r] = dict(n=len(cs), mean=float(cs.mean()), sd=sd, se=sd / math.sqrt(len(cs)),
                                rms_err_own=float(np.sqrt(((cs - own) ** 2).mean())),
                                mean_err_own=float(cs.mean() - own), mean_err_other=float(cs.mean() - other))
            slope = float(np.polyfit(np.log(WIDTHS), np.log([per_r[r]["rms_err_own"] for r in WIDTHS]), 1)[0])
            top = per_r[rmax]
            a_ok = abs(top["mean_err_own"]) <= 3 * top["se"] + 1e-4
            b_ok = -0.8 <= slope <= -0.2
            cz = abs(top["mean_err_other"]) / top["se"]
            cell = [x for x in raw if (x["law"], x["stream"], x["pair"]) == (law, mode, pname)]
            summary[f"{law}/{mode}/{pname}"] = dict(
                own_limit=own, other_limit=other, per_r=per_r, rms_slope=slope,
                a_own_limit_consistent=a_ok, a_z=abs(top["mean_err_own"]) / top["se"], b_rate_ok=b_ok,
                approaches_own_limit=a_ok and b_ok, c_z_vs_other=cz, c_separated=cz >= 10,
                max_parity=max(x["parity"] for x in cell), min_denominator=min(x["min_denominator"] for x in cell),
                parity_pass=max(x["parity"] for x in cell) <= 1e-5,
                denominators_positive=min(x["min_denominator"] for x in cell) > 0)
    return summary, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    from gist.attention import _GaugeInvariantAttention
    from gist.fastrp import fastrp

    torch.set_num_threads(2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    e1s = e1_supplement()
    (out / "e1_exact_population.json").write_text(json.dumps(e1s, indent=2))
    e2rows = e2(_GaugeInvariantAttention)
    with open(out / "e2_exact_quadrature.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(e2rows[0]))
        w.writeheader()
        w.writerows(e2rows)
    t2 = time.time()
    e3sum, checks = e3(_GaugeInvariantAttention, fastrp, out)
    summary = dict(
        e1_supplement=e1s, e2=e2rows, e2_all_pass=all(r["pass"] for r in e2rows),
        e3=e3sum, e3_sampler_checks_all_ok=all(c["nnz_min"] == c["nnz_max"] == 10 and c["max_abs_value_dev"] < 1e-12
                                               and c["support_equal"] and c["signs_equal"] for c in checks),
        e3_sampler_checks=checks, seeds=list(SEEDS), widths=list(WIDTHS),
        runtime_seconds=dict(e1_e2=t2 - t0, e3=time.time() - t2),
        versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                      platform=platform.platform()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("e3_sampler_checks", "e1_supplement")}, indent=1))


if __name__ == "__main__":
    main()
