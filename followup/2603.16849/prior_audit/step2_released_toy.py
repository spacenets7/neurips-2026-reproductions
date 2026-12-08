"""Step 2: released FastRP sampler + released gauge-invariant attention on controlled rows.

Protocol: PROTOCOL_step2.md (frozen before this script was run).
Usage: python step2_released_toy.py --repo gist --out results/step2
"""

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

N, S = 100, 10
WIDTHS = (256, 2048, 8192)
SEEDS = (7301, 7302, 7303, 7304, 7305)
EPS = 1e-6
PARITY_TOL = 1e-5


def capture_released_projection(fastrp, seed, width):
    """Run the released fastrp() on a 100-node cycle and capture `projection` (fastrp.py:88)."""
    src = torch.arange(N)
    edge_index = torch.stack((src, (src + 1) % N))           # undirected cycle; fastrp symmetrizes (l.47)
    captured = {}
    original = torch.sparse.mm

    def spy(a, b):
        if "projection" not in captured:
            captured["projection"] = b.to_dense().clone()
        return original(a, b)

    torch.sparse.mm = spy
    try:
        fastrp(edge_index, N, width, 1, seed)
    finally:
        torch.sparse.mm = original
    return captured["projection"].double() * math.sqrt(2.0)   # undo deg^-1/2 with deg = 2 (l.83)


def reimplemented_sampler(seed, width):
    """Independent transcription of fastrp.py:68-79 for a parity check of supports and signs."""
    g = torch.Generator().manual_seed(seed)
    s = int(N / math.sqrt(N))
    rows = torch.cat([torch.randperm(N, generator=g)[:s] for _ in range(width)])
    cols = torch.arange(width).repeat_interleave(s)
    signs = 2 * torch.randint(0, 2, (rows.numel(),), generator=g) - 1
    dense = torch.zeros(N, width, dtype=torch.float64)
    dense[rows, cols] = signs.double() * math.sqrt(N / s)
    return dense


def exact_limits():
    diag = 0.5
    off = {
        ("sparse", "coord"): (S - 1) / (4 * (N - 1)),
        ("sparse", "rot"): (N - S) / (4 * (N - 1)),
        ("gaussian", "coord"): 1 / (2 * math.pi),
        ("gaussian", "rot"): 1 / (2 * math.pi),
    }
    return {k: v / (diag + v + EPS) for k, v in off.items()}


def released_attention_matrix(module_cls, phi32):
    m = module_cls(2, 1, 0.0)
    with torch.no_grad():
        m.vw.weight.copy_(torch.eye(2))
        m.proj.weight.copy_(torch.eye(2))
        m.proj.bias.zero_()
        out = m(phi32, torch.eye(2), None, 1)
        q = torch.relu(phi32 - m.threshold.repeat_interleave(phi32.shape[-1]))
        denom = q.float() @ q.float().sum(0)                  # attention.py:41, one head
    return out.double().numpy(), denom.double().numpy()


def independent_attention_matrix(phi):
    f = np.maximum(phi, 0.0)
    g = f @ f.T
    rs = g.sum(1)
    return g / (rs[:, None] + EPS), rs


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
    pairs = {
        "coord": np.eye(2, N),
        "rot": np.vstack((np.eye(1, N, 0) + np.eye(1, N, 1), np.eye(1, N, 0) - np.eye(1, N, 1))) / math.sqrt(2),
    }
    for name, a in pairs.items():
        assert np.allclose(a @ a.T, np.eye(2)), name
    limits = exact_limits()
    rows, sampler_checks = [], []
    for seed in SEEDS:
        r_sparse = capture_released_projection(fastrp, seed, max(WIDTHS))
        r_reimp = reimplemented_sampler(seed, max(WIDTHS))
        nnz = (r_sparse != 0).sum(0)
        sampler_checks.append({
            "seed": seed,
            "nnz_per_column_min": int(nnz.min()), "nnz_per_column_max": int(nnz.max()),
            "max_abs_value_dev_from_sqrt10": float((r_sparse[r_sparse != 0].abs() - math.sqrt(10)).abs().max()),
            "same_support_as_reimplementation": bool(torch.equal(r_sparse != 0, r_reimp != 0)),
            "same_signs_as_reimplementation": bool(torch.equal(torch.sign(r_sparse), torch.sign(r_reimp))),
            "max_abs_diff_vs_reimplementation": float((r_sparse - r_reimp).abs().max()),
            "empirical_E_rrT_diag_mean": float((r_sparse ** 2).mean()),
        })
        r_gauss = torch.randn(N, max(WIDTHS), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        for law, rmat in (("sparse", r_sparse.numpy()), ("gaussian", r_gauss.numpy())):
            for pname, a in pairs.items():
                for r in WIDTHS:
                    phi32 = torch.from_numpy(a @ rmat[:, :r] / math.sqrt(r)).float()
                    w_rel, den_rel = released_attention_matrix(_GaugeInvariantAttention, phi32)
                    w_ind, den_ind = independent_attention_matrix(phi32.double().numpy())
                    c = 0.5 * (w_ind[0, 1] + w_ind[1, 0])
                    rows.append({
                        "law": law, "pair": pname, "seed": seed, "r": r,
                        "W00_released": w_rel[0, 0], "W01_released": w_rel[0, 1],
                        "W10_released": w_rel[1, 0], "W11_released": w_rel[1, 1],
                        "W00_indep": w_ind[0, 0], "W01_indep": w_ind[0, 1],
                        "W10_indep": w_ind[1, 0], "W11_indep": w_ind[1, 1],
                        "parity_max_abs": float(np.abs(w_rel - w_ind).max()),
                        "min_denominator_released": float(den_rel.min()),
                        "min_denominator_indep": float(den_ind.min()),
                        "cross_weight": c,
                        "own_limit": limits[(law, pname)],
                        "err_own_limit": c - limits[(law, pname)],
                        "err_arccos_limit": c - limits[("gaussian", pname)],
                    })
    with open(out / "seed_level.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Pre-registered diagnostics
    summary = {"cells": {}, "criteria": {}}
    parity_max = max(x["parity_max_abs"] for x in rows)
    min_den = min(min(x["min_denominator_released"], x["min_denominator_indep"]) for x in rows)
    summary["criteria"]["parity_tolerance"] = PARITY_TOL
    summary["criteria"]["parity_max_observed"] = parity_max
    summary["criteria"]["parity_pass_all_cells"] = parity_max <= PARITY_TOL
    summary["criteria"]["min_denominator_observed"] = min_den
    summary["criteria"]["all_denominators_positive"] = min_den > 0
    for law in ("sparse", "gaussian"):
        for pname in pairs:
            key = f"{law}/{pname}"
            own = limits[(law, pname)]
            other = limits[("gaussian", pname)] if law == "sparse" else limits[("sparse", pname)]
            per_r = {}
            for r in WIDTHS:
                cs = np.array([x["cross_weight"] for x in rows if x["law"] == law and x["pair"] == pname and x["r"] == r])
                per_r[r] = {
                    "mean": float(cs.mean()), "sd": float(cs.std(ddof=1)), "se": float(cs.std(ddof=1) / math.sqrt(len(cs))),
                    "rms_err_own": float(np.sqrt(np.mean((cs - own) ** 2))),
                    "mean_err_own": float(cs.mean() - own), "mean_err_other": float(cs.mean() - other),
                }
            slope = float(np.polyfit(np.log(WIDTHS), np.log([per_r[r]["rms_err_own"] for r in WIDTHS]), 1)[0])
            top = per_r[max(WIDTHS)]
            a_ok = abs(top["mean_err_own"]) <= 3 * top["se"] + 1e-4
            b_ok = -0.8 <= slope <= -0.2
            c_z = abs(top["mean_err_other"]) / top["se"]
            summary["cells"][key] = {
                "own_limit": own, "other_limit": other, "per_r": per_r, "rms_slope": slope,
                "a_own_limit_consistent_at_8192": a_ok, "b_rate_in_[-0.8,-0.2]": b_ok,
                "approaches_own_limit": a_ok and b_ok,
                "c_z_vs_other_limit_at_8192": c_z, "c_separated_from_other_limit": c_z >= 10,
            }
    summary["sampler_checks"] = sampler_checks
    summary["runtime_seconds"] = time.time() - t0
    summary["versions"] = {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "platform": platform.platform(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
