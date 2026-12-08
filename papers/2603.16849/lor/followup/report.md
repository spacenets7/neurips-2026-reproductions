# GIST Figure 3 follow-up: 10 paired seeds, CPU

**Result.** On the primary metric (P0, ReLU-feature estimator, full Cora), the r=256 error is **15.46 ± 1.35% for Gaussian
projections (slope −0.50)** and **106.40 ± 4.83% for sparse projections (slope −0.20)**. All 16 conditions fall outside the paper's
2–3%. The estimator causes the largest differences: the sparse curve's plateau belongs to the ReLU-feature estimator. With the
closed-form arc-cos estimator on the same draws, sparse converges at r^-1/2 (slope −0.54 for P0, −0.50 for REPO). Scope and
preprocessing matter mainly for sparse + ReLU, through Cora's 77 small components.

Frozen protocol: `FOLLOWUP_PROTOCOL.md` (commit f1dc35f, made before any follow-up error). The pilot module is imported unchanged
(sha256 7afc0c7b…), and the pilot files in `../` were verified unchanged by sha256. Seeds 0–1 of P0/relu/full reproduce the pilot CSV
exactly (max abs diff 0.0).

## r=256 (mean ± sd over 10 seeds) and fitted slope (OLS of log mean error on log r, r ∈ {64, 256, 1024})
| pipeline | proj | estimator | full (primary) | slope | lcc (diagnostic) | slope |
|---|---|---|---|---|---|---|
| P0 | gaussian | relu | **15.46 ± 1.35%** | −0.50 | 10.08 ± 1.55% | −0.50 |
| P0 | gaussian | arccos | 10.32 ± 0.51% | −0.51 | 6.65 ± 0.54% | −0.51 |
| P0 | sparse | relu | **106.40 ± 4.83%** | −0.20 | 19.43 ± 1.78% | −0.24 |
| P0 | sparse | arccos | 17.69 ± 1.11% | −0.54 | 8.98 ± 1.29% | −0.41 |
| REPO | gaussian | relu | 14.22 ± 0.62% | −0.49 | 14.09 ± 0.65% | −0.49 |
| REPO | gaussian | arccos | 8.68 ± 0.25% | −0.50 | 8.61 ± 0.27% | −0.50 |
| REPO | sparse | relu | 32.14 ± 0.69% | −0.28 | 27.86 ± 0.73% | −0.28 |
| REPO | sparse | arccos | 8.70 ± 0.15% | −0.50 | 8.63 ± 0.16% | −0.50 |

`summary_followup.md` has r=64/1024 means, per-seed slope mean ± sd, and every paired difference.

## Attribution (paired differences per seed at r=256, percentage points)
- **Estimator (arccos − relu).** Lower in every cell. Gaussian: −3.4 to −5.5 pts, about a third of the error. Sparse: −10 to −89 pts.
  The ReLU-feature dot product with very sparse R (52 nonzeros per column) appears to converge to a biased limit, giving slopes of
  −0.20 to −0.28. The arc-cos estimator sees only the projected Gram (norms and angles) and converges at −0.5. Under REPO, sparse and
  Gaussian arc-cos estimates are then almost identical (8.70 vs 8.68%).
- **Preprocessing (REPO − P0).**
  - Gaussian: small and sign-dependent. Full scope: −1.2 (relu), −1.6 (arccos). LCC scope: +4.0 (relu), +2.0 (arccos).
  - Sparse: large only in one case, relu + full scope (−74.3 ± 5.1). In the LCC it goes the other way (+8.4).
  - Arc-cos + sparse: −9.0 for full scope, −0.4 for LCC.
- **Scope (lcc − full).** In P0 the restriction removes most of the sparse-relu error (−87.0 ± 4.9) and 3.7–8.7 pts elsewhere. In REPO
  scope barely matters (≤ 0.13 pts) except sparse relu (−4.3). So under P0, most of the sparse-relu error comes from the 223 nodes
  outside the LCC and their cross-component entries. Centering zeroes 123 of those nodes, and row normalization equalizes the rest.
- These effects interact and are not additive. For example, preprocessing helps sparse relu at full scope but hurts it in the LCC.

## Not decided here
None of these conditions reproduces 2–3%. Per the protocol, no metric or variant was chosen for being closer. The Gaussian
ReLU-feature error at full scope is 2.47/√r (P0) and 2.28/√r (REPO). Hypothesis (untested): the
paper's number is a different aggregate (per-row, averaged over seeds before scoring, or on attention outputs) or uses other
settings (4 heads, θ≠0).

## Commands (Python 3.12.3, torch 2.14.1+cpu, torch-geometric 2.8.1, scipy 1.18.1, numpy 2.5.4, einops 0.8.2; repo @ ada446b)
```bash
cd fig3/followup && export PYTHONWARNINGS=ignore
python fig3_followup.py preflight --repo ../../repo     # tiny-graph checks + Cora REPO == gist.fastrp (≈10 s)
python fig3_followup.py run --dims 64 256 1024 --seeds 0 1 2 3 4 5 6 7 8 9 --projections gaussian sparse --out errors_followup.csv   # 141 s wall
python fig3_followup.py summarize --csv errors_followup.csv --out summary_followup.md
```
Hardware: 2 vCPU Xeon @2.8 GHz, 3 GB RAM (peak about 1 GB). No paid compute.
