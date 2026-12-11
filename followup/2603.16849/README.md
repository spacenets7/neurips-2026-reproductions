# GIST 2603.16849 · Figure 3 follow-up

**Figure 3 stays inconclusive. The Cora replay is pending until the original Figure 3 protocol is established.** The
official-operator diagnostic below is a separate, completed result: the released attention operator, fed the released
FastRP sparse projections, converges to a limit that depends on more than the input Gram matrix. Two query pairs with the
same Gram matrix get cross weights of 1/23 and 5/16, while Gaussian projections give 1/(π+1) ≈ 0.2415 for both.

Frozen protocol: [PROTOCOL.md](PROTOCOL.md) (git `ca84f91`, committed before E2/E3 ran, one post-run amendment).
Pins: release `ibm/gist-neurips-2026@ada446b7`, packet `e3184d7b`, env = `papers/2603.16849/lor/requirements-lock.txt` (+pyyaml),
see [env_freeze.txt](env_freeze.txt). Compute: 57 s wall, 0.5 GB peak RSS, unpaid 2-vCPU sandbox. No paid or GPU compute.

## Results

### 1 · Controlled-input kernel test (official operator, one head, θ = 0, identity values)
Queries are two rows in R^100 with Gram I: `coord` = (e1, e2), `rot` = ((e1+e2)/√2, (e1−e2)/√2).

| Law | coord cross weight | rot cross weight | Same for equal Gram? |
|---|---|---|---|
| Released FastRP fixed support (n=100, s=10) | **1/23 = 0.04348** | **5/16 = 0.3125** | no |
| i.i.d. Li et al. sparse (supplementary) | 1/21 = 0.04762 | 9/29 = 0.31034 | no |
| Gaussian | 1/(π+1) = 0.24145 | 1/(π+1) = 0.24145 | yes |

- **E1** (exact rationals): the attached `check_sparse_relu_population.py` reproduces 1/23, 5/16 and 1/(π+1). Its output is
  identical to the prior audit's output ([results/e1_attached_script_output.json](results/e1_attached_script_output.json)).
- **E2, the exact counterexample through the released operator.** Exact-quadrature inputs were passed through
  `_GaugeInvariantAttention(dim=2, num_heads=1, threshold=0)`: 9 probability-weighted columns for each sparse law and 65,536
  angular nodes for Gaussian. All 6 cells pass the pre-set criteria. Released vs exact (eps included): max 1.5e-7 against a
  tolerance of 2e-6 (sparse) / 1e-5 (Gaussian). Released vs direct numpy matrix: max 1.5e-7. Every float32 denominator is
  positive, minimum 0.052. See [results/e2_exact_quadrature.csv](results/e2_exact_quadrature.csv).
- **E3, Monte Carlo streams.** 40 fresh seeds (8101–8140) at r ∈ {256, 1024, 4096, 16384}. The sparse stream is the released
  sampler captured from `gist.fastrp.fastrp`; supports and signs match an independent transcription in 40/40 seeds. Every
  pre-registered criterion passes:

  | Stream / pair | Own limit | Mean at r=16384 (SE) | (a) \|z\| to own limit | (b) RMS slope | (c) z vs other law's limit |
  |---|---|---|---|---|---|
  | sparse nested / coord | 0.04348 | 0.04304 (0.00103) | 0.43 ✓ | −0.51 ✓ | 193 ✓ |
  | sparse nested / rot | 0.31250 | 0.31195 (0.00109) | 0.50 ✓ | −0.41 ✓ | 65 ✓ |
  | Gaussian nested / coord | 0.24145 | 0.24134 (0.00046) | 0.26 ✓ | −0.56 ✓ | 434 ✓ |
  | Gaussian nested / rot | 0.24145 | 0.24148 (0.00066) | 0.05 ✓ | −0.45 ✓ | 108 ✓ |
  | sparse direct-width / coord, rot | as above | as above | 0.43, 0.50 ✓ | −0.49, −0.47 ✓ | 193, 65 ✓ |

  Direct-matrix parity between the released operator and float64 numpy is at most 4.4e-7 in every cell, against a tolerance of
  1e-5. Every denominator is positive. Each stream approaches its own exact limit at about r^−1/2, and the sparse stream is
  separated from the arc-cosine value. The prior 5-seed run had marginally failed criterion (a) for sparse/rot at r=8192.
  With 40 seeds, (a) passes, which is consistent with the prior audit's post-hoc reading that 5 seeds underestimated the SD.
  The prior result is kept as published in [prior_audit/](prior_audit/).

### 2 · Bearing on Corollary A.8 (`cor:output_mismatch`)
Assumption (f) requires the population kernel E_R⟨relu(φ̃_i), relu(φ̃_j)⟩ to be a Lipschitz function of the Gram quantities.
E1/E2 show two inputs with identical Gram quantities and different population kernels under the released sparse law. So for
the released FastRP projection, (f) does not hold in general. The same is true for the i.i.d. Li law, which satisfies Lemma
A.7's i.i.d. sub-Gaussian hypothesis. The paper asserts (f) only for Gaussian projections, where E2/E3 agree with
arc-cosine. This is a statement about the hypothesis. It does not show that the corollary's bound fails on any particular graph.

### 3 · FastRP Cora pipeline / Figure 3
The Cora replay is **not run**, per the frozen decision rule and the user's instruction. The prior GIST audit's source review
([prior_audit/FIGURE3_PROTOCOL_STATUS.md](prior_audit/FIGURE3_PROTOCOL_STATUS.md)) found five unresolved choices: estimator
(closed-form arc-cosine vs relu Gram), operator and row scaling, embedding normalization, zero-row policy and Frobenius
scope, and the sparse law. An independent re-search of all 11 commits in the release, pull-request heads included, found no
Figure 3 runner and no arc-cosine, Frobenius or `kernel_convergence` code ([logs/e4_release_search.log](logs/e4_release_search.log)).
The 20-seed × {64, 256, 1024} Cora sweep therefore stays pending. The GPU candidate (a larger Cora kernel sweep) is not
pursued, and no GPU pilot was requested.

## Effect on the original verdict
**Unchanged: inconclusive.** The diagnostic strengthens one point in the published README. For the controlled inputs tested here, the ReLU-Gram estimator with
FastRP's sparse law converges to a law-dependent kernel distinct from arc-cosine. The diagnostic does not identify the
authors' estimator or establish the magnitude or limiting behavior of the Cora error in Figure 3.

## Files and commands
```bash
python3 -B check_sparse_relu_population.py > results/e1_attached_script_output.json
~/gist_audit/.venv/bin/python -B -W ignore gist_operator_diagnostic.py --repo ~/campaign/work/2603.16849/gist --out results
```
- `results/summary.json` (all criteria), `results/e3_seed_level.csv` (960 rows, with two directed cross weights per row), `results/e2_exact_quadrature.csv`,
  `results/e1_exact_population.json`, logs in `logs/` (run log, timing JSON, sampler value check, release search).
- `prior_audit/`: read-only copy of the prior GIST audit (source commit in `prior_audit/SOURCE_COMMIT.txt`).

## Not verified
The authors' Figure 3 estimator and preprocessing; any Cora-level effect of the sparse-law bias; multi-head or θ ≠ 0 behavior.
