# 2510.26401 (R-MOGP, Table 2) follow-up protocol — splits 40–69

Frozen 2026-12-08 (UTC) after the pilot and before any fit on split IDs 40–69. Later changes go in
"Amendments" at the end with a UTC timestamp; nothing above it is edited.

## Separation from earlier evidence
- Original recipe, split IDs 0–9: `papers/2510.26401/local/` (Windows). Not re-run here except the pilot
  check below (split 0, and split 1 uniform as a benchmark), stored in `out/pilot/` only.
- Clean-only follow-up, split IDs 10–39: `papers/2510.26401/lor/out/sweep_10_39.csv`. Not modified, not pooled
  into the primary analysis.
- This study: split IDs 40–69, outputs under `followup/2510.26401/out/main/` and `out/tight/`.

## Code and environment (pins)
- Upstream: joshuarooijakkers/rmogp @ 4d5c871ed31410c3261a771c14284fe67905fcc5, checkout `~/rmogp`, unmodified
  (`git status` shows only the untracked `repro/` folder from the earlier audit).
- Environment: `~/rmogp/.venv`, Python 3.12.3. `uv pip freeze` matches
  `papers/2510.26401/lor/requirements-lock.txt` line for line (69 lines). The only difference is the editable
  `-e file://~/rmogp` line, which the lock replaces with a comment. Key pins: tensorflow 2.18.1, tf-keras 2.18.0,
  tensorflow-probability 0.25.0, gpflow 2.11.3, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.9.1, pandas 3.0.6.
- Data: UCI ENB2012_data.xlsx, SHA-256 0089fcffc1415e41e2ff63730cca5280efe54fc43d722dfde1b0aaa808e35dc4
  (same as verification.json).
- CPU only: `CUDA_VISIBLE_DEVICES=""`. One process with 2 TF intra-op threads (`--threads 2`). Every run goes through
  `~/campaign/tools/heavy` in chunks of at most 50 fits (`--max-fits 50`).
- Runner: `run_followup.py` (this folder). It calls upstream `load_energy`, `make_split`, `build_model`, `TOL`
  and `model.optimize(maxiter=None, tol=...)` exactly as upstream `run()` does.

## Source check (upstream `experiments/energy_efficiency/energy_efficiency.py`)
- Split: `train_test_split(test_size=0.25, random_state=split)`. X and Y scalers are fit on train only. Test outputs stay clean.
- Contamination after standardisation: `np.random.default_rng(split)` chooses `round(0.1*576)=58` training rows of
  heating load (output 0) without replacement. Uniform adds `U(6,9)` times a random sign. Asymmetric adds `+U(6,9)`.
  The realisation is a deterministic function of (split, scenario) and is built once and passed to both methods. Each
  row logs the data hashes, the number of changed rows and a hash of the contamination difference.
- eps = 0.1 in every scenario (upstream default `--eps`). It sets the contamination fraction, the FastMCD support
  fraction (0.9) for both methods' initial A, and R-MOGP epsilons (0.1, 0). This includes the clean scenario.
- Optimiser: L-BFGS-B through `rmogp.optim.lbfgs` with TF autodiff gradients. Repository tolerance is 1e-5 for both methods.
  SciPy maps `tol` to `ftol` and `gtol` (both 1e-5). maxiter = maxfun = 15000 (SciPy default). If a Cholesky
  factorisation fails or the loss is not finite, the upstream objective returns f = 1e10 and g = 0 (a "penalty evaluation").
  The runner counts these through a passive wrapper.

## Pilot (completed before freezing; `out/pilot/`)
- Split 0, three scenarios: all 6 RMSEs match the local Windows 0–9 run (`papers/.../local/results/energy_efficiency.csv`)
  within 1e-9 absolute. All status 0, with no penalty evaluations.
- Throughput for split 1 uniform (MOGP and R-MOGP):
  - One process with 2 threads: 84.3 s wall for both fits.
  - Two concurrent processes with 1 thread each: 95.6 s wall and about 1.5 GB RSS combined.
  - Decision: run one process with 2 threads.
- Measured about 21–43 s per fit. Estimate for 190 fits: about 1.5–2 h of locked CPU time.
- The thread count changes RMSE by up to about 3e-9 at fixed data. This is numerical noise, and both members of a pair use the same setting.

## Design
- Split IDs: 40–69 (30).
- Scenarios: none, uniform, asymmetric (eps = 0.1).
- Methods: MOGP and R-MOGP at repository defaults.
- 180 main fits are run in this order: clean 40–69, uniform 40–69, asymmetric 40–69.
- Tight-tolerance sensitivity: clean pairs on split IDs **40, 46, 52, 58, 64**, fixed by the rule "every 6th ID from 40".
  Both methods use `tol = 1e-9` (`ftol = gtol = 1e-9`), the value of the published follow-up, for 10 more fits in `out/tight/`.
  The repository-tolerance fits of those splits come from the main run.
- Failures: an exception produces a recorded failure row (status −1) and is not retried. Nonzero SciPy status
  (for example ABNORMAL_TERMINATION or iteration limits) and penalty evaluations are recorded and reported. No fit is
  dropped or re-run selectively.

## Metrics and analysis (`summarize_followup.py`)
- Per fit: pooled test RMSE over both standardised outputs (upstream `rmogp.metrics.rmse`). NLPD and per-output RMSEs are also recorded.
- Primary metric per scenario: paired gap = RMSE(R-MOGP) − RMSE(MOGP) on the same split ID, over complete pairs.
  The primary analysis includes every fit that returned a finite RMSE, whatever its status.
- Uncertainty:
  - Mean gap with a paired t 95% CI.
  - Percentile bootstrap 95% CI for the mean (10,000 resamples, seed 20261208).
  - Median, SD, wins, paired-t p and Wilcoxon signed-rank p.
  - Population SD of each method's RMSE, as in the paper.
- Sensitivity: the same statistics restricted to pairs where both fits have status 0 and did not end on a penalty value.
- Gradient and stopping diagnostics per scenario × method: status and message counts, nit, nfev, ‖g‖∞ and ‖g‖₂ at
  the returned point, penalty evaluations and runtime.
- Tight tolerance: for each of the 5 splits, report the gap at the repository tolerance and at 1e-9, and Δgap = gap(1e-9) − gap(repo).
  Also report per-method RMSE changes, stopping messages and gradients. This part is descriptive only, with n = 5.

## Interpretation rules (fixed now)
- **Clean equivalence margin δ = 0.01 RMSE** (standardised units). Justification:
  - The paper reports Table 2 to two decimals (0.12 ± 0.01). A gap below 0.01 cannot be resolved at the reported precision.
  - δ is about 8% of the clean MOGP mean RMSE (about 0.127 on splits 10–39).
  - Disclosure: δ is chosen with knowledge of the 10–39 result (SD of gaps 0.017). With n = 30 that gives an expected 90% CI half-width of about 0.005.
- TOST at α = 0.05 per side: equivalence holds if the paired-t 90% CI lies inside (−0.01, +0.01).
- Verdicts:
  - "Equivalent within ±0.01" if TOST passes and the 95% CI contains 0.
  - "Equivalent within ±0.01 but nonzero" if TOST passes and the 95% CI excludes 0.
  - "Different" if TOST fails and the 95% CI excludes 0.
  - Otherwise "inconclusive".
- Scope of any clean-gap conclusion:
  - Mean gap for UCI Energy Efficiency under this split procedure (seeds 40–69).
  - Repository defaults (single deterministic initialisation, eps = 0.1, tol 1e-5).
  - This CPU environment.
  - It is not a statement about the paper's exact seeds 0–9, other datasets, or per-split agreement.
- Outlier scenarios: R-MOGP's advantage is supported if the 95% CI upper bound of the gap is < 0. Magnitudes are compared
  descriptively with the paper (uniform 2.27 vs 0.17, asymmetric 2.18 vs 0.16).
- Secondary, labelled as such and kept in a separate output: a descriptive clean-gap estimate pooling 10–39 (published CSV, read-only)
  with 40–69. Same recipe, but runs used different thread settings. It does not replace the primary 40–69 result.

## Amendments
(none)
