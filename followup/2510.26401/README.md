# R-MOGP (arXiv 2510.26401) Table 2 follow-up: fresh split IDs 40–69

The protocol was frozen in `PROTOCOL.md` (commit 38ee172) before any fit on split IDs 40–69. All 180 main fits and the 10
tight-tolerance fits ran on unpaid CPU, with no exceptions. The published 0–9 (Windows) and 10–39 (clean-only) evidence in
`papers/2510.26401/` is not modified.

## Headline (30 paired split IDs, 40–69, repository defaults, eps = 0.1)

The gap is the paired difference RMSE(R-MOGP) − RMSE(MOGP). Means are pooled test RMSE over both standardised outputs. "Pop sd" is the population SD across splits, as in the paper.

| Scenario | MOGP mean (pop sd) | R-MOGP mean (pop sd) | Mean gap | t 95% CI | Bootstrap 95% CI | Wins MOGP / R-MOGP |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Clean | 0.1317 (0.035) | 0.1311 (0.029) | −0.0006 | [−0.0099, +0.0087] | [−0.0097, +0.0079] | 15 / 15 |
| Uniform 10% | 2.276 (0.258) | 0.182 (0.117) | −2.094 | [−2.196, −1.992] | [−2.194, −1.999] | 0 / 30 |
| Asymmetric 10% | 2.224 (0.253) | 0.158 (0.030) | −2.066 | [−2.160, −1.972] | [−2.159, −1.980] | 0 / 30 |

The paper's Table 2 values are: clean 0.12 / 0.12, uniform 2.27 / 0.17, asymmetric 2.18 / 0.16.

- **Outliers.** The advantage replicates on fresh splits, with similar magnitudes to the paper. R-MOGP wins all 60 outlier pairs. Both 95% CIs lie far below 0.
- **Clean data, frozen TOST** (margin ±0.01 RMSE, declared before the run).
  - The 90% CI is [−0.0083, +0.0071], with p_TOST = 0.023. The verdict is **equivalent within ±0.01**.
  - Sensitivity, excluding the one clean pair with an abnormal MOGP stop (split 60): n = 29, mean +0.0022, 90% CI [−0.0042, +0.0085]. This is still inside ±0.01.
  - Neither CI has much room to spare at the upper bound.
- **Fresh-split clean RMSEs** round to 0.13, not the paper's 0.12. This matches the 10–39 follow-up (0.127 / 0.127).
- **Secondary (descriptive), pooling the published 10–39 with 40–69:** n = 60, mean −0.0006, 95% CI [−0.0061, +0.0049]. See `out/secondary_pooled_clean_10_69.txt`.

### Tight-tolerance sensitivity (clean, split IDs 40, 46, 52, 58, 64; tol 1e-9 for both methods)

| Split | Gap at repo tol 1e-5 | Gap at 1e-9 | Δgap |
| ---: | ---: | ---: | ---: |
| 40 | −0.0014 | −0.0014 | +0.0001 |
| 46 | −0.0128 | −0.0129 | −0.0001 |
| 52 | +0.0445 | +0.0389 | −0.0056 |
| 58 | +0.0143 | +0.0157 | +0.0013 |
| 64 | +0.0034 | **−0.0623** | **−0.0657** |

- Three splits move by at most 0.0014. Split 52 moves by 0.0056.
- On split 64, MOGP at 1e-9 reached a much better LOO objective (−1349.4 vs −1294.6). Its test RMSE got *worse* (0.184 → 0.251), and the optimiser ended with status 2 (ABNORMAL line search, ‖g‖∞ = 20.9).
- So per-split clean gaps depend on where L-BFGS-B stops.
- At the repository tolerance, every status-0 stop was "RELATIVE REDUCTION OF F". The ftol is 1e-5 relative on |f| ≈ 1000. The returned gradients are not small: median ‖g‖∞ is 1.3 for MOGP and 1.8 for R-MOGP on clean data, with a maximum of 13.
- This sensitivity check has only n = 5 and is descriptive. It does not re-test the 30-pair TOST.

## Fit failures and diagnostics (all recorded, none re-run or dropped)

- **Exceptions:** 0 of 190. **Penalty evaluations** (upstream f = 1e10 on a Cholesky or non-finite failure): 0.
- **Nonzero SciPy status:** all are status 2, "ABNORMAL" (L-BFGS-B line-search failure). Each still returned finite parameters and a finite RMSE.
  - Main, clean, split 60, MOGP: nfev 176, RMSE 0.245. This pair has the largest clean gap, −0.080.
  - Main, uniform, split 63, R-MOGP: nfev 145, RMSE 0.802. This is R-MOGP's worst outlier fit, and it still beats MOGP's 2.x.
  - Tight tolerance: split 52 R-MOGP, split 64 MOGP and split 64 R-MOGP.
- Per scenario × method (median): nfev 23–37; ‖g‖∞ 1.3–3.3 for MOGP and 0.03–1.8 for R-MOGP.
- Locked fit time: 1.64 h for the main run plus 0.2 h for tight tolerance. Tables with stopping-message counts are in `out/summary/summary.txt`.
- Pairing checks:
  - Each (scenario, split) has identical X/Y train/test hashes for both methods, and for both tolerances.
  - Outlier scenarios contaminate exactly 58 standardised heating-load training rows. Asymmetric shifts are all positive (mean +7.3 to +7.8).
  - The clean scenario has 0 contaminated rows.

## Effect on the original verdict

- **The outlier advantage reproduced.** The claim is now replicated on 30 fresh splits with CIs.
- **Clean Table 2 claim** (R-MOGP ≈ MOGP without outliers): supported as equivalence within ±0.01 RMSE for the mean gap under repository defaults.
  - Scope: UCI Energy Efficiency, this 75/25 split procedure, split IDs 40–69, a single deterministic initialisation, tol 1e-5, CPU TF 2.18.1.
  - It is not a statement about per-split agreement: gaps range from −0.080 to +0.062, with SD 0.025.
  - It is also not a statement about the paper's exact seeds 0–9, other datasets, or tighter optimisation, which changed one of 5 gaps by 0.066.
- The default-seed (0–9) exact-number verdict remains inconclusive as published.

## Commands

```
# pilot (split 0, three scenarios, + thread benchmark), locked
~/campaign/tools/heavy rmogp-pilot bash pilot.sh > out/pilot/pilot.log 2>&1
# main 180 fits + 10 tight-tol fits, chunks of <=50 fits through the FIFO lock, resumable
bash run_main.sh
# analysis
~/rmogp/.venv/bin/python -B summarize_followup.py --csv out/main/main_40_69.csv --tight out/tight/tight_1e-9.csv --out out/summary
~/rmogp/.venv/bin/python -B secondary_pooled_clean.py ../../papers/2510.26401/lor/out/sweep_10_39.csv out/main/main_40_69.csv
```

Environment:
- Pinned checkout `~/rmogp` at 4d5c871, unmodified, with `.venv` (Python 3.12.3).
- `uv pip freeze` matches `papers/2510.26401/lor/requirements-lock.txt` except the editable rmogp line.
- Runs used `CUDA_VISIBLE_DEVICES=""` and 2 TF intra-op threads.
- Data SHA-256: 0089fcff…5dc4.

## Files

- `PROTOCOL.md`: frozen design, margin and interpretation rules.
- `run_followup.py`: runner. It calls upstream `make_split` / `build_model` / `optimize`, appends one CSV row per fit, logs hashes, gradients and penalty counts, and supports resume.
- `pilot.sh`, `out/pilot/`: pilot. The split 0 RMSEs match the local Windows run within 1e-10. It also has the thread benchmark: one process with 2 threads took 84 s for 2 fits; two processes with 1 thread each took 96 s.
- `run_main.sh`, `out/main/main_40_69.csv` and `.log`: the 180 main fits.
- `out/tight/tight_1e-9.csv` and `.log`: the 10 tight-tolerance fits.
- `summarize_followup.py`, `out/summary/summary.{txt,json}`: primary analysis, TOST, sensitivity and diagnostics.
- `secondary_pooled_clean.py`, `out/secondary_pooled_clean_10_69.txt`: secondary pooled estimate.

## Notes and unverified items

- The margin was chosen after seeing the 10–39 result (disclosed in the protocol).
- Thread count changes RMSEs by about 1e-9 at fixed data (pilot), so cross-run bit-identity is not expected.
- Not verified: other initialisations, other eps values or datasets, GPU or other BLAS builds, and whether status-2 stops would change under a different line search.
- One operational event: the first queued lock waiter (old `heavy` script) was killed and re-queued under the new FIFO `heavy` before it started. No fit ran, so nothing was lost.
