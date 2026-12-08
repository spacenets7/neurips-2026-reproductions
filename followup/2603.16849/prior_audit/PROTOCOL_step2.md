# Step 2 protocol: controlled-input check of the released sampler + attention (frozen before any run)

Frozen: 2026-12-08 07:15 UTC, before `step2_released_toy.py` was executed.
Changes after this point are appended under "Amendments" with a timestamp; nothing above is edited.

## Pinned code
- `ibm/gist-neurips-2026` @ `ada446b79680f9739b36faafe64d6f98db4fc545`
  - `gist/fastrp.py` sha256 `d6408a08…8b174`: sampler lines 67-86, diffusion 88-92, centering 93, row normalization 94.
  - `gist/attention.py` sha256 `1fea8635…a5628f5`: `linear_attention` 11-46 (epsilon `1e-6`, line 46), `_attend` 48-67 (ReLU, lines 64-65), `_GaugeInvariantAttention` 128-152 (threshold, line 143).
- Python 3.12.3, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1, einops 0.8.2, torch-geometric 2.8.1.

## What is tested
This is a controlled-input check. The released operator receives projected rows `Phi_r = A R[:, :r] / sqrt(r)`, where `A` is a fixed 2 x 100 input pair and `R` is a 100 x 8192 projection. It is NOT an end-to-end FastRP graph run: there is no graph diffusion, no per-component centering, no `F.normalize(...) * sqrt(r)`, no learned threshold and no 4-head split.

- Input pairs (n = 100): `coord` = (e1, e2); `rot` = ((e1+e2)/sqrt2, (e1-e2)/sqrt2). Both have Gram = I.
- Sparse R: the released sampler itself. Call `gist.fastrp.fastrp` on a 100-node cycle graph (every degree 2) with `deg=1`, `embed_dim=8192` and the seed. Capture the `projection` argument of the first `torch.sparse.mm` call (fastrp.py:88) with a temporary wrapper, then multiply it by sqrt(2) to undo the `deg^-1/2` row factor (fastrp.py:83). The result has entries ±sqrt(10) on exactly 10 rows per column, so E[r r^T] = I. Check that the capture has 10 nonzeros per column and |values| = sqrt(10), and that an independent re-implementation of fastrp.py:68-79 with the same seed yields identical supports and signs.
- Gaussian R: `torch.randn(100, 8192, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)`.
- Nested widths r ∈ {256, 2048, 8192} are prefixes `R[:, :r]` of one 8192-column draw per seed. Columns of both laws are iid, so each prefix is an exact draw at width r. A direct released call with `embed_dim=256` would not equal the prefix, because the signs are drawn after all supports (fastrp.py:72-79).
- Seeds: 7301, 7302, 7303, 7304, 7305. These are fresh; prior runs used 0-9.
- Released operator: `gist.attention._GaugeInvariantAttention(dim=2, num_heads=1, threshold=0.0)` with `vw.weight = I2`, `proj.weight = I2`, `proj.bias = 0`, `x = I2` (identity values), `graph_embed = Phi_r` in float32, `batch=None`, `num_graphs=1`. The output is then the 2 x 2 attention matrix `W[i,j] = relu(phi_i).relu(phi_j) / (sum_j relu(phi_i).relu(phi_j) + 1e-6)`.
- Independent calculation: numpy float64 on the same float32 inputs, upcast: `F = max(Phi, 0)`, `G = F F^T`, `W = G / (G.sum(1)[:, None] + 1e-6)`.

## Pre-registered criteria
1. **Parity (released vs independent):** `max_ij |W_released - W_indep| <= 1e-5` in every (law, pair, seed, r) cell. Report the maximum observed value.
2. **Positive denominators:** in every cell, both the released float32 denominator `q32 . sum_j k32` (recomputed as in attention.py:41) and the independent row sums must be > 0. Any zero is reported as a failed cell, not dropped.
3. **Exact limits** (r → ∞, including the 1e-6 epsilon, unit-variance R so that diag G∞ = 1/2):
   - sparse/coord: off-diagonal G∞ = (s-1)/(4(n-1)) = 9/396; weight ≈ 1/23
   - sparse/rot: off-diagonal G∞ = (n-s)/(4(n-1)) = 90/396; weight ≈ 5/16
   - gaussian/either pair: off-diagonal G∞ = 1/(2π); weight ≈ 1/(π+1)
4. **Approach diagnostic.** Statistic: `c_r` = mean of the two off-diagonal weights of W. For each (law, pair, r), compute the seed mean, SD and SE = SD/sqrt(5).
   - (a) *Own-limit consistency at r = 8192:* |mean − own limit| <= 3·SE + 1e-4.
   - (b) *Rate:* the OLS slope of log RMS_seeds(c_r − own limit) against log r over {256, 2048, 8192} lies in [−0.8, −0.2], where r^-1/2 predicts −0.5.
   - (c) *Separation from the other law's limit at r = 8192:* |mean − other limit| >= 10·SE. For sparse, the other limit is 1/(π+1). For Gaussian, the sparse limits for the same pair are used.
   A law "approaches its exact limit" in a pair if (a) and (b) hold. The sparse law "is distinguishable from the arc-cosine reference" if (c) holds.

## Amendments
(none)
- 2026-12-08 ~07:17 UTC (after the run; outcome of no criterion changed): criterion (a) failed for sparse/rot at r=8192.
  The 5-seed mean was 0.31769 against a limit of 0.31250, a deviation of 0.00519 against a threshold of 3·SE + 1e-4 = 0.00441,
  with the sample SD at 0.00321. A POST-HOC simulation (`step2_posthoc_sd.py`, 4000 replicates of the exact 2-coordinate law)
  gives a single-seed SD of 0.0077 at r=8192. The observed 5-seed SD therefore underestimates the population value,
  and against the population SE (0.00344) the deviation is 1.5 SE. This is reported as interpretation only.
  The pre-registered verdict for (a) remains "fail".
