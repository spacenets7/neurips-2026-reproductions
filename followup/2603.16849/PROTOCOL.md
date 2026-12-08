# GIST 2603.16849 · Figure 3 follow-up — frozen protocol

Frozen before any E2/E3 result was computed. Later changes go under "Amendments" with a UTC time; nothing above is edited.

## Pins
- Starting packet: `spacenets7/neurips-2026-reproductions` @ `e3184d7bc6ad4ff7f92040a88640a810e7542040`.
- Release: `ibm/gist-neurips-2026` @ `ada446b79680f9739b36faafe64d6f98db4fc545` (fresh checkout at `~/campaign/work/2603.16849/gist`).
  `gist/fastrp.py` sha256 `d6408a08220d00588baa6af9c4f052a026827c9d6bfa09749222fa6388c8b174`,
  `gist/attention.py` sha256 `1fea8635ad1091312da867325c11087e71320386cf6fdbccedf96f61ca5628f5`.
- Environment: Python 3.12.3 venv whose packages equal `papers/2603.16849/lor/requirements-lock.txt` (31 pins; torch 2.14.1+cpu,
  numpy 2.5.4) plus pyyaml 6.0.4 (not imported here). Freeze saved as `env_freeze.txt`.
- Inputs from the prior GIST audit task (read-only, copied): `check_sparse_relu_population.py` (attached script, unchanged) and
  its focused source audit `FIGURE3_PROTOCOL_STATUS.md`.

## Scope separation (three distinct results)
1. **Controlled-input kernel test (E1–E3).** Two queries in R^100 with identical Gram matrix I. No graph, no diffusion, no centering,
   no row normalization of embeddings, one head, threshold 0, identity values. Says nothing directly about Cora.
2. **Bearing on Corollary A.8 (cor:output_mismatch), assumption (f)** — reported as a logical consequence of E1/E2 only:
   (f) requires the population kernel E_R<relu(phi_i), relu(phi_j)> to be a (Lipschitz) function of the Gram quantities.
   Equal Grams with unequal population kernels violate (f) for that projection law. The paper asserts (f) only for Gaussian R.
3. **FastRP Cora pipeline / Figure 3 (E4).** Conditional replication; see decision rule below.

## E1 · exact population weights (stdlib, exact rationals)
- Run the attached script unchanged. Expected: sparse/coord cross weight 1/23, sparse/rot 5/16, Gaussian 1/(pi+1).
- Supplementary (labelled as such): the same exact enumeration for the i.i.d. Li et al. law (each entry ±sqrt(s) w.p. 1/(2s),
  0 otherwise, s = 10). This law satisfies Lemma A.7's i.i.d. sub-Gaussian hypothesis, so it separates "fixed support" from
  "non-Gaussian".

## E2 · exact-quadrature check through the released operator (deterministic)
- Released operator: `gist.attention._GaugeInvariantAttention(dim=2, num_heads=1, threshold=0.0)`, `vw.weight = I2`,
  `proj.weight = I2`, `proj.bias = 0`, `x = I2`, `batch=None`, `num_graphs=1`. Output = 2x2 weight matrix W.
- Sparse law (released fixed-support sampler, n=100, s=10): the two relevant coordinates of a column take values in
  {-1,0,1}^2 (times a common magnitude) with exact probabilities p_c from the attached script. Use the 9 weighted columns
  sqrt(p_c)*c (ReLU is positively homogeneous, so relu(A R_w) relu(A R_w)^T equals the exact population Gram). Same for the
  i.i.d. Li law (supplementary).
- Gaussian law: angular quadrature, M = 65536 columns sqrt(2/M)(cos t_m, sin t_m), t_m = 2 pi (m + 1/2)/M (deterministic;
  quadrature error O(M^-2)).
- Targets: W* = G*/(rowsum(G*) + 1e-6) from the exact population Gram in float64.
- **Pass criteria (fixed now):** every released W within 2e-6 (sparse, Li) / 1e-5 (Gaussian) absolute of W*; every released
  float32 denominator > 0; released vs independent numpy W within 1e-6.

## E3 · Monte Carlo projection streams (fresh seeds)
- Seeds 8101–8140 (40 seeds; prior runs used 0–9 and 7301–7305). Widths r ∈ {256, 1024, 4096, 16384}.
- Sparse stream: the released sampler captured from `gist.fastrp.fastrp` on a 100-node cycle (deg = 1, embed_dim = 16384),
  rescaled by sqrt(2) to undo deg^-1/2; widths are nested prefixes of one 16384-column draw (columns are i.i.d.).
  Sampler checks: 10 nonzeros per column, |value| = sqrt(10), and supports/signs equal to an independent transcription.
  Secondary sparse stream: a direct released call at each width (`embed_dim = r`, same seed; independent across r).
- Gaussian stream: `torch.randn(100, 16384, generator=manual_seed(seed), float64)`, nested prefixes.
- Phi_r = A R[:, :r]/sqrt(r), passed to the released operator in float32. Independent numpy float64 W on the same inputs.
- Statistic c_r = mean of the two off-diagonal weights. Per (law, pair, r): seed mean, SD, SE = SD/sqrt(40).
- **Criteria (fixed now):** parity max|W_rel − W_np| <= 1e-5 in every cell; all denominators > 0;
  (a) |mean − own exact limit| <= 3 SE + 1e-4 at r = 16384; (b) OLS slope of log RMS(c_r − own limit) vs log r in [-0.8, -0.2];
  (c) |mean − other law's limit| >= 10 SE at r = 16384 (sparse vs 1/(pi+1); Gaussian vs the sparse limit for the same pair).
  "Approaches own limit" = (a) and (b). "Distinguishable from arc-cosine" = (c) for sparse.
  The prior 5-seed run failed (a) for sparse/rot at r = 8192 (1.6 SE over the threshold); E3 is the larger fresh re-test and
  its verdict replaces neither the prior run nor its failure, it is reported alongside.

## E4 · Figure 3 Cora replication — decision rule
- Precondition: the original Figure 3 estimator, normalization, projection law and zero-row policy are established from source
  evidence (paper text, release, author material). Independent re-check: grep the pinned release (all refs) for a Figure 3
  runner and re-read caption/main text; compare with the prior audit's choice-by-choice table.
- If established: 20 fresh paired seeds per projection at widths 64, 256, 1024; width 256 primary. (Protocol would be appended.)
- If unresolved: Figure 3 stays **inconclusive**; no Cora sweep, no preprocessing search; the E1–E3 official-operator diagnostic
  is delivered as a distinct result. The GPU candidate (larger Cora kernel sweep) is then not pursued, so no GPU pilot is requested.

## Amendments
(none)
- 2026-12-08 07:40 UTC (after the E1–E3 run; no criterion changed). The summary flag `e3_sampler_checks_all_ok` came out
  false. Cause: the script's summary code (not this protocol) tested |value| = sqrt(10) to 1e-12, but the released sampler
  builds values in float32 (`signs.to(torch.float32) * math.sqrt(sparsity) * inverse_sqrt_degrees`, fastrp.py:83). The observed
  deviation is 4.642921e-08 in all 40 seeds, which equals float32(sqrt(10)·2^-1/2)·sqrt(2) − sqrt(10) exactly
  (logs/e3_sampler_value_check.log). Supports equal, signs equal and 10 nonzeros per column hold in 40/40 seeds. The raw flag is
  kept as written in results/summary.json. Interpretation: the sampler check passes at float32 precision.
