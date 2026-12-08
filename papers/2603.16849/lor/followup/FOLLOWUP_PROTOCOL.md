# Follow-up protocol: 10-seed sweep, two pipelines × two estimators × two scopes

Frozen BEFORE any follow-up error is computed. Pilot files in `../` are not modified;
this sweep imports `../fig3_kernel_convergence.py` (sha256 7afc0c7b…0fd68, pilot commit 1f88faa) unchanged.

## Held fixed from the pilot (PROTOCOL.md P0)
Same Cora graph (PyG Planetoid public, symmetrized/binarized), repo commit ada446b, P = D⁻¹A,
f(P)=Σ_{i=1..128} Pⁱ, float64, Gaussian generator `gaussian_projection` and repo sparse generator
`repo_sparse_projection` (both `torch.Generator().manual_seed(seed)`), ReLU θ=0, one head,
row normalization over all N nodes including j=i with ε=0, zero-row rule (row 16 of PROTOCOL.md).

## Grid
r ∈ {64, 256, 1024}; seeds 0–9; projections {gaussian, sparse}. For each (projection, r, seed)
a single R is drawn and shared by both pipelines and both estimators (paired design).
Across r, seed s gives independent draws (not nested), as in the pilot.

## Pipelines (linear map L, embedding Φ, exact rows a_i)
- **P0**: L = f(P); Φ = L R; a_i = rows of f(P).
- **REPO** (full repo pipeline = A2+A3+A4 combined): L = C f(P) D⁻¹ᐟ² (C = per-component centering);
  Φ = row-L2-normalize(L R); a_i = row-L2-normalize(rows of L). The sqrt(r) factor is omitted (cancels).
  Equivalence with `gist.fastrp.fastrp` at r=64 is rechecked on Cora in the preflight.
  Nodes whose exact row of L is ~0 (‖a_i‖ ≤ 1e-10·max) are inactive: their rows/columns are zeroed in
  every weight matrix (expected 123 nodes; P0 expected 0).

## Exact reference (per pipeline)
A = row-normalize(k1(a_i, a_j)), k1 = (1/π)‖a‖‖b‖[sin θ + (π−θ) cos θ].

## Finite-r estimators (same Φ)
- **relu**: E = ReLU(Φ) ReLU(Φ)ᵀ (as in the pilot).
- **arccos**: E = k1(φ̃_i, φ̃_j), closed form on the projected rows.
Both are row-normalized with the same active mask and compared with the same A.

## Scoring scopes
- **full** (primary): ‖Â − A‖_F / ‖A‖_F over all 2708×2708 entries.
- **lcc** (labeled diagnostic): restrict Â and A to the rows and columns of the largest
  connected component (2485 nodes), re-row-normalize each, then compute the relative Frobenius error.

## Summaries (fixed in advance)
- For each (pipeline, projection, estimator, scope): mean and sample std (ddof=1) over 10 seeds at r=256;
  slope = OLS fit of log(mean error) on log r over {64, 256, 1024}; plus mean ± std of the
  per-seed slopes (seed s across the three r).
- Attribution at r=256, as paired differences per seed (mean ± std over 10 seeds), each changing one factor:
  estimator (arccos − relu | pipeline, projection, scope), preprocessing (REPO − P0 | estimator, projection, scope),
  scope (lcc − full | pipeline, estimator, projection).
- All 16 conditions are reported. None is selected or emphasized based on closeness to the paper's 2–3%.
  The primary condition stays (P0, relu, full), and the pilot's comparison rule is applied unchanged.

## Stop
Stop after this sweep. CPU only, no paid compute.
