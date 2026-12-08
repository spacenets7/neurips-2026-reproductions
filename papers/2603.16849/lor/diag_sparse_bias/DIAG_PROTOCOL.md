# Diagnostic protocol: sparse ReLU population error on Cora (P0, full-Cora scoring)

Frozen BEFORE any diagnostic error is computed. Pilot and follow-up files are not modified;
the frozen pilot module `../fig3_kernel_convergence.py` (sha256 7afc0c7b…0fd68) is imported unchanged.

## Fixed (from PROTOCOL.md P0)
Cora (PyG Planetoid public), repo @ ada446b, P=D⁻¹A, f(P)=Σ_{i=1..128}Pⁱ, float64, Φ=f(P)R (no deg scaling,
centering, or row-norm), ReLU θ=0, one head, ε=0, all 2708 nodes active. Exact reference
A = row-normalize(k1(rows of f(P))), the closed-form first-order arc-cosine kernel.

## Streams
Two independent streams, S0 and S1, each built from the repo sparse distribution (`repo_sparse_projection`: 52 nonzeros per column,
±N^¼, `torch.Generator().manual_seed(seed)`). Each stream is a sequence of batches of 512 columns;
batch b of stream s uses seed 10_000_000·(s+1) + b, which is disjoint from all earlier seeds (0–9) and from the other stream.
Columns of the repo generator are iid across columns, so concatenating batches samples the same distribution.
Each stream accumulates the unnormalized G_s = Σ_b ReLU(f(P)R_b) ReLU(f(P)R_b)ᵀ.
Snapshots at r = 1024, 4096, 8192 (after 2, 8, 16 batches). Row normalization happens only at a snapshot: Â_s = G_s / rowsum(G_s).

## Quantities at each snapshot
- err_s = ‖Â_s − A‖_F / ‖A‖_F for s ∈ {S0, S1}.
- d_01 = ‖Â_S0 − Â_S1‖_F / ‖A‖_F (same denominator as the errors).
- Bias estimate (first-order, ignores ratio-estimator nonlinearity): bias² ≈ mean(err_S0², err_S1²) − d_01²/2,
  since for independent streams E‖Â_0−Â_1‖² = 2·E‖Â−EÂ‖². Reported as bias_rel = sqrt(max(bias², 0)) and as the share of mean err².
- Also ‖(Â_S0+Â_S1)/2 − A‖_F/‖A‖_F (error of the 2-stream average).

## Block partition (original full-Cora normalization, no renormalization)
Each node pair (i, j) falls in exactly one block:
- **within_lcc**: i and j both in the largest component (2485 nodes);
- **cross_component**: i and j in different components;
- **outside_component**: i and j in the same component, which is not the largest (the 77 small components).
For each snapshot and each residual R ∈ {Â_S0−A, Â_S1−A, Â_S0−Â_S1}, report ‖R_block‖²/‖A‖²_F (which sums over blocks to the
squared relative error) and the block's share of ‖R‖². Also report the reference mass ‖A_block‖²/‖A‖²_F.
Per-block bias² ≈ mean over streams of block err² − block d²/2.

## Decision rule (fixed in advance)
A persistent bias is **supported** if all of the following hold:
(a) d_01(8192)/d_01(1024) ≤ 0.5 (pure r^-1/2 variance predicts 0.354);
(b) err(8192)/err(1024) ≥ 0.75 for both streams;
(c) the bias² estimate at r=8192 is ≥ 50% of mean err².
If (a) holds but (b) or (c) fails, the result is "partly supported", with the failing conditions named; if (a) fails, "not supported".

## Validation (tiny graph, before Cora)
Batched accumulation equals the ReLU Gram of the concatenated R (to 1e-12); the block partition covers every pair exactly once and the
block sums equal the total; the stream seeds are disjoint.

Stop after this diagnostic. CPU only; stop if a paid allocation would be required.
