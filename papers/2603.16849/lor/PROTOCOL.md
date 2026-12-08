# Frozen protocol: GIST Figure 3 reconstruction (kernel convergence on Cora)

Frozen BEFORE any Cora error was computed. Changes after freezing must be
appended as dated amendments, never edited in place.

Sources
- Paper: arXiv 2603.16849v4, Appendix C.3 + Figure 3 caption, Sec. 3.1 (eq. 3-4),
  Lemma A.5/A.7, Remark A.4, Appendix B (Algorithm 1, Algorithm 2, feature-map note).
- Repo: github.com/ibm/gist-neurips-2026 @ ada446b79680f9739b36faafe64d6f98db4fc545.
  No Figure 3 runner exists in the pinned repo (grep for arc-cos/Frobenius/convergence/
  Gaussian/figure: no hits; scripts/ has only generate_embeddings.py, airfrans_factor.py).

## Primary protocol (P0)

| # | Choice | P0 value | Basis |
|---|--------|----------|-------|
| 1 | Graph | PyG `Planetoid("Cora", split="public")`, edges symmetrized + binarized exactly as `gist/fastrp.py`; N=2708, 10556 directed edges, 78 components, no isolated nodes, no self-loops added | repo (`gist/datasets.py`, `gist/fastrp.py`) |
| 2 | Operator P | random walk D^-1 A | paper Sec. 3 + Remark A.4 ("P_n = D^-1 A used in our FastRP implementation"), repo `transition` |
| 3 | Filter | f(P) = sum_{i=1..k} P^i, k=128 | paper Sec. 3 + Fig. 3 caption; repo `deg` loop |
| 4 | Projection row scaling | none: Phi = f(P) R with E[R R^T] ∝ I | paper eq. 3 / Lemma A.5 |
| 5 | Component centering | none | paper eq. 3 (silent on centering) |
| 6 | Row L2 normalization of Phi | none | paper eq. 3 (silent) |
| 7 | Sparse R | repo generator: per column exactly int(N/sqrt N)=52 rows by `torch.randperm`, signs ±1 by `torch.randint`, value ±sqrt(s), s=sqrt(N); `torch.Generator().manual_seed(seed)`, drawn in the same order as `fastrp()` | repo `gist/fastrp.py` ("sparse projections used by FastRP") |
| 8 | Gaussian R | iid N(0,1), `torch.randn(N, r, generator=torch.Generator().manual_seed(seed), dtype=float64)` | inferred (paper: "Gaussian projections") |
| 9 | Feature map | ReLU(x), threshold θ=0 | paper "first-order arc-cosine" |
| 10 | Heads | one head over all r coordinates | inferred (repo uses 4 heads of r/4) |
| 11 | Estimated weights | E = ReLU(Phi) ReLU(Phi)^T (N x N, includes j=i, across all components); Â = E / rowsum(E); eps=0 | Fig. 3 caption "row-normalized"; Algorithm 2 normalizer |
| 12 | Exact weights | rows a_i of f(P): k1(a_i,a_j) = (1/π)‖a_i‖‖a_j‖[sin θ + (π-θ) cos θ]; A = k1 / rowsum(k1) | Fig. 3 caption + App. B feature-map note |
| 13 | Metric | ‖Â - A‖_F / ‖A‖_F over the full N x N matrix | Fig. 3 caption "relative Frobenius error" (full-matrix scope inferred) |
| 14 | Precision | float64 for f(P), R, Gram, weights | inferred |
| 15 | Pilot grid | r ∈ {64, 256, 1024}; seeds {0, 1}; projections {gaussian, sparse}; independent draw per (r, seed) (not nested) | user request; paper uses 10 seeds |
| 16 | Zero rows | if any exact row has norm ≤ 1e-10·max row norm, set its row and column to 0 in both A and Â (only occurs under A3 centering: e.g. 2-node components) | inferred; mirrors repo (normalize→0, linear attention eps) |

## Single-choice alternatives (each differs from P0 in exactly one row)

- **A1-P_sym** (row 2): P = D^-1/2 A D^-1/2 (paper Algorithm 1).
- **A2-R_degscale** (row 4): Phi = f(P) D^-1/2 R (repo multiplies projection rows by deg^-1/2); exact rows are rows of f(P) D^-1/2.
- **A3-center** (row 5): subtract per-connected-component mean row (repo `_subtract_component_means`); applied linearly, exact rows are rows of C f(P).
- **A4-rownorm** (row 6): L2-normalize each row of Phi (repo `F.normalize`); exact rows normalized likewise (r→∞ limit).
- **A5-sparse_li** (row 7, sparse only): iid very sparse entries sqrt(s)·{+1 w.p. 1/(2s), 0 w.p. 1-1/s, -1 w.p. 1/(2s)}, s=sqrt(N) (Li et al. 2006, cited by Algorithm 1).

No run combines several choices. (The full repo pipeline = A2+A3+A4 combined; it is
only used to check bit-level equivalence of the graph/filter/sparse generator with
`gist.fastrp.fastrp`, never to compute errors.)

## Comparison rule (fixed before seeing errors)

Paper: "At r=256 ... the relative error is about 2–3% for both projections."
For each projection, take the mean over seeds {0,1} of P0 at r=256:
- inside [2%, 3%] → "matches the reported range";
- inside [1.33%, 4.5%] (range widened by a factor 1.5 each side) → "near the reported range";
- otherwise → "not near".
Rate check: least-squares log-log slope of mean error vs r over {64,256,1024};
paper predicts ≈ -0.5.

## Validation before Cora (tiny graph, direct dense calculation)

1. f(P) by sparse power iteration == dense `matrix_power` sum (and eigendecomposition for P_sym).
2. Vectorized k1 == explicit per-pair loop with `math.acos`; k1 == 2-D numerical integral
   2·E[ReLU(x)ReLU(y)] for one pair (scipy dblquad).
3. Row normalization: rows sum to 1; Â invariant to rescaling R.
4. Gaussian Monte-Carlo weights → exact weights as r grows; slope ≈ -0.5.
5. Sparse generator + filter (+A2+A3+A4) reproduce `gist.fastrp.fastrp` output exactly
   (tiny graph and Cora, r=64), confirming graph preprocessing and RNG order.

## Amendments
- 2026-12-07 15:22 UTC (before any Cora error): validation item 5 tolerance for the Cora
  repo equivalence changed from max|diff|<1e-3 to (min row cosine > 1-1e-6 and max|diff| < 1e-2);
  observed 1.49e-3 / cosine 0.99999997, i.e. float32 (repo) vs float64 (ours). Rows that are
  exactly zero in exact arithmetic (centered identical rows, e.g. 2-node components with even k)
  are excluded from the equivalence check and reported; the repo may normalize float32 rounding
  residue in such rows to full norm (seen on the tiny graph, not on Cora). Error protocol unchanged.
