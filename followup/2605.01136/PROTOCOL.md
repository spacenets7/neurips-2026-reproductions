# PROTOCOL — 2605.01136 Figure 2 follow-up: 20 fresh graphs per family (frozen before main run)

Status: FROZEN at the commit that adds this file. Nothing in the main sweep (`main/`) had been computed when it
was committed. Later changes go only in the "Amendments" section with a UTC timestamp.

## 1. Question
Does the final relative parameter gap between a dense-graph GNN and its matched sparsifier-graph GNN rise with
the sparsifier's distortion (paper Fig. 2), when uncertainty is taken over independently generated graphs instead
of sparsifier draws on one graph per family?

## 2. Code, environment, pins
- Authors' code: `synthetic_final.py` from chimeraki/Spectral-Sparsification-Preserves-Representation-Geometry
  @ `06032f75ce27a69efe48d44fb87df185a781a9a5`, SHA-256 (LF) `5b640f27a7d4560b7ff6c4d1e8aac8ede3d0a5898932ae6d568f7863a6c358a9`,
  copy at `~/campaign/work/2605.01136/synthetic_final.py`, checked at every load. Not modified.
- Environment: uv venv `~/campaign/work/2605.01136/.venv`, CPython 3.11.15, exact pins of
  `papers/2605.01136/requirements.txt` (numpy 2.2.6, scipy 1.15.3, pandas 2.2.3, matplotlib 3.10.3, ...).
  Setup log: `~/campaign/work/2605.01136/env_setup.log` (copied to `logs/env_setup.log`).
- Runner: `followup/2605.01136/spectral_followup.py` (this commit). It calls the authors' `Config`,
  `make_weighted_sbm`, `make_geometric_graph`, `make_class_structured_features` and `run_fig2_family` unchanged;
  diagnostics are recomputed afterwards with the authors' own sampler/eigensolver from the same seeds.
- BLAS threads: OMP/OPENBLAS/MKL_NUM_THREADS=1 per worker process. CPU only, unpaid sandbox.

## 3. Fixed original recipe (unchanged from the authors' `Config`)
n = 320 nodes per graph (4 blocks x 80); SBM p_in 0.20, p_out 0.05, weights U(0.8,1.2), 32-d features;
geometric 20-d, kNN k=30, Gaussian weights, 20-d features; feature noise 0.5; filter p(L)=1-0.60L+0.15L^2 on
L/||L||_2 (dense-graph scale shared by both operators); targets **(0.18, 0.26, 0.36, 0.48, 0.60, 0.72)**;
budget search q = floor(c n log n) over 24 c-values linspace(0.8, 8.0), one search draw per c, pick the c whose
draw's distortion is closest to the target (authors' `select_budget_for_target`, unchanged = "target selection
fixed"); 100 full-batch GD updates; one-layer lr 0.01 (out 16), two-layer lr 0.003 (hidden 32, out 16),
weight decay 1e-3, grad clip 5.0; teacher Y = S X (0.3 N(0,1)) from the dense filter. Matched weights: the
authors' trainers set the sparse model's initial weights to a copy of the dense model's (checked: epoch-0 gap = 0).

## 4. Design and seed schedule
- Graph replicate g = 0..19 has **master seed M_g = 1,000,000 x (g+1)** (1e6 ... 2e7). Each M_g gives one SBM graph
  and one geometric graph through the authors' own offsets in `main()`/`run_fig2_family`:

  | quantity | SBM | Geometric |
  |---|---|---|
  | graph | M+1 | M+3 |
  | features | M+2 | M+4 |
  | budget search, target index i, grid index j | M+70+1000i+j | M+90+1000i+j |
  | the one preassigned sparsifier draw for target T (repeat r=0) | M+80+10000*round(100T) | M+100+10000*round(100T) |
  | one-layer init / two-layer init | draw seed +100 / +200 | draw seed +100 / +200 |
  | teacher weights | M+4242 | M+4242 |

  All seeds lie in [1,000,001, 20,720,304]; per-graph seed blocks never overlap (max offset 720,304 < 1e6), and
  all are disjoint from the published run (master seed 0, seeds < 1e6) and from the timing benchmark seeds
  (>= 9.01e8, discarded). `repeats_per_target = 1`.
- Size: 2 families x 20 graphs x 6 targets = 240 sparsifiers; x 2 architectures = **480 matched dense/sparse
  training pairs**. Units = (family, graph): 40 units, run in graph order; no unit is rerun with other seeds.

## 5. Recorded per pair (raw, `main/units/<family>_gNN/`)
selected c, q, selection-draw distortion and |miss| to target, achieved distortion eps_emp of the training draw
(authors' `empirical_epsilon_exact`), lam_min/lam_max, dense and sparse edge counts and edge fraction, connected
components (dense/sparse), saturation flags, ER-sampler fallback flag, full 101-step gap trajectory, final gap,
initial gap, non-finite values, timings.

**Saturation / fallback definitions (pre-specified).**
- *Saturated (high-budget)*: selected c == 8.0 (grid maximum) — the target is below what the grid can reach.
  *Saturated (low-budget)*: selected c == 0.8.
- *Target miss*: selection |eps - target| > 0.05.
- *ER fallback*: sum of effective-resistance scores <= 0, so the authors' sampler silently uses uniform probabilities.
- *Disconnected sparsifier*: >1 connected component in the sparsified graph (lam_min ~ 0, eps ~ 1).
- *Failure*: exception, or any non-finite gap. Failures are kept and reported; cells are then summarized over the
  graphs that succeeded (n reported). No substitution seeds.
Reported as counts and fractions per family x target.

## 6. Metric and uncertainty
- Primary metric: **final relative parameter gap** at step 100, as computed by the authors' trainers
  (one-layer ||W-W~||_F/||W||_F; two-layer sqrt(sum ||Wl-W~l||^2 / sum ||Wl||^2)).
- Unit of replication = graph. Per (family, architecture, target) cell: mean over the 20 graphs and
  **95% t-interval (t_{0.975,19}) over graphs**. Same for achieved eps_emp. Between-target comparisons are
  paired within graph.

## 7. Analyses and interpretation rule
**A. Target grid (primary).** For each of the 4 family x architecture combinations:
1. Per graph, Spearman rho between target (6 values) and final gap; mean rho with 95% t-CI over graphs.
2. Paired contrast d = gap(0.72) - gap(0.18) per graph; mean with 95% t-CI.
3. Adjacent-target paired contrasts (5 per combination), mean with 95% t-CI (descriptive; a "significant reversal"
   = CI entirely below 0; no multiplicity correction, reported as such).
**Rule:** "gap rises with target distortion" is **supported** for a combination if both the CI of mean rho and the
CI of d lie entirely above 0; **contradicted** if either lies entirely below 0; otherwise **inconclusive**.
The paper's qualitative claim counts as replicated on fresh graphs if it is supported in all 4 combinations;
partially if in 1–3.

**B. Collapse of lower targets (pre-specified, descriptive).** Per family, targets T_i < T_j are "collapsed" if the
paired 95% CI of eps_emp(T_j) - eps_emp(T_i) includes 0 or its mean is < 0.05. Report the collapsed set, its
achieved-eps range (min/max of cell means and the 5–95% range over pairs), and saturation fractions.

**C. Measured distortion (pre-specified secondary).** Scatter of final gap vs achieved eps_emp for all 240 pairs
per architecture, coloured by target, plus cell means ± CI at mean eps. Per graph OLS slope of final gap on
eps_emp (6 points); mean slope with 95% t-CI over graphs per combination. This is labelled "secondary,
measured distortion". Any other analysis against measured distortion (binning, pooled fits, etc.) is labelled
**post-hoc**.

**D. Original-recipe check (separate).** Parity pilot vs the published CSVs (`parity/`) is not a stress test and is
not pooled with the main sweep.

## 8. Effect on original verdict (decided in advance)
Supported in all 4 -> original "Verified (qualitative)" stands with graph-level uncertainty; partial/inconclusive ->
verdict downgraded to "Verified on the published graphs; partially supported across fresh graphs"; contradicted in
any -> flag as not robust across graphs. Magnitude check: report the range of cell means vs the paper's
~0.001–0.01 scale (descriptive only).

## Amendments

### Amendment 1 — 2026-12-08T08:20Z (after the main sweep ran, BEFORE any gap/trend result was inspected)
Only integrity outputs had been read: run status, tracebacks, `ncomp_dense`, and the g12 eps/lam columns of `diag.csv`.
- **Observed:** 6/20 fresh geometric graphs (g = 3, 8, 12, 14, 16, 18) are disconnected *as dense graphs*. One or two
  whole 80-node classes form their own kNN component (`logs/geometric_connectivity_check.log`). Every SBM graph and
  the published geometric graph (seed 3) are connected. For g = 3, 8, 14, 16, 18 the authors' `empirical_epsilon_exact`
  raised `LinAlgError` (Q^T L Q not positive definite). Those units produced no pairs. For g = 12 it did not raise, but
  returned meaningless distortions (eps 0.8–9.9, negative lam_min), and its budget selection followed that noise.
- **Rule added:** a graph whose dense Laplacian has more than one connected component is **invalid**: relative spectral
  distortion is undefined there, and the authors' code is ill-posed. Its pairs are excluded from all analyses and
  counted as failures ("dense graph disconnected"), whether or not the code raised. Sections 5 and 6 already allow fewer
  than 20 graphs per cell. **Primary analysis = Geometric n = 14 connected graphs, SBM n = 20.** That gives 34 graphs,
  204 sparsifiers and 408 of the targeted 480 pairs.
- **Supplement S1 (labelled, not primary):** the schedule continues with g = 20, 21, ... (M_g = 1e6·(g+1), same offsets).
  Geometric units run in order until 6 more *connected* geometric graphs exist; disconnected ones are recorded and skipped.
  The analysis is then repeated on the first 20 connected geometric graphs and reported separately as
  "S1: 20 connected graphs, extended schedule". It conditions on connectivity, so it describes connected kNN graphs only.
  No SBM units are added.
- No other part of the protocol changes.
