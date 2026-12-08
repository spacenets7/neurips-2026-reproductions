# GIST Figure 3 reconstruction: CPU pilot (Cora, FastRP k=128)

**Result: the pilot is not near the reported range.** At r=256 the primary protocol (P0) gives a
mean relative Frobenius error of **16.1% for Gaussian projections and 107.5% for the repo's sparse projections**.
The paper reports "about 2–3% for both". The Gaussian curve does follow r^-1/2 (fitted slope −0.46), but its
constant is about 6× larger than the paper's. The sparse curve is far off and flattens (slope −0.20). None
of the five single-choice alternatives reaches the range either; the closest is A4-rownorm Gaussian at 8.2%.

## 1. Is there an exact Figure 3 runner in the pinned repo?
No. At `ada446b79680f9739b36faafe64d6f98db4fc545` the repo has only `scripts/generate_embeddings.py`
and `scripts/airfrans_factor.py`, plus the `gist/` package. A grep for arc-cos, Frobenius,
convergence, Gaussian and figure finds nothing related. Figure 3 was therefore reconstructed from the paper
and repo; `gist.fastrp.fastrp` is used only as a reference to check equivalence.

## 2. What the sources specify and what was inferred
| Item | Paper (v4) | Repo | Used in P0 | Status |
|---|---|---|---|---|
| Graph | Cora | PyG `Planetoid("Cora", split="public")`, symmetrize + binarize | same | specified (repo) |
| Operator P | §3 + Remark A.4: D⁻¹A. **Algorithm 1: D⁻¹ᐟ²AD⁻¹ᐟ²** | D⁻¹A | D⁻¹A | paper conflicts with itself → alt **A1** |
| Filter | f(P)=Σ_{i=1..k}Pⁱ, k=128 | `deg` loop sums P¹…P¹²⁸ | same | specified |
| Row scaling of R | Φ=f(P)R, E[RRᵀ]=I | projection rows × deg⁻¹ᐟ² | none | paper ≠ repo → alt **A2** |
| Centering | not mentioned | per-component mean subtracted | none | paper ≠ repo → alt **A3** |
| Embedding row L2-norm | not mentioned | `F.normalize(...)*sqrt(r)` | none | paper ≠ repo → alt **A4** |
| Sparse R | "very sparse … Li et al." | exactly 52 = int(√N) nonzeros/column, ±N^¼, torch RNG | repo generator | paper vague → alt **A5** (Li iid) |
| Gaussian R | "Gaussian projections" | — | iid N(0,1), `torch.Generator(seed)` | inferred |
| Feature map | ReLU = first-order arc-cos (θ=0) | ReLU(x−θ), θ₀=2.0 for Cora, 4 heads | ReLU, θ=0, 1 head | θ specified by caption; heads inferred |
| Exact target | weights from exact rows of f(P), r→∞ | — | closed-form k1 on rows of f(P) | specified (formula from App. B) |
| Normalization | "row-normalized" | linear attention Z=Q(Kᵀ1)+ε | e/rowsum(e), j=i included, all N nodes, ε=0 | partly inferred |
| Metric | "relative Frobenius error" | — | ‖Â−A‖_F/‖A‖_F, full 2708×2708 | scope inferred |
| Seeds | 10 | — | 2 (pilot) | user request |
| Precision | — | float32 compute, float16 cache | float64 | inferred |

The full frozen table is in `PROTOCOL.md`, committed (`1f88faa`) before any Cora error was computed.

## 3. Validation (tiny 11-node graph + Cora equivalence), all PASS
- f(P) from sparse power iteration matches the dense `matrix_power` sum to 4e-16, and matches U f(Λ)Uᵀ for P_sym to 3e-15.
- Identity f(D⁻¹A)D⁻¹ᐟ² = D⁻¹ᐟ² f(D⁻¹ᐟ²AD⁻¹ᐟ²) holds. So the repo pipeline equals Algorithm 1 up to a row scaling.
- Vectorized k1 matches a per-pair `math.acos` loop (2e-15) and matches 2·E[ReLU·ReLU] by 2-D quadrature (10 significant digits).
- Rows sum to 1; Â is invariant to rescaling R.
- On the tiny graph, the Gaussian Monte-Carlo error goes 3.8e-2 → 1.6e-3 for r = 10³ → 10⁶, slope −0.46.
- Our graph, filter and sparse generator, run as the repo's full pipeline, reproduce `gist.fastrp.fastrp` on Cora
  (r=64, seeds 0 and 1): min row cosine 0.99999997, max|diff| 1.5e-3, which is the float32 vs float64 gap. The 123 rows that are
  exactly zero after centering are zero in the repo too.
- Two items were amended before any Cora error and are logged in `PROTOCOL.md`. First, the Cora equivalence tolerance went from abs 1e-3 to a
  cosine criterion. Second, degenerate rows are excluded from the check. On the tiny graph the repo normalizes float32 rounding residue in a
  row that is exactly zero up to full norm (node 7, norm 8.0). This is a small repo numerical artifact.

## 4. Pilot results (mean of seeds 0 and 1; raw per-seed values in `errors.csv`)
| variant (single change) | proj | r=64 | r=256 | r=1024 | log-log slope |
|---|---|---|---|---|---|
| **P0** | gaussian | 30.0% | **16.1%** | 8.3% | −0.46 |
| **P0** | sparse (repo) | 147.0% | **107.5%** | 84.9% | −0.20 |
| A1-P_sym | gaussian / sparse | 32.0 / 132.7% | 16.5 / 100.0% | 7.6 / 83.1% | −0.52 / −0.17 |
| A2-R_degscale | gaussian / sparse | 32.8 / 136.0% | 16.3 / 103.5% | 7.7 / 86.3% | −0.52 / −0.16 |
| A3-center | gaussian / sparse | 28.9 / 57.1% | 15.2 / 40.6% | 7.4 / 31.2% | −0.49 / −0.22 |
| A4-rownorm | gaussian / sparse | 13.1 / 69.7% | 8.2 / 37.4% | 4.0 / 19.0% | −0.43 / −0.47 |
| A5-sparse_li | sparse | 140.2% | 103.9% | 85.9% | −0.18 |

Comparison rule (frozen): [2%,3%] = matches; [1.33%,4.5%] = near; otherwise not near. **Every row is "not near" at r=256.**

## 5. Why the gap may exist (hypotheses, not tested)
- **Gaussian constant.** With iid Gaussian R, each entry e_ij=Σ_c ReLU(x_ic)ReLU(x_jc) has relative standard deviation
  ≈ c/√r. c ≈ 2.2 when rows are parallel and ≈ 3.0 when they are orthogonal, from the moments of ReLU of a standard normal.
  Row normalization removes only the factor shared by a row, so a full-matrix Frobenius error should be about 2–3/√r.
  We measured 2.58/√r. Reaching 2.5% at r=256 needs c≈0.4. That would point to a different metric scope or aggregation,
  for example averaged before the error is taken, computed on attention outputs, or on a subset. This is a guess.
- **Sparse curve.** With only 52 nonzeros per column, the coordinates are far from Gaussian, especially for the 77 small
  components (223 nodes). The r→∞ limit of the sparse ReLU kernel is then not the arc-cos kernel, so the error flattens
  at a bias instead of falling as r^-1/2. Centering (A3) and row normalization (A4) each shrink this bias. This is a guess.

## 6. Unresolved choices that could change the r=256 comparison (roughly most to least likely to matter)
1. Metric scope and aggregation: full N×N vs per-row or per-component averages, largest component only, or error on A·V outputs.
2. Embedding post-processing: centering and/or row L2-normalization. A4 alone halves the Gaussian error; the repo uses both together.
3. The sparse projection's target: the arc-cos limit (used here) vs the sparse projection's own r→∞ limit. Also the sparsity s.
4. Heads (4 heads of r/4 in the repo) and threshold θ (θ₀=2.0 in the repo vs 0 for the arc-cos kernel).
5. Graph: full Cora (78 components) vs the largest connected component (2485 nodes).
6. Seeds (2 vs 10): the seed-to-seed spread is about ±2 points at r=256, too small to explain the gap.
7. P (A1) and deg⁻¹ᐟ² scaling (A2) changed the result by under 1 point.

## 7. Reproduce
```bash
git clone https://github.com/ibm/gist-neurips-2026 repo && git -C repo checkout ada446b79680f9739b36faafe64d6f98db4fc545
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric==2.8.1 scipy==1.18.1 numpy==2.5.4 einops==0.8.2
cd fig3 && export PYTHONWARNINGS=ignore
python fig3_kernel_convergence.py validate --repo ../repo                 # tiny-graph checks (~3 s)
python fig3_kernel_convergence.py repo-check --repo ../repo --r 64 --k 128  # Cora vs gist.fastrp (~11 s)
python fig3_kernel_convergence.py run --variants P0 A1-P_sym A2-R_degscale A3-center A4-rownorm A5-sparse_li \
    --dims 64 256 1024 --seeds 0 1 --out errors.csv --print-errors           # pilot (42 s wall)
```
Data: Cora is downloaded by PyG from `https://github.com/kimiyoung/planetoid/raw/master/data/ind.cora.*`
(sha256 of `ind.cora.graph` = 58f13302…b383d). It is processed by PyG's Planetoid into N=2708 nodes and 10556 directed
edges (symmetric, no self-loops, no isolated nodes), with 78 components (largest 2485). Our preprocessing
concatenates both directions and clamps to 1, as `gist/fastrp.py` does. It is a no-op here.

Environment (primary, matches `uv.lock` for Python 3.12): Python 3.12.3, torch 2.14.1+cpu, torch-geometric 2.8.1,
scipy 1.18.1, numpy 2.5.4, einops 0.8.2 (full list in `requirements.lock.txt`). The first pilot (`run.log`, `errors.csv`) was run
by mistake with the lock's Python<3.12 entries (scipy 1.17.1, numpy 2.4.6). Rerunning under the 3.12 lock versions (`run_lockenv.log`,
`errors_lockenv.csv`) gives the same 66 errors bit for bit (max abs diff 0.0), and validation and repo-check pass again.
For the lock versions, install with `pip install torch-geometric==2.8.1 scipy==1.18.1 numpy==2.5.4 einops==0.8.2`.
Hardware: 2 vCPU Xeon @2.8 GHz, 3 GB RAM. No GPU and no paid compute.
Runtime: validation 3 s, repo-check 11 s, pilot 42 s wall (66 error evaluations, 23 s in total, the rest spent building the six exact-weight matrices).
