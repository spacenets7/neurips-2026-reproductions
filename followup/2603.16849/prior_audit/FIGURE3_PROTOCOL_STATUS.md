# Step 3: is the exact Figure 3 protocol established? No. The Cora replay was stopped.

Sources searched:
- Paper: arXiv 2603.16849v4, HTML §C.3 and the TeX source `main.tex`. Figure 3 is new in v4. The v3 source has no `cora_kernel_convergence` figure.
- Figure file: `figs/cora_kernel_convergence.pdf` from the v4 TeX source. It was made with Matplotlib 3.10.6 on 2026-07-24 at 16:05:24 +02:00.
- Release: `ibm/gist-neurips-2026` @ `ada446b`, every commit and both branches (`logs/step3_release_grep.log`).
- Project page: `docs/index.html` and `docs/llms.txt`. GitHub issues: 4, none about the figure. Web search found no runner, notebook or author post.
- Prior packet: `spacenets7/neurips-2026-reproductions` @ `e3184d7`, `papers/2603.16849`. Its numbers are cited here; I did not re-run them.

No Figure 3 runner exists in the release or in any public author material I found.

## Plotted values, digitized exactly from the figure's vector stream (`results/step3/figure3_digitized.csv`)

| r | Gaussian mean (band) | Sparse "FastRP" mean (band) |
|---|---|---|
| 16 | 9.14% (7.85–10.43) | 13.40% (9.13–17.66) |
| 64 | 4.04% | 5.35% |
| 256 | **2.14%** (2.00–2.28) | **2.85%** (2.34–3.37) |
| 1024 | 1.03% | 1.33% |
| 8192 | 0.365% (0.347–0.382) | 0.439% (0.394–0.483) |

The x grid is the 10 powers of 2 from 16 to 8192. The OLS log-log slope is −0.51 for Gaussian and −0.54 for sparse. The sparse/Gaussian ratio is 1.20 at r=8192, with no sign of a floor.

## Choice-by-choice status

| Choice | Status | What the sources say |
|---|---|---|
| Dataset | explicit | "on Cora" (main.tex:813). Loader and preprocessing are not stated for the figure. The release loads PyG `Planetoid(..., split="public")` (`gist/datasets.py:188`). |
| Filter f(P) = Σ_{i=1}^{k} P^i, k=128 | explicit | caption (main.tex:820); §3 (main.tex:198) |
| Operator P | **conflicting** | Algorithm 1 uses D^{-1/2} A D^{-1/2} (main.tex:686). Remark A.4 (main.tex:558) and the release (`fastrp.py:56-65`) use D^{-1}A. |
| Row scaling of R | **conflicting / missing** | The caption writes Φ̃ = f(P)R with E[RR^T] = I. The release multiplies the projection rows by deg^{-1/2} (`fastrp.py:80-83`), which makes the effective covariance ∝ D^{-1}. |
| Embedding normalization | **missing** | The caption is silent. The release centers each connected component (`fastrp.py:93`) and L2-normalizes rows × √r (`fastrp.py:94`). It is unknown whether the "exact rows of f(P)" get the same treatment. |
| Zero-row policy | **missing** | Centering makes exact rows zero in 2-node components: Σ_{i=1}^{128} P^i = 64(I + swap) gives identical rows, which cancel. The arc-cosine angle and the row normalizer are then undefined. The release maps such rows to 0 through `F.normalize` eps and the `+1e-6` (`attention.py:46`). The paper gives no policy. The prior packet reports 123 such nodes on Cora. |
| Sparse projection law | **conflicting** | "sparse projections used by FastRP" (main.tex:813). Algorithm 1 says "according to Li et al." (main.tex:685), which is iid. The release uses exactly int(N/√N) nonzeros per column via `randperm` (`fastrp.py:70-79`). Lemma A.7 assumes iid sub-Gaussian entries (main.tex:589). |
| Gaussian law / scale | partly explicit | "Gaussian projections". The scale is not stated, but it cancels after row normalization (up to eps). |
| **Estimator** | **ambiguous (the decisive gap)** | "row-normalized first-order arc-cosine attention weights are computed from the embeddings Φ̃" (main.tex:820). This can mean (A) the closed form k1(φ̃_i, φ̃_j) on projected rows, or (B) relu(Φ̃) relu(Φ̃)^T, as the released attention computes (`attention.py:64-65`, 41-46). The reference, "the same weights computed from the exact rows of f(P)", can only be the closed form (A) on exact rows. For sparse R, (A) and (B) have different r→∞ limits (step 1/2 counterexample). |
| Heads / threshold θ | **missing** | The figure implies one ReLU kernel with θ=0. The release trains Cora with 4 heads and θ₀ = 2.0 (`configs/cora.yaml`). |
| Row normalization incl. self, epsilon | partly explicit | "row-normalized" is stated. Whether j=i is included and the epsilon value are not. The release sums over all j with eps = 1e-6. |
| Metric | explicit name, missing scope | "relative Frobenius error" is stated. The scope is not: full N×N, per component or LCC, and whether zero rows are excluded. |
| Seeds / aggregation | partly explicit | "±1 std over 10 projection seeds" is stated. Seed values and whether draws are nested or independent across r are not. The non-monotone sparse curve, e.g. 4.27% at 128 against 2.85% at 256, suggests independent draws. That is an inference. |
| Precision | missing | — |

## What the figure data does constrain (inference, not an established protocol)

By Jensen, ‖E Ŵ_r − W‖_F ≤ E‖Ŵ_r − W‖_F. In the authors' setup, the sparse estimator's mean at r=8192 is therefore within about 0.44% (relative Frobenius) of their reference, and the curve shows no floor. That is incompatible with every relu-Gram (B) variant with sparse R that the prior packet ran on Cora: those had slopes −0.20 to −0.28 and r=256 errors of 19–106%. It is compatible with the closed form (A), which the prior packet found converges at slope −0.50. It would also be compatible with a preprocessing or projection law in which Cora's rows of f(P) are delocalized enough for the sparse population kernel to be within about 0.4% of arc-cosine. Nothing public pins which one was used.

There is a separate gap for Gaussian projections, where the estimator choice matters least. The figure reports 2.14% at r=256. The prior packet's Gaussian conditions gave 6.65–10.32% (closed form) and 10.08–15.46% (relu-Gram). So at least one other choice (normalization, scope, zero rows or metric aggregation) also differs from every reconstruction tried.

## Decision

The protocol is not established. Five choices are missing or conflicting: (1) estimator A vs B; (2) operator/row scaling, P_sym vs D^{-1}A with deg^{-1/2}; (3) embedding normalization (centering, L2×√r) on both sides; (4) the zero-row policy and the Frobenius scope; (5) the sparse law, Li iid vs the release's fixed support.

Per the instructions, the ten-seed r=256 Cora replay was **not run**, and no r=64/1024 run was made. Running one more guessed combination would be another parameter sweep.

Resolving this needs the authors' Figure 3 script, or explicit answers to (1)–(5). With those answers, the frozen replay takes about 1 minute on this 2-vCPU CPU sandbox. The prior packet's 10 seeds × 3 widths × 2 projections × 16 conditions took 141 s. No paid compute is needed.
