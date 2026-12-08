# 2605.01136 Figure 2 follow-up: fresh graphs, one sparsifier draw per target per graph

**Headline.** On fresh graphs the final dense-vs-sparse parameter gap still rises with target distortion. Under the
pre-registered rule this holds in all 4 family × architecture combinations, with 95% CIs over independently generated
graphs. The three lowest targets (0.18, 0.26, 0.36) are not separable: their achieved distortion is ≈0.39–0.40 in both
families, and their gaps are statistically flat. The rise comes entirely from 0.48 → 0.72.

**New failure mode.** 6 of the 20 fresh geometric graphs are **disconnected as dense graphs**, because a whole class
forms its own kNN component. In 5 of them the authors' distortion code raised `LinAlgError`. In 1 (g12) it silently
returned meaningless distortions (eps up to 9.9, negative λ_min). The published geometric graph (seed 3) happens to be
connected. Across all scanned geometric seeds, 11 of 32 were disconnected.

## Effect on the original verdict
The original verdict was "Verified (qualitative Fig. 2 claim)". It **stands, with two qualifications** (PROTOCOL §8:
all 4 supported):
1. The claim is resolved only above ≈0.45 achieved distortion. Below that, the target grid collapses, so Fig. 2 has no
   evidence of a trend within 0.18–0.36.
2. For the geometric family, the result holds only for connected kNN graphs. Under the authors' generator, about a
   third of fresh seeds give disconnected graphs on which the method's distortion is undefined.

The published README says only SBM hit the c = 8.0 limit. The published geometric run also selected c = 8.0 for
targets 0.18 and 0.36 (`parity/all5/Geometric/diag.csv`).

## Design (frozen in `PROTOCOL.md`, commit e45091e; Amendment 1, commit abe0f6b)
- The authors' pinned `synthetic_final.py` @ 06032f75 is SHA-checked and run unmodified, with `run_fig2_family`
  called directly. Environment: uv, CPython 3.11.15, exact `requirements.txt` pins, BLAS threads = 1 per worker.
- Graph g = 0..19 uses master seed M_g = 1e6·(g+1) with the authors' own seed offsets. Each graph gets 6 targets and
  1 preassigned draw per target (`repeats_per_target = 1`), with matched initial weights. Targeted: 480 pairs. All
  seeds are disjoint from the published run (seed 0).
- Metric: final relative parameter gap after 100 updates. Uncertainty: 95% t-interval over graphs.
- Amendment 1 was written after the run but before any gap was inspected: a graph whose dense graph is disconnected is
  invalid. **Primary analysis: SBM n = 20 and Geometric n = 14 graphs, 408 pairs.**
- Supplement S1 continues the same schedule (g = 20–31) up to 20 connected geometric graphs, giving 480 pairs. It is
  labelled separately.

## Results — target grid (primary)
| family / model | n | mean per-graph Spearman ρ (95% CI) | gap(0.72) − gap(0.18) (95% CI) | verdict |
|---|---|---|---|---|
| SBM one-layer | 20 | 0.81 [0.71, 0.91] | +4.5e-3 [3.5e-3, 5.6e-3] | supported |
| SBM two-layer | 20 | 0.57 [0.39, 0.75] | +2.0e-3 [1.2e-3, 2.9e-3] | supported |
| Geometric one-layer | 14 | 0.88 [0.81, 0.95] | +1.7e-3 [1.3e-3, 2.0e-3] | supported |
| Geometric two-layer | 14 | 0.73 [0.66, 0.81] | +8.6e-4 [5.8e-4, 1.2e-3] | supported |

S1 (20 connected geometric graphs) gives the same verdicts: Geometric one-layer ρ 0.87 [0.81, 0.92], two-layer 0.70
[0.64, 0.76].

- Adjacent-target contrasts: none show a significant reversal. Every contrast among 0.18/0.26/0.36 has a CI covering 0.
  0.36 → 0.48 rises significantly in all 4 combinations.
- Cell means range from 1.16e-3 (Geometric two-layer, 0.18) to 9.97e-3 (SBM one-layer, 0.72). Individual pairs range
  from 9.1e-4 to 1.23e-2. This matches the paper's ≈0.001–0.01 scale.
- Full per-cell table: `main/cell_summary_target_grid.csv`.

## Collapse, saturation and fallback (pre-specified, §7B and §5)
- Collapsed set: {0.18, 0.26, 0.36} in both families. In each case the paired Δeps CI covers 0.
  - Mean achieved eps — SBM: 0.396 / 0.403 / 0.387. Geometric: 0.394 / 0.400 / 0.396.
  - 5–95% range of achieved eps in the collapsed set — SBM: 0.336–0.469. Geometric: 0.352–0.445.
  - The lowest achieved eps for any pair was 0.324.
- c = 8.0 saturation: 30 of 204 sparsifiers, all at targets ≤ 0.48. In each case the minimum-|miss| draw sat at the grid
  edge.
- Most low-target selections land below c = 8 because single search draws at c ≈ 5–8 are noisy around eps ≈ 0.35–0.45.
- Target miss > 0.05: 72 of 204 sparsifiers, every 0.18 and 0.26 cell plus a few at 0.72.
- No ER uniform fallback, no disconnected sparsifier, no non-finite gaps. The epoch-0 gap was exactly 0 in all pairs.
- Edge counts: dense SBM ≈ 4469 edges, Geometric ≈ 6354. Sparsified SBM ≈ 4245 at the low targets and 2924 at 0.72.
  Columns `m_dense` and `m_sparse` in `main/pairs.csv`.

## Measured distortion (pre-specified secondary; nothing post-hoc was run)
Per-graph OLS slope of final gap on achieved eps, with 95% CI:
- SBM one-layer: 0.0136 [0.0109, 0.0163]
- SBM two-layer: 0.0067 [0.0041, 0.0092]
- Geometric one-layer: 0.0046 [0.0038, 0.0055]
- Geometric two-layer: 0.0025 [0.0018, 0.0032]

All are positive. The figure `main/figure2_followup.png` shows the target grid on the left (primary) and the pair
scatter against achieved eps on the right (secondary). The shaded band is the collapsed-target range.

## Original-recipe check (kept separate)
The full published configuration was re-run: 120 pairs through the authors' code, compared with
`papers/2605.01136/*.csv`.
- **PASS** at the stated tolerance (rtol 1e-9, atol 1e-12, integers exact).
- Max |Δeps| = 2.3e-14 and max |Δgap| = 1.0e-16. The outputs are not bitwise identical, which is expected across
  platforms and BLAS builds.
- Evidence: `parity/all5/parity_report.json`; the repeat-0 subset is in `parity/repeat0/`.

## Throughput / compute
Each (family, graph) unit takes ≈7 s with 1 worker and BLAS threads = 1.
- Benchmark on 4 throwaway-seed units: 1 worker 28.0 s, 2 workers 25.4 s, a 1.10× speedup (2 hyperthreads of 1 core).
  Outputs were byte-identical. See `bench/bench_summary.json`.
- Main run: 40 units, 2 workers, 206 s wall.
- Total locked CPU: 384 s. No paid compute.

## Failures (kept)
- `main/units/FAILED_Geometric_g{03,08,14,16,18}.json` and their `.log` files: `LinAlgError`, dense graph disconnected.
- `main/units/Geometric_g12/`: completed but invalid (dense graph disconnected); excluded under Amendment 1.
- S1 disconnected seeds: g20, 21, 22, 26 (raised), 31 (raised). g30 is connected but not used, because the rule takes the
  first 6.
- Connectivity scan: `logs/geometric_connectivity_check.log`.

## Commands
```
W=~/campaign/work/2605.01136; PY=$W/.venv/bin/python   # uv python 3.11.15 + requirements.txt
~/campaign/tools/heavy x $PY spectral_followup.py parity --out $W/parity_r5 --repeats 5
~/campaign/tools/heavy x $PY spectral_followup.py run --workers 2 --out main/units
$PY analyze.py main main
~/campaign/tools/heavy x $PY spectral_followup.py run --workers 2 --families Geometric --g0 20 --g1 32 --out supplement_S1/units
$PY analyze.py supplement_S1/combined supplement_S1 supplement_S1/S1_subset.json
```

## File map
- `PROTOCOL.md`: frozen protocol and Amendment 1.
- `spectral_followup.py`: runner. `analyze.py`: analysis.
- `main/units/<fam>_gNN/`: raw per-unit outputs (`selected.csv`, `final.csv`, `traj.csv.gz` with 101-step trajectories,
  `diag.csv`, `meta.json`) plus per-unit logs.
- `main/pairs.csv`, `main/cell_summary_target_grid.csv`, `main/analysis.json`, `main/figure2_followup.png`: primary
  outputs.
- `supplement_S1/`: same outputs for S1. [S1_selection.json](supplement_S1/S1_selection.json) records which graphs
  were used. The [combined unit manifest](supplement_S1/combined/units_manifest.json) points to the completed
  input directories used by the supplemental analysis.
- `parity/`, `bench/`, `logs/`: parity check, benchmark and logs.

## Unverified / caveats
- The CIs use t-intervals over graphs, and the adjacent contrasts have no multiplicity correction (as pre-specified).
- The S1 supplement is conditioned on connectivity.
- Teacher seed M+4242 follows the authors' schedule, so the teacher varies with the graph.
- Only the original grid and generator were tested. There was no attempt to reach eps < 0.33, for example by a larger
  c grid.
