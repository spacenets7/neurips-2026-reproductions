# Spectral graph sparsification and GNN training trajectories

Figure 2 of the paper compares a GNN trained on a dense graph with a matched GNN trained on an effective-resistance sparsifier. We reran the stochastic block model (SBM) and geometric graph experiments for both architectures, six target distortions, five draws per target, and 100 full-batch training updates. [Paper, Section 3.3](https://arxiv.org/html/2605.01136#S3.SS3)

## Verdict

**Verified for the qualitative Figure 2 claim.** All 120 paired trajectories started at zero relative weight gap. The gaps stayed small, and the final group means generally rose with measured distortion. Some adjacent groups reversed order.

| Figure 2 measurement | Paper | Reproduction |
| --- | --- | --- |
| Relative parameter gap at initialization | 0 with matched weights | 0 in all 120 pairs |
| Mean final relative gaps | Approximately 0.001 to 0.01, read from the plotted scale | 0.001070 to 0.009901 across 24 groups |
| Relationship with measured distortion | Larger gaps at higher distortion overall | Positive association for all four graph and architecture combinations, with local reversals |

The reproduction compares the Figure 2 trend and scale. The paper supplies plots as the numerical reference for this comparison. Individual runs ended between 0.000825 and 0.011211. The three lowest target distortions (0.18, 0.26, and 0.36) produced mean measured distortions in a narrow 0.365–0.409 band. The SBM sparsifier hit its c=8.0 limit. The sweep offers limited resolution within that band.

## December follow-up

The qualitative Figure 2 trend holds across both graph families and both architectures. The fresh-graph analysis used 408 paired runs. Six of the first 20 geometric graphs were disconnected and were excluded before the gaps were inspected. A separate supplement brought the total to 480 usable pairs and supported the same trend.

Targets 0.18, 0.26, and 0.36 produced nearly the same measured distortion, around 0.39–0.40. The experiment resolves the trend above about 0.45 achieved distortion on connected graphs. Both graph families hit the sparsifier’s c = 8 limit.

[Full follow-up](../../followup/2605.01136/README.md) · [Frozen protocol](../../followup/2605.01136/PROTOCOL.md) · [Run log](../../followup/2605.01136/logs/geometric_connectivity_check.log)

[Fresh-graph summary CSV](../../followup/2605.01136/main/cell_summary_target_grid.csv) · [Fresh-graph plot](../../followup/2605.01136/main/figure2_followup.png) · [120-pair replay parity](../../followup/2605.01136/parity/all5/parity_report.json)

The same follow-up replayed all 120 original pairs within the specified tolerance (rtol 1e-9, atol 1e-12).

## Reproduce

Use Python 3.11.15 and the exact versions in [requirements.txt](requirements.txt).

    python -m pip install -r requirements.txt
    python reproduce.py

The script fetches the authors’ synthetic code from commit 06032f75ce27a69efe48d44fb87df185a781a9a5 and checks the source SHA-256. It calls the authors’ Figure 2 build and training functions, records the weights at every step, and recomputes the relative gaps directly from the saved weights. [Pinned upstream repository](https://github.com/chimeraki/Spectral-Sparsification-Preserves-Representation-Geometry/tree/06032f75ce27a69efe48d44fb87df185a781a9a5)

- [Comparison figure](figure2.png)
- [Per-step data](fig2_traj_data.csv)
- [Per-run final gaps](fig2_final_data.csv)
- [Group means and standard deviations](fig2_summary.csv)
- [Independent weight audit](independent_gap_check.json)
- [Author-code replay log](logs/03_author_figure2.log) and [setup logs](logs/). The dated logs record the earlier independent run ([script](run_paper1.py), [log](logs/20261207-183925_spectral_full.log)) and weight audit ([script](verify_weight_gaps.py), [log](logs/20261207-185240_spectral_verify.log)). The replay command above uses the bundled reproduce.py.

[Machine-readable results](results.json)

## Participant takeaway and explainer rationale

### What confused me

At first, I couldn't figure out why two models starting with the exact same weights would drift apart when the sparsified graph is close to the original. Once I checked the update steps, it clicked: tiny gradient nudges from the slightly altered graph pile up over 100 updates. The final gap stays small, but those little differences steadily add up.

### What I learned

Comparing requested targets against measured distortion changed how I read Figure 2. In the fresh-graph follow-up for one-layer SBM, asking for 0.18, 0.26, or 0.36 landed at nearly the same real distortion (0.39–0.40). Looking only at target numbers made the flat gaps seem odd, until checking real distortion showed those runs stacked together, while 0.72 pushed distortion to 0.68 and widened the gap.

### Why these plots

Keep the setup fixed on one-layer SBM and flip between the low targets and 0.72. The left plot shows the weights slowly pulling apart during training, while the right plot makes it clear that final drift follows real distortion, not the target you asked for.

The Lor trace records the five-paper follow-up campaign and includes this paper’s follow-up run.

[Lor follow-up trace](https://huggingface.co/datasets/spacenets/2605.01136-repro-trace)
