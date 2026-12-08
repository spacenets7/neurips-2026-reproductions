# NeurIPS 2026 Reproductions

Five independent reproductions of NeurIPS 2026 results in graph neural networks, spectral kernels, grouped tree inference, robust Gaussian processes, and ocean forecasting. Each paper folder includes the replay code, environment, saved results, and run logs. The linked Hugging Face Spaces show the results interactively.

## Results

| Paper | What reproduced | Evidence |
| --- | --- | --- |
| **Spectral graph sparsification** · Figure 2 | **Verified for the qualitative trend.** All 120 paired training runs started at zero parameter gap. Mean final gaps stayed small and generally rose with measured distortion. | [Reproduction](papers/2605.01136/README.md) · [Space](https://huggingface.co/spaces/spacenets/2605.01136) · [Trace](traces/2605.01136/README.md) |
| **GIST** · Figure 3 | **Inconclusive.** The closed-form arc-cosine estimator recovered the expected convergence rate. The closest two-seed checks at width 256 gave 5.09% and 5.31% relative error, above the reported 2–3%. | [Reproduction](papers/2603.16849/README.md) · [Space](https://huggingface.co/spaces/spacenets/2603.16849) · [Trace](traces/2603.16849/README.md) |
| **TreeWalker** · Table 10 | **Verified for correctness and the group-size trend.** All 16 cases passed prediction validation and showed higher per-group speedup at larger group sizes. Large-group timing magnitudes are specific to the local run. | [Reproduction](papers/2610.03939/README.md) · [Space](https://huggingface.co/spaces/spacenets/2610.03939) · [Trace](traces/2610.03939/README.md) |
| **R-MOGP** · Table 2 | **Outlier advantage reproduced.** The robust method reduced RMSE in both contamination scenarios. The exact clean-data row remains inconclusive. Across 30 fresh clean splits, the mean paired gap was −0.00064 RMSE. | [Reproduction](papers/2510.26401/README.md) · [Space](https://huggingface.co/spaces/spacenets/2510.26401) · [Trace](traces/2510.26401/README.md) |
| **Njord** · Table 11 | **Verified under the pinned observation selector.** All five surface-temperature RMSEs match to three decimals. Lead days 1 and 3 use only the January 3 forecast initialization. | [Reproduction](papers/2605.15470/README.md) · [Space](https://huggingface.co/spaces/spacenets/2605.15470) · [Trace](traces/2605.15470/README.md) |

## Follow-up campaign

[followup/](followup/README.md) adds pre-registered follow-up runs for all five papers. These include fresh seeds and splits, repeated benchmark rounds, an operator-level GIST diagnostic, and scoring of every Njord initialization at leads 1 and 3. Each paper folder states the frozen protocol, results, failures, caveats and the effect on the verdicts above. The published results above are unchanged.

## Verify the saved evidence

Run this from the repository root with Python 3.11 or later. The verifier uses the standard library and checks the bundled results and checksums offline.

    python -B verify_review.py

The paper READMEs give the pinned upstream revisions, dependencies, full replay commands, and the limits of each comparison. A full replay may download data and require more compute than the saved-evidence checks.

## Repository layout

- [papers/](papers/) contains the experiment scripts, environment files, numerical results, and logs, including failed runs.
- [traces/](traces/) contains the redacted Codex and Lor records for all five papers. TreeWalker’s trace excerpts long command output. Its full build and benchmark logs are in the paper folder.
- [explorers/](explorers/) contains the four comparison apps with CSV export. Regenerate them from the committed results with [build_explorers.py](tools/build_explorers.py).
- [Submission links](SUBMISSION-LINKS.md) maps papers to their published Spaces, trace datasets, and suggested build entries.

Upstream code and data retain their original terms. The paper READMEs identify the sources and revisions.
