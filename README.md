# NeurIPS 2026 Reproductions

Five independent reproductions of NeurIPS 2026 results in graph neural networks, spectral kernels, grouped tree inference, robust Gaussian processes, and ocean forecasting. Each paper folder includes the replay code, environment, saved results, and run logs. The linked Hugging Face Spaces show the results interactively.

All five entries are recorded as complete in the NeurIPS 2026 reproduction submission portal. [Submission record](SUBMISSION-LINKS.md)

## Results

| Paper | Result and submission verdict | Evidence |
| --- | --- | --- |
| **Spectral graph sparsification** · Figure 2 | **Verified for the qualitative trend.** Parameter gaps stayed small, and the fresh-graph comparison supported an increase with measured distortion over the resolved range. The three lowest targets produced similar measured distortions. | [Reproduction](papers/2605.01136/README.md) · [Space](https://huggingface.co/spaces/spacenets/2605.01136) · [Lor trace](https://huggingface.co/datasets/spacenets/2605.01136-repro-trace) |
| **GIST** · Figure 3 | **Inconclusive.** The closed-form arc-cosine estimator recovered the expected convergence rate, while the errors exceeded the reported 2–3% at width 256. A separate controlled test found that the released sparse sampler can produce different attention weights for equal-Gram query pairs. | [Reproduction](papers/2603.16849/README.md) · [Space](https://huggingface.co/spaces/spacenets/2603.16849) · [Lor trace](https://huggingface.co/datasets/spacenets/2603.16849-repro-trace) |
| **TreeWalker** · Table 10 | **Inconclusive for the exact Intel and Arm figures.** All 16 cells passed the correctness oracle in five quiet Linux rounds. Speedup rose with group size and fell as more features varied. | [Reproduction](papers/2610.03939/README.md) · [Space](https://huggingface.co/spaces/spacenets/2610.03939) · [Lor trace](https://huggingface.co/datasets/spacenets/2610.03939-repro-trace) |
| **R-MOGP** · Table 2 | **Inconclusive for the exact clean row.** R-MOGP won all 60 paired comparisons with outliers in the follow-up. On fresh clean splits, the paired mean gap was equivalent within ±0.01 RMSE on this dataset under repository defaults. | [Reproduction](papers/2510.26401/README.md) · [Space](https://huggingface.co/spaces/spacenets/2510.26401) · [Lor trace](https://huggingface.co/datasets/spacenets/2510.26401-repro-trace) |
| **Njord** · Table 11 | **Verified under the pinned observation selector.** All five RMSEs match to three decimals. The replay uses only the January 3 initialization at leads 1 and 3. Scoring all 52 initializations gives higher RMSEs and preserves Njord's lead over GLO12 on matched observations. | [Reproduction](papers/2605.15470/README.md) · [Space](https://huggingface.co/spaces/spacenets/2605.15470) · [Lor trace](https://huggingface.co/datasets/spacenets/2605.15470-repro-trace) |

## Follow-up campaign

[followup/](followup/README.md) adds pre-registered follow-up runs for all five papers. These include fresh seeds and splits, repeated benchmark rounds, an operator-level GIST diagnostic, and scoring of every Njord initialization at leads 1 and 3. Each follow-up folder includes the protocol, results, failures, and limits of the comparison.

## Verify the saved evidence

Run this from the repository root with Python 3.11 or later. The verifier uses the standard library and checks the bundled results and checksums offline.

    python -B verify_review.py

The paper READMEs give the pinned upstream revisions, dependencies, full replay commands, and the limits of each comparison. A full replay may download data and require more compute than the saved-evidence checks.

## Repository layout

- [papers/](papers/) contains the experiment scripts, environment files, machine-readable `results.json`, saved results, participant takeaways, and run logs, including failed runs.
- [followup/](followup/) contains the pre-registered December follow-up campaign runs, frozen protocols, and verification script (`python -B followup/check_followup.py`).
- [traces/](traces/) contains the submitted redacted Lor agent trace datasets matching the five public Hugging Face trace repositories.
- [explorers/](explorers/) contains the four comparison apps with CSV export. Regenerate them from the committed results with [build_explorers.py](tools/build_explorers.py).
- [source-audit/](source-audit/) contains public repository and OceanBench observation-archive provenance checks.
- [further-checks/](further-checks/) contains the post-hoc Njord spatial-coverage weighting sensitivity check.
- [submission-audit/](submission-audit/) contains the Space sync, preflight checker, public-artifact audit, and form handoff records.
- [Submission links](SUBMISSION-LINKS.md) maps papers to their submitted Spaces, trace datasets, and award categories.

Upstream code and data retain their original terms. The paper READMEs identify the sources and revisions.
