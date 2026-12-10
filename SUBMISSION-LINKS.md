# NeurIPS reproduction submission handoff

Each entry still needs a participant-written takeaway. The Spectral explainer also needs your rationale in the Space README.

| Paper | Reproduction Space | Trace dataset | Suggested build entry |
| --- | --- | --- | --- |
| Spectral sparsification (2605.01136) | [Space](https://huggingface.co/spaces/spacenets/2605.01136) | [Trace](https://huggingface.co/datasets/spacenets/2605.01136-repro-trace) | [Explainer](https://huggingface.co/spaces/spacenets/2605.01136) |
| GIST (2603.16849) | [Space](https://huggingface.co/spaces/spacenets/2603.16849) | [Trace](https://huggingface.co/datasets/spacenets/2603.16849-repro-trace) | [Open artifact · Comparison explorer](https://huggingface.co/spaces/spacenets/2603.16849) |
| TreeWalker (2610.03939) | [Space](https://huggingface.co/spaces/spacenets/2610.03939) | [Trace](https://huggingface.co/datasets/spacenets/2610.03939-repro-trace) | [Open artifact · Comparison explorer](https://huggingface.co/spaces/spacenets/2610.03939) |
| R-MOGP (2510.26401) | [Space](https://huggingface.co/spaces/spacenets/2510.26401) | [Trace](https://huggingface.co/datasets/spacenets/2510.26401-repro-trace) | [Open artifact · Comparison explorer](https://huggingface.co/spaces/spacenets/2510.26401) |
| Njord (2605.15470) | [Space](https://huggingface.co/spaces/spacenets/2605.15470) | [Trace](https://huggingface.co/datasets/spacenets/2605.15470-repro-trace) | [Open artifact · Comparison explorer](https://huggingface.co/spaces/spacenets/2605.15470) |

## Evidence verdicts

- **Spectral sparsification** — Verified for the qualitative Figure 2 trend.
- **GIST** — Inconclusive.
- **TreeWalker** — Inconclusive for the exact Intel and Arm Table 10 figures. Correctness and both speedup trends were verified on the tested Linux host.
- **R-MOGP** — Inconclusive for the combined Table 2 claim, with the outlier advantage reproduced.
- **Njord** — Verified under the pinned selector, with first-initialization-only coverage at leads 1 and 3.

The GIST, TreeWalker, R-MOGP, and Njord build links point to interactive tools that expose comparison views and export CSV files. Select Open artifact for those tools. Build-category decisions belong to the organizers.

The submission form entries are pending.

[Organizer requirements](https://huggingface.co/Neurips-2026-MLIntern-Repro#what-to-submit) · [Submission form](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submission-form)
