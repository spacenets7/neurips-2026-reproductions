# NeurIPS 2026 reproduction submissions

The official portal recorded all five entries under `spacenets` and marked them complete on December 11, 2026. Each entry lists **Lor** as the agent. The participant takeaways are in the Space READMEs, including the rationale for the Spectral explainer.

| Paper | Recorded verdict | Award category | Reproduction Space | Submitted Lor trace |
| --- | --- | --- | --- | --- |
| Spectral sparsification (2605.01136) | Verified | Best explainer | [Space](https://huggingface.co/spaces/spacenets/2605.01136) | [Trace](https://huggingface.co/datasets/spacenets/2605.01136-repro-trace) |
| GIST (2603.16849) | Inconclusive | Open artifact | [Space](https://huggingface.co/spaces/spacenets/2603.16849) | [Trace](https://huggingface.co/datasets/spacenets/2603.16849-repro-trace) |
| TreeWalker (2610.03939) | Inconclusive | Open artifact | [Space](https://huggingface.co/spaces/spacenets/2610.03939) | [Trace](https://huggingface.co/datasets/spacenets/2610.03939-repro-trace) |
| R-MOGP (2510.26401) | Inconclusive | Open artifact | [Space](https://huggingface.co/spaces/spacenets/2510.26401) | [Trace](https://huggingface.co/datasets/spacenets/2510.26401-repro-trace) |
| Njord (2605.15470) | Verified | Open artifact | [Space](https://huggingface.co/spaces/spacenets/2605.15470) | [Trace](https://huggingface.co/datasets/spacenets/2605.15470-repro-trace) |

## Scope of the verdicts

- **Spectral sparsification** — Verified for the qualitative Figure 2 trend over the measured range resolved by the sweep.
- **GIST** — Inconclusive for Figure 3. The original Cora evaluation procedure remains unresolved.
- **TreeWalker** — Inconclusive for the exact Intel and Arm Table 10 figures. Correctness and both speedup trends held on the tested Linux host.
- **R-MOGP** — Inconclusive for the exact clean Table 2 results. The outlier advantage reproduced.
- **Njord** — Verified under the pinned selector. The two shortest reported leads each use one forecast initialization in the replay.

The four Open artifact entries are interactive comparison tools with CSV export. The Spectral and TreeWalker trace datasets contain the Lor conversation from the shared follow-up campaign. The original evidence and follow-up runs are organized in [the repository README](README.md).

[Organizer requirements](https://huggingface.co/Neurips-2026-MLIntern-Repro#what-to-submit) · [Official submission portal](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submission-form)
