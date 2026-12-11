# GIST Figure 3 reproduction

**Inconclusive.** Lor’s ten-seed follow-up recovered the expected slope near −0.5 for both projections with repository-style preprocessing and closed-form arc-cosine scoring. At r=256, the full-Cora errors were 8.68% for Gaussian projections and 8.70% for sparse projections. The lowest mean among Lor’s 16 follow-up conditions was 6.65% in the largest-component diagnostic. Figure 3 reports about 2–3%, and the search of the pinned repository found no exact figure runner.

The coordinatewise ReLU estimator is sensitive to the sparse projection distribution. In the full-Cora diagnostic at r=8192, two independent sparse streams were 13.4% apart, while their average remained 82.6% from the Gaussian arc-cosine reference. This supports persistent bias for that reconstruction. The paper’s exact Figure 3 scoring procedure remains unresolved.

[Paper, Appendix C.3](https://arxiv.org/html/2603.16849v4#A3.SS3) · [Pinned source](https://github.com/ibm/gist-neurips-2026/tree/ada446b79680f9739b36faafe64d6f98db4fc545)

## December follow-up

Figure 3 remains inconclusive. In a separate controlled-input test, the released attention operator and FastRP sampler gave limiting cross weights of 1/23 and 5/16 for two query pairs with identical Gram matrices. All frozen checks passed with 40 fresh seeds. The Gaussian reference gives 1/(π + 1) for both pairs.

The result shows that the Gram-matrix assumption in Corollary A.8 can fail for the released sparse law. The paper asserts that assumption for Gaussian projections. The controlled test uses one head, a zero threshold and no graph preprocessing. The exact Figure 3 estimator and Cora preprocessing are still unresolved.

| Projection | Coordinate pair | Rotated pair |
| --- | --- | --- |
| Released sparse | 1/23 ≈ 0.04348 | 5/16 = 0.31250 |
| Gaussian | 1/(π + 1) ≈ 0.24145 | 1/(π + 1) ≈ 0.24145 |

[Full follow-up](../../followup/2603.16849/README.md) · [Frozen protocol](../../followup/2603.16849/PROTOCOL.md) · [Run log](../../followup/2603.16849/logs/e4_release_search.log) · [Figure 3 protocol question](https://github.com/IBM/gist-neurips-2026/issues/5)

[Released-operator parity CSV](../../followup/2603.16849/results/e2_exact_quadrature.csv) · [40-seed results CSV](../../followup/2603.16849/results/e3_seed_level.csv)

## Local reconstruction

The ten-seed local reconstruction yielded 8.84% for Gaussian projections and 8.68% for sparse projections at r=256. In the local two-seed smoke tests at the same dimension, the paper setting gave 10.59% and 17.33%, and paper-unit gave 5.09% and 5.31% ([paper](local/paper_smoke/summary.csv), [paper-unit](local/paper_unit_smoke/summary.csv)). The latter was closest to the paper’s range among the saved configurations and covers two exploratory seeds.

## Saved evidence

- The local reconstruction has [its script](local/reproduce.py), [pinned requirements](local/requirements.txt), [results](local/figure3_run/comparison.json), and logs including smoke tests.
- Lor’s [pilot protocol](lor/PROTOCOL.md), [follow-up protocol](lor/followup/FOLLOWUP_PROTOCOL.md), and [stream diagnostic protocol](lor/diag_sparse_bias/DIAG_PROTOCOL.md) are included with their scripts, raw CSVs, and logs.
- The exact Cora graph used by the local script is included with its hash check in the runner. Lor’s scripts obtain Cora through PyG using the public Planetoid split and a live data source.
- The [r=256 audit replay](local/logs/06_audit_r256_replay.log) checks the current runner against the earlier saved values on seeds 0 and 1. All three filter settings reproduced the four corresponding projection/seed errors to within 7e-9.
- The original [Lor pilot report](lor/pilot-report.md) names files from its live workspace. This packet carries the combined run log as [pilot.log](lor/pilot.log), the pilot CSV as [errors.csv](lor/errors.csv), and the Python 3.12 versions as [requirements-lock.txt](lor/requirements-lock.txt). The report records a zero difference between the two pilot CSVs. The upstream uv.lock is available in the linked pinned checkout.

## Replay

For the local reconstruction in an isolated Python 3.11.15 environment, run from this directory:

    python -m pip install -r local/requirements.txt
    python local/reproduce.py --data local/data/ind.cora.graph --filter repo-centered --output replay/local

For the Lor runs, use a separate Python 3.12.3 Linux CPU environment. The versions in lor/requirements-lock.txt are the versions recorded on Lor. Install the PyTorch CPU wheel from its CPU index. Run from this directory:

    git clone https://github.com/ibm/gist-neurips-2026.git repo
    git -C repo checkout --detach ada446b79680f9739b36faafe64d6f98db4fc545
    python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r lor/requirements-lock.txt
    mkdir -p replay
    python lor/fig3_kernel_convergence.py validate --repo repo
    python lor/fig3_kernel_convergence.py repo-check --repo repo --data replay/Cora --r 64 --k 128
    python lor/fig3_kernel_convergence.py run --data replay/Cora --variants P0 A1-P_sym A2-R_degscale A3-center A4-rownorm A5-sparse_li --dims 64 256 1024 --seeds 0 1 --out replay/pilot.csv
    python lor/followup/fig3_followup.py preflight --repo repo --data replay/Cora
    python lor/followup/fig3_followup.py run --data replay/Cora --dims 64 256 1024 --seeds 0 1 2 3 4 5 6 7 8 9 --out replay/followup.csv
    python lor/followup/fig3_followup.py summarize --csv replay/followup.csv --out replay/summary.md
    python lor/diag_sparse_bias/fig3_sparse_bias_diag.py validate
    python lor/diag_sparse_bias/fig3_sparse_bias_diag.py run --data replay/Cora --batch 512 --snapshots 1024 4096 8192 --out replay/diagnostic.csv

[Machine-readable results](results.json)

## Participant takeaway

I expected two query pairs with the exact same lengths and angle to end up with the same limiting cross weight, just like they do under Gaussian projections (~0.241 for both). Instead, the released sparse sampler split them into ~0.043 and ~0.313, showing that it depends on how the vectors line up with the coordinate axes rather than just their geometry. Next time I reproduce a kernel-convergence plot, I would test whether the kernel estimate changes when I rotate simple query pairs before trusting the aggregate error curves.

## Open artifact

The comparison explorer lets readers view specific experimental conditions and download the displayed data as CSV. The evidence directory contains the original scripts, environments, results, and logs. Run the replay commands in the evidence directory.

[Comparison explorer](https://huggingface.co/spaces/spacenets/2603.16849) · [Complete evidence files](https://huggingface.co/spaces/spacenets/2603.16849/tree/main/evidence) · [Agent trace dataset](https://huggingface.co/datasets/spacenets/2603.16849-repro-trace)
