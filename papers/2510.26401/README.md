# R-MOGP Table 2 reproduction and audit

[Paper and Table 2](https://arxiv.org/html/2510.26401v2#S4) · [Pinned code](https://github.com/joshuarooijakkers/rmogp/tree/4d5c871ed31410c3261a771c14284fe67905fcc5) · [UCI Energy Efficiency data](https://archive.ics.uci.edu/dataset/242/energy+efficiency)

## Verdict

**The outlier advantage reproduced. The exact Table 2 clean results remain inconclusive.** The Windows run recovered the large reduction in RMSE under both types of contamination. A separate clean-data study on 30 fresh splits estimated a mean paired gap close to zero.

| Scenario | Paper MOGP | Paper R-MOGP | Local MOGP | Local R-MOGP |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.12 ± 0.01 | 0.12 ± 0.01 | 0.122 ± 0.014 | 0.132 ± 0.020 |
| Uniform outliers | 2.27 ± 0.29 | 0.17 ± 0.02 | 2.227 ± 0.255 | 0.152 ± 0.019 |
| Asymmetric outliers | 2.18 ± 0.18 | 0.16 ± 0.02 | 2.256 ± 0.181 | 0.153 ± 0.020 |

The local run used the repository’s default split seeds 0–9. Each entry is the mean and population standard deviation of pooled test RMSE across both standardized outputs. On these seeds, the clean paired gap (R-MOGP minus MOGP) was +0.0107 with an approximate paired 95% t interval of [−0.0082, +0.0297]. The [local comparison record](local/results/comparison.json) retains its inconclusive verdict for the combined claim on this run.

Lor used fresh split seeds 10–39. Mean RMSEs were 0.12748 for MOGP and 0.12684 for R-MOGP. The mean paired gap (R-MOGP minus MOGP) was −0.00064, with a median of +0.00126, a 90th percentile of +0.01567, and an approximate paired 95% t interval of [−0.00702, +0.00574]. MOGP won 19 splits and R-MOGP won 11. The interval describes the mean gap under this split procedure on this dataset. Its half-width is about 0.0064 RMSE, roughly 5% of the baseline mean. No equivalence margin was specified. Both fresh means round to 0.13 at the precision of the paper. This follow-up narrows the estimate of the mean clean gap on fresh splits. The default-seed Table 2 verdict remains inconclusive.

On seed 3, tightening the tolerance from 1e-5 to 1e-9 changed the gap from +0.07419 to +0.07349. The 60 fresh fits all reported SciPy status 0 on the relative objective reduction criterion.

## December follow-up

The outlier advantage reproduced on 30 fresh splits per scenario. R-MOGP won all 60 paired outlier comparisons. On clean data, the mean paired RMSE gap was −0.0006 with a 90% confidence interval of [−0.0083, +0.0071], inside the pre-set ±0.01 equivalence margin.

The margin was frozen before splits 40–69 were run, after the 10–39 results were known. Equivalence applies to the mean for this dataset and the tested defaults. Individual split gaps ranged from −0.080 to +0.062, and the exact clean results on the original seeds remain inconclusive.

| Scenario | MOGP RMSE | R-MOGP RMSE | Paired gap |
| --- | --- | --- | --- |
| Clean | 0.1317 | 0.1311 | -0.0006 |
| Uniform outliers | 2.2763 | 0.1823 | -2.094 |
| Asymmetric outliers | 2.2244 | 0.1582 | -2.0662 |

[Full follow-up](../../followup/2510.26401/README.md) · [Frozen protocol](../../followup/2510.26401/PROTOCOL.md) · [Run log](../../followup/2510.26401/out/main/main_40_69.log)

[Paired analysis and equivalence test](../../followup/2510.26401/out/summary/summary.json) · [Per-fit results CSV](../../followup/2510.26401/out/main/main_40_69.csv)

## Evidence

- [Local per-fit results](local/results/energy_efficiency.csv) cover 60 fits. The [local logs](local/logs/) include the setup and smoke-test failures.
- [Lor per-fit results](lor/out/sweep_10_39.csv) cover 60 fresh clean fits. The [run log](lor/out/sweep_10_39.log), [pilot results](lor/out/results.json), and [seed 3 results](lor/out/seed3_tol.csv) are included.
- The [verification record](verification.json) contains recalculated statistics, checksums, and the four-fit agreement across Windows and Linux. Verification used the saved artifacts. The replay commands below run the fits again.

The local setup logs contain path redactions. Lor’s dependency lock replaces a sandbox-specific editable path with the pinned checkout instructions below. The saved per-fit results are copied byte for byte. In verification.json, bundle_sha256 identifies the original Lor MOGP Table 2 audit download (the scripts, CSVs, and logs tar.gz). The extracted evidence is included here.

## Replay

Fetch the pinned source from the extracted package root:

    git clone https://github.com/joshuarooijakkers/rmogp.git upstream
    git -C upstream checkout --detach 4d5c871ed31410c3261a771c14284fe67905fcc5

On Windows, use an isolated Python 3.11.15 environment:

    python -m pip install -r local/requirements.txt
    python local/reproduce.py --repo upstream --output replay/local

On Linux, use a separate isolated Python 3.12.3 environment:

    python -m pip install -r lor/requirements-lock.txt
    python -m pip install --no-deps --no-build-isolation -e ./upstream
    mkdir -p upstream/repro
    cp lor/run_clean_seeds.py lor/run_paired.py lor/summarize_paired.py upstream/repro/
    export CUDA_VISIBLE_DEVICES=""
    python upstream/repro/run_clean_seeds.py --splits 0 1 --out replay/lor/pilot
    python upstream/repro/run_paired.py --splits 3 --tols repo 1e-9 --csv replay/lor/seed3_tol.csv
    python upstream/repro/run_paired.py --splits 10-39 --tols repo --csv replay/lor/sweep_10_39.csv
    python upstream/repro/summarize_paired.py replay/lor/sweep_10_39.csv

The runners download the UCI input when needed. Its SHA-256 is in the verification record. Both model pipelines use the repository’s train-only standardization. In the clean scenario, R-MOGP retains the repository’s default heating-output epsilon of 0.10.

[Machine-readable results](results.json)

## Participant takeaway

For the outlier scenarios we tested, R-MOGP was the clear choice: across fresh splits 40–69, it dropped mean outlier RMSE from over 2.2 to under 0.19 and won every single paired comparison. The default 0–9 seeds showed why clean-data equivalence is tricky to claim from a small rerun, since mean RMSEs of 0.122 and 0.132 across those ten splits were hard to interpret next to the paper's 0.12 for both. To call two models genuinely comparable on clean data, I'd want to see a pre-defined equivalence margin tested on paired fresh splits, where the entire 90% confidence interval for the paired gap falls within the ±0.01 margin instead of just eyeballing similar means.

## Open artifact

The comparison explorer lets readers view specific experimental conditions and download the displayed data as CSV. The evidence directory contains the original scripts, environments, results, and logs. Run the replay commands in the evidence directory.

[Comparison explorer](https://huggingface.co/spaces/spacenets/2510.26401) · [Complete evidence files](https://huggingface.co/spaces/spacenets/2510.26401/tree/main/evidence) · [Agent trace dataset](https://huggingface.co/datasets/spacenets/2510.26401-repro-trace)
