# Njord Table 11 reproduction

**Verified for the reported 0–5 m temperature RMSE values under the pinned OceanBench selector.** All five Njord values match Table 11 to three decimals and fall below the corresponding published GLO12 values. Leads 5, 7, and 10 draw on the 52-initialization evaluation. Leads 1 and 3 use only the January 3 initialization, so their GLO12 comparisons have one week of coverage in this reproduction.

[Paper and Table 11](https://arxiv.org/abs/2605.15470v3) · [Pinned Njord forecasts](https://huggingface.co/datasets/deinal/njord-forecasts/tree/e8a6ec77f99d413f2648df6041cd4682904e45b2)

| Lead (days) | Recomputed Njord (°C) | Valid observations | Paper Njord (°C) | Paper GLO12 (°C) | Reproduction coverage |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.46992 | 3,508 | 0.470 | 0.491 | January 3 initialization only |
| 3 | 0.51942 | 4,098 | 0.519 | 0.570 | January 3 initialization only |
| 5 | 0.84443 | 77,334 | 0.844 | 0.865 | 52-initialization evaluation |
| 7 | 0.83637 | 78,530 | 0.836 | 0.881 | 52-initialization evaluation |
| 10 | 0.91193 | 72,461 | 0.912 | 0.961 | 52-initialization evaluation |

The experiment scores the released Njord ensemble mean against the archived daily observations using OceanBench at commit db2b572049502766a422abc5ea3c20c56563bce4. It compares the recomputed Njord row with the paper’s published GLO12 row.

## December follow-up

The pinned OceanBench selector reproduces the five Table 11 Njord values to three decimals. Under that policy, leads 1 and 3 come from the January 3 initialization only. Scoring each of the 52 weekly initializations at its own short leads gives 0.777 °C and 0.832 °C, compared with the published 0.470 °C and 0.519 °C.

On identical valid observations, Njord still beats GLO12 at both leads, by 0.016 °C and 0.031 °C. The block-bootstrap intervals for both advantages are above zero. A descriptive check excluding January gave the same ranking. GLO12 came from the public OceanBench mirror, whose identity with the original source is unconfirmed.

| Lead (days) | Paper Njord (°C) | 52-week Njord (°C) | 52-week GLO12 (°C) | Matched observations |
| --- | --- | --- | --- | --- |
| 1 | 0.47 | 0.7774 | 0.7934 | 76363 |
| 3 | 0.519 | 0.8323 | 0.8633 | 75534 |

[Full follow-up](../../followup/2605.15470/README.md) · [Frozen protocol](../../followup/2605.15470/PROTOCOL.md) · [Run log](../../followup/2605.15470/logs/sensitivity_excl_january.log) · [Observation provenance question](https://github.com/mercator-ocean/oceanbench/issues/402)

[Matched RMSE and uncertainty](../../followup/2605.15470/results/main/summary_0-5m.json) · [Per-initialization Njord CSV](../../followup/2605.15470/results/main/per_init_0-5m.csv) · [Matched GLO12 CSV](../../followup/2605.15470/results/main/glo12_matched_per_init_glo12_value.csv)

## Observation coverage at short leads

The pinned OceanBench selector assigns an observation to the earliest eligible initialization. The 52 forecasts begin weekly and each covers ten days. The first three lead days of each later forecast overlap days 8–10 of the previous forecast. The selector attributes those observations to the previous forecast. Each observation day is assigned to one initialization and one lead. Leads 4–10 each draw on roughly one observation day per week.

In this evaluation, lead days 1–3 therefore use observations from the January 3 initialization only. All three leads have identical scores and valid observation counts across the one-, two-, and 52-week runs. The numerical match suggests that Table 11 may use the same selector. The paper’s exact short-lead coverage remains unconfirmed. The follow-up also found a sharp drop in valid 0–5 m observations after January, from about 3,500–4,200 to 1,000–1,500 per day. The shift is already present in the archived observation mirror. Its cause remains open. [OceanBench issue #402](https://github.com/mercator-ocean/oceanbench/issues/402)

## Inspect and replay

- [Five reported leads](vm-run/outputs/full/table11.csv) and [all score cells and counts](vm-run/outputs/full/class4_temperature_counts.csv)
- [VM pilot log](vm-run/logs/lor-pilot.log), [VM full-run log](vm-run/logs/lor-full.log), and [VM memory log](vm-run/logs/vm-mem-monitor.log)
- [Free sandbox pilot log](sandbox-attempt/logs/lor-pilot.log) and [Windows full-run failure](windows-logs/04_class4_full.log)
- [Original one-week reference](reference/class4_temperature.csv) and [verification record](verification.json)

Run the independent evidence check with Python 3.

    python3 verify_outputs.py

It reconstructs the aggregate counts and RMSEs from the batch checkpoints, verifies all Table 11 rows, and checks short-lead coverage. The bundled pilot logs record the comparisons with the saved one-week result and the original OceanBench scorer for two overlapping weeks. This verification reads saved evidence.

The successful replay used a Linux CPU VM with 16 GiB RAM and 35 GiB of disk. The 3.8 GiB sandbox ran out of memory during the original OceanBench two-week reference check. Use the tested 16 GiB setup with Bash and uv, and allow disk space beyond the roughly 11.3 GB temperature download for the environment and outputs. The VM monitor sampled about 2.4 GB of total memory at peak. A lower working RAM requirement remains untested.

The pinned [requirements.txt](requirements.txt) uses the [VM dependency constraints](requirements-lor-constraints.txt), which record the package versions from the pilot log. OceanBench 0.0.3 comes from the bundled source archive. To preload those versions with Python 3.13.14 and run the verified Linux workflow, use these commands.

    uv venv --python 3.13.14 .venv
    uv pip install --python .venv/bin/python -r requirements.txt ./oceanbench-db2b572049502766a422abc5ea3c20c56563bce4.zip
    bash run_lor.sh all

The replay validates the pilot before running the full evaluation. It stores new outputs under outputs/. For a resumed full run after validation, use the same host and output paths with:

    bash run_lor.sh full

The replay uses the daily CloudFerro observation mirror. The runner keeps a checkpoint per date batch. The evidence copy contains sanitized log paths and checkpoint manifests. The replay generates its own manifests and checkpoints. The included reproduce.py is the earlier Windows attempt preserved with its failure log. The successful VM used run_lor.sh and run_class4_batched.py.

In verification.json, lor_original_archive_sha256 identifies the original Lor results download (njord-class4-results.zip). The review kit contains its audited outputs and logs. The handoff ZIP was a separate input archive.

[Machine-readable results](results.json)

## Participant takeaway

I assumed Table 11's lead-1 (0.470 °C) and lead-3 (0.519 °C) scores averaged over the full year of weekly forecasts. Our replay matched them using only the January 3 initialization left over after OceanBench's overlap selector assigned overlapping observations to prior weeks. Bringing in all 52 initializations pushed those errors up to 0.777 °C and 0.832 °C, showing how quietly a data-selection policy can leave a year-long evaluation with just one start date at its shortest leads. Before trusting a forecast comparison again, I would always check how many initializations and valid observations actually survive the scoring filter at each lead.

## Open artifact

The comparison explorer lets readers view specific experimental conditions and download the displayed data as CSV. The evidence directory contains the original scripts, environments, results, and logs. Run the replay commands in the evidence directory.

[Comparison explorer](https://huggingface.co/spaces/spacenets/2605.15470) · [Complete evidence files](https://huggingface.co/spaces/spacenets/2605.15470/tree/main/evidence) · [Agent trace dataset](https://huggingface.co/datasets/spacenets/2605.15470-repro-trace)
