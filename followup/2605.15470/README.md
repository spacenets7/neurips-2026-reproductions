# Njord (arXiv 2605.15470), Table 11: scoring every initialization at leads 1 and 3

**Result.** Our replay with the pinned selector matches the short-lead Njord numbers in Table 11 (0.470 °C at lead 1 and 0.519 °C at lead 3, 0–5 m temperature RMSE) using one week of observations, scored against the 2024-01-03 forecast. The paper's exact short-lead coverage remains unconfirmed. I scored all 52 weekly initializations separately on their own lead-1 and lead-3 observation dates. The pooled Njord RMSE is **0.777 °C at lead 1** (circular block-bootstrap 95 % CI 0.655–0.907) and **0.832 °C at lead 3** (CI 0.710–0.965). The CIs come from resampling initializations. Both published values lie well below these CIs. The 2024-01-03 week ranks 4th and 11th best of the 52 weeks. Njord still ranks better than GLO12 under this policy. On identical valid observations, GLO12 − Njord RMSE is +0.016 °C at lead 1 (block CI +0.009 to +0.023; Njord lower in 41 of 52 weeks) and +0.031 °C at lead 3 (CI +0.011 to +0.053; 38 of 52 weeks). By the frozen rule, the verdict at both leads is **"Njord lower"**.

**Effect on the original verdict.** The reproduction verdict still holds: with the pinned selector, the Table 11 values are reproduced exactly, and I replayed that selector here with bit-identical results. What changes is how the lead-1 and lead-3 values should be read:
- Under the earliest-initialization selector, they are one-week numbers.
- Across all 52 weeks, short-lead errors are about 0.3 °C larger. Lead 1 and lead 3 then sit only slightly below lead 5 (0.844).
- Njord's short-lead advantage over GLO12 holds across the year, but it is smaller: 0.016 and 0.031 °C, against 0.021 and 0.051 in the paper's Table 11.

I also checked GLO12 itself. Scored on the 2024-01-03 initialization with the pinned selector, my GLO12 pipeline gives 0.4906 and 0.5699. These round to the paper's GLO12 values (0.491 and 0.570). This is strong evidence that the paper's GLO12 short-lead values come from the same one-week sample.

## Numbers (0–5 m, °C)

| Lead | Policy | Initializations | Obs. dates | Valid obs. | Njord RMSE | 95 % CI (block-4 / iid) | Weekly RMSE median [IQR] |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | original (earliest) | 1 | 1 | 3,508 | 0.4699 | — | — |
| 1 | all initializations | 52 | 52 | 76,363 | **0.7774** | 0.655–0.907 / 0.702–0.858 | 0.734 [0.539, 1.003] |
| 3 | original (earliest) | 1 | 1 | 4,098 | 0.5194 | — | — |
| 3 | all initializations | 52 | 52 | 75,538 | **0.8323** | 0.710–0.965 / 0.748–0.920 | 0.716 [0.554, 1.072] |

Coverage is ×21.8 at lead 1 and ×18.4 at lead 3 in valid observations, and ×52 in observation dates.

Matched GLO12 comparison (rows where the observation, Njord and GLO12 values are all finite):

| Lead | Matched obs. | Njord | GLO12 | Δ (GLO12 − Njord) | Block 95 % CI | Weeks Njord lower | Verdict |
|---:|---:|---:|---:|---:|---|---:|---|
| 1 | 76,363 | 0.7774 | 0.7934 | +0.0160 | +0.0094 to +0.0229 | 41/52 | Njord lower |
| 3 | 75,534 | 0.8323 | 0.8633 | +0.0310 | +0.0108 to +0.0530 | 38/52 | Njord lower |

I also ran a sensitivity version of GLO12 that reads time step k+1 instead of k. In the GLO12 stores, time step 0 is stamped 12:00 on the initialization day, while OceanBench pairs lead index 0 with observations on the following day. That gives Δ = +0.017 (lead 1) and +0.034 (lead 3), with the verdict unchanged. GLO12 scored on its own valid points, the OceanBench way, gives 0.7934 (n = 77,069) at lead 1 and 0.8614 (n = 76,146) at lead 3.

**Descriptive notes** (pattern only; the cause is not established):
- Observation density drops after January: about 3,500–4,200 valid 0–5 m observations per day in January, about 1,000–1,500 from February on.
- Errors are larger from March to August, with a monthly median weekly RMSE of about 0.87–1.15 at lead 1.
- The January weeks therefore get more weight in the pooled RMSE, and they have the lowest errors.

## Sensitivity: excluding January (descriptive, post hoc)
This check was added after the main results were known. It is **not** in the frozen PROTOCOL.md, has no interpretation
rule and does not replace the primary result above. Rule: drop every cell whose observation date is in January 2024
(lead 1: Jan 4, 11, 18, 25; lead 3: Jan 6, 13, 20, 27). The 2024-01-31 initialization stays, because its observations
fall in February. Uncertainty uses the same circular block bootstrap as `analyze.py` (blocks of 4 weeks, 10,000
replicates, same seed) over the remaining weeks. The bootstrap draws a different random stream from the primary run, so
the all-52 intervals here differ in the third decimal. The script reads only the saved per-initialization tables:
[sensitivity_excl_january.py](sensitivity_excl_january.py) →
[results/sensitivity_excl_january/](results/sensitivity_excl_january/) (`summary_0-5m.json`, `monthly_0-5m.csv`),
log [logs/sensitivity_excl_january.log](logs/sensitivity_excl_january.log).

| Lead | Set | Inits | Valid obs | Njord RMSE | 95% CI (block) | GLO12 − Njord (matched) | 95% CI (block) | Njord lower |
|---|---|---|---|---|---|---|---|---|
| 1 | all 52 | 52 | 76,363 | 0.777 | 0.657–0.903 | +0.0160 | +0.009 to +0.023 | 41/52 |
| 1 | excl. January | 48 | 60,877 | **0.836** | 0.722–0.935 | **+0.0149** | +0.008 to +0.022 | 38/48 |
| 1 | January only | 4 | 15,486 | 0.484 | — | +0.0249 | — | 3/4 |
| 3 | all 52 | 52 | 75,538 | 0.832 | 0.711–0.964 | +0.0310 | +0.011 to +0.053 | 38/52 |
| 3 | excl. January | 48 | 59,447 | **0.870** | 0.729–0.995 | **+0.0190** | +0.007 to +0.033 | 34/48 |
| 3 | January only | 4 | 16,091 | 0.673 | — | +0.0858 | — | 4/4 |

- The 4 January weeks hold about 20% of all valid observations, about 3,900–4,000 per day against about 1,200–1,350 in every
  later month (`monthly_0-5m.csv`).
- Excluding them raises the pooled Njord RMSE by about 0.06 °C at lead 1 and about 0.04 °C at lead 3. It moves the year
  further from the published single-week values (0.470 and 0.519).
- On matched observations GLO12 − Njord stays positive at both leads, with block intervals above zero. At lead 3 it
  shrinks from +0.031 to +0.019 °C. January carried a disproportionate share of Njord's lead-3 advantage (+0.086 in those
  4 weeks).
- January-only intervals are omitted, because 4 weeks are too few for a 4-week block bootstrap.

## Validation (pilot, before the main run)
- **Earliest-initialization replay vs saved checkpoints.** `overlap_scorer.py --policy earliest` scored observations from 2024-01-04 to 2024-01-20 using the cached inits 0–1. I compared each (date batch, depth bin, lead) cell with the published `vm-run/outputs/pilot-2/batches` (5 batches) and `full/batches` (the 4 batches that need only inits 0–1). Counts were exactly equal and the maximum relative SSE difference was 0.0. The tolerance (1e-9) was stated in `compare_pilot_parity.py` before the run. Output: `results/pilot/parity.json`.
- **Mapping tables.** Each observation date maps to one initialization and lead. Pilot, earliest policy: `results/pilot/mapping_earliest.csv`. Main run, all initializations: `results/main/mapping_all.csv` (104 cells, 104 distinct observation dates, one cell per (init, lead); asserted).
- **Consistency of the two policies.** For init 2024-01-03, the all-initialization cells are bit-identical to the earliest-policy cells. The same holds for the local byte-verified observation copies versus the remote reads.
- **GLO12 pipeline check vs paper:** `results/pilot/glo12_earliest_check.csv` (above).
- **Profile.** Peak RSS was 0.70 GB. Scoring one cell takes about 0.8 s with leads 1 and 3 loaded. GLO12 interpolation takes about 4.3 s per cell, mostly network reads. Downloading one Njord initialization (218 MB) took 4.9 s on average. Disk peak was about 1.6 GB (observation copies 0.9 GB plus up to 10 initializations streamed one at a time). Remote observation reads ran 25–130 s per day, which is why I prefetched them outside the CPU lock.

## Commands
Run from this folder with `PY=~/njord/.venv/bin/python`. That venv matches `requirements-lor-constraints.txt` exactly (pinned OceanBench zip, SHA-256 checked).
```
$PY -B overlap_scorer.py --store $W/data/njord_forecasts.zarr --output results/pilot --policy earliest --inits 0 1 --obs-dates 2024-01-04 … 2024-01-20 --rows-dir $W/rows/pilot
$PY -B compare_pilot_parity.py
$PY -B prefetch_obs.py --dest $W/obs $(cat main_obs_dates)      # 104 dates = init + 1 and init + 3
./main_run.sh  (inits 0–7)  then  FIRST=8 ./main_run2.sh   # download → verify_chunks.py → overlap_scorer.py --policy all --leads 1 3 → glo12_matched.py
$PY -B analyze.py --run results/main --glo12-dir $W/glo12/main/all
$PY -B finalize.py $W/glo12/main/all
$PY -B glo12_pilot_check.py $W/glo12/pilot/earliest results/pilot/glo12_earliest_check.csv
```
`W=~/campaign/work/2605.15470`. Forecast chunks for inits 2–51 were deleted after scoring, and their SHA-256 checks against the HF LFS hashes are logged in `results/main/chunk_sha256.jsonl` (300/300 match). Inits 0–1 are symlinks to `~/njord`, which I left untouched.

## File map
- `PROTOCOL.md`: frozen protocol (committed in e2b4ba7, before the main run), plus Amendment 1 (scheduling only).
- `overlap_scorer.py`: overlap-aware scorer (`earliest` / `all` policies). `glo12_matched.py`: GLO12 on the same rows. `prefetch_obs.py`, `verify_chunks.py`, `main_run*.sh`, `analyze.py`, `finalize.py`, `compare_pilot_parity.py`, `glo12_pilot_check.py`.
- `results/pilot/`: per-cell JSON (`cells/{earliest,all}`), `parity.json`, `mapping_earliest.csv`, `glo12_earliest_check.csv`, and per-observation 0–5 m rows.
- `results/main/`: per-cell JSON (`cells/all`, all depth bins), `per_init_0-5m.csv` (per-initialization SSE, count, RMSE), `cells_all_bins.csv`, `summary_0-5m.json`, `glo12_matched_per_init_*.csv`, `glo12_own_valid.json`, `mapping_all.csv`, `rows_0-5m/` (per-observation Njord and GLO12 values), and timing, download and SHA logs.
- `logs/`: all run logs, including failures.

## Failures and caveats
- **Failed lock-slot attempts.** Two attempts failed without producing results. In the first, `/usr/bin/time` was missing (rc 127). In the second, the GLO12 mirror once returned a store without consolidated metadata (`KeyError: 'time'`). I added retries and reran; logs are in `logs/`.
- **Mirror locations.** The GLO12 forecasts are read from the OceanBench CloudFerro mirror. The `minio.dive.edito.eu` path hard-coded in the pinned OceanBench now returns 404. I did not confirm independently that the mirror is the exact GLO12 source used for the paper. The match to the paper's GLO12 values at leads 1 and 3 supports it.
- **GLO12 depth levels.** I read only GLO12 levels 0 and 1 (0.494 m and 47.37 m). For 0–5 m observations this is exactly equivalent to reading all 21 levels under OceanBench's bracket interpolation (asserted per file). Other depth bins were not computed for GLO12.
- **Rounding in the matched comparison.** Matched-row Njord values were written with 9 significant digits. As a result, the matched lead-1 Njord RMSE differs from the cell-based value only in the 9th decimal.
- **Scope.** The scope was leads 1 and 3 only, as specified. Leads 5, 7 and 10 under the all-initialization policy were not scored.
- **Uncertainty method.** The bootstrap over weeks treats the 52 weekly cells as the resampling unit. It does not model spatial correlation within a day.
- **Locked CPU time** was about 32 minutes in total (pilot plus main run, from `~/campaign/locks/heavy.log`), with no paid compute.
