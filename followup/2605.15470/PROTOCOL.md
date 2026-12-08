# Njord Table 11 follow-up: all-initialization scoring at leads 1 and 3 (frozen protocol)

Frozen after the pilot and before any main-run result is computed. Later changes go under **Amendments**.

## Question
The published reproduction uses the pinned OceanBench selector, which assigns every observation to the
**earliest** eligible weekly initialization. With 10-day forecasts issued weekly, days 1–3 of every later
forecast are attributed to days 8–10 of the previous one, so Table 11 leads 1 and 3 rest on the
2024-01-03 initialization only (3,508 and 4,098 valid 0–5 m observations). This follow-up scores **every**
initialization at leads 1 and 3 on its own observation dates, as a sensitivity test of Table 11's short-lead
Njord numbers and (where matched forecasts exist) of the Njord-vs-GLO12 short-lead ranking.

## Pins (unchanged from the published reproduction)
- OceanBench `db2b572049502766a422abc5ea3c20c56563bce4` (bundled zip, SHA-256 `768701d1…6c837`), Python 3.13.14,
  environment = `~/njord/.venv`, verified identical to `papers/2605.15470/requirements-lor-constraints.txt`
  (185 packages; only difference: OceanBench recorded as a local file URL of the same zip).
- Njord forecasts: HF `deinal/njord-forecasts` @ `e8a6ec77f99d413f2648df6041cd4682904e45b2`, variable `thetao`
  (ensemble mean), `.zmetadata` SHA-256 `0328e4a2…a7e1` (same as published manifests). Chunk files verified
  against HF LFS SHA-256 (inits 0–1 reused from `~/njord`; inits 2–51 downloaded one at a time and deleted
  after scoring).
- Observations: OceanBench CloudFerro mirror `public/observations2024/<YYYYMMDD>.zarr` (the source used for
  Table 11), copied byte-for-byte to local disk by `prefetch_obs.py` (size + MD5-ETag check). The pilot showed
  local copies give bit-identical cells to the remote reads (2024-01-04, 2024-01-06).
- GLO12 forecasts: OceanBench CloudFerro mirror `public/GLO12/<YYYYMMDD>.zarr` (52 weekly stores, 10 daily
  steps, 1/12°, 21 levels), i.e. the store `oceanbench.core.challenger_datasets.glo12()` points to (edito host
  path is now 404; same object layout on CloudFerro).
- Scorer: `overlap_scorer.py` (this folder). Selection/binning/interpolation/RMSD = pinned
  `oceanbench.core.classIV_support`, called as in the published `run_class4_batched.py`; earliest policy uses
  the published `assign_first_day`. Published scorer, checkpoints and outputs are only read.

## Design
- Initializations: all 52 (2024-01-03 … 2024-12-25, weekly). No seeds (deterministic scoring).
- Policy `all`: for initialization *i* and lead *L* ∈ {1, 3}, score the observations of date *i + L days*
  (OceanBench lead index *L−1*; daily observation files contain only that date's times — checked).
  One cell per (observation date, initialization, lead); each forecast–observation pair is used exactly once
  per lead (asserted: every cell contains exactly one lead).
- Mapping table: `results/main/mapping_all.csv` (obs_date, init, lead, selected and valid counts).
- Primary metric: 0–5 m temperature (Table 11 bin), aggregate RMSE = sqrt(ΣSSE / Σcount) over the 52 cells
  per lead. All depth bins are stored as raw output (secondary, not interpreted).
- Per-initialization output: SSE, count, RMSE (`per_init_0-5m.csv`).
- Uncertainty across weeks: bootstrap over initializations (the week is the resampling unit), B = 10,000,
  seed 260515470, ratio estimator re-computed per replicate; (a) iid over inits, (b) circular moving-block
  bootstrap with block length 4 weeks (**primary**, allows week-to-week dependence). 95 % percentile CIs.
- Coverage comparison: original policy (1 init, 1 obs date, published counts) vs all-init (number of inits,
  obs dates, valid observations), per lead.
- Built-in checks: all-init cells for init 2024-01-03 must equal the earliest-policy cells bit-for-bit
  (pilot: passed); scorer earliest mode reproduced every published pilot-2 and full-run checkpoint for
  2024-01-03…01-20 exactly (counts equal, max relative SSE difference 0.0; pre-stated tolerance 1e-9).

## Njord-only interpretation rule
For each lead, the original one-week Table 11 value is called **representative** if it lies inside the
primary (block) 95 % CI of the all-init RMSE; otherwise **not representative** (state the direction). The
rank of the 2024-01-03 week among the 52 weekly RMSEs is reported descriptively. This does not change the
reproduction verdict (which concerns the published selector) — it qualifies how much the short-lead values
generalize.

## Matched GLO12 comparison (secondary, only on matched rows)
- For each all-init cell, GLO12 is interpolated to the exact 0–5 m observation rows scored for Njord
  (`glo12_matched.py`), with the pinned OceanBench horizontal-linear / vertical-bracket interpolation, reading
  GLO12 levels 0–1 only (exact for depths < 47.37 m; asserted).
- Primary GLO12 column: OceanBench convention (lead index k = position k on GLO12's time axis).
  Sensitivity column: position k+1 (GLO12 position 0 is stamped <init> 12:00 while OceanBench pairs lead
  index 0 with observations on <init>+1). Both are reported; only the primary is used for the verdict.
- Matched set: rows where the observation, Njord and GLO12 values are all finite.
- Statistic: Δ = RMSE_GLO12 − RMSE_Njord on matched rows, paired bootstrap over initializations (same
  B, seed, iid and block-4 schemes). Rule (primary = block CI): CI entirely > 0 → "Njord lower";
  entirely < 0 → "GLO12 lower"; otherwise "inconclusive". Weeks where Njord is lower are counted.
- Pipeline check (reported, not tuned): earliest-policy GLO12 for the 2024-01-03 initialization at leads 1
  and 3 vs the paper's GLO12 row (0.491, 0.570). If it does not round to the paper values, the GLO12
  comparison is labeled "OceanBench-mirror GLO12, not confirmed identical to the paper's GLO12 numbers".

## Failure handling
Any initialization or observation date that cannot be downloaded/verified after retries is excluded,
listed in the README, and the CIs are computed on the remaining initializations. No re-running to change a
result; no tuning toward the paper's numbers.

## Amendments
- 2026-12-08T09:58Z (scheduling only; nothing computed differently): after inits 0-7 were scored with
  `main_run.sh` (one CPU-lock ticket per 4 inits, ~25 min FIFO wait each), the remaining inits are run with
  `main_run2.sh`, which holds one lock per 10 inits and streams download -> verify -> score -> delete per init.
  Same scorer, arguments, observation copies and output directory. A GLO12 pipeline check done in the pilot
  (before main results) matched the paper's GLO12 lead-1/lead-3 values (0.4906 -> 0.491, 0.5699 -> 0.570).
