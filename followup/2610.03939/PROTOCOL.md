# TreeWalker 2610.03939 · Table 10 follow-up — frozen protocol

Frozen after the pilot (`rounds/tw-pilot`, not part of the main result) and before any main round ran. Later changes go under
"Amendments" with a UTC time; nothing above is edited.

## Pins and environment
- Packet `spacenets7/neurips-2026-reproductions` @ `e3184d7b`. Upstream `Shopify/treewalker` @ `e7fdd9c6c422b91c80c64fdb4d02f1ed04abdb83`
  (checkout `~/campaign/work/2610.03939/repo`). Its `uv.lock`, `Cargo.lock` and `rust-toolchain.toml` equal the packet's stored
  `environment/` copies after removing CR line endings (sha256 checked, `logs/env_files_check.log`).
- Python 3.14.5 via `uv sync --locked`; Rust 1.97.1 (`rustc 1.97.1 (8bab26f4f 2026-07-14)`, LLVM 22.1.6).
- Binary: upstream `bench.build` (release, features `external-bench,pmu` on Linux, `RUSTFLAGS=-C target-cpu=native`); its sha256 is
  recorded per round. The published Windows run used features `external-bench` (+quickscorer-bench) via `cargo build --locked`.
- Host: Lor sandbox, KVM guest on GCP kernel 7.0.0-1017-gcp, Intel Xeon @ 2.80 GHz, 2 vCPU = 2 hyperthreads of one physical
  core, 3 GB RAM. No cpufreq interface (clock control and governor unavailable; /proc/cpuinfo MHz recorded). perf_event_paranoid
  = 4 (hardware counters expected unavailable; upstream treats them as optional). Timer: rdtsc at 2.8002 GHz (measured by runner).

## Workload, model and oracle (unchanged from upstream / the published run)
- Suite `scenario-v1`, 16 cells `scenario_credit/lightgbm/whatif-v1-k{1,2,4,8}-G{4,16,64,128}`: one LightGBM model
  (500 trees, depth 8, credit dataset, 24,000/6,000 split) prepared by `treewalker-exp prepare --suite scenario-v1 --framework lightgbm`.
  Grouped (`treewalker`, all-on) and full-walk (`treewalker_fullwalk`) paths use the same model, cells, sampled groups and blocks.
- Oracle: `sweep_bench validate <cell> --no-exact-sums` for all 16 cells before every round (as in the published reproduce.py),
  plus the runner's in-cell oracle. Any failure is reported; the round's timings for a failed cell are excluded.
- Drift sentinel: upstream `support/nt500_md4_h16/lightgbm/panel` (prepared with
  `treewalker-exp prepare --suite factorial --cell support/nt500_md4_h16/lightgbm/panel`), warm-up + measure at the start of every
  round (sentinel_every = 25 > 16 cells, so no mid-round sentinel), flagged at > 2.0% drift (grids.toml). It stops nothing.

## Main design
- 5 independent rounds `tw-main-r1` … `tw-main-r5`, run back to back. Each round is a fresh `treewalker-exp run --suite
  scenario-v1 --core 0 --only treewalker,treewalker_fullwalk` invocation (fresh process per cell and per sentinel, pinned to CPU 0
  with taskset, default grids.toml run settings: seed 42, min 4 / max 10 internal rounds, 12 blocks, precision stop 1%). Method
  order alternates A B B A across internal rounds (runner built-in). Cell order is the manifest order in every round (the
  runner has no reordering option). 30 s idle gap between rounds. All other campaign compute is held off by the QUIET flag and
  the CPU lock; host load, steal and top processes are snapshotted before/after each round and CPU accounting is recorded.
- Warmup: the runner's own (sentinel warm-up per invocation; per-cell warm-up as implemented upstream). No extra warmup.

## Metric and interpretation (fixed now)
- Primary per round and cell: upstream `results.speedups_one(run, "local")`, row `treewalker_fullwalk`, column `speedup`
  = full-walk latency / grouped latency, latency = median over blocks of each block's median time per group (Table 10's statistic).
- Across rounds: geometric mean and 95% t interval on log speedup, df = 4 (`tw_analyze.py`). Secondary: the row-weighted
  `speedup_rw`, summarized the same way.
- "Speed rises with group size" for a k: geometric means strictly increase over G = 4, 16, 64, 128 AND the paired
  S(G=128)/S(G=4) 95% interval is above 1. Reported for each k; "holds overall" if it holds for all four k.
- "Speed declines as varying features rise" for a G: geometric means strictly decrease over k = 1, 2, 4, 8 AND the paired
  S(k=8)/S(k=1) 95% interval is below 1. Adjacent steps with a paired interval above 1 are "significant reversals".
- Anomaly (large cells, G ∈ {64, 128}): between-round SD of log speedup > 0.25, or a significant adjacent-k reversal. A flagged
  cell is repeated 5× alone (`--cells <id>`) as a separately labelled diagnostic (`diag-*` runs) that never enters the main table.
- Host flags (reported, not excluded): steal > 5% or a non-benchmark process > 10% CPU in a round; sentinel drift > 2%.
- Comparison with the paper's Arm and Intel hosts and with the published Windows run is descriptive only (ratios printed).

## Amendments
(none)
