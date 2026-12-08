# TreeWalker 2610.03939 · Table 10 follow-up

**Both Table 10 trends hold on a quiet Linux host, across five independent rounds.** The grouped kernel beats the
same-layout full walk in all 16 cells (1.31×–21.5×). Speedup rises with group size for every k and falls as more features
vary at every G, with no significant reversals. Round-to-round uncertainty is about ±1% or less. All 16 cells passed the
original oracle in all 5 rounds. The upstream drift sentinel ran in every round, with no drift flag.

Protocol: [PROTOCOL.md](PROTOCOL.md) (git `fa79bd7`, frozen after the pilot and before the main rounds; no amendments).
Compute: unpaid sandbox, about 10 min wall for five rounds (84–93 s each) plus a 4.8 min build. No paid compute.

## Main result: geometric mean over 5 rounds, 95% t interval (df = 4)
Upstream statistic: the median over blocks of each block's median time per group, full walk ÷ grouped
(`results.speedups_one`, `treewalker_fullwalk` row).

| k \ G | 4 | 16 | 64 | 128 |
|---|---|---|---|---|
| 1 | 2.315 [2.311, 2.320] | 6.098 [6.075, 6.120] | 16.52 [16.40, 16.64] | 21.50 [21.39, 21.62] |
| 2 | 1.901 [1.897, 1.905] | 5.016 [5.003, 5.030] | 12.91 [12.86, 12.96] | 17.66 [17.58, 17.74] |
| 4 | 1.557 [1.551, 1.564] | 3.979 [3.964, 3.994] | 9.99 [9.91, 10.07] | 13.78 [13.73, 13.83] |
| 8 | 1.310 [1.301, 1.319] | 3.180 [3.166, 3.194] | 7.49 [7.45, 7.54] | 10.12 [10.07, 10.18] |

- **Group size:** each k strictly increases over G, and the paired S(G=128)/S(G=4) interval is above 1. This holds for all four k.
- **Varying features:** each G strictly decreases over k = 1, 2, 4, 8, and the paired S(k=8)/S(k=1) interval is below 1. This holds
  for all four G. No adjacent step reverses.
- **Anomaly rule:** no large cell was flagged (every SD of log speedup is far below 0.25), so no diagnostic repeat was run.
- **Secondary, row-weighted:** values sit within about 2% of the primary in every cell, e.g. 21.32 at k1/G128 and 1.330 at k8/G4
  ([main/main_cells.csv](main/main_cells.csv)).

## Descriptive comparison (not a test)
- **Paper:** the measured speedups are 1.18–1.42× the paper's Intel values and 1.26–2.33× its Arm values. The paper's
  hardware differs: event tables were mapped for Emerald Rapids, Granite Rapids and Neoverse V2, while this host is Intel
  family 6 / model 85 (Cascade Lake–class).
- **Published Windows run:** at G = 4 and 16 the two runs agree within 2–12%. At G = 64 and 128 with k ≥ 2, the Windows run
  was 1.5–3.8× higher, e.g. k2/G128 at 62.99 vs 17.66 here, and it was non-monotone in k. The published README noted that
  other work was active on that host. That fits the quiet-host result, but the cause is not proven. The full walk's wide
  block spread on Windows (3,244–21,646 µs at k2/G128) compares with 1,639–1,676 µs here (range of p5–p95 bounds over the five main rounds).

## Host and conditions (recorded per round in `rounds/<id>/`)
- **Host:** KVM guest on a GCP kernel (7.0.0-1017-gcp); Intel Xeon @ 2.80 GHz, family 6 model 85 stepping 7. It has 2 vCPU,
  which are the 2 hyperthreads of one core (SMT active).
- **Pinning:** the runner used taskset on CPU 0, and the sibling hyperthread was idle (CPU accounting about 49.6% user and
  49.6% idle; steal 0.0% in all rounds).
- **Isolation:** all other campaign work was held off by a QUIET flag and a CPU lock for the full window.
- **Clocks:** no cpufreq or governor interface is exposed, so clocks are unavailable; `/proc/cpuinfo` reports 2800.2 MHz. The
  rdtsc timer is calibrated at 2.8002 GHz.
- **Hardware counters:** unavailable (`perf_event_paranoid` = 4, no event table for this CPU).
- **Execution:** fresh runner invocation per round, with a fresh process per cell and per sentinel. Methods alternated
  A B B A across internal rounds, and cells ran in manifest order every round, because the runner has no reordering option.
  Each cell stopped at 4 internal rounds × 12 blocks on upstream's 1% precision rule. Warmup used the runner's sentinel
  warm-up plus its per-cell handling.
- **Sentinel** (`support/nt500_md4_h16/lightgbm/panel`): the original run skipped it because the cell was never prepared. It is
  now prepared with upstream's `prepare --suite factorial --cell …`. First-load effects stayed within ±0.8%, with no drift
  flag above 2%.
- **Binary:** sha256 `73ec5bb8…`, identical in all rounds. Built by upstream `bench.build` with features external-bench,
  quickscorer-bench and pmu, and `-C target-cpu=native`.
- **Versions:** Python 3.14.5 (`uv sync --locked`) and Rust 1.97.1. Lock files match the packet's `environment/` files
  ([logs/env_files_check.log](logs/env_files_check.log)).

## Effect on the original verdict
**Strengthened and corrected.** "Verified for correctness and the group-size trend" stands, now with 5 independent
rounds and interval estimates. The published README reported that the decline with varying features appeared only at
G = 4 and 16. On this quiet host the decline holds at all four group sizes, so the paper's monotone-in-k claim is supported
here. The very large published large-group speedups did not recur. Treat those as specific to that run.

## Files
- `tw_round.sh` runs one round: host snapshot, upstream build, oracle validation of all 16 cells, `treewalker-exp run`, pack,
  summarize, and copies of the raw run outputs.
- `tw_analyze.py` does the cross-round analysis using upstream's `results` module.
- `rounds/tw-main-r{1..5}/` hold per-round `run.log`, `validate.log`, `summarize.log`, `host.json`, `host_state.log`,
  `cpu_accounting.json`, `binary.sha256` and `raw/` (run.json, samples/groups/stages/timer/hw/counters parquet, cells.json).
- `rounds/tw-pilot/` and `pilot/` hold the pilot (not in the main table). `main/` holds `main_per_round.csv` (80 rows),
  `main_cells.csv` and `main_summary.json`.
- `logs/` holds the toolchain install, `uv sync`, build, prepare and driver logs.

Commands: see PROTOCOL.md. In short: `uv sync --project repo --locked --python 3.14.5`; `treewalker-exp prepare --suite
scenario-v1 --framework lightgbm`; the sentinel `prepare` above; `tw_round.sh tw-main-r{1..5}`;
`tw_analyze.py --runs tw-main-r1 … r5`.

## Not verified
Results on the paper's Arm and Intel hosts. Effects of turbo or frequency, which cannot be observed here. Behavior with
hardware counters. Behavior under a different cell order.
