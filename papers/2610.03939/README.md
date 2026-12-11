# TreeWalker Table 10 reproduction

**Verified for grouped prediction correctness and the group-size trend on the local host.** All 16 credit-card LightGBM cases passed validation. Using Table 10’s per-group latency measure, the grouped kernel beat the same-layout full walk in every cell (1.17×–62.99×), and speedup rose with group size for each number of varying features.

[Paper, Table 10](https://arxiv.org/html/2610.03939) · [Pinned source](https://github.com/Shopify/treewalker/tree/e7fdd9c6c422b91c80c64fdb4d02f1ed04abdb83)

## December follow-up

**Exact hardware verdict: inconclusive.** The full claim card gives speedups on specific Intel and Arm platforms. Our Windows and quiet Linux runs verify correctness and measure the trends on our hosts. The numerical speedups on the paper’s hosts, and the separate trace-work-ratio check, remain unverified here.

On quiet Linux, all 16 cells passed the correctness oracle in all five rounds, and the drift sentinel passed every round. Grouped inference was 1.31×–21.50× faster by Table 10’s per-group statistic. Speedup rose with group size at every feature count and fell as more features varied at every group size.

Round-to-round intervals were about ±1% or less. The earlier Windows peak of 62.99× did not recur. Treat speedup magnitudes as specific to the tested hosts. CPU clocks and hardware counters were unavailable on the Linux host.

| Varying features | Group size | Speedup (×) | 95% interval (×) |
| --- | --- | --- | --- |
| 1 | 4 | 2.315 | 2.311–2.320 |
| 1 | 16 | 6.098 | 6.075–6.120 |
| 1 | 64 | 16.521 | 16.399–16.643 |
| 1 | 128 | 21.504 | 21.387–21.621 |
| 8 | 4 | 1.31 | 1.301–1.319 |
| 8 | 16 | 3.18 | 3.166–3.194 |
| 8 | 64 | 7.493 | 7.452–7.535 |
| 8 | 128 | 10.122 | 10.068–10.177 |

[Full follow-up](../../followup/2610.03939/README.md) · [Frozen protocol](../../followup/2610.03939/PROTOCOL.md) · [Run log](../../followup/2610.03939/rounds/tw-main-r1/validate.log)

[Five-round benchmark CSV](../../followup/2610.03939/main/main_cells.csv) · [Timing and trend checks](../../followup/2610.03939/main/main_summary.json)

## Timing measure and limits

The [pinned Table 10 generator](https://github.com/Shopify/treewalker/blob/e7fdd9c6c422b91c80c64fdb4d02f1ed04abdb83/experiments/treewalker_exp/tables.py) divides full-walk latency by grouped latency. For each method the statistic is the median across blocks of each block’s median latency per group. The local CSV uses that same statistic. The separate row-weighted statistic reported in the log was 0.988× (95% interval 0.644–1.572) at eight varying features and group size four.

The paper reports declining speedup as more features vary. The local results show that decline at group sizes 4 and 16. At group sizes 64 and 128 the sequences across 1, 2, 4, and 8 varying features were 16.22×, 24.86×, 25.05×, 11.01× and 27.24×, 62.99×, 52.55×, 35.41×, respectively. At those sizes the measured speedups reached about five times the paper’s Intel figures. At two varying features and group size 128, the full walk’s 5th–95th percentile block latencies spanned 3,244–21,646 µs and the speedup interval was 43.1×–89.0×.

The timing run used Windows x86-64 with four logical CPUs, Python 3.14.5, and Rust 1.97.1 in release mode with the native CPU target. The log identifies Intel family 6/model 140. The model name in the earlier comparison record is an inference. Other work was active, CPU pinning was unrecorded, and the drift check was skipped because its reference workload was unavailable. Treat the large-group timing magnitudes as specific to this run.

[Table 10 CSV](outputs/table10.csv) · [Run metadata](outputs/run.json) · [Timing samples](outputs/samples.parquet) · [Validation and timing log](logs/10_table10_retry.log)

## Replay

The saved benchmark used the GNU-host Rust toolchain on Windows. Use PowerShell with Git, uv, and rustup on PATH. From this directory, run the commands in order. The GNU host toolchain places its binary in repo/target/release, where the runner looks for it.

    git clone https://github.com/Shopify/treewalker.git repo
    git -C repo checkout --detach e7fdd9c6c422b91c80c64fdb4d02f1ed04abdb83
    uv sync --project repo --locked --python 3.14.5
    rustup toolchain install 1.97.1-x86_64-pc-windows-gnu --profile minimal
    Push-Location repo
    $env:RUSTFLAGS = "-C target-cpu=native"
    cargo +1.97.1-x86_64-pc-windows-gnu build --locked --release --manifest-path experiments/benchmarks/Cargo.toml --features external-bench --bin sweep_bench
    if ($LASTEXITCODE -ne 0) { throw "TreeWalker build failed" }
    Pop-Location
    .\repo\.venv\Scripts\python.exe reproduce.py --repo repo --output replay --skip-build

The saved [GNU build log](logs/08_build_gnu_host.log) records the successful release build. The saved [MSVC failure log](logs/05_build_msvc.log) documents the earlier linker error. The successful benchmark skipped the runner’s build step and used the separately built binary. The commands above reconstruct that build and run sequence. This audit checked the GNU invocation through compilation startup.

On a Linux CPU host, use the following commands. This path remains untested end to end.

    git clone https://github.com/Shopify/treewalker.git repo
    git -C repo checkout --detach e7fdd9c6c422b91c80c64fdb4d02f1ed04abdb83
    uv sync --project repo --locked --python 3.14.5
    RUSTFLAGS="-C target-cpu=native" repo/.venv/bin/python reproduce.py --repo repo --output replay

The pinned checkout supplies uv.lock, Cargo.lock, and rust-toolchain.toml. Copies are included under [environment/](environment/). The runner prepares the released workload, validates every group, times both implementations, and regenerates the comparison.

[Machine-readable results](results.json)

## Participant takeaway

What changed my mind most was watching the speedup for 2 varying features at group size 128 drop from 62.99× on the initial Windows run to 17.66× (95% CI: 17.58–17.74×) on quiet Linux using the same pinned source. That swing showed how much a headline speedup can vary across setups. The Linux result was closer to the paper's 12.82× Intel and 8.38× Arm figures. Before trusting a speedup in my own benchmarks, I would isolate the machine, run multiple rounds, and check confidence intervals instead of relying on a single run.

## Open artifact

The comparison explorer lets readers view specific experimental conditions and download the displayed data as CSV. The evidence directory contains the original scripts, environments, results, and logs. Run the replay commands in the evidence directory.

The Lor trace records the five-paper follow-up campaign and includes this paper’s follow-up run.

[Comparison explorer](https://huggingface.co/spaces/spacenets/2610.03939) · [Complete evidence files](https://huggingface.co/spaces/spacenets/2610.03939/tree/main/evidence) · [Lor follow-up trace](https://huggingface.co/datasets/spacenets/2610.03939-repro-trace)
