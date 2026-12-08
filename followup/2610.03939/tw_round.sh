#!/usr/bin/env bash
# One independent TreeWalker Table 10 benchmark round (fresh runner invocation).
# Usage: tw_round.sh <run_id>     e.g. tw_round.sh tw-main-r1
# Runs inside the campaign QUIET window and holds the CPU lock (caller does both).
set -uo pipefail
RID="$1"
W=~/campaign/work/2610.03939/repo
F=~/campaign/repo/followup/2610.03939
OUT="$F/rounds/$RID"
mkdir -p "$OUT"
export PATH=$HOME/.cargo/bin:$PATH
cd "$W"

snapshot() {  # $1 = label
  {
    echo "== $1 $(date -u +%FT%TZ)"
    cat /proc/loadavg
    head -1 /proc/stat
    free -m | sed -n 2p
    ps -eo pid,pcpu,pmem,etimes,comm --sort=-pcpu | head -8
    ls ~/campaign/locks/QUIET 2>/dev/null && echo "QUIET flag present"
    grep -E 'cpu MHz' /proc/cpuinfo
  } >> "$OUT/host_state.log"
}

snapshot before
python3 - <<EOF > "$OUT/host.json"
import json, os, platform, subprocess
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
json.dump({"run_id": "$RID", "uname": platform.uname()._asdict(), "lscpu": sh("lscpu"),
  "cpuinfo_model": sh("grep -m1 'model name' /proc/cpuinfo"), "cpu_mhz": sh("grep 'cpu MHz' /proc/cpuinfo"),
  "cpufreq": os.path.exists("/sys/devices/system/cpu/cpu0/cpufreq"), "rustc": sh("rustc -V"),
  "python": sh("$W/.venv/bin/python -V"), "taskset_core": 0, "affinity_check": sh("taskset -c 0 taskset -p \$\$"),
  "perf_event_paranoid": sh("cat /proc/sys/kernel/perf_event_paranoid"), "thp": sh("cat /sys/kernel/mm/transparent_hugepage/enabled"),
  "aslr": sh("cat /proc/sys/kernel/randomize_va_space")}, open("/dev/stdout", "w"), indent=1)
EOF

# Build exactly as upstream `treewalker-exp run` does (bench.build: release, Linux features external-bench,pmu,
# RUSTFLAGS=-C target-cpu=native) so validation and timing use the same binary; no-op when up to date.
.venv/bin/python -c "from treewalker_exp import bench, paths; bench.build(paths.resolve())" > "$OUT/build.log" 2>&1
sha256sum target/release/sweep_bench > "$OUT/binary.sha256"
# Original correctness oracle: validate every prepared cell (as the published reproduce.py did).
MAN=experiments/artifacts/manifests/scenario-v1.json
.venv/bin/treewalker-exp manifest --suite scenario-v1 > "$OUT/manifest.log" 2>&1
BIN=target/release/sweep_bench
: > "$OUT/validate.log"
vfail=0
for d in $(.venv/bin/python -c "
import json; from pathlib import Path
m=json.load(open('$MAN')); a=Path(m['artifacts_dir'])
print('\n'.join(str(a/c['dir']) for c in m['cells'] if c['status']=='ready'))"); do
  if ! "$BIN" validate "$d" --no-exact-sums >> "$OUT/validate.log" 2>&1; then vfail=$((vfail+1)); echo "VALIDATE FAILED $d" >> "$OUT/validate.log"; fi
done
echo "validate_failures=$vfail" >> "$OUT/validate.log"

# Timing: upstream runner, pinned to core 0, fresh process per cell and sentinel, A B B A method order.
STAT0=$(head -1 /proc/stat)
t0=$(date +%s)
.venv/bin/treewalker-exp run --suite scenario-v1 --run-id "$RID" --core 0 \
  --only treewalker,treewalker_fullwalk > "$OUT/run.log" 2>&1
rc=$?
t1=$(date +%s)
STAT1=$(head -1 /proc/stat)
python3 - "$STAT0" "$STAT1" <<'EOF' > "$OUT/cpu_accounting.json"
import json, sys
f = lambda s: list(map(int, s.split()[1:]))
a, b = f(sys.argv[1]), f(sys.argv[2])
d = [y - x for x, y in zip(a, b)]
names = ["user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal", "guest", "guest_nice"]
tot = sum(d[:8])
print(json.dumps({n: round(100 * v / tot, 3) for n, v in zip(names, d)} | {"total_jiffies": tot}, indent=1))
EOF
echo "{\"run_rc\": $rc, \"wall_s\": $((t1-t0)), \"validate_failures\": $vfail}" > "$OUT/status.json"
.venv/bin/treewalker-exp pack "experiments/data/runs/$RID" > "$OUT/pack.log" 2>&1
.venv/bin/treewalker-exp summarize "experiments/data/runs/$RID" > "$OUT/summarize.log" 2>&1
snapshot after
# Raw machine-readable outputs (small parquet/json) copied next to the logs.
mkdir -p "$OUT/raw"
cp experiments/data/runs/"$RID"/*.json experiments/data/runs/"$RID"/*.parquet "$OUT/raw/" 2>/dev/null
cat "$OUT/status.json"
