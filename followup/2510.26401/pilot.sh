#!/bin/bash
# Pilot (not part of the main design): split IDs 0 and 1 only (original 0-9 IDs, compared with the local Windows run).
# Run through the lock:  ~/campaign/tools/heavy rmogp-pilot bash pilot.sh
set -u
cd "$(dirname "$0")"
PY=~/rmogp/.venv/bin/python
export CUDA_VISIBLE_DEVICES=""
O=out/pilot
TIMEFORMAT='WALL %R s (user %U, sys %S)'
echo "== P1: split 0, three scenarios, TF default threads"
time $PY -B run_followup.py --scenarios none uniform asymmetric --splits 0 --csv $O/pilot_split0.csv
echo "== P2a: benchmark 1 process x 2 threads, split 1 uniform, MOGP then R-MOGP"
time $PY -B run_followup.py --scenarios uniform --splits 1 --threads 2 --csv $O/bench_1x2.csv
echo "== P2b: benchmark 2 processes x 1 thread, same two fits concurrently"
time {
$PY -B run_followup.py --scenarios uniform --splits 1 --threads 1 --methods MOGP --csv $O/bench_2x1_mogp.csv > $O/bench_2x1_mogp.log 2>&1 &
$PY -B run_followup.py --scenarios uniform --splits 1 --threads 1 --methods R-MOGP --csv $O/bench_2x1_rmogp.csv > $O/bench_2x1_rmogp.log 2>&1 &
wait
}
grep -h "FIT\|DONE" $O/bench_2x1_*.log
