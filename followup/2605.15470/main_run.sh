#!/usr/bin/env bash
# Main run (PROTOCOL.md): all 52 initializations, policy "all", leads 1 and 3, streamed in groups of 4 inits.
# Downloads (network-bound) run outside the CPU lock and pause while QUIET exists; scoring runs under
# ~/campaign/tools/heavy in bounded chunks. Forecast chunks for inits >= 2 are deleted after scoring.
set -euo pipefail
cd "$(dirname "$0")"
W=~/campaign/work/2605.15470
PY=~/njord/.venv/bin/python
REV=e8a6ec77f99d413f2648df6041cd4682904e45b2
STORE=$W/data/njord_forecasts.zarr
GROUP=${GROUP:-4}
quiet_wait() { while [ -e ~/campaign/locks/QUIET ]; do sleep 30; done; }

for start in $(seq 0 "$GROUP" 51); do
  inits=$(seq "$start" $((start + GROUP - 1)) | awk '$1<=51' | tr '\n' ' ')
  done_all=1
  for i in $inits; do
    d=$(date -u -d "2024-01-03 + $((7*i)) days" +%Y%m%d)
    for l in 1 3; do
      o=$(date -u -d "2024-01-03 + $((7*i + l)) days" +%Y%m%d)
      [ -f "results/main/cells/all/${o}_${d}.json" ] || done_all=0
    done
  done
  if [ "$done_all" = 1 ]; then echo "group $inits: done"; continue; fi
  for i in $inits; do
    if [ "$i" -ge 2 ]; then
      quiet_wait
      t=$(date +%s)
      "$(dirname "$PY")/hf" download deinal/njord-forecasts --type dataset --revision $REV \
        --local-dir "$W/data" --max-workers 4 --include "njord_forecasts.zarr/thetao/$i.0.*" >/dev/null
      $PY -B verify_chunks.py --data "$W/data" --init "$i"
      echo "{\"init_index\": $i, \"download_s\": $(( $(date +%s) - t ))}" >> results/main/download_times.jsonl
    fi
  done
  ~/campaign/tools/heavy "njord-main-$start" bash -c "
    set -e
    $PY -B -u overlap_scorer.py --store $STORE --output results/main --policy all --inits $inits --leads 1 3 \
      --observations-base $W/obs --rows-dir $W/rows/main --timing-log results/main/timing.jsonl
    $PY -B -u glo12_matched.py --rows-dir $W/rows/main/all --output $W/glo12/main/all"
  for i in $inits; do
    if [ "$i" -ge 2 ]; then rm -f "$STORE"/thetao/"$i".0.*; fi
  done
  df -h ~ | tail -1
done
echo MAIN_DONE
