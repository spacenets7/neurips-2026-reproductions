#!/usr/bin/env bash
# Main run, continuation (Amendment 1 in PROTOCOL.md: scheduling only, no change to what is computed).
# main_run.sh queued one CPU-lock ticket per 4 inits and waited ~25 min per ticket in the shared FIFO.
# This driver takes one lock per group of GROUP inits and, inside it, streams each init:
# download (network, ~5-15 s) -> SHA-256 verify -> score leads 1,3 -> GLO12 rows -> delete chunks.
set -euo pipefail
cd "$(dirname "$0")"
W=~/campaign/work/2605.15470
PY=~/njord/.venv/bin/python
REV=e8a6ec77f99d413f2648df6041cd4682904e45b2
STORE=$W/data/njord_forecasts.zarr
FIRST=${FIRST:-12}
GROUP=${GROUP:-10}

cell_done() {  # init index -> 0 if both cells exist
  local i=$1 d o
  d=$(date -u -d "2024-01-03 + $((7*i)) days" +%Y%m%d)
  for l in 1 3; do
    o=$(date -u -d "2024-01-03 + $((7*i + l)) days" +%Y%m%d)
    [ -f "results/main/cells/all/${o}_${d}.json" ] || return 1
  done
}

one_init() {
  local i=$1 t
  if cell_done "$i"; then echo "init $i: done"; rm -f "$STORE"/thetao/"$i".0.*; return; fi
  t=$(date +%s)
  "$(dirname "$PY")/hf" download deinal/njord-forecasts --type dataset --revision $REV \
    --local-dir "$W/data" --max-workers 4 --include "njord_forecasts.zarr/thetao/$i.0.*" >/dev/null 2>&1
  $PY -B verify_chunks.py --data "$W/data" --init "$i"
  echo "{\"init_index\": $i, \"download_s\": $(( $(date +%s) - t ))}" >> results/main/download_times.jsonl
  $PY -B -u overlap_scorer.py --store "$STORE" --output results/main --policy all --inits "$i" --leads 1 3 \
    --observations-base "$W/obs" --rows-dir "$W/rows/main" --timing-log results/main/timing.jsonl
  rm -f "$STORE"/thetao/"$i".0.*
}
export -f one_init cell_done
export W PY REV STORE

for start in $(seq "$FIRST" "$GROUP" 51); do
  inits=$(seq "$start" $((start + GROUP - 1)) | awk '$1<=51' | tr '\n' ' ')
  pending=0
  for i in $inits; do cell_done "$i" || pending=1; done
  if [ "$pending" = 0 ]; then echo "group $inits: done"; continue; fi
  ~/campaign/tools/heavy "njord-main2-$start" bash -c "
    set -e
    for i in $inits; do one_init \$i; done
    $PY -B -u glo12_matched.py --rows-dir $W/rows/main/all --output $W/glo12/main/all"
  df -h ~ | tail -1
done
echo MAIN_DONE
