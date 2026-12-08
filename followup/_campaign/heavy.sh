#!/bin/bash
# Serialize CPU-heavy work on this 2-vCPU sandbox (FIFO).
# Usage: ~/campaign/tools/heavy <label> <command...>
# 1) waits while ~/campaign/locks/QUIET exists (TreeWalker timing window), unless HEAVY_IGNORE_QUIET=1
# 2) takes a FIFO ticket in ~/campaign/locks/queue and waits until it is the oldest live ticket
# 3) holds an exclusive flock on ~/campaign/locks/cpu.lock for the command's lifetime
# 4) appends start/end lines to ~/campaign/locks/heavy.log
L=~/campaign/locks
label="$1"; shift
quiet_wait() { [ -n "$HEAVY_IGNORE_QUIET" ] && return; while [ -e "$L/QUIET" ]; do sleep 20; done; }
quiet_wait
mkdir -p "$L/queue"
ticket="$L/queue/$(date +%s%N)-$$"
echo "$label" > "$ticket"
trap 'rm -f "$ticket"' EXIT
echo "$(date -u +%FT%TZ) WAIT  $label pid=$$ (fifo)" >> "$L/heavy.log"
while :; do
  head=""
  for f in $(ls "$L/queue" | sort); do
    pid=${f##*-}
    if kill -0 "$pid" 2>/dev/null; then head="$f"; break; else rm -f "$L/queue/$f"; fi
  done
  [ "$L/queue/$head" = "$ticket" ] && break
  sleep 5
done
exec 9>"$L/cpu.lock"
flock 9
if [ -z "$HEAVY_IGNORE_QUIET" ] && [ -e "$L/QUIET" ]; then flock -u 9; quiet_wait; flock 9; fi
rm -f "$ticket"
echo "$(date -u +%FT%TZ) START $label pid=$$" >> "$L/heavy.log"
"$@"; rc=$?
echo "$(date -u +%FT%TZ) END   $label rc=$rc" >> "$L/heavy.log"
exit $rc
