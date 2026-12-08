#!/usr/bin/env python3
"""Usage: timed <outfile.json> <command...>  -- runs command, writes wall seconds, exit code, peak child RSS (KiB)."""
import json, resource, subprocess, sys, time, datetime
out, cmd = sys.argv[1], sys.argv[2:]
t0 = time.time(); start = datetime.datetime.now(datetime.timezone.utc).isoformat()
rc = subprocess.call(cmd)
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
json.dump({"cmd": cmd, "start_utc": start, "wall_s": round(time.time() - t0, 3), "exit": rc,
           "user_s": ru.ru_utime, "sys_s": ru.ru_stime, "max_rss_kib": ru.ru_maxrss}, open(out, "w"), indent=1)
sys.exit(rc)
