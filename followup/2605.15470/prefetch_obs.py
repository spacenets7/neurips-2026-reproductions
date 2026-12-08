"""Mirror daily observation zarr stores from the OceanBench CloudFerro bucket to local disk (network-bound).

Byte-for-byte copy of every object under public/observations2024/<YYYYMMDD>.zarr/, verified against the
bucket listing's size and (single-part) MD5 ETag. Writes <dest>/<YYYYMMDD>.zarr and a manifest line per day.
Usage: python prefetch_obs.py --dest DIR 2024-01-04 2024-01-06 ...
"""

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BUCKET = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket"
PREFIX = "public/observations2024"


def listing(day):
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": f"{PREFIX}/{day}.zarr/"}
        if token:
            params["continuation-token"] = token
        text = requests.get(BUCKET, params=params, timeout=60).text
        for key, etag, size in re.findall(r"<Key>([^<]*)</Key>.*?<ETag>([^<]*)</ETag><Size>(\d+)</Size>", text):
            keys.append((key, etag.replace("&quot;", "").strip('"'), int(size)))
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", text)
        if not m:
            return keys
        token = m.group(1)


def fetch(item, dest):
    key, etag, size = item
    path = dest / key[len(PREFIX) + 1:]
    if path.is_file() and path.stat().st_size == size:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            data = requests.get(f"{BUCKET}/{key}", timeout=120).content
            if len(data) != size or ("-" not in etag and hashlib.md5(data).hexdigest() != etag):
                raise IOError(f"verification failed for {key}")
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return True
        except Exception as error:  # retry transient errors
            print(f"retry {attempt} {key}: {error}", file=sys.stderr)
            time.sleep(2 ** attempt)
    raise IOError(f"failed {key}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("dates", nargs="+")
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for date in args.dates:
        day = date.replace("-", "")
        done = args.dest / f"{day}.zarr" / ".prefetch_complete"
        if done.is_file():
            continue
        t = time.time()
        items = listing(day)
        if not items:
            raise IOError(f"no objects for {day}")
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda item: fetch(item, args.dest), items))
        record = {"day": day, "objects": len(items), "bytes": sum(i[2] for i in items),
                  "seconds": round(time.time() - t, 1)}
        done.write_text(json.dumps(record))
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
