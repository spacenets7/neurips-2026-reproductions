"""Verify Njord thetao chunk files of one initialization against the pinned HF revision's LFS SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi

REV = "e8a6ec77f99d413f2648df6041cd4682904e45b2"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--init", type=int, required=True)
    p.add_argument("--log", type=Path, default=Path(__file__).resolve().parent / "results" / "main" / "chunk_sha256.jsonl")
    a = p.parse_args()
    paths = [f"njord_forecasts.zarr/thetao/{a.init}.0.{d}.0.0" for d in range(6)]
    info = {x.path: x for x in HfApi().get_paths_info("deinal/njord-forecasts", paths, repo_type="dataset", revision=REV)}
    a.log.parent.mkdir(parents=True, exist_ok=True)
    for path in paths:
        digest = hashlib.sha256((a.data / path).read_bytes()).hexdigest()
        expected = info[path].lfs.sha256
        with open(a.log, "a") as log:
            log.write(json.dumps({"path": path, "sha256": digest, "match": digest == expected}) + "\n")
        if digest != expected:
            raise SystemExit(f"SHA-256 mismatch for {path}")


if __name__ == "__main__":
    main()
