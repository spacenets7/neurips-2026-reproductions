"""Check the five reproduction packets from saved evidence using the standard library."""

import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verify_checksums(folder=ROOT):
    listed = set()
    for line in (folder / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (folder / name).resolve()
        assert path.is_relative_to(folder) and path not in listed
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        listed.add(path)
    assert listed
    scope = "" if folder == ROOT else f" in {folder.relative_to(ROOT).as_posix()}"
    print(f"Checksums matched for {len(listed)} files{scope}.", flush=True)


def verify_spectral():
    folder = PAPERS / "2605.01136"
    trajectories = defaultdict(dict)
    for row in rows(folder / "fig2_traj_data.csv"):
        key = row["family"], row["model"], row["target_eps"], row["repeat"]
        epoch = int(row["epoch"])
        assert epoch not in trajectories[key]
        trajectories[key][epoch] = float(row["rel_gap"])
    assert len(trajectories) == 120
    assert all(set(traj) == set(range(101)) and traj[0] == 0 for traj in trajectories.values())
    groups = rows(folder / "fig2_summary.csv")
    assert len(groups) == 24 and all(row["repeats"] == "5" for row in groups)
    for row in groups:
        key = row["family"], row["model"], row["target_eps"]
        finals = [scores[100] for cell, scores in trajectories.items() if cell[:3] == key]
        assert len(finals) == 5
        assert math.isclose(statistics.mean(finals), float(row["final_gap_mean"]), rel_tol=1e-10)
    print("Spectral 2605.01136: 120 paired trajectories, 24 final-gap means.")


def verify_gist():
    folder = PAPERS / "2603.16849"
    sweep = rows(folder / "lor/followup/errors_followup.csv")
    groups = defaultdict(dict)
    for row in sweep:
        key = tuple(row[name] for name in ("pipeline", "projection", "estimator", "scope"))
        cell = int(row["r"]), int(row["seed"])
        assert cell not in groups[key]
        groups[key][cell] = float(row["rel_frobenius_error"])
    assert len(sweep) == 480 and len(groups) == 16
    expected = {(r, seed) for r in (64, 256, 1024) for seed in range(10)}
    means = {}
    for key, series in groups.items():
        assert set(series) == expected
        low, mid, high = (statistics.mean(series[r,s] for s in range(10)) for r in (64, 256, 1024))
        assert mid > 0.03
        means[key] = mid
        if key[0] == "REPO" and key[2:] == ("arccos", "full"):
            assert -0.51 < math.log(high / low) / math.log(16) < -0.49
    diagnostic = rows(folder / "lor/diag_sparse_bias/diag_sparse_bias.csv")
    values = {(r["quantity"], int(r["r"])): float(r["value"]) for r in diagnostic if r["block"] == "all"}
    assert 0.35 < values["S0_vs_S1",8192] / values["S0_vs_S1",1024] < 0.36
    assert 0.82 < values["mean2_vs_ref",8192] < 0.83
    smoke = rows(folder / "local/paper_unit_smoke/seed_errors.csv")
    assert {(r["projection"], r["dimension"], r["seed"]) for r in smoke} == {
        (projection, "256", seed) for projection in ("gaussian", "sparse") for seed in ("0", "1")
    } and len(smoke) == 4
    local_errors = {
        projection: statistics.mean(float(r["relative_error"]) for r in smoke if r["projection"] == projection)
        for projection in ("gaussian", "sparse")
    }
    assert 0.0508 < local_errors["gaussian"] < 0.0510 and 0.0530 < local_errors["sparse"] < 0.0532
    print(f"GIST 2603.16849: 480 Lor sweep rows, lowest Lor r=256 mean {min(means.values()):.2%}.")
    print(f"  Local two-seed paper-unit means: {local_errors['gaussian']:.2%} Gaussian, {local_errors['sparse']:.2%} sparse.")


def verify_treewalker():
    folder = PAPERS / "2610.03939"
    table = rows(folder / "outputs/table10.csv")
    by_key = {(int(r["k"]),int(r["G"])):float(r["local_speedup"]) for r in table}
    assert len(table) == len(by_key) == 16
    assert set(by_key) == {(k,g) for k in (1,2,4,8) for g in (4,16,64,128)}
    assert all(value > 1 for value in by_key.values())
    assert all(by_key[k,a] < by_key[k,b] for k in (1,2,4,8) for a,b in ((4,16),(16,64),(64,128)))
    log = (folder / "logs/10_table10_retry.log").read_text(encoding="utf-8")
    checks = [json.loads(m) for m in re.findall(r"(?m)^oracle: (.+)$",log)]
    assert len(checks) == 16
    assert all(c["status"] == "pass" and c["output_vs_predict"]["mismatches"] == 0 for c in checks)
    decreasing = {g for g in (4, 16, 64, 128) if all(by_key[a,g] > by_key[b,g] for a,b in ((1,2),(2,4),(4,8)))}
    assert decreasing == {4, 16}
    print("TreeWalker 2610.03939: all 16 checks pass and per-group speedups exceed 1x.")
    print("  Speedup rises with group size and falls with varying features only at G=4 and G=16.")


def verify_rmogp():
    folder = PAPERS / "2510.26401"
    table = rows(folder / "lor/out/sweep_10_39.csv")
    by_key = {(int(r["split"]),r["method"]):r for r in table}
    assert len(table) == len(by_key) == 60
    assert set(by_key) == {(s,m) for s in range(10,40) for m in ("MOGP","R-MOGP")}
    assert all(r["status"] == "0" and r["scenario"] == "none" and r["tol_setting"] == "repo" for r in table)
    gaps = []
    for split in range(10,40):
        first, second = by_key[split,"MOGP"], by_key[split,"R-MOGP"]
        assert all(first[k] == second[k] for k in ("x_train_sha","x_test_sha","y_train_sha","y_test_sha"))
        gaps.append(float(second["rmse"]) - float(first["rmse"]))
    verified = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
    assert math.isclose(statistics.mean(gaps), verified["gap_mean"], abs_tol=1e-12)
    assert Counter((g>0)-(g<0) for g in gaps) == {1:19,-1:11}
    print("R-MOGP 2510.26401: 60 fresh fits, 30 matched splits, paired statistics verified.")


def verify_traces():
    traces = ROOT / "traces"
    assert {path.name for path in traces.iterdir()} == {path.name for path in PAPERS.iterdir()}
    for folder in sorted(traces.iterdir()):
        raw = (folder / "trace.jsonl").read_bytes()
        events = [json.loads(line) for line in raw.splitlines()]
        assert events and all(isinstance(event, dict) for event in events), folder.name
        verification = folder / "verification.json"
        if verification.is_file():
            record = json.loads(verification.read_bytes())
            assert len(events) == record["events"], folder.name
            assert hashlib.sha256(raw).hexdigest() == record["trace_sha256"], folder.name
    print("Verified JSONL trace structure for all five papers.")


def main():
    verify_checksums()
    verify_traces()
    verify_checksums(PAPERS / "2605.15470")
    verify_spectral()
    verify_gist()
    verify_treewalker()
    verify_rmogp()
    subprocess.run([sys.executable, "-B", str(PAPERS / "2605.15470/verify_outputs.py")], check=True)
    print("All five saved-evidence checks passed.", flush=True)


if __name__ == "__main__":
    main()
