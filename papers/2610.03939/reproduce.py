"""Prepare and replay all 16 TreeWalker Table 10 scenario cells."""

import argparse
import ctypes
import csv
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import types
from ctypes import wintypes


def add_windows_resource():
    if sys.platform != "win32":
        return

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("page_fault_count", wintypes.DWORD),
            *[(name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "quota_peak_paged", "quota_paged",
                "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile",
            )],
        ]

    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    counter_api = ctypes.windll.psapi.GetProcessMemoryInfo
    counter_api.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    counter_api.restype = wintypes.BOOL

    def getrusage(_who):
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not counter_api(process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return types.SimpleNamespace(ru_maxrss=counters.peak_working_set // 1024)

    resource = types.ModuleType("resource")
    resource.getrusage = getrusage
    resource.RUSAGE_SELF = 0
    sys.modules["resource"] = resource


def configure_git():
    if shutil.which("git"):
        return
    if sys.platform == "win32":
        install = (
            "Microsoft Visual Studio/*/*/Common7/IDE/CommonExtensions/"
            "Microsoft/TeamFoundation/Team Explorer/Git/cmd/git.exe"
        )
        for key in ("ProgramFiles", "ProgramFiles(x86)"):
            directory = os.environ.get(key)
            if directory:
                bundled_git = next(Path(directory).glob(install), None)
                if bundled_git is not None:
                    os.environ["PATH"] = str(bundled_git.parent) + os.pathsep + os.environ["PATH"]
                    return
    raise RuntimeError("TreeWalker's manifest records provenance with Git. Add git to PATH.")


def prepare(repo):
    configure_git()
    add_windows_resource()
    os.chdir(repo)
    from treewalker_exp.cli import app

    app(
        ["prepare", "--suite", "scenario-v1", "--framework", "lightgbm"],
        standalone_mode=False,
    )


def build(repo, developer_cmd):
    arguments = [
        "cargo", "build", "--locked", "--release", "--manifest-path",
        "experiments/benchmarks/Cargo.toml", "--features", "external-bench", "--bin", "sweep_bench",
    ]
    if sys.platform == "win32" and shutil.which("link.exe") is None:
        if developer_cmd is None:
            raise RuntimeError("Pass --vs-devcmd with the path to VsDevCmd.bat.")
        command = f'call "{developer_cmd}" -no_logo -arch=x64 && ' + subprocess.list2cmdline(arguments)
        subprocess.run(["cmd.exe", "/d", "/c", command], cwd=repo, check=True)
    else:
        subprocess.run(arguments, cwd=repo, check=True)


def compare_table(output):
    from treewalker_exp import results

    published = {
        1: [(1.77, 1.96), (4.46, 5.16), (7.74, 11.79), (9.21, 15.15)],
        2: [(1.47, 1.60), (3.72, 4.16), (6.90, 10.00), (8.38, 12.82)],
        4: [(1.21, 1.29), (2.93, 3.21), (5.97, 8.01), (7.37, 10.32)],
        8: [(1.04, 1.08), (2.40, 2.57), (4.97, 6.17), (6.22, 8.12)],
    }
    expected = {
        (k, group): (arm, intel)
        for k, speedups in published.items()
        for group, (arm, intel) in zip((4, 16, 64, 128), speedups)
    }
    measurements = results.rows(results.speedups_one(output, "local"), "treewalker_fullwalk")
    rows = {(row["k"], row["G"]): row["speedup"] for row in measurements.iter_rows(named=True)}
    if rows.keys() != expected.keys() or any(value is None for value in rows.values()):
        raise ValueError(f"Expected one benchmark speedup for each of the 16 Table 10 cells, got {rows}")
    with (output / "table10.csv").open("w", encoding="utf-8", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(("k", "G", "paper_arm_speedup", "paper_intel_speedup", "local_speedup"))
        for key, values in expected.items():
            writer.writerow((*key, *values, rows[key]))
    print(f"{platform.platform()} {platform.processor()}", flush=True)
    print(f"TreeWalker faster in {sum(value > 1 for value in rows.values())}/16 local cells.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("repo"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--vs-devcmd", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    prepare(repo)
    if args.prepare_only:
        return
    if not args.skip_build:
        build(repo, args.vs_devcmd)

    from treewalker_exp.formats import read_json
    from treewalker_exp.paths import Paths

    manifest = Paths(repo).manifests / "scenario-v1.json"
    document = read_json(manifest)
    artifacts = Path(document["artifacts_dir"])
    cells = [artifacts / cell["dir"] for cell in document["cells"] if cell["status"] == "ready"]
    if len(cells) != 16:
        raise RuntimeError(f"Expected 16 ready Table 10 cases in {manifest}, found {len(cells)}.")

    binary = repo / "target" / "release" / ("sweep_bench.exe" if sys.platform == "win32" else "sweep_bench")
    for cell_dir in cells:
        subprocess.run([binary, "validate", cell_dir, "--no-exact-sums"], cwd=repo, check=True)
    subprocess.run(
        [binary, "run", manifest, "--output-dir", output,
         "--only", "treewalker,treewalker_fullwalk"], cwd=repo, check=True,
    )
    from treewalker_exp.cli import app

    app(["pack", str(output)], standalone_mode=False)
    app(["summarize", str(output)], standalone_mode=False)
    compare_table(output)


if __name__ == "__main__":
    main()

