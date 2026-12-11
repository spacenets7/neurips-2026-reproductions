"""Audit every file in the published Spaces and trace datasets at pinned revisions."""

import ast
import csv
import io
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import HfApi, snapshot_download

from checks import EMAIL_OK, EMAIL_RE, HOME_OK, HOME_RE, SECRET_RES
from run_preflight import PAPERS


BASE = "https://huggingface.co"
HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent
TEXT_EXT = {
    ".csv", ".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml",
    ".log", ".html", ".js", ".out", ".err", ".lock", ".ps1", ".gitattributes",
}
MD_LINK = re.compile(r"\]\(<?([^\s)>]+)>?(?:\s+\"[^\"]*\")?\)")
WINDOWS_HOME = re.compile(r"[a-z]:[\\/]+Users[\\/]+([\w.-]+)[\\/]+", re.I)
TAKEAWAY = re.compile(r"^## Participant takeaway[^\n]*\n\n(.*?)(?=^## |^\[Agent trace dataset\]|\Z)", re.M | re.S)


def text(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if data[:1024].count(b"\x00") > len(data[:1024]) // 6:
        return data.decode("utf-16-le", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def load_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def readall(api, repo, kind, revision):
    names = api.list_repo_files(repo, repo_type=kind, revision=revision)
    directory = Path(snapshot_download(repo, repo_type=kind, revision=revision, token=False, max_workers=6))
    return {name: (directory / name).read_bytes() for name in names}


def verify_manifest(files, notes):
    if "SHA256SUMS.txt" not in files:
        return 0
    checksums = {}
    for line in files["SHA256SUMS.txt"].decode().splitlines():
        digest, name = line.split("  ", 1)
        assert name not in checksums
        checksums[name] = digest
        if name not in files or sha256(files[name]).hexdigest() != digest:
            notes.append(f"Manifest mismatch: {name}")
    extra = set(files) - set(checksums) - {".gitattributes", "SHA256SUMS.txt"}
    if extra:
        notes.append(f"Unlisted files: {', '.join(sorted(extra))}")
    return len(checksums)


def resolve_relative(parent, target):
    location = urlsplit(target)
    if location.scheme or location.netloc or not location.path:
        return None
    path = PurePosixPath(unquote(location.path))
    parts = [] if path.is_absolute() else list(parent.parts)
    for part in (path.parts[1:] if path.is_absolute() else path.parts):
        if part == "..":
            if not parts:
                return target
            parts.pop()
        else:
            parts.append(part)
    return "/".join(parts)


def path_exists(files, path):
    return path in files or any(name.startswith(path + "/") for name in files)


def privacy(document, flags, name):
    normal = document.replace("\\/", "/").replace("\\\\", "\\")
    credentials = [label for label, pattern in SECRET_RES if pattern.search(normal)]
    if credentials:
        flags.append({"file": name, "signals": credentials})
    users = [match[1] for match in HOME_RE.finditer(normal)]
    users.extend(match[1] for match in WINDOWS_HOME.finditer(normal))
    private_homes = sum(user.lower() not in HOME_OK for user in users)
    possible_emails = [
        match[0] for match in EMAIL_RE.finditer(normal)
        if not EMAIL_OK.search(match[0]) and "@pytest.mark." not in match[0]
        and not match[0].lower().endswith("@github.com")
    ]
    if private_homes or possible_emails:
        flags.append({"file": name, "possible_home_paths": private_homes, "possible_emails": len(possible_emails)})


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(text(data))))


def verify_paper_results(paper, files, results):
    reference = LOCAL / "followup" / paper
    for name, data in files.items():
        if name.startswith("followup/"):
            published = reference / name.removeprefix("followup/")
            assert published.is_file() and data == published.read_bytes(), name

    if paper == "2605.01136":
        rows = csv_rows(files["fig2_summary.csv"])
        assert len(rows) == 24 and all(int(row["repeats"]) == 5 for row in rows)
        vals = [float(r["final_gap_mean"]) for r in rows]
        expected = [round(min(vals), 6), round(max(vals), 6)]
        assert results["measured"]["original_run_group_mean_range"] == expected
    elif paper == "2603.16849":
        rows = csv_rows(files["evidence/lor/followup/errors_followup.csv"])
        for key, value in results["measured"].items():
            chosen = [
                float(r["rel_frobenius_error"]) for r in rows
                if (r["pipeline"], r["projection"], r["estimator"], r["scope"], r["r"]) ==
                   ("REPO", key, "arccos", "full", "256")
            ]
            assert len(chosen) == 10 and round(100 * sum(chosen) / 10, 2) == value
    elif paper == "2610.03939":
        rows = csv_rows(files["followup/main/main_cells.csv"])
        cells = results["cells"]
        assert len(rows) == len(cells) == 16
        for row, cell in zip(rows, cells, strict=True):
            assert (int(row["k"]), int(row["G"])) == (cell["varying_features"], cell["group_size"])
            assert float(row["speedup_geo_mean"]) == cell["measured"]["quiet_linux_geometric_mean"]
            assert [float(row["speedup_lo"]), float(row["speedup_hi"])] == cell["measured"]["ci95"]
            assert [float(row["paper_arm"]), float(row["paper_intel"])] == [cell["reported"]["arm"], cell["reported"]["intel"]]
    elif paper == "2510.26401":
        original = csv_rows(files["evidence/local/results/energy_efficiency.csv"])
        assert len(original) == 60
        fresh = json.loads(files["followup/out/summary/summary.json"])["scenarios"]
        measured = results["measured"]["fresh_seeds_40_through_69"]
        assert measured == {name: row["mean_rmse"] for name, row in fresh.items()}
    else:
        table = csv_rows(files["evidence/vm-run/outputs/full/table11.csv"])
        assert table == results["measured"]["njord_replay_rows"] and len(table) == 5
        assert [int(row["lead_day"]) for row in table] == results["leads_days"]
        for method in ("njord", "glo12"):
            assert results["reported"][method] == [float(row[f"paper_{method}_c"]) for row in table]
        assert all(round(float(row["reproduced_njord_c"]), 3) == float(row["paper_njord_c"]) for row in table)


def audit(paper, handoff):
    api = HfApi(token=False)
    repo = f"spacenets/{paper}"
    trace_repo = repo + "-repro-trace"
    info = load_json(f"{BASE}/api/spaces/{repo}")
    trace_info = api.dataset_info(trace_repo)
    assert not info["private"] and not trace_info.private and info["runtime"]["stage"] == "RUNNING"
    sha = info["sha"]
    files = readall(api, repo, "space", sha)
    trace = readall(api, trace_repo, "dataset", trace_info.sha)
    notes = []
    flags = []
    manifest_count = verify_manifest(files, notes)
    trace_events = [json.loads(line) for line in trace["trace.jsonl"].splitlines() if line]
    if "verification.json" in trace:
        verify = json.loads(trace["verification.json"])
        assert verify["events"] == len(trace_events)
        assert verify["trace_sha256"] == sha256(trace["trace.jsonl"]).hexdigest()
    assert trace_events and all(isinstance(event, dict) for event in trace_events)

    docs = []
    for kind, contents in (("space", files), ("trace", trace)):
        for filename, data in contents.items():
            suffix = PurePosixPath(filename).suffix.lower()
            if suffix not in TEXT_EXT:
                continue
            document = text(data)
            if suffix == ".py":
                ast.parse(data, filename=filename)
            if suffix == ".sh":
                subprocess.run(["C:/Git/bin/bash.exe", "-n"], input=data, check=True)
            if suffix in (".md", ".log", ".out", ".err", ".jsonl"):
                privacy(document, flags, f"{kind}/{filename}")
            if suffix != ".md":
                continue
            docs.append(f"{kind}/{filename}")
            for match in MD_LINK.finditer(document):
                target = resolve_relative(PurePosixPath(filename).parent, match[1])
                if target and not path_exists(contents, target):
                    notes.append(f"Broken relative link in {kind}/{filename}: {match[1]}")

    for name, data in files.items():
        if name.endswith(".zip"):
            with ZipFile(io.BytesIO(data)) as archive:
                assert archive.testzip() is None
        if name.endswith(".parquet"):
            assert data.startswith(b"PAR1") and data.endswith(b"PAR1")

    readme = files["README.md"].decode("utf-8")
    results = json.loads(files["results.json"])
    assert results["claim_id"].split("/")[0] == paper and results["entrypoint"] in files
    assert results["verdict"] == PAPERS[paper][0]
    assert f"{BASE}/datasets/{trace_repo}" in readme and "[USER_TAKEAWAY_REQUIRED]" not in readme
    section = TAKEAWAY.search(readme).group(1).strip()
    if paper == "2605.01136":
        assert all("### " + name in section for name in ("What confused me", "What I learned", "Why these plots"))
        section = section.split("### What I learned\n\n", 1)[1].split("\n\n### ", 1)[0]
    form_copy = re.search(rf"\({re.escape(paper)}\)\nSpace:.*?\nParticipant takeaway\n([^\n]+)", handoff, re.S).group(1)
    assert section == form_copy
    assert f"Trace: {BASE}/datasets/{trace_repo}" in handoff and f"Award link: {BASE}/spaces/{repo}" in handoff
    verify_paper_results(paper, files, results)

    with urlopen(info["host"], timeout=30) as response:
        live = response.read().decode("utf-8")
    assert live.split("<body>", 1)[1].strip() == files["index.html"].decode("utf-8").split("<body>", 1)[1].strip()
    for script in re.findall(r"<script>(.*?)</script>", live, re.S):
        subprocess.run(["node", "--check"], input=script, text=True, encoding="utf-8", check=True)
    report = {
        "space_revision": sha, "trace_revision": trace_info.sha, "space_files": len(files), "trace_files": len(trace),
        "docs": docs, "manifest_entries": manifest_count, "trace_events": len(trace_events),
        "space_running_and_serving_pinned_app": True, "results_reconciled": True,
        "takeaway_matches_handoff": True, "notes": notes, "privacy_signals": flags,
    }
    print(paper, len(files), "Space files,", len(trace_events), "trace events,", len(notes), "link or manifest findings,", len(flags), "privacy signals", flush=True)
    return paper, report


if __name__ == "__main__":
    handoff = (HERE / "form-handoff.txt").read_text(encoding="utf-8")
    with ThreadPoolExecutor(max_workers=5) as pool:
        report = dict(pool.map(partial(audit, handoff=handoff), PAPERS))
    output = HERE / "public-artifact-audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for paper, row in report.items():
        for note in row["notes"]:
            print(paper, note)
        for flag in row["privacy_signals"]:
            print(paper, flag)
