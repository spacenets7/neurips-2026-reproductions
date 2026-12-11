"""Stage and publish the verified December follow-up to the five existing Spaces."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
from urllib.request import Request, urlopen

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download


OWNER = "spacenets"
REPO = "spacenets7/neurips-2026-reproductions"
REVISION = "8711387c35866e014da608ce0f584b7cc209da5f"
GITHUB = f"https://github.com/{REPO}/blob/{REVISION}/followup"
LOCAL = Path(__file__).resolve().parents[1] / "followup"
STAGE = Path(__file__).resolve().parent / "space-followup"
ID_PATTERN = re.compile(r'(<script id="evidence" type="application/json">)(.*?)(</script>)', re.S)
HEADING = "## December follow-up"
PLACEHOLDER = "[USER_TAKEAWAY_REQUIRED]"

PAPERS = {
    "2605.01136": {
        "heading": "Fresh-graph Figure 2 results",
        "summary": "The qualitative Figure 2 trend holds across both graph families and both architectures. The fresh-graph analysis used 408 paired runs. Six of the first 20 geometric graphs were disconnected and were excluded before the gaps were inspected. A separate supplement brought the total to 480 usable pairs and supported the same trend.",
        "scope": "Targets 0.18, 0.26, and 0.36 produced nearly the same measured distortion, around 0.39–0.40. The experiment resolves the trend above about 0.45 achieved distortion on connected graphs. Both graph families hit the sparsifier’s c = 8 limit.",
        "files": {
            "main/cell_summary_target_grid.csv": "Fresh-graph summary CSV",
            "main/figure2_followup.png": "Fresh-graph plot",
            "parity/all5/parity_report.json": "120-pair replay parity",
        },
        "log": "logs/geometric_connectivity_check.log",
    },
    "2603.16849": {
        "heading": "Equal-Gram query test",
        "label": "Figure 3 · Inconclusive",
        "intro": "The exact Cora scoring protocol remains unresolved. The follow-up shows that the released sparse sampler gives different attention weights for two query pairs with identical Gram matrices.",
        "summary": "Figure 3 remains inconclusive. In a separate controlled-input test, the released attention operator and FastRP sampler gave limiting cross weights of 1/23 and 5/16 for two query pairs with identical Gram matrices. All frozen checks passed with 40 fresh seeds. The Gaussian reference gives 1/(π + 1) for both pairs.",
        "scope": "The result shows that the Gram-matrix assumption in Corollary A.8 can fail for the released sparse law. The paper asserts that assumption for Gaussian projections. The controlled test uses one head, a zero threshold and no graph preprocessing. The exact Figure 3 estimator and Cora preprocessing are still unresolved.",
        "files": {
            "results/e2_exact_quadrature.csv": "Released-operator parity CSV",
            "results/e3_seed_level.csv": "40-seed results CSV",
        },
        "log": "logs/e4_release_search.log",
        "issue": ("Figure 3 protocol question", "https://github.com/IBM/gist-neurips-2026/issues/5"),
    },
    "2610.03939": {
        "heading": "Quiet Linux benchmark",
        "label": "Table 10 · Correctness and both trends verified on quiet Linux",
        "intro": "All 16 workloads passed the correctness oracle in five rounds. The grouped kernel ran 1.31×–21.50× faster, with larger gains at larger group sizes and smaller gains as more features varied.",
        "summary": "On quiet Linux, all 16 cells passed the correctness oracle in all five rounds, and the drift sentinel passed every round. Grouped inference was 1.31×–21.50× faster by Table 10’s per-group statistic. Speedup rose with group size at every feature count and fell as more features varied at every group size.",
        "scope": "Round-to-round intervals were about ±1% or less. The earlier Windows peak of 62.99× did not recur. Treat speedup magnitudes as specific to the tested hosts. CPU clocks and hardware counters were unavailable on the Linux host.",
        "files": {
            "main/main_cells.csv": "Five-round benchmark CSV",
            "main/main_summary.json": "Timing and trend checks",
        },
        "log": "rounds/tw-main-r1/validate.log",
    },
    "2510.26401": {
        "heading": "Fresh splits 40–69",
        "label": "Table 2 · Outlier advantage reproduced",
        "intro": "R-MOGP won every fresh split in both outlier scenarios. Clean-data mean RMSE was equivalent within ±0.01 on those splits. The exact clean Table 2 figures remain inconclusive.",
        "summary": "The outlier advantage reproduced on 30 fresh splits per scenario. R-MOGP won all 60 paired outlier comparisons. On clean data, the mean paired RMSE gap was −0.0006 with a 90% confidence interval of [−0.0083, +0.0071], inside the pre-set ±0.01 equivalence margin.",
        "scope": "The margin was frozen before splits 40–69 were run, after the 10–39 results were known. Equivalence applies to the mean for this dataset and the tested defaults. Individual split gaps ranged from −0.080 to +0.062, and the exact clean results on the original seeds remain inconclusive.",
        "files": {
            "out/summary/summary.json": "Paired analysis and equivalence test",
            "out/main/main_40_69.csv": "Per-fit results CSV",
        },
        "log": "out/main/main_40_69.log",
    },
    "2605.15470": {
        "heading": "Leads 1 and 3 across all 52 initializations",
        "label": "Table 11 · Verified under the pinned selector",
        "intro": "The published lead-1 and lead-3 scores match one January initialization. Across 52 initializations, those errors were higher, and Njord still led GLO12 on matched observations.",
        "summary": "The pinned OceanBench selector reproduces the five Table 11 Njord values to three decimals. Under that policy, leads 1 and 3 come from the January 3 initialization only. Scoring each of the 52 weekly initializations at its own short leads gives 0.777 °C and 0.832 °C, compared with the published 0.470 °C and 0.519 °C.",
        "scope": "On identical valid observations, Njord still beats GLO12 at both leads, by 0.016 °C and 0.031 °C. The block-bootstrap intervals for both advantages are above zero. A descriptive check excluding January gave the same ranking. GLO12 came from the public OceanBench mirror, whose identity with the original source is unconfirmed.",
        "files": {
            "results/main/summary_0-5m.json": "Matched RMSE and uncertainty",
            "results/main/per_init_0-5m.csv": "Per-initialization Njord CSV",
            "results/main/glo12_matched_per_init_glo12_value.csv": "Matched GLO12 CSV",
        },
        "log": "logs/sensitivity_excl_january.log",
        "issue": ("Observation provenance question", "https://github.com/mercator-ocean/oceanbench/issues/402"),
    },
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def evidence_bytes(paper_id, file):
    return (LOCAL / paper_id / file).read_bytes()


def view_for(paper_id, paper):
    if paper_id == "2605.01136":
        return None
    file = next(iter(paper["files"]))
    source = evidence_bytes(paper_id, file).decode("utf-8")
    if paper_id == "2603.16849":
        rows = [
            ["Released sparse", "1/23 ≈ 0.04348", "5/16 = 0.31250"],
            ["Gaussian", "1/(π + 1) ≈ 0.24145", "1/(π + 1) ≈ 0.24145"],
        ]
        columns = ["Projection", "Coordinate pair", "Rotated pair"]
        bars = []
        note = "The values are population cross weights before the implementation’s denominator epsilon. The two query pairs have the same Gram matrix. Figure 3 remains inconclusive."
    elif paper_id == "2610.03939":
        rows = [
            [int(row["k"]), int(row["G"]), round(float(row["speedup_geo_mean"]), 3),
             f'{float(row["speedup_lo"]):.3f}–{float(row["speedup_hi"]):.3f}']
            for row in csv.DictReader(source.splitlines())
        ]
        columns = ["Varying features", "Group size", "Speedup (×)", "95% interval (×)"]
        bars = [2]
        note = "Geometric mean over five quiet Linux rounds, using Table 10’s per-group latency statistic. Every cell passed the correctness oracle in every round."
    elif paper_id == "2510.26401":
        scenarios = json.loads(source)["scenarios"]
        rows = []
        for key, label in (("none", "Clean"), ("uniform", "Uniform outliers"), ("asymmetric", "Asymmetric outliers")):
            scenario = scenarios[key]
            means = scenario["mean_rmse"]
            rows.append([label, round(means["MOGP"], 4), round(means["R-MOGP"], 4), round(scenario["primary"]["mean_gap"], 4)])
        columns = ["Scenario", "MOGP RMSE", "R-MOGP RMSE", "Paired gap"]
        bars = [1, 2]
        note = "Thirty paired splits per scenario. Negative gaps favor R-MOGP. On clean data, the 90% paired interval was [−0.0083, +0.0071], within the ±0.01 equivalence margin."
    else:
        summary = json.loads(source)
        rows = [
            [int(lead), summary["leads"][lead]["paper_njord"], round(row["rmse_njord"], 4),
             round(row["rmse_glo12"], 4), int(row["matched_obs"])]
            for lead, row in summary["glo12_matched_glo12_value"].items()
        ]
        columns = ["Lead (days)", "Paper Njord (°C)", "52-week Njord (°C)", "52-week GLO12 (°C)", "Matched observations"]
        bars = [1, 2, 3]
        note = "The published Njord values match the January 3 initialization. The 52-week values use the same valid observations for both models."
    return {"label": paper["heading"], "columns": columns, "rows": rows, "bars": bars, "note": note}


def edit_readme(original, paper, paper_id, view):
    if HEADING in original:
        return original
    if not original.startswith("---\n") or original.count(PLACEHOLDER) != 1:
        raise ValueError(f"Unexpected Space front matter or takeaway in {paper_id}")
    followup = f"{HEADING}\n\n{paper['summary']}\n\n{paper['scope']}\n\n"
    if view:
        columns = view["columns"]
        rows = view["rows"]
        if paper_id == "2610.03939":
            rows = [row for row in rows if row[0] == 1 or row[0] == 8]
        followup += "\n".join(
            "| " + " | ".join(map(str, row)) + " |" for row in [columns, ["---"] * len(columns), *rows]
        ) + "\n\n"
    base = f"{GITHUB}/{paper_id}"
    links = [f"[Full follow-up]({base}/README.md)", f"[Frozen protocol]({base}/PROTOCOL.md)", f"[Run log]({base}/{paper['log']})"]
    if "issue" in paper:
        label, href = paper["issue"]
        links.append(f"[{label}]({href})")
    followup += " · ".join(links) + "\n\n"
    followup += " · ".join(f"[{label}](followup/{name})" for name, label in paper["files"].items()) + "\n\n"
    if paper_id == "2605.01136":
        followup += "The same follow-up replayed all 120 original pairs within the specified tolerance (rtol 1e-9, atol 1e-12).\n\n"
    insertion = original.index("## ", original.index("\n# ") + 1)
    if original[insertion:insertion + 10] == "## Verdict":
        insertion = original.index("\n## ", insertion + 1) + 1
    return original[:insertion] + followup + original[insertion:]


def edit_app(original, paper, paper_id, view):
    link = f"{GITHUB}/{paper_id}/README.md"
    if link in original:
        return original
    if view is None:
        footer = (
            f'<a href="{link}">Fresh-graph follow-up</a>'
            '<a href="https://huggingface.co/datasets/spacenets/2605.01136-repro-trace">Agent trace</a>'
        )
        note = (
            '<p class="description" style="margin-top:13px;font-size:.9rem">'
            'On fresh connected graphs, the trend was resolved above about 0.45 measured distortion. '
            'The three lowest target settings reached nearly the same measured distortion.</p>\n'
        )
        return original.replace("<footer>", note + "<footer>", 1).replace("</footer>", footer + "</footer>", 1)
    new_header = (
        f'  <header>\n    <p class="label">{escape(paper["label"])}</p>\n'
        f'    <h1>{re.search(r"<h1>(.*?)</h1>", original).group(1)}</h1>\n'
        f'    <p>{escape(paper["intro"])}</p>\n  </header>'
    )
    updated = re.sub(r"  <header>.*?</header>", lambda _: new_header, original, count=1, flags=re.S)
    match = ID_PATTERN.search(updated)
    payload = json.loads(match.group(2))
    payload["views"].insert(0, view)
    updated = (
        updated[:match.start(2)] + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + updated[match.end(2):]
    )
    return updated.replace(
        '  <nav aria-label="Paper and evidence">',
        f'  <nav aria-label="Paper and evidence">\n    <a href="{link}">Full follow-up evidence</a>',
        1,
    )


def public_link(url):
    with urlopen(Request(url, headers={"User-Agent": "SpaceFollowupVerification/1.0"}), timeout=30) as response:
        return response.read()


def read_hub(repo, revision, filename):
    return Path(hf_hub_download(repo, filename, repo_type="space", revision=revision, token=False)).read_bytes()


def update_inventory(manifest, originals, changes):
    lines = manifest.decode("utf-8").splitlines()
    entries = {}
    for line in lines:
        digest, filename = line.split("  ", 1)
        entries[filename] = digest
    for file, contents in originals.items():
        if entries.get(file) != sha(contents):
            raise ValueError(f"Published manifest mismatch for {file}")
    entries.update((file, sha(data)) for file, data in changes.items())
    return "".join(f"{digest}  {file}\n" for file, digest in sorted(entries.items())).encode()


def stage(api, paper_id, paper):
    repo = f"{OWNER}/{paper_id}"
    current = api.space_info(repo)
    if current.private or current.sdk != "static":
        raise ValueError(f"Expected an existing public static Space: {repo}")
    originals = {file: read_hub(repo, current.sha, file) for file in ("README.md", "index.html")}
    view = view_for(paper_id, paper)
    changes = {
        "README.md": edit_readme(originals["README.md"].decode("utf-8"), paper, paper_id, view).encode(),
        "index.html": edit_app(originals["index.html"].decode("utf-8"), paper, paper_id, view).encode(),
    }
    for file in paper["files"]:
        data = evidence_bytes(paper_id, file)
        raw = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/followup/{paper_id}/{file}"
        if public_link(raw) != data:
            raise ValueError(f"Local data differs from the merged commit: {paper_id}/{file}")
        changes[f"followup/{file}"] = data

    for name in ("README.md", "PROTOCOL.md", paper["log"]):
        public_link(f"https://raw.githubusercontent.com/{REPO}/{REVISION}/followup/{paper_id}/{name}")
    trace = api.dataset_info(f"{repo}-repro-trace")
    if trace.private or "trace.jsonl" not in {item.rfilename for item in trace.siblings}:
        raise ValueError(f"Missing public agent trace for {repo}")

    files = {item.rfilename for item in current.siblings}
    if "SHA256SUMS.txt" in files:
        changes["SHA256SUMS.txt"] = update_inventory(
            read_hub(repo, current.sha, "SHA256SUMS.txt"), originals, changes
        )
    if changes["README.md"].count(PLACEHOLDER.encode()) != 1:
        raise ValueError(f"Takeaway placeholder changed for {repo}")
    if HEADING.encode() not in changes["README.md"] or f"{GITHUB}/{paper_id}/README.md".encode() not in changes["index.html"]:
        raise ValueError(f"Follow-up links missing for {repo}")

    for file, contents in changes.items():
        target = STAGE / paper_id / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    scripts = re.findall(r"<script>(.*?)</script>", changes["index.html"].decode("utf-8"), re.S)
    for script in scripts:
        subprocess.run(["node", "--check"], input=script, text=True, encoding="utf-8", check=True)
    print(f"Staged {repo} at {current.sha}. Verified evidence and public trace {trace.sha}.", flush=True)
    return repo, current.sha, files, changes


def publish(api, staged):
    repo, parent, files, changes = staged
    expected = {name for name in changes if name not in files or read_hub(repo, parent, name) != changes[name]}
    if expected:
        commit = HfApi().create_commit(
            repo, repo_type="space", parent_commit=parent,
            operations=[CommitOperationAdd(path_in_repo=file, path_or_fileobj=changes[file]) for file in sorted(expected)],
            commit_message="Publish verified December reproduction follow-up",
        )
        published = commit.oid
    else:
        published = parent
    live = api.space_info(repo)
    if live.private or live.sha != published or {item.rfilename for item in live.siblings} != files | changes.keys():
        raise ValueError(f"Unexpected public repository state for {repo}")
    for file, data in changes.items():
        if read_hub(repo, published, file) != data:
            raise ValueError(f"Published bytes differ for {repo}/{file}")
    print(f"Verified public {repo} at {published}.", flush=True)
    return {"space": repo, "commit": published, "previous_commit": parent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--paper", action="append", choices=PAPERS)
    args = parser.parse_args()
    papers = args.paper or PAPERS
    api = HfApi(token=False)
    with ThreadPoolExecutor(max_workers=5) as pool:
        staged = list(pool.map(lambda key: stage(api, key, PAPERS[key]), papers))
    if args.publish:
        if HfApi().whoami()["name"] != OWNER:
            raise ValueError(f"Expected to publish as {OWNER}")
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(lambda update: publish(api, update), staged))
        (STAGE / "verified.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
