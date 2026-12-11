"""Apply the documented submission-readiness fixes to the five hackathon Spaces."""

import csv
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import CommitOperationAdd, HfApi

from update_reproduction_spaces import read_hub, update_inventory


def csv_rows(read, name):
    return list(csv.DictReader(io.StringIO(read(name).decode("utf-8"))))


def results(paper, read):
    if paper == "2605.01136":
        means = [float(row["final_gap_mean"]) for row in csv_rows(read, "followup/main/cell_summary_target_grid.csv")]
        return dict(claim_id=f"{paper}/figure-2", entrypoint="reproduce.py",
                    metric="Final relative parameter gap",
                    reported={"approximate_range_from_figure": [0.001, 0.01], "initial_gap": 0},
                    measured={"original_run_group_mean_range": [0.001070, 0.009901], "original_run_initial_gap": 0,
                              "fresh_graph_group_mean_range": [min(means), max(means)]},
                    verdict="verified", scope="Qualitative trend on matched training runs and connected graphs.")
    if paper == "2603.16849":
        return dict(claim_id=f"{paper}/figure-3", entrypoint="evidence/lor/followup/fig3_followup.py",
                    metric="Mean relative Frobenius error (%) at projection width 256",
                    reported={"approximate_range": [2, 3]},
                    measured={"gaussian": 8.68, "sparse": 8.70},
                    verdict="inconclusive",
                    scope="Ten-seed full-Cora reconstruction with repository-style preprocessing and closed-form arc-cosine scoring.")
    if paper == "2610.03939":
        data = csv_rows(read, "followup/main/main_cells.csv")
        return dict(claim_id=f"{paper}/table-10", entrypoint="evidence/reproduce.py",
                    metric="Full-walk latency divided by grouped latency",
                    cells=[dict(varying_features=int(row["k"]), group_size=int(row["G"]),
                                reported={"arm": float(row["paper_arm"]), "intel": float(row["paper_intel"])},
                                measured={"quiet_linux_geometric_mean": float(row["speedup_geo_mean"]),
                                          "ci95": [float(row["speedup_lo"]), float(row["speedup_hi"])]})
                           for row in data],
                    verdict="inconclusive",
                    scope="Verified correctness and the speedup trends on the tested Linux host. Exact Arm and Intel figures remain unverified.")
    if paper == "2510.26401":
        fresh = json.loads(read("followup/out/summary/summary.json"))["scenarios"]
        return dict(claim_id=f"{paper}/table-2", entrypoint="evidence/local/reproduce.py",
                    metric="Pooled standardised test RMSE",
                    reported={"clean": {"MOGP": 0.12, "R-MOGP": 0.12},
                              "uniform": {"MOGP": 2.27, "R-MOGP": 0.17},
                              "asymmetric": {"MOGP": 2.18, "R-MOGP": 0.16}},
                    measured={"original_seeds_0_through_9": {"clean": {"MOGP": 0.122, "R-MOGP": 0.132},
                              "uniform": {"MOGP": 2.227, "R-MOGP": 0.152},
                              "asymmetric": {"MOGP": 2.256, "R-MOGP": 0.153}},
                              "fresh_seeds_40_through_69": {name: row["mean_rmse"] for name, row in fresh.items()}},
                    verdict="inconclusive", scope="The outlier advantage was reproduced. Exact clean Table 2 values remain inconclusive.")
    path = "evidence/vm-run/outputs/full/table11.csv"
    table = csv_rows(read, path)
    return dict(claim_id=f"{paper}/table-11", entrypoint="evidence/run_lor.sh",
                metric="0–5 m temperature pooled RMSE (°C)", leads_days=[1, 3, 5, 7, 10],
                reported={"njord": [0.470, 0.519, 0.844, 0.836, 0.912],
                          "glo12": [0.491, 0.570, 0.865, 0.881, 0.961]},
                measured={"njord_replay_rows": table}, verdict="verified",
                scope="Reported Njord scores under the pinned OceanBench selector. Leads 1 and 3 each cover one initialization.")


def update(paper):
    public = HfApi(token=False)
    repo = f"spacenets/{paper}"
    head = public.space_info(repo)
    read = lambda file: read_hub(repo, head.sha, file)
    names = {file.rfilename for file in head.siblings}
    old = {"README.md": read("README.md")}
    readme = old["README.md"].decode("utf-8")
    if paper == "2610.03939" and "Exact hardware verdict" not in readme:
        text = ("**Exact hardware verdict: inconclusive.** The full claim card gives speedups on specific Intel and "
                "Arm platforms. Our Windows and quiet Linux runs verify correctness and measure the trends on our "
                "hosts. The numerical speedups on the paper’s hosts, and the separate trace-work-ratio check, "
                "remain unverified here.\n\n")
        readme = readme.replace("## December follow-up\n\n", "## December follow-up\n\n" + text, 1)
    changes = {}
    if paper == "2605.15470":
        new_pins = b"-c requirements-lor-constraints.txt\n" + read("evidence/requirements-lor.txt")
        changes["evidence/requirements.txt"] = new_pins
        path = "evidence/run_lor.sh"
        old[path] = read(path)
        changes[path] = old[path].replace(b"-r requirements-lor.txt", b"-r requirements.txt")
        readme = readme.replace("-r requirements-lor.txt -c requirements-lor-constraints.txt", "-r requirements.txt")
        readme = readme.replace("The [VM dependency constraints]", "The pinned [requirements.txt](evidence/requirements.txt) uses the [VM dependency constraints]")
        start = "The numerical match suggests that Table 11 may use the same selector. The paper’s exact short-lead coverage remains unconfirmed."
        note = (" The follow-up also found a sharp drop in valid 0–5 m observations after January, from about "
                "3,500–4,200 to 1,000–1,500 per day. The shift is already present in the archived observation mirror. "
                "Its cause remains open. [OceanBench issue #402](https://github.com/mercator-ocean/oceanbench/issues/402)")
        if note not in readme:
            assert start in readme
            readme = readme.replace(start, start + note)
    if "[Machine-readable results](results.json)" not in readme:
        readme = readme.replace("## Participant takeaway", "[Machine-readable results](results.json)\n\n## Participant takeaway", 1)
    changes["README.md"] = readme.encode("utf-8")
    output = results(paper, read)
    assert output["entrypoint"] in names
    changes["results.json"] = (json.dumps(output, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if "SHA256SUMS.txt" in names:
        originals = {name: read(name) for name in changes if name in names}
        changes["SHA256SUMS.txt"] = update_inventory(read("SHA256SUMS.txt"), originals, changes)
    changed = {name: data for name, data in changes.items() if name not in names or data != read(name)}
    if not changed:
        return repo, head.sha
    commit = HfApi().create_commit(
        repo, repo_type="space", parent_commit=head.sha,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=data) for name, data in changed.items()],
        commit_message="Align reproduction artifacts with the official submission checklist",
    )
    live = public.space_info(repo)
    assert not live.private and live.sha == commit.oid
    assert all(read_hub(repo, live.sha, name) == data for name, data in changed.items())
    print(f"Verified {repo} at {live.sha}", flush=True)
    return repo, live.sha


if __name__ == "__main__":
    assert HfApi().whoami()["name"] == "spacenets"
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(update, ["2605.01136", "2603.16849", "2610.03939", "2510.26401", "2605.15470"]))
