"""Check public GIST sources for updates that could resolve the Figure 3 setup."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

REPO = "https://api.github.com/repos/IBM/gist-neurips-2026"
PAPER = "https://arxiv.org/abs/2603.16849"
AUDITED_SHA = "ada446b79680f9739b36faafe64d6f98db4fc545"
MATCH = re.compile(r"figure[ _.-]*0?3|cora.{0,20}kernel|kernel.{0,20}convergence|arc.?cosine", re.I)


def get(url):
    request = Request(url, headers={"User-Agent": "GIST-figure-3-reproduction-audit"})
    with urlopen(request, timeout=20) as response:
        return response.read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    repo = json.loads(get(REPO))
    branches = json.loads(get(f"{REPO}/branches?per_page=100"))
    trees = {}
    for branch in branches:
        sha = branch["commit"]["sha"]
        snapshot = json.loads(get(f"{REPO}/git/trees/{sha}?recursive=1"))
        if snapshot["truncated"]:
            raise ValueError(f"GitHub returned an incomplete tree for {branch['name']}")
        paths = [entry["path"] for entry in snapshot["tree"] if entry["type"] == "blob"]
        trees[branch["name"]] = {
            "commit": sha,
            "scripts": [path for path in paths if path.startswith("scripts/")],
            "figure_candidates": [path for path in paths if MATCH.search(path) or path.endswith(".ipynb")],
        }
    issues = json.loads(get(f"{REPO}/issues?state=all&per_page=100"))
    releases = json.loads(get(f"{REPO}/releases?per_page=100"))
    latest = re.search(r"this version,\s*v(\d+)", get(PAPER), re.I)
    main = trees[repo["default_branch"]]["commit"]
    output = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "paper_latest_version": f"v{latest[1]}" if latest else None,
        "default_branch_head": main,
        "default_branch_matches_audited_commit": main == AUDITED_SHA,
        "branches": trees,
        "public_release_count": len(releases),
        "matching_issue_titles": [
            {"title": row["title"], "url": row["html_url"]} for row in issues if MATCH.search(row["title"])
        ],
        "scope": "Public branch file names, release listing, issue titles and arXiv version. Any candidate needs manual protocol review.",
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Checked {len(branches)} branches, {len(issues)} issue or PR titles, and {len(releases)} public releases.")


if __name__ == "__main__":
    main()
