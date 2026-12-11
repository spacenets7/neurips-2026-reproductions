"""Run the organizers' read-only checks against the public submission artifacts."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import checks


PAPERS = {
    "2605.01136": (
        "verified", "Weight gaps remain small and increase with measured distortion over the resolved range.", "explainer",
    ),
    "2603.16849": (
        "inconclusive", "The reconstructed Cora curve had the expected trend, but the original recipe and reported error magnitude remain unresolved.", "open_artifact",
    ),
    "2610.03939": (
        "inconclusive", "Correctness and both speedup trends held on quiet Linux. The exact Arm and Intel figures were not reproduced on the authors' hardware.", "open_artifact",
    ),
    "2510.26401": (
        "inconclusive", "Both outlier advantages replicated. Fresh clean splits support equivalence under the stated margin, while the exact clean Table 2 numbers remain inconclusive.", "open_artifact",
    ),
    "2605.15470": (
        "verified", "All five Njord RMSEs match the paper under the pinned selector and are below the published GLO12 numbers. The two shortest reported leads each cover one initialization under that policy.", "open_artifact",
    ),
}


def audit(paper):
    verdict, reason, category = PAPERS[paper]
    space = f"spacenets/{paper}"
    result = checks.run_checks(
        space, paper, verdict, reason,
        f"https://huggingface.co/datasets/{space}-repro-trace",
        categories=[category], category_links=f"https://huggingface.co/spaces/{space}",
    )
    return paper, result


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = dict(pool.map(audit, PAPERS))
    path = Path(__file__).with_name("official-checks.json")
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for paper, result in results.items():
        print(paper, "complete", result["complete"])
        for item in result["items"]:
            if item["status"] != "pass":
                print(f"  {item['key']} ({item['status']}, required={item['required']}): {item['detail']}")
    if not all(result["complete"] for result in results.values()):
        raise SystemExit(1)
