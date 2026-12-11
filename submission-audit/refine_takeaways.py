"""Apply the participant-approved factual wording edits and sync the submission copy."""

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from update_reproduction_spaces import read_hub, update_inventory


EDITS = {
    "2605.01136": (
        ("On the one-layer SBM setup,", "In the fresh-graph follow-up for one-layer SBM,"),
    ),
    "2603.16849": (
        ("I would test the sampler on simple rotated pairs first to see if it breaks rotational invariance",
         "I would test whether the kernel estimate changes when I rotate simple query pairs"),
    ),
    "2610.03939": (
        ("on quiet Linux with the same code.", "on quiet Linux using the same pinned source."),
        ("That swing showed how easily host conditions can inflate a headline number far above the paper's 12.82× Intel and 8.38× Arm figures.",
         "That swing showed how much a headline speedup can vary across setups. The Linux result was closer to the paper's 12.82× Intel and 8.38× Arm figures."),
    ),
    "2510.26401": (
        ("Anytime outliers can enter the dataset, R-MOGP is the clear choice:",
         "For the outlier scenarios we tested, R-MOGP was the clear choice:"),
        ("it dropped outlier RMSE", "it dropped mean outlier RMSE"),
        ("a 0.122 vs. 0.132 split looks ambiguous next to the reported 0.12.",
         "mean RMSEs of 0.122 and 0.132 across those ten splits were hard to interpret next to the paper's 0.12 for both."),
        ("where the 90% gap interval actually clears the bound (±0.01)",
         "where the entire 90% confidence interval for the paired gap falls within the ±0.01 margin"),
    ),
    "2605.15470": (
        ("assigned later observations to prior weeks", "assigned overlapping observations to prior weeks"),
        ("collapse an entire year down to one start date",
         "leave a year-long evaluation with just one start date at its shortest leads"),
    ),
}

README = "README.md"
MANIFEST = "SHA256SUMS.txt"
SECTION = re.compile(r"^## Participant takeaway[^\n]*\n\n(.*?)(?=^## |^\[Agent trace dataset\]|\Z)", re.M | re.S)
STAGE = Path(__file__).resolve().parent


def edit(text, edits):
    for old, new in edits:
        if text.count(old) == 1:
            text = text.replace(old, new, 1)
        elif text.count(new) != 1:
            raise ValueError(f"Unexpected takeaway wording around {old!r}")
    return text


def stage(paper):
    repo = f"spacenets/{paper}"
    head = HfApi(token=False).space_info(repo)
    if head.private:
        raise RuntimeError(f"{repo} is private")
    paths = {item.rfilename for item in head.siblings}
    original = read_hub(repo, head.sha, README)
    text = original.decode("utf-8")
    section = SECTION.search(text)
    old_section = section.group(1)
    new_section = edit(old_section, EDITS[paper])
    updated = (text[:section.start(1)] + new_section + text[section.end(1):]).encode("utf-8")
    changes = {README: updated}
    if MANIFEST in paths:
        changes[MANIFEST] = update_inventory(read_hub(repo, head.sha, MANIFEST), {README: original}, changes)
    return repo, head.sha, changes if updated != original else {}, old_section.strip(), new_section.strip()


def publish(staged):
    repo, parent, files, _, _ = staged
    revision = parent
    if files:
        info = HfApi().create_commit(
            repo, repo_type="space", parent_commit=parent,
            operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=data) for name, data in files.items()],
            commit_message="Clarify the scope of the participant takeaway",
        )
        revision = info.oid
    live = HfApi(token=False).space_info(repo)
    if live.private or live.sha != revision or any(read_hub(repo, revision, name) != data for name, data in files.items()):
        raise RuntimeError(f"Public revision could not be verified for {repo}")
    print(f"Verified {repo} at {revision}", flush=True)


def handoff_copy(stages):
    path = STAGE / "form-handoff.txt"
    handoff = path.read_text(encoding="utf-8")
    for (paper, edits), (_, _, _, _, updated) in zip(EDITS.items(), stages, strict=True):
        pattern = rf"(\({re.escape(paper)}\)\nSpace:.*?\nParticipant takeaway\n)([^\n]+)"
        match = re.search(pattern, handoff, re.S)
        old_form_copy = match.group(2)
        revised = edit(old_form_copy, edits)
        if paper == "2605.01136":
            updated = updated.split("### What I learned\n\n", 1)[1].split("\n\n### ", 1)[0]
        if revised != updated:
            raise ValueError(f"Submission wording differs from Space for {paper}")
        handoff = handoff[:match.start(2)] + revised + handoff[match.end(2):]
    return path, handoff


def main():
    if HfApi().whoami()["name"] != "spacenets":
        raise RuntimeError("Expected to publish as spacenets")
    with ThreadPoolExecutor(max_workers=5) as pool:
        stages = list(pool.map(stage, EDITS))
        path, handoff = handoff_copy(stages)
        list(pool.map(publish, stages))
    path.write_text(handoff, encoding="utf-8", newline="\n")
    if path.read_text(encoding="utf-8") != handoff:
        raise RuntimeError("Could not verify the updated handoff")
    print("Verified matching takeaways in the submission handoff.")


if __name__ == "__main__":
    main()
