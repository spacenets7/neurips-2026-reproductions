"""Publish the conversation from the native Lor export to the two existing trace datasets."""

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from checks import EMAIL_RE, HOME_RE, SECRET_RES
from update_reproduction_spaces import update_inventory

TITLE = "Running NeurIPS reproduction follow-ups"
PAPERS = {
    "2605.01136": "Spectral graph sparsification · Figure 2",
    "2610.03939": "TreeWalker · Table 10",
}
ROLE = re.compile(r"^\*\*(User|Assistant):\*\*\n\n", re.M)
WINDOWS_HOME = re.compile(r"[A-Z]:[\\/]Users[\\/][^\\/\s]+", re.I)


class _PrivacyPatterns:
    PRIVATE_BLOCK = re.compile(r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----")
    SECRET_PATTERNS = [
        (re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[REDACTED_HF_TOKEN]"),
        (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{16,}\b"), "[REDACTED_GH_TOKEN]"),
        (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
        (re.compile(r"(?i)(token|password|secret|api_key|copernicus[a-z0-9_]*)\s*[:=]\s*['\"]?[^\s'\",;]+"), r"\1=[REDACTED]"),
    ]
    _user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    PATH_PATTERNS = [
        (re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+"), r"<HOME>"),
        (re.compile(r"[A-Za-z]:/Users/[^/\s\"']+"), r"<HOME>"),
        (re.compile(r"/home/[^/\s\"']+"), r"<HOME>"),
        (re.compile(r"/Users/[^/\s\"']+"), r"<HOME>"),
        *(([(re.compile(rf"(?i)\b{re.escape(_user)}\b"), "<USER>")] if _user else [])),
    ]
    ASSIGNED_SECRET = re.compile(
        r"""(?ix)(\b(?:token|password|passwd|api[_-]?key|access[_-]?key|client[_-]?secret|credential|secret)
        \s*["']?\s*[:=]\s*["']?)([A-Za-z0-9_+./=-]{8,})(?=[\s"',;\x60]|$)"""
    )
    SIGNED_QUERY = re.compile(r"(?i)([?&](?:token|sig|signature|key|X-Amz-[\w-]+)=)[^&\s\"'<>]+")
    OWNER = re.compile(rf"(?i)\b{re.escape(_user)}\b") if _user else re.compile(r"(?!x)x")
    JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
    KEY = re.compile(r"(?i)\b(?:github_pat_|AKIA|ASIA|hf_|lor_|xox[baprs]-)[A-Za-z0-9_-]{18,}\b")
    CLOUD_ID = re.compile(r"(?i)\b(?:vm|task|artifact|container|workspace|usr|account|org|project|sess|job)-[a-z0-9][a-z0-9-]{9,}\b")
    CREDIT = re.compile(r"\$(?:93\.70|92\.45)(?!\d)")


privacy = _PrivacyPatterns()
HERE = Path(__file__).resolve().parent


def digest(data):
    return sha256(data).hexdigest()


def load_conversation(archive):
    with ZipFile(archive) as export:
        if export.testzip() is not None or export.namelist().count("transcript.md") != 1:
            raise ValueError("The Lor ZIP has no unique, intact transcript")
        native_bytes = export.read("transcript.md")
    native = native_bytes.decode("utf-8")
    text, boundary, _ = native.partition("\n## Artifacts\n")
    if not boundary or not text.startswith(f"# {TITLE}\n"):
        raise ValueError("This export does not contain the expected Lor conversation")
    if not all(paper in text for paper in PAPERS):
        raise ValueError("The Lor conversation misses one of the requested reproductions")

    # The native export contains the visible messages and an attachment index. Publish the messages.
    # Apply the existing redaction patterns before publishing, then independently screen the output.
    scrubbed = privacy.PRIVATE_BLOCK.sub("<PRIVATE_KEY>", text)
    for pattern, replacement in [*privacy.SECRET_PATTERNS[:-1], *privacy.PATH_PATTERNS]:
        scrubbed = pattern.sub(replacement, scrubbed)
    scrubbed = privacy.ASSIGNED_SECRET.sub(r"\1<REDACTED>", scrubbed)
    scrubbed = privacy.SIGNED_QUERY.sub(r"\1<REDACTED>", scrubbed)
    for pattern, replacement in (
        (privacy.OWNER, "<USER>"), (privacy.JWT, "<TOKEN>"), (privacy.KEY, "<KEY>"),
        (privacy.CLOUD_ID, "<CLOUD_ID>"), (privacy.CREDIT, "<CREDIT_BALANCE>"),
    ):
        scrubbed = pattern.sub(replacement, scrubbed)
    if any(pattern.search(scrubbed) for pattern in [EMAIL_RE, HOME_RE, WINDOWS_HOME, *(p for _, p in SECRET_RES)]):
        raise ValueError("Private information needs another review before publication")

    original_roles = list(ROLE.finditer(text))
    roles = list(ROLE.finditer(scrubbed))
    counts = Counter(match.group(1).lower() for match in roles)
    if counts != {"user": 5, "assistant": 64} or [m.group(1) for m in roles] != [m.group(1) for m in original_roles]:
        raise ValueError("Missing or rearranged conversation messages")
    markdown = (scrubbed.rstrip() + "\n").encode("utf-8")
    messages = [
        {
            "type": "message",
            "message": {
                "role": match.group(1).lower(),
                "content": scrubbed[match.end():roles[i + 1].start() if i + 1 < len(roles) else len(scrubbed)].rstrip("\n"),
            },
        }
        for i, match in enumerate(roles)
    ]
    session = {"type": "session", "harness": "lor", "id": "lor-followup-" + digest(markdown)[:16], "name": TITLE}
    if not all(row["message"]["content"].strip() for row in messages):
        raise ValueError("The exported message sequence contains an empty message")
    trace = ("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in [session, *messages])).encode("utf-8")
    verification = {
        "source": "Lor native conversation ZIP, transcript.md",
        "source_transcript_sha256": digest(native_bytes),
        "published_transcript_sha256": digest(markdown),
        "trace_sha256": digest(trace),
        "events": len(messages) + 1,
        "messages": len(messages),
        "roles": counts,
        "export_includes_structured_tool_events": False,
        "conversation_text_changed_by_privacy_scan": scrubbed != text,
    }
    return {
        "transcript.md": markdown,
        "trace.jsonl": trace,
        "verification.json": (json.dumps(verification, indent=2) + "\n").encode("utf-8"),
    }


def read(repo, kind, rev, name):
    return Path(hf_hub_download(repo, name, repo_type=kind, revision=rev, token=False)).read_bytes()


def publish(repo, kind, head, files, message):
    public = HfApi(token=False)
    info = public.repo_info(repo, repo_type=kind, revision=head)
    existing = {item.rfilename for item in info.siblings}
    changes = {name: data for name, data in files.items() if name not in existing or read(repo, kind, head, name) != data}
    revision = head
    if changes:
        result = HfApi().create_commit(
            repo, repo_type=kind, parent_commit=head, commit_message=message,
            operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=data) for name, data in changes.items()],
        )
        revision = result.oid
    live = public.repo_info(repo, repo_type=kind)
    if live.private or live.sha != revision or any(read(repo, kind, revision, name) != data for name, data in files.items()):
        raise RuntimeError(f"Unable to verify public files for {repo}")
    return live


def publish_for_paper(paper, trace_files):
    public = HfApi(token=False)
    space_repo = f"spacenets/{paper}"
    trace_repo = space_repo + "-repro-trace"
    card = f"""---
pretty_name: {PAPERS[paper]} Lor follow-up trace
tags:
  - format:agent-traces
  - agent-trace
  - lor
  - neurips-2026-repro
---

# {PAPERS[paper]} Lor follow-up trace

This dataset contains the native Lor conversation export for the five-paper follow-up campaign.
The conversation covers this paper's follow-up experiment along with the other four papers.
The [reproduction Space](https://huggingface.co/spaces/{space_repo}) contains the original and follow-up evidence.

- [transcript.md](transcript.md) contains all 69 exported messages in order. The attachment index was omitted.
- [trace.jsonl](trace.jsonl) contains the same 69 messages in Session Trace Simple Format with one session header.
- [verification.json](verification.json) records the source and published transcript checksums and the message counts.

The native Lor ZIP supplied the user and assistant messages. The export lacked structured tool-call and tool-result records.
The [follow-up evidence](https://github.com/spacenets7/neurips-2026-reproductions/tree/main/followup/{paper}) carries the experiment code and logs.
"""
    head = public.dataset_info(trace_repo)
    if head.private:
        raise RuntimeError(f"Trace dataset is not public: {trace_repo}")
    old_files = {item.rfilename for item in head.siblings}
    if old_files - {".gitattributes", "README.md", "trace.jsonl", "transcript.md", "verification.json"}:
        raise RuntimeError(f"Unexpected files in {trace_repo}")
    trace = publish(
        trace_repo, "dataset", head.sha, dict(trace_files, **{"README.md": card.encode("utf-8")}),
        "Publish the original Lor follow-up conversation",
    )
    if "lor" not in trace.tags:
        raise RuntimeError(f"The Hub did not register the Lor tag for {trace_repo}")

    head = public.space_info(space_repo)
    readme = read(space_repo, "space", head.sha, "README.md")
    text = readme.decode("utf-8")
    link = f"https://huggingface.co/datasets/{trace_repo}"
    original_label = f"[Agent trace dataset]({link})"
    current_label = f"[Lor follow-up trace]({link})"
    if text.count(original_label) == 1:
        target = text.index(original_label)
        start = text.rfind("\n", 0, target) + 1
        note = "The Lor trace records the five-paper follow-up campaign and includes this paper’s follow-up run.\n\n"
        text = (text[:start] + note + text[start:]).replace(original_label, current_label, 1)
    if text.count(current_label) != 1:
        raise RuntimeError(f"Could not find a unique trace link in {space_repo}")
    changes = {"README.md": text.encode("utf-8")}
    if "SHA256SUMS.txt" in {item.rfilename for item in head.siblings}:
        manifest = read(space_repo, "space", head.sha, "SHA256SUMS.txt")
        changes["SHA256SUMS.txt"] = update_inventory(manifest, {"README.md": readme}, changes)
    space = publish(space_repo, "space", head.sha, changes, "Identify the published Lor follow-up trace")
    print(f"Verified {trace_repo} at {trace.sha} and {space_repo} at {space.sha}.", flush=True)
    return paper


def update_handoff():
    path = HERE / "form-handoff.txt"
    text = path.read_text(encoding="utf-8")
    for paper in PAPERS:
        pattern = rf"(\({re.escape(paper)}\)\nSpace:[^\n]+\nVerdict:[^\n]+\nVerdict reason:[^\n]+\n)Agent:[^\n]+"
        text, count = re.subn(pattern, lambda m: m[1] + "Agent: Lor", text)
        if count != 1:
            raise RuntimeError(f"Missing form handoff entry for {paper}")
    if text.count("\nAgent: Lor\n") != 5:
        raise RuntimeError("The handoff does not list five Lor entries")
    path.write_text(text, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    files = load_conversation(args.export)
    print(files["verification.json"].decode("utf-8"), flush=True)
    if args.publish:
        if HfApi().whoami()["name"] != "spacenets":
            raise RuntimeError("Expected to publish as spacenets")
        with ThreadPoolExecutor(max_workers=2) as pool:
            completed = set(pool.map(lambda paper: publish_for_paper(paper, files), PAPERS))
        if completed != PAPERS.keys():
            raise RuntimeError("The pending trace replacements did not all complete")
        update_handoff()
        print("Verified that the form handoff now lists Lor for all five papers.")


if __name__ == "__main__":
    main()
