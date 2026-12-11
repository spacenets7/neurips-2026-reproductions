"""The claim list: every paper on the papers Space, with its one claim.

The papers Space keeps one JSON file per paper in three places:
    tasks.json            a few hand-written papers
    data/p/<id>.json      papers with a reviewed figure or table
    data/x/p/<id>.json    add-on papers from the claim atlas
Together these are the 2,075 papers on the claim list. The list of IDs is read from the Space's file
listing (one API call) and refreshed every REFRESH_S seconds; a paper's details are fetched on demand.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time

from huggingface_hub import HfApi, hf_hub_download

logger = logging.getLogger("submission.claims")

PAPERS_SPACE = "Neurips-2026-MLIntern-Repro/papers"
REFRESH_S = 3600
ARXIV_RE = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?![\d])")

_lock = threading.Lock()
_paths: dict[str, str] = {}  # arxiv id -> file in the papers Space ("tasks.json" for hand-written ones)
_tasks: dict[str, dict] = {}
_details: dict[str, dict] = {}
_loaded_at = 0.0


def _load() -> None:
    global _loaded_at
    api = HfApi(token=False)
    files = api.list_repo_files(PAPERS_SPACE, repo_type="space")
    paths = {}
    for f in files:
        m = re.fullmatch(r"data/(?:x/)?p/([^/]+)\.json", f)
        if m:
            paths[m.group(1)] = f
    tasks = {}
    if "tasks.json" in files:
        p = hf_hub_download(PAPERS_SPACE, "tasks.json", repo_type="space", token=False)
        for e in json.load(open(p, encoding="utf-8")):
            if e.get("id"):
                tasks[e["id"]] = e
                paths[e["id"]] = "tasks.json"
    with _lock:
        _paths.clear()
        _paths.update(paths)
        _tasks.clear()
        _tasks.update(tasks)
        _loaded_at = time.time()
    logger.info("Claim list loaded: %d papers", len(paths))


def ensure_loaded() -> None:
    if not _paths or time.time() - _loaded_at > REFRESH_S:
        try:
            _load()
        except Exception as e:  # noqa: BLE001
            if not _paths:
                raise
            logger.warning("Could not refresh the claim list, keeping the old one: %s", e)


def count() -> int:
    ensure_loaded()
    return len(_paths)


def normalize(arxiv_id: str) -> str:
    """'https://arxiv.org/abs/2601.20251v2' -> '2601.20251'. Returns '' if there is no arXiv ID in the text."""
    m = ARXIV_RE.search(str(arxiv_id or ""))
    return m.group(1) if m else ""


def on_list(arxiv_id: str) -> bool:
    ensure_loaded()
    return normalize(arxiv_id) in _paths


def get(arxiv_id: str) -> dict | None:
    """Title, authors, claim and source for a paper on the list, or None."""
    aid = normalize(arxiv_id)
    ensure_loaded()
    if aid not in _paths:
        return None
    if aid in _details:
        return _details[aid]
    path = _paths[aid]
    if path == "tasks.json":
        e = _tasks[aid]
    else:
        p = hf_hub_download(PAPERS_SPACE, path, repo_type="space", token=False)
        e = json.load(open(p, encoding="utf-8"))
    d = {
        "arxiv_id": aid,
        "title": e.get("title", ""),
        "authors": e.get("authors", ""),
        "claim": e.get("claim", ""),
        "source": e.get("source", ""),
        "url": f"{'https://huggingface.co/spaces/' + PAPERS_SPACE}#{aid}",
    }
    _details[aid] = d
    return d


def find_in_text(text: str) -> list[str]:
    """arXiv IDs in the text that are on the claim list, in order of first appearance."""
    ensure_loaded()
    seen = []
    for m in ARXIV_RE.finditer(text or ""):
        aid = m.group(1)
        if aid in _paths and aid not in seen:
            seen.append(aid)
    return seen
