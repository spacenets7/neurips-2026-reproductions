"""Checks a participant's Space against the hackathon's submission rules and builds the checklist.

Everything is read anonymously (token=False), so "public" means what a judge or another participant can see.
Space content is untrusted: it is only read as text and searched with regular expressions, never executed.

The rules come from the org card ("What to submit"): one public Space per paper, containing the code, the exact
environment, the results (paper's number and yours), the logs of every run, the verdict with a reason, and the agent
trace in a Hub dataset. A falsified verdict also needs a script that shows the problem and what kind of problem it is.

The "strongly recommended" items (a machine-readable results file, an exact environment, a raw trace in the Session
Traces Format, and the RL environment extras) are advice only: they never make a submission incomplete.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath

from huggingface_hub import HfApi, constants, get_session
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, HFValidationError, RepositoryNotFoundError

import claims

logger = logging.getLogger("submission.checks")

PASS, WARN, FAIL, INFO = "pass", "warn", "fail", "info"
VERDICTS = ["verified", "falsified", "inconclusive"]

CODE_EXT = {".py", ".sh", ".ipynb", ".jl", ".r", ".cpp", ".cu", ".rs", ".js", ".ts"}
ENV_FILES = {"requirements.txt", "uv.lock", "pyproject.toml", "dockerfile", "environment.yml", "environment.yaml",
             "pipfile.lock", "poetry.lock", "conda-lock.yml", "pixi.lock", "requirements.lock", "setup.py"}
LOCK_FILES = {"uv.lock", "pipfile.lock", "poetry.lock", "conda-lock.yml", "pixi.lock", "requirements.lock"}
TEXT_EXT = {".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".log", ".csv", ".tsv", ".ipynb",
            ".cfg", ".ini", ".html", ".js", ".ts", ".out", ".err", ""}
RESULT_EXT = {".json", ".jsonl", ".csv", ".tsv", ".parquet", ".npz", ".pkl"}
MAX_TEXT_FILE = 1_000_000      # bytes; bigger text files are not scanned
MAX_TEXT_TOTAL = 12_000_000    # bytes scanned per Space
MAX_TEXT_FILES = 400

SECRET_RES = [
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{34,}\b")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{30,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("W&B key", re.compile(r"(?i)wandb[_-]?api[_-]?key\W{1,4}[0-9a-f]{40}\b")),
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
EMAIL_OK = re.compile(r"(?i)@(?:example\.(?:com|org)|users\.noreply\.github\.com|noreply\.|anthropic\.com$)|^noreply@|^no-reply@")
HOME_RE = re.compile(r"(?:/Users|/home)/([A-Za-z0-9._-]{2,})/")
HOME_OK = {"runner", "user", "ubuntu", "app", "root", "jovyan", "vscode", "codespace", "me", "username", "you"}
DATASET_LINK_RE = re.compile(r"huggingface\.co/datasets/([A-Za-z0-9][\w.-]*/[\w.-]+)")

# Machine-readable results: results.json (or *_results.json) or the draft spec's submission.yaml.
RESULTS_FILE_RE = re.compile(r"(^|/)([\w.-]*results|submission)\.(json|ya?ml)$")
RESULTS_TEMPLATE = ('`{"claim_id": "<arXiv ID>/table-2", "reported": 94.1, "measured": 93.8, '
                    '"tolerance": 0.5, "entrypoint": "run.sh", "hardware": "1x A100", "runtime_min": 40}`')
# A key counts when it contains one of these words, so `paper_accuracy` or `reproduced_mean` match too.
REPORTED_WORDS = ("reported", "paper", "claimed", "expected", "target")
MEASURED_WORDS = ("measured", "reproduc", "ours", "observed", "replicat", "independent")

# Agent traces. TRACE_HEAD bytes of the first trace file are enough to tell the harness and see tool calls.
TRACE_HEAD = 300_000
TRACE_EXT = (".jsonl", ".json")
TRACE_SIGNS = [  # (agent, pattern), first match wins
    ("ML Intern", re.compile(r'"harness"\s*:\s*"(chat-ui|ml-intern)|"mlAssistant"\s*:\s*true|"agent_mode"\s*:\s*"ML Intern"')),
    ("Lor", re.compile(r"You are Lor\b|\"event_id\".{0,200}\"notification\"", re.S)),
    ("Claude Code", re.compile(r'"sessionId".{0,400}("queue-operation"|"permission-mode"|"parentUuid"|"toolu_|claude_code_session)', re.S)),
    ("Codex", re.compile(r'"type"\s*:\s*"(session_meta|response_item|turn_context)"|"agent\\?"\s*:\s*\\?"Codex')),
    ("Antigravity", re.compile(r'PLANNER_RESPONSE|"harness"\s*:\s*"antigravity')),
    ("Cursor", re.compile(r"model selected dynamically")),
    ("ML Intern", re.compile(r'"time"\s*:.{0,80}"role"\s*:.{0,80}"blocks"\s*:', re.S)),
]
TOOL_CALL_RE = re.compile(r'"(tool_use|tool_use_id|tool_call|tool_calls|tool_call_id|tool_name|tool_result|function_call|'
                          r'function_call_output|toolCall|toolCalls|toolCallId|toolUseID|toolUseId)"'
                          r'|"type"\s*:\s*"(tool_use|tool_result|function_call)"')
SUMMARY_RE = re.compile(r'"(summary|detail|editorial|reconstructed)"\s*:')
# Exports that keep the tool-call events but drop what went in and came out (not replayable).
OMITTED_RE = re.compile(r"(?i)payload omitted|omitted from the public export|metadata_only|\"reconstructed\"\s*:\s*true"
                        r"|editorial annotation|\"verboseOutputs\"\s*:\s*\"condensed")
EXPORT_HINT = {
    "ML Intern": "use the *Publish Trace* button",
    "Claude Code": "upload the session file from `~/.claude/projects/<project>/<session-id>.jsonl`",
    "Codex": "upload the rollout file from `~/.codex/sessions/<yyyy>/<mm>/<dd>/rollout-*.jsonl`",
    "Lor": "export the session from Lor and upload the event file as is",
}
TRACES_DOCS = "https://huggingface.co/docs/hub/session-traces-format"

# RL environment entries (dataset in Harbor or OpenEnv format, plus a trained model).
MODEL_LINK_RE = re.compile(r"huggingface\.co/(?!datasets/|spaces/)([A-Za-z0-9][\w.-]*/[\w.-]+)")


@dataclass
class Item:
    key: str
    label: str
    status: str
    detail: str
    required: bool = True


@dataclass
class Snapshot:
    space_id: str
    exists: bool = False
    public: bool = False
    error: str = ""
    sha: str = ""
    sdk: str = ""
    author: str = ""
    last_modified: str = ""
    files: dict = field(default_factory=dict)   # path -> size in bytes
    texts: dict = field(default_factory=dict)   # path -> text (scanned subset)
    readme: str = ""
    commit_authors: list = field(default_factory=list)


# ------------------------------------------------------------------ parsing
def parse_space_id(text: str) -> str:
    """Accepts 'user/name', 'https://huggingface.co/spaces/user/name[/...]' or 'https://user-name.hf.space'."""
    s = str(text or "").strip().strip("/")
    m = re.search(r"huggingface\.co/spaces/([A-Za-z0-9][\w.-]*/[\w.-]+)", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", s):
        return s
    return ""


def parse_dataset_ref(text: str) -> tuple[str, str]:
    """A Hub dataset reference -> (repo_id, path inside it or ''). Accepts URLs to the repo, a folder or a file."""
    s = str(text or "").strip()
    m = re.search(r"huggingface\.co/datasets/([A-Za-z0-9][\w.-]*/[\w.-]+)(?:/(?:blob|resolve|tree)/[^/]+/(.+))?", s)
    if m:
        return m.group(1), (m.group(2) or "").split("?")[0].strip("/")
    m = re.fullmatch(r"(?:datasets/)?([A-Za-z0-9][\w.-]*/[\w.-]+)", s)
    if m:
        return m.group(1), ""
    return "", ""


def _ext(path: str) -> str:
    return PurePosixPath(path.lower()).suffix


def _name(path: str) -> str:
    return PurePosixPath(path.lower()).name


# ------------------------------------------------------------------ fetching
def _fetch_text(space_id: str, sha: str, path: str) -> str:
    url = f"{constants.ENDPOINT}/spaces/{space_id}/resolve/{sha}/{path}"
    r = get_session().get(url, timeout=20)
    r.raise_for_status()
    return r.content[:MAX_TEXT_FILE].decode("utf-8", errors="replace")


def inspect_space(space_id: str) -> Snapshot:
    snap = Snapshot(space_id=space_id)
    api = HfApi(token=False)
    try:
        info = api.space_info(space_id, files_metadata=True)
    except (RepositoryNotFoundError, GatedRepoError):
        snap.error = "not found, or not public"
        return snap
    except HfHubHTTPError as e:
        snap.error = f"the Hub returned an error ({getattr(e.response, 'status_code', '?')})"
        return snap
    snap.exists = True
    snap.public = not info.private
    snap.sha = info.sha or ""
    snap.sdk = info.sdk or ""
    snap.author = info.author or space_id.split("/")[0]
    snap.last_modified = info.last_modified.isoformat() if info.last_modified else ""
    snap.files = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    try:
        snap.commit_authors = sorted({a for c in api.list_repo_commits(space_id, repo_type="space") for a in (c.authors or [])})
    except Exception as e:  # noqa: BLE001
        logger.info("Could not list commits of %s: %s", space_id, e)

    # Text files to scan: README first, then small text files, within the size budgets.
    candidates = sorted(
        (p for p, size in snap.files.items() if _ext(p) in TEXT_EXT and 0 < size <= MAX_TEXT_FILE and not p.startswith(".")),
        key=lambda p: (p.lower() != "readme.md", snap.files[p]),
    )
    chosen, total = [], 0
    for p in candidates:
        if len(chosen) >= MAX_TEXT_FILES or total + snap.files[p] > MAX_TEXT_TOTAL:
            continue
        chosen.append(p)
        total += snap.files[p]

    def get(p):
        try:
            return p, _fetch_text(space_id, snap.sha, p)
        except Exception as e:  # noqa: BLE001
            logger.info("Could not read %s/%s: %s", space_id, p, e)
            return p, None

    with ThreadPoolExecutor(8) as ex:
        for p, text in ex.map(get, chosen):
            if text is not None:
                snap.texts[p] = text
    snap.readme = next((t for p, t in snap.texts.items() if p.lower() == "readme.md"), "")
    return snap


def dataset_status(repo_id: str, path: str = "") -> tuple[bool, str, list[str]]:
    """(ok, message, files) for a public Hub dataset, optionally a file or folder inside it."""
    api = HfApi(token=False)
    try:
        info = api.dataset_info(repo_id)
    except (RepositoryNotFoundError, GatedRepoError, HFValidationError):
        return False, f"dataset {repo_id} was not found or is not public", []
    except HfHubHTTPError as e:
        return False, f"the Hub returned an error for {repo_id} ({getattr(e.response, 'status_code', '?')})", []
    if info.private:
        return False, f"dataset {repo_id} is private", []
    try:
        files = api.list_repo_files(repo_id, repo_type="dataset")
    except Exception:  # noqa: BLE001
        files = [s.rfilename for s in (info.siblings or [])]
    files = [f for f in files if f != ".gitattributes"]
    if path:
        inside = [f for f in files if f == path or f.startswith(path.rstrip("/") + "/")]
        if not inside:
            return False, f"{path} was not found in dataset {repo_id}", files
        return True, f"{repo_id}/{path}", inside
    if not files:
        return False, f"dataset {repo_id} is empty", files
    return True, repo_id, files


def _dataset_tags(repo_id: str) -> list[str]:
    try:
        return list(HfApi(token=False).dataset_info(repo_id).tags or [])
    except Exception:  # noqa: BLE001
        return []


def _fetch_dataset_head(repo_id: str, path: str, n: int = TRACE_HEAD) -> str:
    url = f"{constants.ENDPOINT}/datasets/{repo_id}/resolve/main/{path}"
    r = get_session().get(url, headers={"Range": f"bytes=0-{n - 1}"}, timeout=20)
    r.raise_for_status()
    return r.content[:n].decode("utf-8", errors="replace")


# ------------------------------------------------------------------ checklist
def _list(paths, n=4) -> str:
    paths = list(paths)
    shown = ", ".join(f"`{p}`" for p in paths[:n])
    return shown + (f" and {len(paths) - n} more" if len(paths) > n else "")


def _check_code(snap: Snapshot) -> Item:
    code = [p for p in snap.files if _ext(p) in CODE_EXT]
    experiment = [p for p in code if _name(p) != "app.py"]
    label = "Code: one script that runs the experiment from start to finish"
    if experiment:
        named = [p for p in experiment if re.match(r"(run|main|reproduce|repro|train|eval|experiment)", _name(p))]
        return Item("code", label, PASS, f"found {_list(named or experiment)}")
    if code:
        return Item("code", label, WARN, "only `app.py` was found. Add the script that runs your experiment, "
                    "not just the app")
    return Item("code", label, FAIL, "no code files found (.py, .sh, .ipynb, ...)")


def _check_env(snap: Snapshot) -> Item:
    label = "Environment: the exact software versions you used"
    found = [p for p in snap.files if _name(p) in ENV_FILES]
    if not found:
        return Item("environment", label, FAIL, "add `requirements.txt` with pinned versions, `uv.lock`, or a `Dockerfile`")
    if any(_name(p) in LOCK_FILES or _name(p) == "dockerfile" for p in found):
        return Item("environment", label, PASS, f"found {_list(found)}")
    reqs = [p for p in found if _name(p) == "requirements.txt" and p in snap.texts]
    if reqs:
        lines = [ln.split("#")[0].strip() for p in reqs for ln in snap.texts[p].splitlines()]
        lines = [ln for ln in lines if ln and not ln.startswith(("-", "--"))]
        pinned = [ln for ln in lines if "==" in ln or " @ " in ln or "@git+" in ln.replace(" ", "")]
        if lines and len(pinned) < len(lines):
            return Item("environment", label, WARN, f"found {_list(found)}, but {len(lines) - len(pinned)} of "
                        f"{len(lines)} packages have no exact version. Pin them (`pip freeze`) so the run can be repeated")
    return Item("environment", label, PASS, f"found {_list(found)}")


def _check_results(snap: Snapshot) -> Item:
    label = "Results: the number the paper reports and the number you got"
    files = [p for p in snap.files if _ext(p) in RESULT_EXT and ("result" in p.lower() or p.lower().startswith(("results/", "outputs/")))]
    table = re.search(r"^\s*\|.*\|\s*$\n^\s*\|\s*:?-{3,}", snap.readme, re.M)
    if table:
        extra = f" and {_list(files, 3)}" if files else ""
        return Item("results", label, PASS, "a results table in the README" + extra)
    if files:
        return Item("results", label, WARN, f"found {_list(files, 3)}, but no results table in the README. Put the "
                    "paper's number next to yours in a README table so readers can compare them")
    return Item("results", label, FAIL, "no results table in the README and no results file. Put the paper's number "
                "next to yours in a README table")


def _check_logs(snap: Snapshot) -> tuple[Item, list[str]]:
    label = "Logs: the full output of every run, including failed ones"
    logs = [p for p in snap.files if _ext(p) in {".log", ".out", ".err"}
            or re.search(r"(^|/)logs?/", p.lower()) or re.search(r"(^|/)[^/]*log[^/]*\.(txt|jsonl)$", p.lower())]
    linked = []
    for rid in dict.fromkeys(DATASET_LINK_RE.findall(snap.readme)):
        ok, _, files = dataset_status(rid)
        if ok:
            linked.append(rid)
            if any(_ext(f) in {".log", ".out", ".err"} or re.search(r"(^|/)logs?/", f.lower()) for f in files):
                logs.append(f"datasets/{rid}")
        if len(linked) >= 6:
            break
    if logs:
        return Item("logs", label, PASS, f"found {_list(logs)}"), linked
    if linked:
        return Item("logs", label, WARN, f"no log files in the Space; the README links {_list(linked, 3)}, but no `.log` "
                    "files or `logs/` folder were found there either"), linked
    return Item("logs", label, FAIL, "no `.log` files or `logs/` folder found, in the Space or in a dataset linked "
                "from its README"), linked


def _check_verdict(snap: Snapshot, verdict: str, reason: str) -> Item:
    label = "Verdict: verified, falsified or inconclusive, with a short reason"
    v = str(verdict or "").strip().lower()
    if v not in VERDICTS:
        return Item("verdict", label, FAIL, "choose a verdict in the form")
    if len(str(reason or "").strip()) < 20:
        return Item("verdict", label, FAIL, "explain the main takeaway from this reproduction in your own words (a few sentences)")
    words = {w for w in VERDICTS if re.search(rf"\b{w}\b", snap.readme, re.I)}
    if v in words:
        return Item("verdict", label, PASS, f"**{v}**, also stated in the README")
    if words:
        return Item("verdict", label, WARN, f"the form says **{v}**, but the README only mentions {', '.join(sorted(words))}. "
                    "Make them match")
    return Item("verdict", label, WARN, f"**{v}** in the form; also state it in the README so readers see it")


def _check_trace(trace: str) -> Item:
    label = "Agent trace: the log of your agent session, in a public Hub dataset"
    rid, path = parse_dataset_ref(trace)
    if not rid:
        return Item("agent_trace", label, FAIL, "give the link to the Hub dataset with your agent trace "
                    "(ML Intern: use the *Publish Trace* button)")
    ok, msg, files = dataset_status(rid, path)
    if ok:
        return Item("agent_trace", label, PASS, f"`{msg}` ({len(files)} file{'s' if len(files) != 1 else ''})")
    return Item("agent_trace", label, FAIL, msg)


def _check_falsification(snap: Snapshot, verdict: str, script: str, kind: str) -> Item | None:
    if str(verdict or "").strip().lower() != "falsified":
        return None
    label = "Falsification proof: a script that shows the problem, and what kind of problem it is"
    script = str(script or "").strip().lstrip("/")
    if not script:
        return Item("falsification", label, FAIL, "give the path of the script in your Space that shows the problem")
    if script not in snap.files:
        return Item("falsification", label, FAIL, f"`{script}` is not in the Space")
    if not str(kind or "").strip():
        return Item("falsification", label, FAIL, "say what kind of problem it is")
    return Item("falsification", label, PASS, f"`{script}` ({kind})")


def _check_secrets(snap: Snapshot) -> list[Item]:
    secrets, emails, homes = {}, {}, {}
    for p, text in snap.texts.items():
        for name, rx in SECRET_RES:
            if rx.search(text):
                secrets.setdefault(name, []).append(p)
        for e in set(EMAIL_RE.findall(text)):
            if not EMAIL_OK.search(e) and not re.search(r"\.(png|jpe?g|gif|svg|webp)$", e, re.I):
                emails.setdefault(e.lower(), []).append(p)
        for h in set(HOME_RE.findall(text)):
            if h.lower() not in HOME_OK:
                homes.setdefault(h, []).append(p)
    items = []
    scanned = f"{len(snap.texts)} text file{'s' if len(snap.texts) != 1 else ''} scanned"
    if secrets:
        where = "; ".join(f"{k} in {_list(v, 2)}" for k, v in secrets.items())
        items.append(Item("secrets", "No keys or tokens in the Space", FAIL,
                          f"{where}. **Revoke these keys now**, then remove them from the files and from the Space's "
                          "git history (or recreate the Space)"))
    else:
        items.append(Item("secrets", "No keys or tokens in the Space", PASS, f"none found ({scanned})"))
    pii = []
    if emails:
        pii.append(f"{len(emails)} email address{'es' if len(emails) != 1 else ''} (in {_list(sorted({p for v in emails.values() for p in v}), 3)})")
    if homes:
        pii.append(f"local home folders that may include your name (in {_list(sorted({p for v in homes.values() for p in v}), 3)})")
    if pii:
        items.append(Item("personal_data", "Personal data removed from logs and trace", WARN,
                          "found " + " and ".join(pii) + ". Remove anything personal that isn't meant to be public",
                          required=False))
    else:
        items.append(Item("personal_data", "Personal data removed from logs and trace", PASS,
                          "no email addresses or home folders found", required=False))
    return items


# ------------------------------------------------------------------ strongly recommended (advice only)
def _keys(obj, depth: int = 3) -> set[str]:
    """All dict keys in a parsed JSON/YAML value, a few levels deep, lower-cased."""
    if depth < 0:
        return set()
    if isinstance(obj, dict):
        out = {str(k).lower() for k in obj}
        for v in obj.values():
            out |= _keys(v, depth - 1)
        return out
    if isinstance(obj, list):
        out = set()
        for v in obj[:50]:
            out |= _keys(v, depth - 1)
        return out
    return set()


def _check_results_file(snap: Snapshot) -> Item:
    label = "Recommended: a machine-readable results file (`results.json` or `submission.yaml`)"
    found = sorted((p for p in snap.files if RESULTS_FILE_RE.search(p.lower())), key=lambda p: (p.count("/"), p))
    if not found:
        return Item("results_file", label, WARN, "add a `results.json` to the Space, for example " + RESULTS_TEMPLATE
                    + ". It lets the results be re-run and compared automatically", required=False)
    for p in found:
        text = snap.texts.get(p)
        if text is None:
            continue
        try:
            if _ext(p) == ".json":
                data = json.loads(text)
            else:
                import yaml  # installed with gradio
                data = yaml.safe_load(text)
        except Exception:  # noqa: BLE001
            continue
        keys = _keys(data)
        if isinstance(data, dict) and str(data.get("schema", "")).startswith("neurips26-repro/") and "claims" in keys:
            return Item("results_file", label, PASS, f"`{p}` ({data['schema']})", required=False)
        if any(w in k for k in keys for w in REPORTED_WORDS) and any(w in k for k in keys for w in MEASURED_WORDS):
            return Item("results_file", label, PASS, f"`{p}` has the paper's value and yours", required=False)
    return Item("results_file", label, WARN, f"found {_list(found, 3)}, but none has clearly named fields for the "
                "paper's value and yours. The recommended shape is " + RESULTS_TEMPLATE, required=False)


def _check_exact_env(snap: Snapshot) -> Item | None:
    found = [p for p in snap.files if _name(p) in ENV_FILES]
    if not found:
        return None  # the required environment check already says what to add
    label = "Recommended: an exact environment (a lockfile or a `Dockerfile`)"
    exact = [p for p in found if _name(p) in LOCK_FILES or _name(p) == "dockerfile"]
    if exact:
        return Item("exact_env", label, PASS, f"found {_list(exact)}", required=False)
    return Item("exact_env", label, WARN, "add `uv.lock` (`uv lock`) or a `Dockerfile` so the environment can be "
                "rebuilt exactly, not just installed again", required=False)


def _check_trace_format(trace: str) -> Item | None:
    rid, path = parse_dataset_ref(trace)
    if not rid:
        return None  # the required trace check already asks for the link
    ok, _, files = dataset_status(rid, path)
    if not ok:
        return None
    label = "Recommended: the raw agent session, with its tool calls, tagged `format:agent-traces`"
    cands = sorted((f for f in files if f.lower().endswith(TRACE_EXT) and not RESULTS_FILE_RE.search(f.lower())),
                   key=lambda f: (not f.lower().endswith(".jsonl"), f.count("/"), f))
    if not cands:
        return Item("trace_format", label, WARN, f"no `.jsonl` session file in `{rid}`. Upload the raw session as JSONL "
                    f"([Session Traces Format]({TRACES_DOCS}))", required=False)
    try:
        head = _fetch_dataset_head(rid, cands[0])
    except Exception as e:  # noqa: BLE001
        logger.info("Could not read trace %s/%s: %s", rid, cands[0], e)
        return None
    agent = next((name for name, rx in TRACE_SIGNS if rx.search(head)), "")
    who = f"{agent} session" if agent else "session"
    hint = EXPORT_HINT.get(agent, "upload the session file your agent saved, not a summary of it")
    if not TOOL_CALL_RE.search(head):
        what = "a summary of the session" if SUMMARY_RE.search(head[:5000]) else "a chat log without tool calls"
        return Item("trace_format", label, WARN, f"`{cands[0]}` looks like {what}. Judges and the organisers can only "
                    f"replay a raw trace: {hint}. Removing keys and personal data is fine; rewriting is not",
                    required=False)
    if len(OMITTED_RE.findall(head)) >= 3 or re.search(r'"reconstructed"\s*:\s*true', head[:5000]):
        return Item("trace_format", label, WARN, f"`{cands[0]}` lists the tool calls but leaves out what went in and came "
                    f"out, so it can't be replayed: {hint}. Removing keys and personal data is fine; rewriting is not",
                    required=False)
    if "format:agent-traces" not in _dataset_tags(rid):
        return Item("trace_format", label, WARN, f"raw {who} with tool calls in `{cands[0]}`. Add `format:agent-traces` "
                    f"to the dataset card's tags ([Session Traces Format]({TRACES_DOCS}))", required=False)
    return Item("trace_format", label, PASS, f"raw {who} with tool calls in `{cands[0]}`", required=False)


def _check_rl_env(categories: list[str] | None, category_links: str) -> Item | None:
    if "Best RL environment" not in (categories or []):
        return None
    label = "Recommended for the RL environment: runnable reward checks, a held-out split and paper tags"
    links = str(category_links or "")
    envs = list(dict.fromkeys(DATASET_LINK_RE.findall(links)))
    if not envs:
        return Item("rl_env", label, WARN, "link the environment's Hub dataset in your award entries", required=False)
    rid = envs[0]
    ok, msg, files = dataset_status(rid)
    if not ok:
        return Item("rl_env", label, WARN, msg, required=False)
    tags = {t.lower() for t in _dataset_tags(rid)}
    low = [f.lower() for f in files]
    missing = []
    if not any(f.endswith(("task.toml", "openenv.yaml")) for f in low):
        missing.append("a Harbor `task.toml` or an OpenEnv `openenv.yaml`")
    if "rl-environment" not in tags or not tags & {"harbor", "openenv"}:
        missing.append("the tags `rl-environment` and `harbor` or `openenv`")
    if not any(t.startswith("arxiv:") for t in tags) or "neurips-2026" not in tags:
        missing.append("the tags `arxiv:<paper ID>` and `neurips-2026`")
    if not any(re.search(r"(^|/)(solution|oracle)", f) for f in low):
        missing.append("a reference solution (`solution/`) that scores 1.0")
    if not any("baseline" in f for f in low):
        missing.append("baselines, trivial and cheating, that should score about 0")
    if not any(re.search(r"held[-_]?out|heldout|(^|/)(test|eval)(_|/|\.)", f) for f in low):
        missing.append("a held-out task split")
    models = [m for m in MODEL_LINK_RE.findall(links) if m.split("/")[0] not in ("docs", "papers", "organizations")]
    if not models:
        missing.append("a link to the trained model")
    if missing:
        return Item("rl_env", label, WARN, f"`{rid}` is missing: " + "; ".join(missing), required=False)
    return Item("rl_env", label, PASS, f"`{rid}`: oracle, baselines, held-out split and tags, plus `{models[0]}`",
                required=False)


def run_checks(space_id: str, arxiv_id: str = "", verdict: str = "", verdict_reason: str = "",
               agent_trace: str = "",
               falsification_script: str = "", falsification_kind: str = "",
               categories: list[str] | None = None, category_links: str = "",
               snap: Snapshot | None = None) -> dict:
    """The full checklist for a Space. Returns a JSON-safe dict (also what the MCP tools return)."""
    sid = parse_space_id(space_id)
    if not sid:
        return {"space_id": str(space_id or ""), "complete": False, "items": [asdict(Item(
            "space_public", "Space is public on the Hub", FAIL,
            "give your Space as `username/space-name` or its huggingface.co URL"))], "detected_papers": []}
    snap = snap or inspect_space(sid)
    items: list[Item] = []
    if not snap.exists or not snap.public:
        items.append(Item("space_public", "Space is public on the Hub", FAIL,
                          f"`{sid}` is {snap.error or 'private'}. Make it public, then check again"))
        return {"space_id": sid, "sha": snap.sha, "complete": False, "items": [asdict(i) for i in items],
                "detected_papers": []}
    items.append(Item("space_public", "Space is public on the Hub", PASS, f"`{sid}` ({snap.sdk or 'unknown'} SDK, "
                      f"{len(snap.files)} files, commit `{snap.sha[:8]}`)"))

    detected = claims.find_in_text(snap.readme)
    aid = claims.normalize(arxiv_id) or (detected[0] if len(detected) == 1 else "")
    paper = claims.get(aid) if aid else None
    label = "Paper is on the claim list"
    if paper:
        items.append(Item("paper", label, PASS, f"[{paper['title']}]({paper['url']}) ({aid})"))
    elif aid:
        items.append(Item("paper", label, FAIL, f"{aid} is not on the claim list. Pick a paper from the papers Space"))
    else:
        hint = f" The README mentions {', '.join(detected)}." if detected else ""
        items.append(Item("paper", label, FAIL, "give the arXiv ID of the paper you reproduced." + hint))
    if paper and aid not in claims.find_in_text(snap.readme):
        items.append(Item("readme_paper", "README names the paper", WARN,
                          f"the README doesn't mention {aid}. Link the paper so readers know what you reproduced",
                          required=False))
    if not snap.readme.strip():
        items.append(Item("readme", "README explains the reproduction", FAIL, "the Space has no README.md"))

    items.append(_check_code(snap))
    items.append(_check_env(snap))
    items.append(_check_results(snap))
    log_item, _ = _check_logs(snap)
    items.append(log_item)
    items.append(_check_verdict(snap, verdict, verdict_reason))
    items.append(_check_trace(agent_trace))
    fals = _check_falsification(snap, verdict, falsification_script, falsification_kind)
    if fals:
        items.append(fals)
    items.extend(_check_secrets(snap))
    items.append(_check_results_file(snap))
    for extra in (_check_exact_env(snap), _check_trace_format(agent_trace), _check_rl_env(categories, category_links)):
        if extra:
            items.append(extra)

    complete =all(i.status != FAIL for i in items if i.required)
    return {
        "space_id": sid,
        "sha": snap.sha,
        "space_author": snap.author,
        "commit_authors": snap.commit_authors,
        "arxiv_id": aid,
        "paper": paper,
        "detected_papers": detected,
        "complete": complete,
        "items": [asdict(i) for i in items],
    }
