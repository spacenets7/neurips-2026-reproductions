---
title: Submit · NeurIPS 2026 Repro Hackathon
emoji: 📮
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: '3.12'
pinned: false
license: mit
short_description: Check and submit your NeurIPS 2026 reproduction Space
hf_oauth: true
tags:
  - mcp-server
---

# NeurIPS 2026 Papers · Reproduce with ML Intern · Submission form

Participants sign in with Hugging Face, give their public Space and answer a few questions. The form checks the Space
against the rules, shows what is complete and what is missing, and records the submission with the Space's current
commit, because judges look at each Space as it was at its last submission. People can resubmit and edit
until the deadline. The same functions are MCP tools, so an agent can check and submit for the person it works for.

The Space, agent-trace and award-entry fields use the Hub search box from
[`gradio_huggingfacehub_search_next`](https://pypi.org/project/gradio-huggingfacehub-search-next/), the Gradio 6
rebuild of [radames/gradio_huggingfacehub_search](https://huggingface.co/spaces/radames/gradio_huggingfacehub_search).
It autocompletes from `huggingface.co/api/quicksearch`, and a pasted URL works too. Award entries picked by ID are
stored as full URLs; the server works out whether each is a Space, dataset or model.

## What is checked

| Item | Required | How |
|---|---|---|
| Space is public | yes | read anonymously |
| Paper is on the claim list | yes | arXiv ID from the form, or the one the README mentions; checked against the 2,075 papers on [the papers Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers) |
| Code | yes | a code file other than `app.py` (only `app.py` is a warning) |
| Environment | yes | `requirements.txt`, `uv.lock`, `pyproject.toml`, `Dockerfile`, ...; unpinned requirements are a warning |
| Results | yes | a results table in the README with the paper's number next to yours (a results file alone is a warning) |
| Logs | yes | `.log`/`.out` files or a `logs/` folder, in the Space or in a dataset its README links |
| Verdict | yes | verdict and reason in the form; a warning if the README doesn't state it |
| Agent trace | yes | a public Hub dataset (or a file or folder in one) |
| Falsification proof | if falsified | the script's path must exist in the Space, plus the kind of problem |
| No keys or tokens | yes | regexes for HF, OpenAI, Anthropic, GitHub, AWS, Google and W&B keys and private keys |
| Personal data | advice | email addresses and `/Users/<name>/` paths are flagged |
| Results file | advice | a `results.json` (or `*_results.json`) with the paper's value and yours, or a `submission.yaml` with `schema: neurips26-repro/v1` |
| Exact environment | advice | a lockfile (`uv.lock`, `poetry.lock`, ...) or a `Dockerfile`, when the Space lists its deps |
| Trace format | advice | reads the first 300 KB of the trace's first `.jsonl`: names the agent, warns when there are no tool calls (a summary or rewritten log), and asks for the `format:agent-traces` tag |
| RL environment | advice, if entered | the linked dataset has `task.toml` or `openenv.yaml`, the `rl-environment`, `harbor`/`openenv`, `arxiv:<id>` and `neurips-2026` tags, a `solution/`, baselines and a held-out split, plus a link to the trained model |

"Advice" items are the org card's *strongly recommended* extras. They show a ✓ or a gentle warning and never make a
submission incomplete. They help the organisers turn submissions into re-runnable results and RL environments.

A submission that fails a required item is still saved, marked incomplete, with the list of what's missing. It is
refused outright only if the Space isn't public, the paper isn't on the list, there is no verdict, or the person
can't submit that Space.

## Rules enforced on save

- **Who can submit a Space:** its owner, anyone who has committed to it, or a member of the org that owns it, except
  the hackathon org itself (it has thousands of members, so only commits count there). Only the submitter can update
  it.
- **One Space per paper per person**, and at most `MAX_PAPERS` (5) papers per person.
- **At least one award category** must be chosen.
- **Teams:** the submitter lists up to 4 teammates (real HF accounts). Teammates can update the submission, and the
  one-Space-per-paper and 5-paper limits apply to each of them.
- **Deadline** `SUB_CLOSES`, enforced on the server for submit and update.

## MCP

Endpoint: `https://<space-host>/gradio_api/mcp/`. Tools: `get_claim`, `check_space`, `submit_reproduction`,
`my_submissions`. The tools that act for a person need that person's HF token in the
`X-HF-Token` header. It is used only for `whoami` and is never stored or logged. The Space is public, so clients
don't need an `Authorization` header to reach it.

## Setup

| Name | Kind | Default | Purpose |
|---|---|---|---|
| `HF_TOKEN` | secret | unset | Write token for `SUB_DATASET`. **Unset = dry run**: submissions go to the Space's local disk and are lost on restart. |
| `SUB_DATASET` | variable | `gradio/neurips26-submissions` | Dataset for submissions, created private if missing. |
| `SUB_CLOSES` | variable | `2026-12-14T11:59:59Z` | Dec 13, 23:59 Anywhere on Earth. |
| `MAX_PAPERS` | variable | `5` | Papers per person. |

## Storage

One file per Space, `submissions/<owner>--<space>.json`, each written in its own commit, so concurrent submissions
can't overwrite each other and the git history keeps every earlier version. A record holds the answers, the Space's
commit SHA at submission, the checklist, `complete`, `via` (`web` or `mcp`) and timestamps.
