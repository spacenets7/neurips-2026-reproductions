# Frozen protocols: references and how to check them

The campaign ran in a private working history. This snapshot publishes its files, not that history. The commit hashes
cited in the paper READMEs and PROTOCOL.md files (`ca84f91`, `fa79bd7`, `38ee172`, `e45091e`, `e2b4ba7`, …) refer to that
private history and do not exist in this repository. To keep the freeze claims checkable,
[protocol_freezes.json](protocol_freezes.json) records the following for each paper's PROTOCOL.md:
- the full freeze commit hash and its commit time;
- the byte length and SHA-256 of the frozen text, from the first byte through the line `## Amendments`;
- the later private commits that touched the file.

[`../check_followup.py`](../check_followup.py) confirms that each published PROTOCOL.md starts with exactly those bytes.
Everything after that line is a timestamped amendment.

| Paper | Freeze commit (private) | Frozen at (UTC) | First main-run computation (UTC, from published logs) | Later protocol changes |
|---|---|---|---|---|
| GIST 2603.16849 | `ca84f91` | 07:23:41 | 07:30:34, E2/E3 start (`2603.16849/logs/e1e2e3_run.time.json`) | `c8173dc`: post-run amendment (sampler float32 tolerance; no criterion changed) |
| TreeWalker 2610.03939 | `fa79bd7` | 07:45:49 | 07:45:56, round 1 driver; runner `started` 07:47:28 (`2610.03939/logs/main_rounds_driver.log`, `rounds/tw-main-r1/raw/run.json`) | none |
| R-MOGP 2510.26401 | `38ee172` | 07:30:58 | 08:18:58, lock start of the first main chunk; first fit finished 08:20:03 (`_campaign/heavy_lock_log.txt`, `out/main/main_40_69.csv`) | none |
| Spectral 2605.01136 | `e45091e` | 07:47:05 | 08:15:31, main sweep lock start (`_campaign/heavy_lock_log.txt`) | `abe0f6b` at 08:19:52: Amendment 1, after the sweep ran but before any gap result was inspected (disconnected dense graphs invalid; S1 supplement) |
| Njord 2605.15470 | `e2b4ba7` | 09:17:43 | 09:21:58, lock start of the first main chunk (`_campaign/heavy_lock_log.txt`) | `6dc1052`: Amendment 1, scheduling only |

All times are 2026-12-08. Each PROTOCOL.md's own Amendments section gives the reasons. Two other parts are not
pre-registered:
- the Njord sensitivity analysis excluding January (`2605.15470/sensitivity_excl_january.py`), which is labelled post hoc;
- the R-MOGP ±0.01 margin, which was fixed before splits 40–69 ran but after the earlier 10–39 results were known.

Sanitization: in text files, local home paths were replaced by `~`, and the account name, host name and sandbox ID by
placeholders (`<user>`, `<sandbox-host>`, `<sandbox-id>`, `<lor-runtime>`). No numerical value was changed. Binary
files (parquet, gzip) contained none of these strings and are byte-identical to the private copies. The frozen-prefix
hashes above are computed after the same sanitization; it affected only R-MOGP's protocol, which contained one local
editable-install path.

Snapshot notes:
- `2605.01136/supplement_S1/combined/units/` holds 52 relative symlinks into `main/units/` and `supplement_S1/units/`. Seven
  of them point at units of disconnected geometric graphs (g03, g08, g14, g16, g18, g26, g31) that raised errors and
  wrote no files. Their empty directories are not stored in git, so those links dangle. `analyze.py` skips any unit
  without `meta.json`. Re-running `analyze.py` for `main` and for `supplement_S1/combined` from this snapshot reproduces
  the committed `pairs.csv`, `cell_summary_target_grid.csv` and `analysis.json` byte for byte. Symlinks are not listed in
  `SHA256SUMS.txt`; their targets are.
