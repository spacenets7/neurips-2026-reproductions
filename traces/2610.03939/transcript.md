# Running NeurIPS reproduction follow-ups

**User:**

Run a targeted follow-up campaign for five NeurIPS reproductions. Use https://github.com/spacenets7/neurips-2026-reproductions as the starting point. Record its commit SHA, read each paper's README, and run python3 -B verify_review.py before changing anything. Use the official upstream pins and stored environment files. Save all new material under followup/<arXiv-ID>/ and preserve the published results.

Use unpaid CPU for source checks, saved-evidence analysis, pilot runs and any full runs that fit. For each proposed paid run, report the live hourly quote, hardware, measured pilot throughput, estimated duration, estimated charge, hard-stop charge, and expected result. Ask before provisioning paid hardware. Treat the following run sizes as targets. Use the measured pilot and limits to propose a smaller fixed design before the main sweep if needed. Reuse downloads and checkpoints without mixing outputs from different protocols.

GPU decision. Keep the current TreeWalker benchmark and archive-based Njord scoring on CPU. For Spectral, first benchmark parallel CPU graphs with a bounded BLAS thread count per worker. The pinned Figure 2 runner uses NumPy and SciPy. For R-MOGP, first benchmark independent CPU fits and keep the locked TensorFlow environment. The best GPU candidate is the larger GIST Cora kernel sweep, only if its exact protocol is established and profiling shows dense products dominate. Request approval and a live quote before a bounded GPU pilot. Compare the same graph, projection draws, widths, seeds, precision and score definitions on both backends. Check per-seed numerical parity against a tolerance chosen beforehand, confirm the target operations run on the GPU, and time end to end including setup and transfers. Report projected elapsed time and total charge on both backends. Seek approval for the main GPU run only if the pilot passes parity and demonstrates a meaningful advantage in cost or elapsed time.

Freeze each main protocol, seed list, version pins, comparison metric and interpretation rule before computing its main-run results. Keep original-recipe checks separate from new stress tests. Return scripts, commands, raw machine-readable results, summaries, failures and logs. State how each result affects the original verdict.

1. GIST · 2603.16849 · Figure 3

Start with the attached check_sparse_relu_population.py and the focused source audit in the prior GIST task, if available. Confirm the exact two-query counterexample against the released attention operator at the pinned commit, with zero threshold, one head, positive denominators and identity values. Compare sparse and Gaussian projection streams and verify direct-matrix parity. Keep the controlled-input kernel test separate from the FastRP Cora pipeline and from the assumptions of Corollary A.8.

A larger Cora replication is conditional on establishing the original Figure 3 estimator, normalization, projection and zero-row policy from source evidence. If established, use twenty fresh paired seeds per projection at widths 64, 256 and 1024, with width 256 the primary numerical comparison. If unresolved, keep Figure 3 inconclusive and deliver the official-operator diagnostic as a distinct result. Avoid searching preprocessing settings for a close number.

2. TreeWalker · 2610.03939 · Table 10

Target five independent Linux benchmark rounds over all sixteen Table 10 cells. Use the upstream median-per-group latency definition, identical model and workload for grouped and full-walk paths, and the original correctness oracle. Prepare and run the upstream drift sentinel or report the concrete obstacle. Use a quiet host, fixed affinity if available, restarts between rounds, and balanced order of the methods where the runner supports it. Record CPU, versions, clocks or their availability, warmup, timings and raw blocks. Preserve the row-weighted statistic as secondary.

Report the per-cell speedups with uncertainty based on independent rounds, whether speed rises with group size, and whether speed declines as varying-feature count rises. Keep the comparison against the paper's Arm and Intel hosts descriptive. If a large cell appears anomalous, repeat that cell in a separately labeled diagnostic.

3. R-MOGP · 2510.26401 · Table 2

Target thirty fresh paired splits, IDs 40–69, for MOGP and R-MOGP across clean, uniform-outlier and asymmetric-outlier scenarios at the original 10% contamination setting. This is 180 fits at the repository defaults. Each pair must share the same split and scenario realization and keep train-only standardization. Reuse the upstream fit path, pin dependencies, and keep the original 0–9 experiment and the clean-only 10–39 follow-up distinct.

Report paired RMSE differences and uncertainty per scenario. Record all fit failures, stopping reasons and gradient diagnostics. For five predetermined split IDs, redo the clean pair at the tighter optimizer tolerance and compare the paired gap. Fit failures and sensitivity runs must be reported explicitly. State the scope of conclusions about the clean gap. An equivalence claim would require a meaningful margin specified before running.

4. Spectral graph sparsification · 2605.01136 · Figure 2

Target twenty fresh graph seeds per graph family, both original architectures, and the six original target distortions with one preassigned sparsifier draw per target per graph. This is 480 matched dense/sparse training pairs. Use matching weights within each pair and the original training schedule. Run a small parity pilot against the saved output before the main sweep. Keep the target selection and the seed schedule fixed.

Record achieved distortion, edge counts, sparsifier saturation or fallback, training gaps and failures. Report uncertainty over independently generated graphs. Show final gaps against achieved distortion, including the range where the lower targets collapse together. Distinguish target-grid results from any post-hoc analysis of measured distortion.

5. Njord · 2605.15470 · Table 11

First validate an overlap-aware scorer over an overlapping multi-week pilot. Replay the original earliest-initialization policy and show agreement with the saved totals or parity fixtures for that slice. Then score every eligible forecast initialization separately on the same observation dates, initially for leads 1 and 3. Keep the original Table 11 scorer and checkpoints intact. Show the mapping of observation date, forecast initialization and lead. Ensure each forecast-observation pair is used once for a lead.

If pilot parity passes and data are available, target 52 initializations and report per-initialization squared-error sums, observation counts, aggregate RMSE and uncertainty across weeks. Compare original and all-initialization coverage. A GLO12 ranking under the new policy requires matched GLO12 forecasts on the same valid observations. If they are unavailable, report the Njord sensitivity result alone. Reuse the existing Njord VM outputs and forecast cache if present. Profile disk and RAM before requesting paid compute.

Start with the GIST CPU pilot while preparing the TreeWalker and R-MOGP pilots. Run independent unpaid pilots in parallel only when the platform can isolate them. Do not benchmark TreeWalker on a host shared with another workload. Send a compact progress table once all five pilots are scoped, showing status, primary output and actual or estimated compute spend.

**Assistant:**

I'll start by orienting: the Task record, the workspace, and the repository.

**Assistant:**

The host is small: 2 vCPUs, 3 GB RAM, 8 GB free disk. Prior work directories exist. Next I'll look at those and find the attached script.

**Assistant:**

Now the starting repository: clone it, record the SHA, and run the verifier before changing anything.

**Assistant:**

Baseline recorded: commit `e3184d7bc6ad4ff7f92040a88640a810e7542040`, verifier passes. Now the five paper READMEs.

**Assistant:**

I've read all five READMEs. Before planning, I'll check what compute is available: sandboxes, VMs, billing, and any existing Njord VM.

**Assistant:**

The prior GIST audit got new commits at 07:18 UTC, after this task started, so another session may be working on this sandbox right now. I'll check before touching anything.

**Assistant:**

Now a shared rules file that the subagents will follow.

**Assistant:**

Now the subagent briefs. Each quotes the user's spec for its paper, what I found, and the shared rules.

**Assistant:**

I have what I need for GIST. I'll make a separate pinned checkout, check the environment against the stored lock, and freeze the protocol before running anything.

**Assistant:**

The environment matches the stored lock; the only difference is an extra `pyyaml`, which these checks don't import. Now the frozen protocol:

**Assistant:**

Protocol frozen at commit `ca84f91`. Now the E1–E3 script:

**Assistant:**

While that runs, I'll start TreeWalker prep (a light clone plus reading the runner).

**Assistant:**

The stored environment files differ from the pinned checkout at an early byte. I'll check whether that is just Windows line endings.

**Assistant:**

The stored env files match the pinned checkout once CRLF line endings are stripped. Now checking the GIST run:

**User:**

reuse the completed GIST audit and leave the Cora replay pending until the original Figure 3 protocol is established.

**Assistant:**

`/usr/bin/time` is absent. I'll add a small timing wrapper that records wall time and peak child RSS, then re-queue.

**Assistant:**

While that waits for the lock, I'll read TreeWalker's runner and look for the drift sentinel, affinity and method-order options.

**Assistant:**

The drift sentinel needs the cell `support/nt500_md4_h16/lightgbm/panel`, which the original run never prepared. I'll find how upstream prepares it.

**Assistant:**

Rust 1.97.1 is installed. Next the locked Python 3.14.5 environment:

**Assistant:**

That's 815 MB and leaves 6.0 GB free. I'll queue the release build under the lock, using the same `-C target-cpu=native` flags as the published run.

**Assistant:**

Both dry runs resolve: 16 scenario cells plus the sentinel cell. I'll queue the real `prepare` for both under the lock.

**Assistant:**

While the build and prepare wait for the lock, I'll pin down the exact upstream speedup statistic.

**Assistant:**

I'll use upstream's `results.speedups_one` and `results.rows`, exactly as the published `reproduce.py` does. Now waiting for the GIST job:

**Assistant:**

E2 passes in every cell, and every E3 criterion passes, but the sampler-integrity check reports `False`. I need to see which sub-check failed before trusting the sparse stream.

**Assistant:**

The only "relative error" hits concern DrivAerNet, which is unrelated. Pull-request refs weren't fetched, so I'll check those too.

**Assistant:**

Now the GIST README:

**Assistant:**

The manifest path is `experiments/artifacts/manifests`, not what I wrote. Checking `data` and `target_dir` too:

**Assistant:**

Fixed. While the build finishes, I'll draft the TreeWalker protocol; I'll freeze it after the pilot shows the real output format.

**Assistant:**

The release build succeeded in 4 m 46 s. Waiting on `prepare` (data, LightGBM model and sentinel cell):

**Assistant:**

The scenario manifest was written before the sentinel was prepared, so it still says `skipped`. Regenerating it:

**Assistant:**

The pilot waits for the current lock holder to finish. Meanwhile I'll check that nothing else is consuming CPU, including the other GIST session.

**Assistant:**

Spectral's parity pilot holds the lock now, and the other GIST session has finished. The TreeWalker pilot runs next. Waiting:

**Assistant:**

The pilot finished in only 84 s, with zero validation failures. That is much faster than the published per-cell times (8–46 s each), so I'll inspect the log before trusting it.

**Assistant:**

The analysis runs correctly; with one round the intervals are NaN, as expected. Next I'll freeze the TreeWalker protocol before the main rounds.

**Assistant:**

That "DIFF" is a bug in my one-liner: it compared fields that still carried their `stored_noCR=` / `pinned_noCR=` labels. Checking the hashes properly:

**Assistant:**

All three match. Starting the five main rounds in the quiet window:

**Assistant:**

All five rounds completed with zero oracle failures. I'll keep the quiet window open until the analysis shows whether a diagnostic repeat is needed.

**Assistant:**

GIST and TreeWalker are complete and committed. R-MOGP and Spectral have reported; Njord hasn't yet. I'll check its progress from the lock log and its output folder.

**Assistant:**

The lock log shows no START for `rmogp-main` or Njord's pilot jobs since 07:31. I'll check whether they're still waiting or have died.

**Assistant:**

All five pilots are now scoped. Before sending the table, I'll confirm the published evidence is still intact.

**Assistant:**

All five pilots are scoped. Every pilot and main run so far fits on the free sandbox, so nothing has been spent on paid compute and there is nothing to approve. The GPU pilot was not requested: its only candidate, the larger GIST Cora sweep, depends on a Figure 3 protocol that is still not established.

Baseline: `spacenets7/neurips-2026-reproductions` at `e3184d7bc6ad4ff7f92040a88640a810e7542040`. `python3 -B verify_review.py` passed before any change and still passes; nothing outside `followup/` has been modified.

The sandbox can't run jobs side by side in isolation (2 vCPUs on one physical core, 3 GB RAM). So all heavy compute runs one job at a time through a shared lock, and the TreeWalker timing ran alone. Only the preparation work ran in parallel.

| Paper | Status | Pilot result | Primary output | Compute used (all unpaid) |
|---|---|---|---|---|
| **GIST** Fig 3 | ✅ Done. Cora replay pending, as you asked | Released operator gives 1/23 vs 5/16 for identical-Gram queries (Gaussian: 1/(π+1)); all frozen checks pass | `followup/2603.16849/README.md` | 1 min |
| **TreeWalker** Table 10 | ✅ Done, 5 rounds | All 16 cells pass the oracle every round; drift sentinel ran (it was skipped in the original) | `followup/2610.03939/README.md` | ~25 min incl. build |
| **R-MOGP** Table 2 | 🔄 Main run (chunk 2 of ~4) | Split 0, all 3 scenarios: all 6 RMSEs match the original run within 1e-9 | `followup/2510.26401/out/main/` | ~1 h so far, ~1–1.5 h left (est.) |
| **Spectral** Fig 2 | ✅ Done | Re-ran the 120 published pairs; match within rtol 1e-9 | `followup/2605.01136/README.md` | 6.4 min |
| **Njord** Table 11 | 🔄 Main run queued | Earliest-initialization replay matches all 9 saved checkpoint batches exactly (Jan 4–20) | `followup/2605.15470/results/` | ~40 min so far, ~20–30 min left (est.) |

**Findings so far:**
- **GIST:** Figure 3 stays inconclusive. With the released sparse projections, the attention weights converge to a limit that is not the arc-cosine kernel and that depends on more than the queries' Gram matrix. That breaks assumption (f) of Corollary A.8 for this projection law; it says nothing directly about Cora. A search of all 11 commits in the release, including pull requests, found no Figure 3 script.
- **TreeWalker:** the verdict is strengthened and partly corrected.
  - Speedups run from 1.31× to 21.5×, with round-to-round intervals of about ±1%.
  - Speedup rises with group size for every number of varying features.
  - Speedup falls as more features vary at every group size. The original run showed this only at group sizes 4 and 16.
  - The very large published speedups at group sizes 64–128 (up to 63×) did not recur. The original README noted other work was running on that host, which fits.
  - Steal time was 0%. Clock speed couldn't be recorded, and hardware counters were unavailable.
- **Spectral:** the qualitative verdict stands, with two limits.
  - The trend is only resolved above about 0.45 achieved distortion. The three lowest targets (0.18, 0.26, 0.36) all land at about 0.39–0.40.
  - 6 of 20 fresh geometric graphs were disconnected as dense graphs. Excluding them was decided in a recorded amendment before any gaps were looked at. Extra graphs from the same seed schedule brought the total to 480 usable pairs, with the same result.
  - The published geometric run also hit the sparsifier's c=8.0 limit; its README says only SBM did.
- **Njord:** a GLO12 ranking under the new scoring is possible. GLO12 forecasts for all 52 initializations are on the public OceanBench mirror, so both models can be scored on the same observations. The main run streams one forecast at a time, so it fits the 4 GB of free disk.

**Protocols frozen before main results:** R-MOGP `38ee172` (clean-gap equivalence margin 0.01 RMSE; tighter tolerance on splits 40, 46, 52, 58, 64); Spectral `e45091e`; Njord `e2b4ba7`; GIST `ca84f91`; TreeWalker `fa79bd7`.

I'll send the R-MOGP and Njord results, and a final check of the whole campaign, when those runs finish.

**Assistant:**

R-MOGP is finished. Before relying on it, I'll recompute the headline numbers from its raw CSV.

**Assistant:**

My recomputation from `main_40_69.csv` matches the subagent's numbers: clean −0.00058 with 90% CI [−0.0083, +0.0071], uniform −2.094, asymmetric −2.066. Only Njord is still running.

**Assistant:**

Everything checks out and nothing is still running. Last step: a campaign index at `followup/README.md` and a final commit.

**Assistant:**

All five follow-ups are finished, with no paid compute: everything ran on the free sandbox and no GPU or paid run was needed. Each protocol was frozen before its main results. The verifier passes before and after, and nothing outside `followup/` changed.

Everything is committed locally in `~/campaign/repo` (head `b776126`) but not pushed. The start is `spacenets7/neurips-2026-reproductions` at `e3184d7bc6ad4ff7f92040a88640a810e7542040`. The overview is `followup/README.md`.

| Paper | Result | Effect on the published verdict |
|---|---|---|
| **GIST** Fig 3 | With FastRP's sparse projections, the official attention operator converges to a limit that depends on more than the input Gram matrix. Two inputs with identical Gram matrices give 1/23 and 5/16; Gaussian projections give 1/(π+1) for both. Exact checks and 40 fresh seeds pass every pre-set test, and the results match direct matrix computation. | **Still inconclusive.** As you asked, the Cora replay waits for the original protocol; no Figure 3 script exists in any of the release's 11 commits. This breaks assumption (f) of Corollary A.8 for the sparse projections, but says nothing about Cora directly. |
| **TreeWalker** Table 10 | 5 rounds × 16 cells on a quiet Linux host; correctness check passed every time; drift sentinel now runs (the original skipped it). Speedups 1.31×–21.5×, within ±1% across rounds. Speedup rises with group size for every number of varying features, and falls as more features vary at every group size. | **Strengthened and corrected.** The decline with more varying features holds at all group sizes, not only 4 and 16. The very large published speedups at group sizes 64 and 128 (up to 63×) did not recur. |
| **R-MOGP** Table 2 | 190 fits on splits 40–69, no crashes. R-MOGP wins all 30 pairs in both outlier scenarios (mean gaps −2.09 and −2.07). Clean mean gap −0.0006, 90% CI [−0.0083, +0.0071]. | **Outlier advantage confirmed.** The clean gap is equivalent to zero within the ±0.01 margin set before the run (this dataset, default settings). Individual splits range from −0.080 to +0.062. The original 0–9 numbers stay inconclusive. |
| **Spectral** Fig 2 | 480 pairs. On fresh graphs the gap rises with distortion in all four graph-family × architecture combinations. The three lowest targets land at almost the same achieved distortion (about 0.39–0.40). | **Stands, with two limits.** The trend is only resolved above about 0.45 achieved distortion. About a third of the authors' geometric graphs are disconnected and had to be excluded. |
| **Njord** Table 11 | The new scorer exactly reproduces the saved results in original-policy mode. Scoring all 52 weeks gives 0.777 °C at lead 1 and 0.832 °C at lead 3, against the published 0.470 / 0.519, which come from one week (Jan 3). GLO12 on the same observations is worse by +0.016 / +0.031 °C. | **The published numbers reproduce, but they don't represent the year.** Njord still beats GLO12 at those leads, by less than the paper reports. |

I checked the key numbers myself from the raw files (R-MOGP gaps, Njord RMSEs and the one-use-per-lead mapping).

**Caveats:**
- **Njord / GLO12:** the GLO12 address in the pinned OceanBench now returns an error, so the subagent used OceanBench's public mirror. That copy gives the paper's GLO12 values for Jan 3, which also suggests the paper's GLO12 short-lead values come from the same single week. It isn't confirmed to be the paper's exact source.
- **Njord / observation counts:** valid observations per day drop from about 3,500–4,200 in January to about 1,000–1,500 afterwards. That isn't explained yet.
- **R-MOGP margin:** the ±0.01 equivalence margin was set before this run, but after the earlier 10–39 results were known.
- **TreeWalker host:** it ran on a cloud VM where clock speed and hardware counters can't be observed. The comparison with the paper's Arm and Intel machines is descriptive only.

Should I push the `followup/` commits to the repository or open a pull request?

**User:**

first give me zip of all the files

**Assistant:**

Here's the zip: [NeurIPS 2026 follow-up campaign (followup/ @ b776126).zip](artifacts/NeurIPS%202026%20follow-up%20campaign%20(followup-%20%40%20b776126).zip).

It holds everything new from this campaign: 956 files, 14.4 MB zipped. I built it from the committed `followup/` folder at `b776126`, so it matches the repository exactly, and the archive tested with no errors. SHA-256: `f432b7f3fc6ee09c391d42d56c70ae636e391f44e7cb69e6e3737c41f1a187b3`.

| Folder | Files | Contents |
|---|---|---|
| `README.md` | 1 | Campaign overview: results, effect on each verdict, CPU time per paper |
| `_campaign/` | 7 | Shared rules, CPU-lock script, timing helper, lock log, verifier output before and after |
| `2603.16849/` (GIST) | 34 | Protocol, diagnostic script, raw results, logs, copy of the earlier GIST audit |
| `2610.03939/` (TreeWalker) | 149 | Protocol, round and analysis scripts, all 5 rounds plus the pilot with raw timing data, logs |
| `2510.26401/` (R-MOGP) | 29 | Protocol, fit and summary scripts, per-fit results for all 190 fits, tighter-tolerance runs, logs |
| `2605.01136/` (Spectral) | 441 | Protocol, scripts, parity check, CPU benchmark, all 480 pairs, extra-graph supplement, figures, logs |
| `2605.15470/` (Njord) | 293 | Protocol, scorer, GLO12 comparison, pilot parity, 52-week results, date-to-forecast mapping, logs |

The zip leaves out the published evidence that was already in the repository, plus the downloaded data, checkpoints and Python environments. Those sit outside the repository; the commands in each paper's README recreate them.

The commits are still not pushed. Do you want me to push them or open a pull request?

**User:**

Open a PR from a fresh branch based on `main`. Commit the sanitized `followup/` snapshot and add a link to it from the root README. Keep the original run history private, preserve the frozen protocol references and caveats, and rerun `python3 -B verify_review.py`. Include the Njord result excluding January as a descriptive sensitivity check. Leave the PR open for review.

**Assistant:**

I'll start by checking GitHub access and what changed on `main`.

**Assistant:**

Pushes work through Lor's git credential, and `main` is still at `e3184d7`. Next I'll check whether the root README is covered by the verifier's checksums.

**Assistant:**

The root README is in `SHA256SUMS.txt`, so adding the link means updating exactly that one checksum line. I'll check nothing else pins its hash.

**Assistant:**

Only `SHA256SUMS.txt` pins it. Now a privacy scan of `followup/` for local paths, usernames, session and sandbox IDs, and anything resembling a token:

**Assistant:**

-I skipped binary files, so I'll also check the parquet and other binary files for embedded paths. And I need to see what the `token`, `sandboxd` and `.lor/` hits are.

**Assistant:**

Two more items: an accidentally committed `__pycache__` file (to drop), and 168 `.gz` files that plain grep can't see into. Checking those:

**Assistant:**

I'll write the January-excluded sensitivity check as a separate, clearly labeled post-hoc script. It reads the saved per-initialization tables and reuses `analyze.py`'s exact bootstrap settings.

**Assistant:**

Next, the campaign index row for Njord:

**Assistant:**

The sensitivity result is committed locally. Now a fresh branch from `origin/main` in a separate worktree. I'll copy the committed `followup/` tree into it, without the `.pyc`, and sanitize the copy.

**Assistant:**

The hostname's second segment is 24 hex characters, not 32, so my pattern missed it. Fixing the pattern and re-running the sanitizer, which is idempotent:

**Assistant:**

Now the index note about private commit references, plus the root README link:

**Assistant:**

The root README doesn't hard-wrap its paragraphs, so I'll make the new section one line to match. Then I'll update the README's checksum line, generate `followup/SHA256SUMS.txt`, and run both checks.

**Assistant:**

The staged count (861) doesn't fit 807 snapshot files plus 2 README/checksum changes. I'll find the extra 52 before committing.

**Assistant:**

The extra 52 are symlinks in Spectral's `supplement_S1/combined/units/`; `find -type f` skips them. I'll check their targets, since an absolute target would leak a local path.

**Assistant:**

Both checks pass, and the verifier output is identical to the copy saved in the snapshot. Committing on the fresh branch as a single commit, so the private history stays local, then pushing:

**Assistant:**

Still 403, so the token itself probably lacks write access to repository contents. Checking its scopes and whether API writes work:

**Assistant:**

The PR is not open yet. GitHub refused the push with a 403: Lor's GitHub connection can read `spacenets7/neurips-2026-reproductions` but has no write access to its contents. Creating the branch through the GitHub integration failed the same way ("Resource not accessible by integration").

The branch is ready locally. `followup-campaign-2026-12` is one commit (`7ca1bf0`) on top of `main` (`e3184d7`), so the run history stays private:
- **Snapshot:** a sanitized copy of `followup/`. Local paths, the account name and host identifiers are replaced with placeholders; no numbers changed. 806 files, each with a checksum in `followup/SHA256SUMS.txt`.
- **Root README:** a short "Follow-up campaign" section linking to `followup/README.md`. Its checksum line in `SHA256SUMS.txt` is updated; no other published file changed.
- **Frozen protocols:** the commit hashes the protocols cite now live only in the private history. `followup/_campaign/PROTOCOL_FREEZES.md` lists each freeze commit and its time, plus the first main-run timestamp from the published logs. `followup/check_followup.py` confirms each published PROTOCOL.md starts with exactly its frozen text; all five pass. The caveats are kept, including that the R-MOGP margin was set after splits 10–39 were seen.
- **Njord excluding January:** this is labelled post hoc, not part of the frozen protocol, and recomputed from the saved per-week tables only.

  | Lead | Njord RMSE, all 52 weeks | Njord RMSE, without January (95% CI) | GLO12 minus Njord, without January (95% CI) |
  |---|---|---|---|
  | 1 | 0.777 | 0.836 (0.722–0.935) | +0.015 (+0.008 to +0.022) |
  | 3 | 0.832 | 0.870 (0.729–0.995) | +0.019 (+0.007 to +0.033) |

  January holds about 20% of all valid observations, at roughly 3× the daily count of any later month.
- **Checks:** `python3 -B verify_review.py` passes on this branch (output saved in the snapshot). Re-running the Spectral analysis from the snapshot reproduces its committed results byte for byte.

**Decision for you:** how should the branch get to GitHub?
1. **Grant access and I'll finish it.** Give the GitHub app behind Lor's GitHub connection read and write access to contents and pull requests on this repository. GitHub's Installed GitHub Apps settings is the likely place, but I haven't confirmed where. Tell me when it's done and I'll push the branch and open the PR against `main`, left open for review.
2. **Push it yourself from the bundle**, then open the PR with the drafted description:

```bash
git clone https://github.com/spacenets7/neurips-2026-reproductions && cd neurips-2026-reproductions
git fetch /path/to/followup-campaign-2026-12.bundle followup-campaign-2026-12:followup-campaign-2026-12
git push -u origin followup-campaign-2026-12
gh pr create --base main --head followup-campaign-2026-12 --title "Add follow-up campaign for the five reproductions" --body-file PR_BODY.md
```

Files are in this Task:
- [followup-campaign-2026-12.bundle](artifacts/followup-campaign-2026-12.bundle%20(branch%20commit%207ca1bf0%20on%20main%40e3184d7).bundle) (11.7 MB, SHA-256 `d4ee7725…f7efb8`)
- [PR description](artifacts/PR%20description-%20Add%20follow-up%20campaign%20for%20the%20five%20reproductions.md) (save it as `PR_BODY.md` for the command above)

**User:**

i gave access

**Assistant:**

The push worked and `main` hasn't moved. Opening the PR:

**Assistant:**

The pull request is open and left for your review: https://github.com/spacenets7/neurips-2026-reproductions/pull/1

It adds one commit, `7ca1bf0`, on a new branch `followup-campaign-2026-12` based on `main` (`e3184d7`). The commit contains the sanitized `followup/` snapshot and the root README link, so the private run history stays off GitHub. GitHub reports it as mergeable into `main`.

I checked it from a fresh clone of the pushed branch:
- **`python3 -B verify_review.py`:** all five saved-evidence checks pass.
- **`python3 -B followup/check_followup.py`:** all file checksums match, and each paper's PROTOCOL.md still starts with exactly the text frozen before its main run.

The PR description includes the per-paper results, the post-hoc Njord check excluding January, the frozen-protocol record and the open caveats.
