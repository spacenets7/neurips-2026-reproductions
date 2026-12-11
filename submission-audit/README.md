# Submission Preflight, Space Sync & Audit Trail

Scripts and saved verification reports used to publish the December follow-ups to the five Hugging Face Spaces, align artifacts with the official submission checklist, update the Spectral and TreeWalker trace datasets to the single-agent Lor campaign conversation, refine participant takeaways, and verify every public Space and trace file prior to final submission.

## Offline summary check

From the repository root:

```bash
python -B submission-audit/recompute_followup_summary.py
```

## Contents

- [form-handoff.txt](form-handoff.txt): Final copy-ready submission form fields, verdicts, trace links, and participant takeaways matching the five completed entries.
- [recompute_followup_summary.py](recompute_followup_summary.py) → [recomputed-results.json](recomputed-results.json): Recomputes key follow-up metrics from the saved CSV/JSON rows in `followup/` and `papers/`.
- [audit_public_artifacts.py](audit_public_artifacts.py) → [public-artifact-audit.json](public-artifact-audit.json): Audits every public Hugging Face Space and trace dataset at pinned revisions for manifest checksums, valid links, privacy signals, JavaScript syntax, and agreement with `form-handoff.txt`.
- [run_preflight.py](run_preflight.py), [checks.py](checks.py), [claims.py](claims.py) → [official-checks.json](official-checks.json): Read-only organizer submission checker mirror and saved preflight output confirming `complete: true` across all five papers.
- [OFFICIAL-SUBMISSION-FORM.md](OFFICIAL-SUBMISSION-FORM.md): Reference copy of the official submission form rules and checklist.
- [update_reproduction_spaces.py](update_reproduction_spaces.py) → [space-followup-verified.json](space-followup-verified.json): Script that published the December follow-up updates and comparison views to the five Hugging Face Spaces.
- [fix_preflight.py](fix_preflight.py), [refine_takeaways.py](refine_takeaways.py), [publish_lor_campaign_trace.py](publish_lor_campaign_trace.py): Hub sync scripts for machine-readable `results.json`, pinned `2605.15470` `requirements.txt`, takeaway scope edits, and single-agent Lor follow-up trace publication.
