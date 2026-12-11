# Source Audits

Public repository and observation-archive provenance checks conducted after the December 8 follow-up campaign.

## Contents

- [gist_public_sources.py](gist_public_sources.py) → [gist_public_sources.json](gist_public_sources.json): Checks all public branches, releases, issue titles, and arXiv versions of `IBM/gist-neurips-2026` for any Figure 3 runner or kernel-convergence script.
- [GIST-FIGURE3-REQUEST.txt](GIST-FIGURE3-REQUEST.txt): Draft inquiry to the GIST authors listing the five unresolved Figure 3 scoring choices.
- [njord_observation_sources.py](njord_observation_sources.py) → [njord_observation_sources.json](njord_observation_sources.json): Audits shallow 0–5 m temperature observation counts and platform metadata linkage between OceanBench `observations2024` and `observations2024-v2` on four sample dates (`2024-01-04`, `2024-01-25`, `2024-02-01`, `2024-02-08`), documenting the post-January drop explored in [OceanBench issue #402](https://github.com/mercator-ocean/oceanbench/issues/402).
- [OCEANBENCH-OBSERVATIONS-REQUEST.txt](OCEANBENCH-OBSERVATIONS-REQUEST.txt): Draft inquiry to the OceanBench maintainers regarding the legacy 2024 Class IV observation cache.
- [run-source-audits.ps1](run-source-audits.ps1): PowerShell helper to rerun both public source audits from the repository root.
