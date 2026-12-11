# Njord Coverage & Spatial Weighting Check

Descriptive post-hoc sensitivity analysis on the 104 matched Njord / GLO12 daily 0–5 m observation files from [followup/2605.15470/results/main](../../followup/2605.15470/results/main).

## Contents

- [coverage_check.py](coverage_check.py): Compares January vs. February–December daily matched observation counts and occupied 5° grid cells at leads 1 and 3, and recomputes Njord vs. GLO12 RMSE under 5° and 10° spatially balanced daily cell weighting with 10,000 four-week circular block-bootstrap replicates.
- [coverage_sensitivity.json](coverage_sensitivity.json): Saved output generated from `followup/2605.15470/results/main`.

## Run

```bash
python -B further-checks/njord-coverage/coverage_check.py followup/2605.15470/results/main
```
