# GIST Figure 3 audit (arXiv 2603.16849v4, §C.3)

Ran on an unpaid CPU sandbox (2 vCPU, 3 GB RAM). No paid job was started or needed.

## Pinned inputs
- Release: `ibm/gist-neurips-2026` @ `ada446b79680f9739b36faafe64d6f98db4fc545`
  - `gist/fastrp.py` sha256 `d6408a08220d00588baa6af9c4f052a026827c9d6bfa09749222fa6388c8b174`
  - `gist/attention.py` sha256 `1fea8635ad1091312da867325c11087e71320386cf6fdbccedf96f61ca5628f5`
- Paper: arXiv HTML v4 (`paper_v4.html` sha256 `8d216515…cd46f4`) and the v4 e-print (`sources/src_v4.tar` sha256 `104421b9…71dff`)
- Prior packet: `spacenets7/neurips-2026-reproductions` @ `e3184d7bc6ad4ff7f92040a88640a810e7542040`
- Environment: Python 3.12.3, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1, einops 0.8.2, torch-geometric 2.8.1. The pins match `lor/requirements-lock.txt` from the prior packet. The step 1 scripts are stdlib-only (step1_verify also uses numpy).

## Commands
```bash
git clone https://github.com/ibm/gist-neurips-2026 gist && git -C gist checkout ada446b79680f9739b36faafe64d6f98db4fc545
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match -r <prior-packet>/lor/requirements-lock.txt pyyaml
python3 check_sparse_relu_population.py                       # step 1, attached script (0.24 s)
.venv/bin/python step1_verify_population.py                   # step 1, independent check (4.7 s)
.venv/bin/python -W ignore step2_released_toy.py --repo gist --out results/step2   # step 2 (5.6 s wall)
.venv/bin/python step2_posthoc_sd.py                          # step 2, post-hoc SD only (9.1 s)
.venv/bin/python step3_extract_figure3.py sources/src_v4/figs/cora_kernel_convergence.pdf results/step3/figure3_digitized.csv
```

## Files
| Step | Code | Outputs / logs |
|---|---|---|
| 1 | `check_sparse_relu_population.py` (attached, unchanged, sha in `SHA256SUMS`), `step1_verify_population.py` | `results/step1_attached_script_output.json`, `logs/step1_attached_script.log`, `results/step1_verify_population.json` |
| 2 | `PROTOCOL_step2.md` (frozen and committed before the run, git `60c05f5`), `step2_released_toy.py`, `step2_posthoc_sd.py` | `results/step2/seed_level.csv` (60 rows: 2 laws × 2 pairs × 5 seeds × 3 widths), `results/step2/summary.json`, `results/step2/posthoc_sd_r8192.json`, `logs/step2_released_toy.log` |
| 3 | `step3_extract_figure3.py`, `FIGURE3_PROTOCOL_STATUS.md` | `results/step3/figure3_digitized.csv`, `logs/step3_release_grep.log` |
