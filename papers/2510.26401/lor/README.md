# rmogp Table 2 clean-data audit (MOGP vs R-MOGP)

Repo: https://github.com/joshuarooijakkers/rmogp @ 4d5c871ed31410c3261a771c14284fe67905fcc5 (unmodified; these files live in `repro/`).
Environment: Linux, 2 vCPU, CPU only. Python 3.12.3, tensorflow 2.18.1, tf-keras 2.18.0, numpy 1.26.4, scipy 1.17.1,
scikit-learn 1.9.1, gpflow 2.11.3, tensorflow-probability 0.25.0 (full lock: requirements-lock.txt).
TF is pinned because an unpinned install resolves TF 2.22 + numpy 1.26 (gpflow needs numpy<2), which fails the NumPy C-API check and segfaults.

Setup and commands (from repo root):

    uv venv .venv --python 3.12 && . .venv/bin/activate
    uv pip install -e ".[experiments]" "tensorflow==2.18.1" "tf-keras==2.18.0"
    export CUDA_VISIBLE_DEVICES=""
    python repro/run_clean_seeds.py --splits 0 1 --out repro/out                                   # seeds 0,1 -> out/run.log, out/results.json
    python repro/run_paired.py --splits 3 --tols repo 1e-9 --csv repro/out/seed3_tol.csv            # tolerance check
    python repro/run_paired.py --splits 10-39 --tols repo --csv repro/out/sweep_10_39.csv           # 30 paired splits
    python repro/summarize_paired.py repro/out/sweep_10_39.csv                                     # -> out/sweep_10_39_summary.txt

All runs: scenario="none", eps=0.10, 75/25 split with train-only standardisation, pooled test RMSE over both outputs.
Raw logs keep TensorFlow's CUDA/cuInit start-up messages (no GPU present; harmless).
