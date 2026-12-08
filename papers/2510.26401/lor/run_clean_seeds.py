"""Clean-data (scenario="none") MOGP vs R-MOGP on UCI Energy Efficiency, split seeds 0 and 1.

Re-uses the repo's own experiment code (experiments/energy_efficiency/energy_efficiency.py at
commit 4d5c871) for data loading, splitting/standardisation, model construction and optimiser
tolerances. The only difference from the repo's ``run()`` is that the full SciPy
OptimizeResult (status, message, nit, nfev) is recorded instead of only ``nfev``.

Usage (from the repo root, CPU only):
    CUDA_VISIBLE_DEVICES="" python repro/run_clean_seeds.py --splits 0 1 --out repro/out
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "energy_efficiency"))
import energy_efficiency as ee  # noqa: E402  (the repo's script, unmodified)
from rmogp.metrics import nlpd, rmse  # noqa: E402

SCENARIO = "none"
EPS = 0.1          # repo default --eps; passed to build_model even when scenario == "none"
MAXITER = None     # repo default --maxiter: None -> SciPy L-BFGS-B default (15000)
METHODS = ["MOGP", "R-MOGP"]


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def params(model):
    return {k: np.asarray(p.numpy()).tolist() for k, p in model.parameters().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", type=Path, default=ROOT / "repro" / "out")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "tf_gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
        **{p: version(p) for p in ["numpy", "scipy", "scikit-learn", "tensorflow", "tensorflow-probability",
                                   "gpflow", "pandas", "openpyxl"]},
    }
    print("ENV", json.dumps(env), flush=True)

    X, Y = ee.load_energy()
    data_file = ee.DATA_DIR / ee.FILENAME
    print(f"DATA X{X.shape} Y{Y.shape} nan={int(np.isnan(X).sum() + np.isnan(Y).sum())} "
          f"file_sha256={hashlib.sha256(data_file.read_bytes()).hexdigest()}", flush=True)
    print(f"CONFIG scenario={SCENARIO} eps={EPS} maxiter={MAXITER} tol={ee.TOL}", flush=True)

    records = []
    for split in args.splits:
        # One split per seed, shared by both methods (exactly as in ee.main()).
        X_tr, Y_tr, X_te, Y_te = data = ee.make_split(X, Y, split, SCENARIO, EPS)
        split_id = {"X_train": sha(X_tr), "Y_train": sha(Y_tr), "X_test": sha(X_te), "Y_test": sha(Y_te)}
        print(f"SPLIT {split} n_train={len(X_tr)} n_test={len(X_te)} "
              f"Ytrain_mean={Y_tr.mean(0).tolist()} Ytrain_std={Y_tr.std(0).tolist()} hashes={split_id}", flush=True)
        for method in METHODS:
            # --- identical to ee.run(), but keeps the whole OptimizeResult ---
            model, opt_kwargs = ee.build_model(method, *data[:2], eps=EPS)
            init = params(model)
            start = time.perf_counter()
            res = model.optimize(maxiter=MAXITER, tol=ee.TOL[method], **opt_kwargs)
            runtime = time.perf_counter() - start
            mean, var = model.predict_y(X_te)
            per_output = np.sqrt(np.mean((Y_te - mean) ** 2, axis=0))
            rec = dict(
                scenario=SCENARIO, split=split, method=method, eps=EPS,
                rmse=rmse(Y_te, mean), nlpd=nlpd(Y_te, mean, var),
                rmse_heating=float(per_output[0]), rmse_cooling=float(per_output[1]),
                runtime_s=runtime, nfev=int(res.nfev), nit=int(res.nit),
                time_per_eval_s=runtime / res.nfev,
                status=int(res.status), success=bool(res.success), message=str(res.message),
                final_objective=float(res.fun), grad_inf_norm=float(np.max(np.abs(res.jac))),
                init_params=init, final_params=params(model), split_hashes=split_id,
            )
            if method == "R-MOGP":
                rec["weight_scale_c"] = np.asarray(model.weights_["scale"]).tolist()
                rec["min_weight"] = float(np.nanmin(model.weights))
            records.append(rec)
            print("RESULT " + json.dumps({k: v for k, v in rec.items()
                                          if k not in ("init_params", "split_hashes")}), flush=True)

    (args.out / "results.json").write_text(json.dumps({"env": env, "records": records}, indent=2))
    print("\nSUMMARY (unrounded)")
    for r in records:
        print(f"split={r['split']} {r['method']:7s} rmse={r['rmse']!r} nlpd={r['nlpd']!r} "
              f"runtime={r['runtime_s']:.3f}s nfev={r['nfev']} nit={r['nit']} status={r['status']} ({r['message']})")


if __name__ == "__main__":
    main()
