"""Paired clean-data (scenario="none") MOGP vs R-MOGP fits on UCI Energy Efficiency.

Re-uses the repo's experiments/energy_efficiency/energy_efficiency.py (commit 4d5c871) unmodified
for data loading, 75/25 split with train-only standardisation, model construction (incl. eps=0.1
passed even for scenario="none") and default tolerances. Differences from the repo's ``run()``:
  * optional ``--tol`` overrides the repo tolerance (SciPy ``tol`` -> L-BFGS-B ftol and gtol);
  * the full OptimizeResult (status, message, nit, nfev, |grad|_inf) and initial/final
    hyperparameters are recorded;
  * each fit is appended to the CSV (flushed) as soon as it finishes; finished
    (split, method, tol) rows are skipped on restart.

Usage (repo root, CPU only):
    CUDA_VISIBLE_DEVICES="" python repro/run_paired.py --splits 10-39 --csv repro/out/sweep.csv
    CUDA_VISIBLE_DEVICES="" python repro/run_paired.py --splits 3 --tols repo 1e-9 --csv repro/out/seed3_tol.csv
"""

import argparse
import csv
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
EPS = 0.1          # repo default --eps
MAXITER = None     # repo default --maxiter -> SciPy L-BFGS-B default
METHODS = ["MOGP", "R-MOGP"]
FIELDS = ["scenario", "split", "method", "eps", "tol_setting", "tol", "rmse", "nlpd", "rmse_heating",
          "rmse_cooling", "runtime_s", "nfev", "nit", "time_per_eval_s", "status", "success", "message",
          "final_objective", "grad_inf_norm", "init_params", "final_params", "weight_scale_c",
          "x_train_sha", "y_train_sha", "x_test_sha", "y_test_sha", "finished_utc"]


def parse_splits(tokens):
    out = []
    for tok in tokens:
        if "-" in tok:
            a, b = map(int, tok.split("-"))
            out.extend(range(a, b + 1))
        else:
            out.append(int(tok))
    return out


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def params(model):
    return {k: np.asarray(p.numpy()).tolist() for k, p in model.parameters().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["10-39"])
    ap.add_argument("--tols", nargs="+", default=["repo"], help='"repo" (ee.TOL) and/or floats')
    ap.add_argument("--csv", type=Path, required=True)
    args = ap.parse_args()
    splits = parse_splits(args.splits)
    args.csv.parent.mkdir(parents=True, exist_ok=True)

    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
           "tf_gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
           **{p: version(p) for p in ["numpy", "scipy", "scikit-learn", "tensorflow", "tf-keras",
                                      "tensorflow-probability", "gpflow", "pandas", "openpyxl"]}}
    print("ENV", json.dumps(env), flush=True)
    X, Y = ee.load_energy()
    data_file = ee.DATA_DIR / ee.FILENAME
    print(f"DATA X{X.shape} Y{Y.shape} file_sha256={hashlib.sha256(data_file.read_bytes()).hexdigest()}", flush=True)
    print(f"CONFIG scenario={SCENARIO} eps={EPS} maxiter={MAXITER} repo_tol={ee.TOL} tols={args.tols} "
          f"splits={splits}", flush=True)

    done = set()
    if args.csv.exists():
        with args.csv.open() as f:
            done = {(int(r["split"]), r["method"], r["tol_setting"]) for r in csv.DictReader(f)}
        print(f"RESUME {len(done)} rows already in {args.csv}", flush=True)
    new_file = not args.csv.exists()
    fh = args.csv.open("a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
        fh.flush()

    for split in splits:
        X_tr, Y_tr, X_te, Y_te = data = ee.make_split(X, Y, split, SCENARIO, EPS)  # shared by both methods
        hashes = dict(x_train_sha=sha(X_tr), y_train_sha=sha(Y_tr), x_test_sha=sha(X_te), y_test_sha=sha(Y_te))
        for tol_setting in args.tols:
            for method in METHODS:
                if (split, method, tol_setting) in done:
                    continue
                tol = ee.TOL[method] if tol_setting == "repo" else float(tol_setting)
                model, opt_kwargs = ee.build_model(method, X_tr, Y_tr, eps=EPS)  # fresh model each fit
                init = params(model)
                start = time.perf_counter()
                res = model.optimize(maxiter=MAXITER, tol=tol, **opt_kwargs)
                runtime = time.perf_counter() - start
                mean, var = model.predict_y(X_te)
                per_out = np.sqrt(np.mean((Y_te - mean) ** 2, axis=0))
                row = dict(scenario=SCENARIO, split=split, method=method, eps=EPS, tol_setting=tol_setting, tol=tol,
                           rmse=repr(rmse(Y_te, mean)), nlpd=repr(nlpd(Y_te, mean, var)),
                           rmse_heating=repr(float(per_out[0])), rmse_cooling=repr(float(per_out[1])),
                           runtime_s=runtime, nfev=int(res.nfev), nit=int(res.nit),
                           time_per_eval_s=runtime / res.nfev, status=int(res.status), success=bool(res.success),
                           message=str(res.message), final_objective=repr(float(res.fun)),
                           grad_inf_norm=float(np.max(np.abs(res.jac))),
                           init_params=json.dumps(init), final_params=json.dumps(params(model)),
                           weight_scale_c=json.dumps(np.asarray(model.weights_["scale"]).tolist())
                           if method == "R-MOGP" else "",
                           finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **hashes)
                writer.writerow(row)
                fh.flush()
                os.fsync(fh.fileno())
                print(f"FIT split={split} method={method} tol={tol:g} rmse={row['rmse']} nlpd={row['nlpd']} "
                      f"runtime={runtime:.2f}s nfev={row['nfev']} nit={row['nit']} status={row['status']} "
                      f"grad_inf={row['grad_inf_norm']:.3g} msg={row['message']!r}", flush=True)
    fh.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
