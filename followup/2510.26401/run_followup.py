"""Paired MOGP vs R-MOGP fits on UCI Energy Efficiency for the 2510.26401 follow-up (splits 40-69).

Re-uses the pinned upstream experiment unmodified (joshuarooijakkers/rmogp @ 4d5c871,
experiments/energy_efficiency/energy_efficiency.py): ``load_energy``, ``make_split`` (75/25 split,
train-only standardisation, contamination of 10% of the standardised heating-load training rows with
``np.random.default_rng(split)``), ``build_model`` and ``TOL``. Each fit is the body of upstream
``run()`` (``model.optimize(maxiter=None, tol=...)``) with extra bookkeeping:

* the split + contamination realisation is built once per (scenario, split) and hashed; both methods
  receive the same arrays, and the hashes are written to every row so pairing is checkable after resumes;
* the contamination realisation is checked against the clean split of the same ID (rows changed, shift);
* full OptimizeResult (status, message, nit, nfev, final objective, gradient inf/L2 norms) and the number
  of "penalty" evaluations (upstream ``rmogp.optim.lbfgs`` returns f=1e10, g=0 when the Cholesky fails or
  the loss is non-finite) are recorded. The penalty counter wraps ``scipy.optimize.minimize`` as seen from
  ``rmogp.optim`` and only observes the values returned by upstream's objective; it changes nothing;
* exceptions are caught and written as failure rows (status=-1) and are NOT retried on resume;
* every fit is appended to the CSV (flush + fsync) as soon as it finishes; finished keys are skipped.

Usage (from anywhere; CPU only, through the campaign lock):
    ~/campaign/tools/heavy rmogp-main ~/rmogp/.venv/bin/python -B run_followup.py \
        --scenarios none uniform asymmetric --splits 40-69 --tols repo --csv out/main/main_40_69.csv
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, default=Path.home() / "rmogp", help="pinned upstream checkout")
ap.add_argument("--scenarios", nargs="+", default=["none", "uniform", "asymmetric"])
ap.add_argument("--splits", nargs="+", default=["40-69"])
ap.add_argument("--methods", nargs="+", default=["MOGP", "R-MOGP"])
ap.add_argument("--tols", nargs="+", default=["repo"], help='"repo" (upstream TOL) and/or floats')
ap.add_argument("--threads", type=int, default=0, help="TF intra-op threads (0 = TF default)")
ap.add_argument("--max-fits", type=int, default=0, help="stop after this many new fits (bounded chunks)")
ap.add_argument("--csv", type=Path, required=True)
args = ap.parse_args()

if args.threads:
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

if args.threads:
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)

sys.path.insert(0, str(args.repo / "experiments" / "energy_efficiency"))
import energy_efficiency as ee  # noqa: E402  (upstream, unmodified)
import rmogp.optim as ropt  # noqa: E402
from rmogp.metrics import nlpd, rmse  # noqa: E402

EPS = 0.1        # upstream default --eps (10% contamination; also R-MOGP epsilon for heating load)
MAXITER = None   # upstream default --maxiter -> SciPy L-BFGS-B defaults (maxiter=maxfun=15000)
PENALTY = 1e10   # value upstream's objective returns on Cholesky failure / non-finite loss
FIELDS = ["scenario", "split", "method", "eps", "tol_setting", "tol", "rmse", "nlpd", "rmse_heating",
          "rmse_cooling", "runtime_s", "cpu_s", "threads", "nfev", "nit", "time_per_eval_s", "status", "success",
          "message", "final_objective", "grad_inf_norm", "grad_l2_norm", "n_penalty_evals", "final_is_penalty",
          "error", "init_params", "final_params", "weight_scale_c", "min_weight", "n_contaminated_rows",
          "contam_sha", "contam_mean_shift", "x_train_sha", "y_train_sha", "x_test_sha", "y_test_sha",
          "host", "finished_utc"]

# --- passive penalty counter around upstream's scipy.optimize.minimize call ---------------------------
_counter = {"n": 0}
_scipy_minimize = ropt.minimize


def _counting_minimize(fun, x0, *a, **kw):
    def wrapped(x, *fa):
        out = fun(x, *fa)
        if out[0] == PENALTY:
            _counter["n"] += 1
        return out
    return _scipy_minimize(wrapped, x0, *a, **kw)


ropt.minimize = _counting_minimize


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
    splits = parse_splits(args.splits)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
           "threads_arg": args.threads, "tf_intra": tf.config.threading.get_intra_op_parallelism_threads(),
           "tf_gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
           "upstream_file": str(Path(ee.__file__).resolve()),
           **{p: version(p) for p in ["numpy", "scipy", "scikit-learn", "tensorflow", "tf-keras",
                                      "tensorflow-probability", "gpflow", "pandas", "openpyxl"]}}
    print("ENV", json.dumps(env), flush=True)
    X, Y = ee.load_energy()
    data_file = ee.DATA_DIR / ee.FILENAME
    print(f"DATA X{X.shape} Y{Y.shape} file_sha256={hashlib.sha256(data_file.read_bytes()).hexdigest()}", flush=True)
    print(f"CONFIG scenarios={args.scenarios} eps={EPS} maxiter={MAXITER} repo_tol={ee.TOL} tols={args.tols} "
          f"methods={args.methods} splits={splits}", flush=True)

    done = set()
    if args.csv.exists():
        with args.csv.open() as f:
            done = {(r["scenario"], int(r["split"]), r["method"], r["tol_setting"]) for r in csv.DictReader(f)}
        print(f"RESUME {len(done)} rows already in {args.csv}", flush=True)
    new_file = not args.csv.exists()
    fh = args.csv.open("a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
        fh.flush()

    n_new = 0
    for scenario in args.scenarios:
        for split in splits:
            todo = [(t, m) for t in args.tols for m in args.methods if (scenario, split, m, t) not in done]
            if not todo:
                continue
            X_tr, Y_tr, X_te, Y_te = ee.make_split(X, Y, split, scenario, EPS)  # shared by both methods
            Y_clean = ee.make_split(X, Y, split, "none", EPS)[1]
            diff = Y_tr - Y_clean
            changed = np.any(diff != 0, axis=1)
            contam = dict(n_contaminated_rows=int(changed.sum()), contam_sha=sha(diff),
                          contam_mean_shift=repr(float(diff[changed, 0].mean())) if changed.any() else "")
            hashes = dict(x_train_sha=sha(X_tr), y_train_sha=sha(Y_tr), x_test_sha=sha(X_te), y_test_sha=sha(Y_te))
            for tol_setting, method in todo:
                if args.max_fits and n_new >= args.max_fits:
                    fh.close()
                    print(f"CHUNK_LIMIT reached after {n_new} new fits", flush=True)
                    return
                tol = ee.TOL[method] if tol_setting == "repo" else float(tol_setting)
                row = dict(scenario=scenario, split=split, method=method, eps=EPS, tol_setting=tol_setting, tol=tol,
                           threads=args.threads, host=platform.node(), **contam, **hashes)
                _counter["n"] = 0
                t0, c0 = time.perf_counter(), time.process_time()
                try:
                    model, opt_kwargs = ee.build_model(method, X_tr, Y_tr, eps=EPS)  # fresh model each fit
                    init = params(model)
                    t0, c0 = time.perf_counter(), time.process_time()
                    res = model.optimize(maxiter=MAXITER, tol=tol, **opt_kwargs)
                    runtime, cpu = time.perf_counter() - t0, time.process_time() - c0
                    mean, var = model.predict_y(X_te)
                    per_out = np.sqrt(np.mean((Y_te - mean) ** 2, axis=0))
                    jac = np.asarray(res.jac, dtype=float)
                    row.update(rmse=repr(rmse(Y_te, mean)), nlpd=repr(nlpd(Y_te, mean, var)),
                               rmse_heating=repr(float(per_out[0])), rmse_cooling=repr(float(per_out[1])),
                               runtime_s=runtime, cpu_s=cpu, nfev=int(res.nfev), nit=int(res.nit),
                               time_per_eval_s=runtime / max(int(res.nfev), 1), status=int(res.status),
                               success=bool(res.success), message=str(res.message),
                               final_objective=repr(float(res.fun)), grad_inf_norm=float(np.max(np.abs(jac))),
                               grad_l2_norm=float(np.linalg.norm(jac)), n_penalty_evals=_counter["n"],
                               final_is_penalty=bool(float(res.fun) == PENALTY), error="",
                               init_params=json.dumps(init), final_params=json.dumps(params(model)))
                    if method == "R-MOGP":
                        row["weight_scale_c"] = json.dumps(np.asarray(model.weights_["scale"]).tolist())
                        row["min_weight"] = repr(float(np.nanmin(model.weights)))
                except Exception as exc:  # recorded as a fit failure, not retried
                    row.update(runtime_s=time.perf_counter() - t0, cpu_s=time.process_time() - c0, status=-1,
                               success=False, message=f"EXCEPTION {type(exc).__name__}",
                               n_penalty_evals=_counter["n"],
                               error=json.dumps(traceback.format_exc()[-2000:]))
                row["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                writer.writerow(row)
                fh.flush()
                os.fsync(fh.fileno())
                n_new += 1
                print(f"FIT {scenario} split={split} {method} tol={tol:g} rmse={row.get('rmse')} "
                      f"runtime={row['runtime_s']:.2f}s cpu={row['cpu_s']:.2f}s nfev={row.get('nfev')} "
                      f"nit={row.get('nit')} status={row['status']} grad_inf={row.get('grad_inf_norm')} "
                      f"penalty={row['n_penalty_evals']} msg={row['message']!r}", flush=True)
    fh.close()
    import resource
    print(f"DONE new_fits={n_new} maxrss_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}", flush=True)


if __name__ == "__main__":
    main()
