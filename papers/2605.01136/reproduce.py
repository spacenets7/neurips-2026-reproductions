"""Reproduce Figure 2 with the pinned authors' code and audit its weights."""

import argparse
from functools import wraps
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd


COMMIT = "06032f75ce27a69efe48d44fb87df185a781a9a5"
SOURCE = (
    "https://raw.githubusercontent.com/chimeraki/"
    "Spectral-Sparsification-Preserves-Representation-Geometry/"
    f"{COMMIT}/synthetic_final.py"
)
SHA256 = "5b640f27a7d4560b7ff6c4d1e8aac8ede3d0a5898932ae6d568f7863a6c358a9"


def load_author_module(output, local_source):
    if local_source is None:
        with urlopen(SOURCE, timeout=60) as response:
            source = response.read()
    else:
        source = local_source.read_bytes()
    source = source.replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError(f"Source does not match the pinned GitHub commit {COMMIT}")

    path = output / "_author_synthetic_final.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("_author_synthetic_final", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def record_weights(train, names, model, weights_dir, records):
    @wraps(train)
    def run(*args, **kwargs):
        snapshots = {name: [] for name in names}

        def on_line(frame, event, _arg):
            if event == "line":
                values = frame.f_locals
                if values.get("t") == len(snapshots[names[0]]):
                    for name in names:
                        snapshots[name].append(values[name].copy())
            return on_line

        def on_call(frame, event, _arg):
            return on_line if event == "call" and frame.f_code is train.__code__ else None

        previous = sys.gettrace()
        sys.settrace(on_call)
        try:
            result = train(*args, **kwargs)
        finally:
            sys.settrace(previous)

        index = len(records[model])
        path = weights_dir / f"{model}-{index:03d}.npz"
        if len(snapshots[names[0]]) != len(result[0]):
            raise RuntimeError(f"Incomplete weight capture for {path.name}")
        np.savez_compressed(path, **{name: np.stack(snapshots[name]) for name in names})
        records[model].append(path)
        return result

    return run


def audit(output, records):
    raw = output / "synthetic_paper_ready_fig1_fig2"
    trajectories = pd.read_csv(raw / "fig2_traj_data.csv")
    finals = pd.read_csv(raw / "fig2_final_data.csv")
    metrics = {}
    for model, paths in records.items():
        computed = []
        for path in paths:
            with np.load(path, allow_pickle=False) as weights:
                dense_names = ["W"] if model == "one-layer" else ["W1", "W2"]
                dense = np.hstack([weights[key].reshape(len(weights[key]), -1) for key in dense_names])
                sparse = np.hstack([weights[key + "s"].reshape(len(weights[key]), -1) for key in dense_names])
            if not np.array_equal(dense[0], sparse[0]):
                raise ValueError(f"Initialization mismatch in {path.name}")
            computed.append(np.linalg.norm(dense - sparse, axis=1) / np.linalg.norm(dense, axis=1))

        errors = np.stack(computed)
        published = trajectories.loc[trajectories.model.eq(model), "rel_gap"].to_numpy()
        published_final = finals.loc[finals.model.eq(model), "final_rel_gap"].to_numpy()
        np.testing.assert_allclose(errors.ravel(), published, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(errors[:, -1], published_final, rtol=1e-10, atol=1e-12)
        metrics[model] = {
            "trajectories": len(paths),
            "epochs": errors.shape[1] - 1,
            "max_initial_gap": float(errors[:, 0].max()),
            "final_gap_min": float(errors[:, -1].min()),
            "final_gap_max": float(errors[:, -1].max()),
            "max_abs_delta_from_author_trajectory": float(np.max(np.abs(errors.ravel() - published))),
        }

    summary = finals.groupby(["family", "model", "target_eps"]).agg(
        eps_emp_mean=("eps_emp", "mean"),
        final_gap_mean=("final_rel_gap", "mean"),
        final_gap_std=("final_rel_gap", "std"),
        repeats=("final_rel_gap", "size"),
    ).reset_index()
    (output / "independent_gap_check.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    summary.to_csv(output / "fig2_summary.csv", index=False)
    print(json.dumps(metrics, indent=2), flush=True)
    print(summary.to_string(index=False), flush=True)


def run_figure2(author, output):
    cfg = author.Config()
    a_sbm, labels_sbm = author.make_weighted_sbm(
        cfg.n_per_sbm, cfg.p_in, cfg.p_out, cfg.weight_low, cfg.weight_high,
        seed=cfg.master_seed + 1,
    )
    x_sbm = author.make_class_structured_features(
        labels_sbm, cfg.feature_dim_sbm, cfg.feature_noise_std, seed=cfg.master_seed + 2
    )
    a_geo, labels_geo = author.make_geometric_graph(
        cfg.n_per_geo, cfg.geo_dim, cfg.geo_k, seed=cfg.master_seed + 3
    )
    x_geo = author.make_class_structured_features(
        labels_geo, cfg.feature_dim_geo, cfg.feature_noise_std, seed=cfg.master_seed + 4
    )
    _, traj_sbm, final_sbm = author.run_fig2_family(
        "SBM", a_sbm, x_sbm, cfg, search_seed=cfg.master_seed + 70, repeat_seed_base=cfg.master_seed + 80
    )
    _, traj_geo, final_geo = author.run_fig2_family(
        "Geometric", a_geo, x_geo, cfg, search_seed=cfg.master_seed + 90, repeat_seed_base=cfg.master_seed + 100
    )
    trajectories = pd.concat([traj_sbm, traj_geo], ignore_index=True)
    finals = pd.concat([final_sbm, final_geo], ignore_index=True)
    data_dir = output / cfg.outdir
    data_dir.mkdir()
    trajectories.to_csv(data_dir / "fig2_traj_data.csv", index=False)
    finals.to_csv(data_dir / "fig2_final_data.csv", index=False)
    author.plot_fig2(trajectories, finals, data_dir / "figure2_paper_ready.pdf", data_dir / "figure2_paper_ready.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--author-source", type=Path, help="Use a local copy of the pinned authors' script.")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    weights_dir = output / "weights"
    weights_dir.mkdir()
    author = load_author_module(output, args.author_source)
    records = {"one-layer": [], "two-layer": []}
    author.run_one_layer_training = record_weights(
        author.run_one_layer_training, ("W", "Ws"), "one-layer", weights_dir, records
    )
    author.run_two_layer_training = record_weights(
        author.run_two_layer_training, ("W1", "W2", "W1s", "W2s"), "two-layer", weights_dir, records
    )
    print(f"Source {COMMIT}, SHA-256 {SHA256}, Python {sys.version.split()[0]}", flush=True)
    run_figure2(author, output)
    audit(output, records)


if __name__ == "__main__":
    main()

