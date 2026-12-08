"""Reconstruct GIST Figure 3 from the paper's Cora/FastRP specification."""

import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import pickle
from urllib.request import urlopen

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse


CORA_URL = (
    "https://raw.githubusercontent.com/kimiyoung/planetoid/"
    "42d4a8b59d52366873cc685bb235c8a87fb77224/data/ind.cora.graph"
)
CORA_SHA256 = "58f13302f39dde8852dad6fe6d15b89b077b6d7f837626bce671ef80344b383d"


class GraphUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("builtins", "list"), ("__builtin__", "list")}:
            return list
        if (module, name) == ("collections", "defaultdict"):
            from collections import defaultdict

            return defaultdict
        raise pickle.UnpicklingError(f"Unexpected global: {module}.{name}")


def cora_adjacency(path):
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(CORA_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != CORA_SHA256:
            raise ValueError("Downloaded Cora graph failed its SHA-256 check")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    if hashlib.sha256(data).hexdigest() != CORA_SHA256:
        raise ValueError("Local Cora graph failed its SHA-256 check")
    graph = GraphUnpickler(io.BytesIO(data), encoding="latin1").load()
    edges = [(i, j) for i, neighbors in graph.items() for j in neighbors if i != j]
    row, col = np.asarray(edges).T
    shape = (2708, 2708)
    graph = sparse.csr_matrix((np.ones(len(edges)), (row, col)), shape=shape)
    graph = graph.maximum(graph.T)
    graph.data[:] = 1.0
    return graph


def exact_filter(adjacency, steps, mode):
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    if mode != "repo-centered":
        scale = sparse.diags(np.sqrt(inverse))
        transition = scale @ adjacency @ scale
    else:
        transition = sparse.diags(inverse) @ adjacency
    term = transition.toarray()
    summed = term.copy()
    for _ in range(1, steps):
        term = transition @ term
        summed += term
    if mode != "repo-centered":
        return summed.astype(np.float32)
    summed *= np.sqrt(inverse)[None, :]
    _, labels = sparse.csgraph.connected_components(adjacency, directed=False)
    for component in np.unique(labels):
        mask = labels == component
        rows = summed[mask]
        summed[mask] = rows - rows.mean(axis=0)
    return summed.astype(np.float32)


def normalize_embedding(embedding, mode):
    norms = np.linalg.norm(embedding, axis=1)
    valid = norms > 1e-12
    unit = np.divide(embedding, norms[:, None], out=np.zeros_like(embedding), where=valid[:, None])
    return unit, norms if mode == "paper" else valid.astype(embedding.dtype)


def weight_block(unit, key_norms, start, end):
    cosine = np.clip(unit[start:end] @ unit.T, -1.0, 1.0)
    kernel = (np.sqrt(np.maximum(0, 1 - cosine**2)) + (np.pi - np.arccos(cosine)) * cosine) / np.pi
    kernel *= (key_norms[start:end, None] > 1e-12) * key_norms[None, :]
    sums = kernel.sum(axis=1, keepdims=True)
    return np.divide(kernel, sums, out=np.zeros_like(kernel), where=sums > 0)


def sparse_projection(nodes, dim, rng):
    per_column = math.isqrt(nodes)
    rows = np.concatenate([rng.choice(nodes, per_column, replace=False) for _ in range(dim)])
    columns = np.repeat(np.arange(dim), per_column)
    signs = 2 * rng.integers(0, 2, len(rows)) - 1
    return sparse.csr_matrix((signs, (rows, columns)), shape=(nodes, dim), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--data", type=Path, default=Path("data/ind.cora.graph"))
    parser.add_argument("--dimensions", nargs="+", type=int, default=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--filter", choices=("paper", "paper-unit", "repo-centered"), default="paper")
    args = parser.parse_args()
    if args.seeds < 1 or min(args.dimensions) < 1:
        parser.error("Dimensions and seed count must be positive")
    args.output.mkdir(parents=True)
    graph = cora_adjacency(args.data)
    filtered = exact_filter(graph, steps=128, mode=args.filter)
    unit, key_norms = normalize_embedding(filtered, args.filter)
    node_count = graph.shape[0]
    blocks = [(start, min(start + 256, node_count)) for start in range(0, node_count, 256)]
    reference = [weight_block(unit, key_norms, *block) for block in blocks]
    ref_norm = math.sqrt(sum(np.linalg.norm(matrix) ** 2 for matrix in reference))
    print(f"Cora: {node_count} nodes, {graph.nnz} directed edges, 128 FastRP steps ({args.filter})", flush=True)

    raw_rows = []
    aggregate = []
    for projection in ("gaussian", "sparse"):
        for dim in args.dimensions:
            errors = []
            for seed in range(args.seeds):
                rng = np.random.default_rng(seed)
                if projection == "gaussian":
                    embedding = filtered @ rng.standard_normal((node_count, dim), dtype=np.float32)
                else:
                    embedding = (sparse_projection(node_count, dim, rng).T @ filtered.T).T
                unit_embedding, embedded_norms = normalize_embedding(embedding, args.filter)
                rel_error = math.sqrt(
                    sum(
                        np.linalg.norm(weight_block(unit_embedding, embedded_norms, *block) - exact) ** 2
                        for block, exact in zip(blocks, reference)
                    )
                ) / ref_norm
                raw_rows.append((projection, dim, seed, rel_error))
                errors.append(rel_error)
            row = (projection, dim, float(np.mean(errors)), float(np.std(errors)))
            aggregate.append(row)
            print(f"{projection:<9} r={dim:>4}: {row[2]:.5f} +/- {row[3]:.5f}", flush=True)

    for name, headers, rows in (
        ("seed_errors.csv", ("projection", "dimension", "seed", "relative_error"), raw_rows),
        ("summary.csv", ("projection", "dimension", "mean_error", "std_error"), aggregate),
    ):
        with (args.output / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(rows)

    fig, axis = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    for projection in ("gaussian", "sparse"):
        _, dimensions, means, stds = zip(*(row for row in aggregate if row[0] == projection))
        means = np.array(means)
        stds = np.array(stds)
        axis.plot(dimensions, means, "o-", label=projection)
        axis.fill_between(dimensions, means - stds, means + stds, alpha=0.15)
        if len(dimensions) > 1:
            slope = np.polyfit(np.log(dimensions), np.log(means), 1)[0]
            print(f"{projection} log-log slope: {slope:.4f}", flush=True)
    axis.set(xscale="log", yscale="log", xlabel="Projection dimension", ylabel="Relative Frobenius error")
    axis.legend()
    fig.savefig(args.output / "figure3.png", dpi=160)


if __name__ == "__main__":
    main()




