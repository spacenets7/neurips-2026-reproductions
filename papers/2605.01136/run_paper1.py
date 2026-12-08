"""Run Paper 1 (2605.01136) synthetic_final.py with raw weight-trajectory capture.

Keeps repo/ untouched at the pinned commit while recording per-epoch dense and
sparsified weight matrices (W, Ws for 1-layer; W1, W2, W1s, W2s for 2-layer)
so a second independent script can recompute the relative parameter gaps.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_DIR = PAPER_DIR / "repo"
OUT_DIR = PAPER_DIR / "outputs"
WEIGHTS_DIR = OUT_DIR / "weights"

sys.path.insert(0, str(REPO_DIR))
import synthetic_final as sf  # noqa: E402


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT_DIR)

    orig_one = sf.run_one_layer_training
    orig_two = sf.run_two_layer_training
    run_counter = {"one": 0, "two": 0}

    def tracked_one_layer(
        S: np.ndarray,
        Ss: np.ndarray,
        X: np.ndarray,
        Y: np.ndarray,
        out_dim: int,
        epochs: int,
        lr: float,
        weight_decay: float,
        grad_clip: float,
        seed: int,
    ):
        rng = np.random.default_rng(seed)
        W = 0.10 * rng.standard_normal((X.shape[1], out_dim))
        Ws = W.copy()

        W_traj = []
        Ws_traj = []
        traj_dense = []
        traj_sparse = []
        rel_gap = []

        for t in range(epochs + 1):
            F = S @ X @ W
            Fs = Ss @ X @ Ws

            W_traj.append(W.copy())
            Ws_traj.append(Ws.copy())
            traj_dense.append(F.copy())
            traj_sparse.append(Fs.copy())
            rel_gap.append(np.linalg.norm(W - Ws, ord="fro") / (np.linalg.norm(W, ord="fro") + 1e-12))

            if t == epochs:
                break

            G = X.T @ S.T @ (F - Y) / X.shape[0] + weight_decay * W
            Gs = X.T @ Ss.T @ (Fs - Y) / X.shape[0] + weight_decay * Ws
            G = sf.clip_grad(G, grad_clip)
            Gs = sf.clip_grad(Gs, grad_clip)
            W -= lr * G
            Ws -= lr * Gs

        idx = run_counter["one"]
        run_counter["one"] += 1
        np.savez_compressed(
            WEIGHTS_DIR / f"one_layer_idx{idx:03d}_seed{seed}.npz",
            W=np.asarray(W_traj, dtype=np.float64),
            Ws=np.asarray(Ws_traj, dtype=np.float64),
            reported_rel_gap=np.asarray(rel_gap, dtype=np.float64),
            seed=np.int64(seed),
            idx=np.int64(idx),
        )
        return np.array(rel_gap), np.array(traj_dense), np.array(traj_sparse)

    def tracked_two_layer(
        S: np.ndarray,
        Ss: np.ndarray,
        X: np.ndarray,
        Y: np.ndarray,
        hidden_dim: int,
        out_dim: int,
        epochs: int,
        lr: float,
        weight_decay: float,
        grad_clip: float,
        seed: int,
    ):
        rng = np.random.default_rng(seed)
        W1 = 0.10 * rng.standard_normal((X.shape[1], hidden_dim))
        W2 = 0.10 * rng.standard_normal((hidden_dim, out_dim))
        W1s = W1.copy()
        W2s = W2.copy()

        W1_traj, W2_traj = [], []
        W1s_traj, W2s_traj = [], []
        rel_gap = []
        traj_dense = []
        traj_sparse = []

        for t in range(epochs + 1):
            A1 = S @ X @ W1
            H = sf.relu(A1)
            F = S @ H @ W2

            A1s = Ss @ X @ W1s
            Hs = sf.relu(A1s)
            Fs = Ss @ Hs @ W2s

            W1_traj.append(W1.copy())
            W2_traj.append(W2.copy())
            W1s_traj.append(W1s.copy())
            W2s_traj.append(W2s.copy())
            traj_dense.append(F.copy())
            traj_sparse.append(Fs.copy())

            num = np.linalg.norm(W1 - W1s, ord="fro") ** 2 + np.linalg.norm(W2 - W2s, ord="fro") ** 2
            den = np.linalg.norm(W1, ord="fro") ** 2 + np.linalg.norm(W2, ord="fro") ** 2 + 1e-12
            rel_gap.append(np.sqrt(num / den))

            if t == epochs:
                break

            E = (F - Y) / X.shape[0]
            G2 = H.T @ S.T @ E + weight_decay * W2
            dH = (S.T @ E) @ W2.T
            dA1 = dH * (A1 > 0)
            G1 = X.T @ S.T @ dA1 + weight_decay * W1

            Es = (Fs - Y) / X.shape[0]
            G2s = Hs.T @ Ss.T @ Es + weight_decay * W2s
            dHs = (Ss.T @ Es) @ W2s.T
            dA1s = dHs * (A1s > 0)
            G1s = X.T @ Ss.T @ dA1s + weight_decay * W1s

            G1 = sf.clip_grad(G1, grad_clip)
            G2 = sf.clip_grad(G2, grad_clip)
            G1s = sf.clip_grad(G1s, grad_clip)
            G2s = sf.clip_grad(G2s, grad_clip)

            W1 -= lr * G1
            W2 -= lr * G2
            W1s -= lr * G1s
            W2s -= lr * G2s

        idx = run_counter["two"]
        run_counter["two"] += 1
        np.savez_compressed(
            WEIGHTS_DIR / f"two_layer_idx{idx:03d}_seed{seed}.npz",
            W1=np.asarray(W1_traj, dtype=np.float64),
            W2=np.asarray(W2_traj, dtype=np.float64),
            W1s=np.asarray(W1s_traj, dtype=np.float64),
            W2s=np.asarray(W2s_traj, dtype=np.float64),
            reported_rel_gap=np.asarray(rel_gap, dtype=np.float64),
            seed=np.int64(seed),
            idx=np.int64(idx),
        )
        return np.array(rel_gap), np.array(traj_dense), np.array(traj_sparse)

    sf.run_one_layer_training = tracked_one_layer
    sf.run_two_layer_training = tracked_two_layer
    try:
        sf.main()
    finally:
        sf.run_one_layer_training = orig_one
        sf.run_two_layer_training = orig_two


if __name__ == "__main__":
    main()
