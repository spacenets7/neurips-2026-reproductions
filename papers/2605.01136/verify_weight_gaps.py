"""Independent verification of Paper 1 (2605.01136) Figure 2 weight gaps.

Recomputes ||W - Ws||_F / ||W||_F (1-layer) and the 2-layer analogue directly
from saved raw weight trajectories and cross-checks against synthetic_final CSVs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parent
OUT_DIR = PAPER_DIR / "outputs"
SYN_DIR = OUT_DIR / "synthetic_paper_ready_fig1_fig2"
WEIGHTS_DIR = OUT_DIR / "weights"


def recompute_one_layer(npz_path: Path) -> np.ndarray:
    d = np.load(npz_path)
    W = d["W"]
    Ws = d["Ws"]
    num = np.linalg.norm(W - Ws, ord="fro", axis=(1, 2))
    den = np.linalg.norm(W, ord="fro", axis=(1, 2))
    return num / (den + 1e-12)


def recompute_two_layer(npz_path: Path) -> np.ndarray:
    d = np.load(npz_path)
    W1, W2 = d["W1"], d["W2"]
    W1s, W2s = d["W1s"], d["W2s"]
    num_sq = (
        np.linalg.norm(W1 - W1s, ord="fro", axis=(1, 2)) ** 2
        + np.linalg.norm(W2 - W2s, ord="fro", axis=(1, 2)) ** 2
    )
    den_sq = (
        np.linalg.norm(W1, ord="fro", axis=(1, 2)) ** 2
        + np.linalg.norm(W2, ord="fro", axis=(1, 2)) ** 2
        + 1e-12
    )
    return np.sqrt(num_sq / den_sq)


def main() -> None:
    traj_df = pd.read_csv(SYN_DIR / "fig2_traj_data.csv")
    final_df = pd.read_csv(SYN_DIR / "fig2_final_data.csv")

    one_files = sorted(WEIGHTS_DIR.glob("one_layer_*.npz"))
    two_files = sorted(WEIGHTS_DIR.glob("two_layer_*.npz"))
    assert one_files and two_files, "Missing saved weight trajectory .npz files"

    max_diff_one = 0.0
    max_init_one = 0.0
    recomputed_one_finals = []
    for p in one_files:
        gaps = recompute_one_layer(p)
        reported = np.load(p)["reported_rel_gap"]
        max_diff_one = max(max_diff_one, float(np.max(np.abs(gaps - reported))))
        max_init_one = max(max_init_one, float(gaps[0]))
        recomputed_one_finals.append(float(gaps[-1]))

    max_diff_two = 0.0
    max_init_two = 0.0
    recomputed_two_finals = []
    for p in two_files:
        gaps = recompute_two_layer(p)
        reported = np.load(p)["reported_rel_gap"]
        max_diff_two = max(max_diff_two, float(np.max(np.abs(gaps - reported))))
        max_init_two = max(max_init_two, float(gaps[0]))
        recomputed_two_finals.append(float(gaps[-1]))

    csv_one_finals = final_df[final_df["model"] == "one-layer"]["final_rel_gap"].to_numpy()
    csv_two_finals = final_df[final_df["model"] == "two-layer"]["final_rel_gap"].to_numpy()
    csv_diff_one = float(np.max(np.abs(np.array(recomputed_one_finals) - csv_one_finals)))
    csv_diff_two = float(np.max(np.abs(np.array(recomputed_two_finals) - csv_two_finals)))

    summary = final_df.groupby(["family", "model", "target_eps"]).agg(
        eps_emp_mean=("eps_emp", "mean"),
        final_gap_mean=("final_rel_gap", "mean"),
        final_gap_std=("final_rel_gap", "std"),
    ).reset_index()

    report = {
        "n_one_layer_trajectories": len(one_files),
        "n_two_layer_trajectories": len(two_files),
        "max_init_gap_one_layer": max_init_one,
        "max_init_gap_two_layer": max_init_two,
        "max_abs_diff_vs_reported_one_layer": max_diff_one,
        "max_abs_diff_vs_reported_two_layer": max_diff_two,
        "max_abs_diff_vs_csv_one_layer": csv_diff_one,
        "max_abs_diff_vs_csv_two_layer": csv_diff_two,
        "final_gap_min": float(final_df["final_rel_gap"].min()),
        "final_gap_max": float(final_df["final_rel_gap"].max()),
    }
    (OUT_DIR / "independent_gap_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary.to_csv(OUT_DIR / "fig2_summary.csv", index=False)

    print("=== Independent Weight-Gap Verification ===")
    print(json.dumps(report, indent=2))
    print("\n=== Mean Final Relative Gap by Family / Model / Target Eps ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
