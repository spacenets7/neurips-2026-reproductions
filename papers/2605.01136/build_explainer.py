"""Stage the Figure 2 chart and replay files for the local Hugging Face Space."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("space", type=Path)
    args = parser.parse_args()
    run = args.run
    space = args.space
    space.mkdir(parents=True, exist_ok=True)
    data_dir = run / "synthetic_paper_ready_fig1_fig2"
    trajectories = pd.read_csv(data_dir / "fig2_traj_data.csv")
    data = []
    for (family, model, target), group in trajectories.groupby(["family", "model", "target_eps"]):
        stats = group.groupby("epoch")["rel_gap"].agg(["mean", "std"])
        if list(stats.index) != list(range(101)) or len(group) != 505:
            raise ValueError(f"Expected five 100-step runs for {(family, model, target)}")
        data.append({
            "family": family, "model": model, "target": target,
            "distortion": float(group["eps_emp"].mean()),
            "mean": stats["mean"].round(10).tolist(), "std": stats["std"].round(10).tolist(),
        })
    if len(data) != 24:
        raise ValueError("The full Figure 2 sweep contains 24 groups")
    (space / "figure_data.js").write_text("const FIGURE_DATA = " + json.dumps(data) + ";\n", encoding="utf-8")
    for name in ("fig2_summary.csv", "independent_gap_check.json"):
        copy2(run / name, space / name)
    for name in ("fig2_traj_data.csv", "fig2_final_data.csv"):
        copy2(data_dir / name, space / name)
    copy2(data_dir / "figure2_paper_ready.png", space / "figure2.png")
    paper = Path(__file__).resolve().parent
    for name in ("reproduce.py", "requirements.txt"):
        copy2(paper / name, space / name)


if __name__ == "__main__":
    main()

