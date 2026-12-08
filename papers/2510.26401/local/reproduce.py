"""Resume the Table 2 MOGP and R-MOGP comparison on UCI Energy Efficiency."""

import argparse
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pandas as pd


SCENARIOS = ("none", "uniform", "asymmetric")
METHODS = ("MOGP", "R-MOGP")
EPS = 0.10


def load_experiment(repo, output):
    path = repo / "experiments" / "energy_efficiency" / "energy_efficiency.py"
    spec = importlib.util.spec_from_file_location("energy_efficiency", path)
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)
    experiment.DATA_DIR = output / "data"
    experiment.METHODS = METHODS
    return experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("repo"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.smoke:
        output = output / "smoke"
    records_dir = output / "splits"
    records_dir.mkdir(parents=True, exist_ok=True)

    experiment = load_experiment(args.repo.resolve(), output)
    features, targets = experiment.load_energy()
    records = []
    for scenario in SCENARIOS:
        for split in range(1 if args.smoke else 10):
            data = experiment.make_split(features, targets, split, scenario, EPS)
            for method in METHODS:
                path = records_dir / f"{scenario}-{split:02d}-{method}.json"
                if path.exists():
                    record = json.loads(path.read_text(encoding="utf-8"))
                else:
                    print(f"{scenario}, split {split}, {method}", flush=True)
                    fit = experiment.run(method, *data, eps=EPS, maxiter=2 if args.smoke else None)
                    record = dict(scenario=scenario, split=split, method=method, **fit)
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(record, default=lambda number: number.item()), encoding="utf-8")
                    temporary.replace(path)
                records.append(record)
                print(f"  RMSE {record['rmse']:.5f}", flush=True)

    results = pd.DataFrame(records)
    results.to_csv(output / "energy_efficiency.csv", index=False)
    table = experiment.table_2(results, SCENARIOS)
    table.to_csv(output / "table2.csv")
    print(table.to_string(), flush=True)


if __name__ == "__main__":
    main()

