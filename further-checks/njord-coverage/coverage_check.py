"""Descriptive coverage and weighting check on the published matched Njord rows."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import random
from statistics import mean, median

GRID_SIZES = (5, 10)
BOOTSTRAP_SEED = 260515471
BLOCK_LENGTH = 4
REPLICATES = 10_000


def read_day(path):
    bins = {size: defaultdict(lambda: [0, 0.0, 0.0]) for size in GRID_SIZES}
    unique_rows = set()
    njord_sse = glo12_sse = 0.0
    count = 0
    cell_key = None
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["time"][:10], int(row["lead_day"]) + 1)
            if cell_key is None:
                cell_key = key
            if key != cell_key:
                raise ValueError(f"Mixed dates or leads in {path}")
            day, lead = key
            try:
                obs, njord, glo12 = map(float, (row["observation_value"], row["njord_value"], row["glo12_value"]))
            except ValueError:
                continue
            if not all(map(math.isfinite, (obs, njord, glo12))):
                continue
            lat, lon = float(row["latitude"]), float(row["longitude"])
            lon = ((lon + 180) % 360) - 180
            unique_rows.add((row["time"], lat, lon, float(row["depth"]), obs))
            njord_error, glo12_error = (njord - obs) ** 2, (glo12 - obs) ** 2
            njord_sse += njord_error
            glo12_sse += glo12_error
            count += 1
            for size, cells in bins.items():
                cell = (math.floor(min(lat + 90, 179.999999) / size), math.floor((lon + 180) / size))
                totals = cells[cell]
                totals[0] += 1
                totals[1] += njord_error
                totals[2] += glo12_error
    if not count:
        raise ValueError(f"No matched observations in {path}")
    balanced = {
        str(size): [mean(cell[i] / cell[0] for cell in cells.values()) for i in (1, 2)]
        for size, cells in bins.items()
    }
    return {
        "day": day, "lead": lead, "matched_rows": count, "exact_duplicate_rows": count - len(unique_rows),
        "occupied_5_degree_cells": len(bins[5]), "njord_sse": njord_sse, "glo12_sse": glo12_sse,
        "balanced_daily_mse": balanced,
    }


def bootstrap_delta(days, size):
    daily = [entry["balanced_daily_mse"][str(size)] for entry in days]
    n = len(daily)
    rand = random.Random(BOOTSTRAP_SEED)
    deltas = []
    for _ in range(REPLICATES):
        indices = [(start + offset) % n for start in (rand.randrange(n) for _ in range(math.ceil(n / BLOCK_LENGTH)))
                   for offset in range(BLOCK_LENGTH)][:n]
        estimates = [math.sqrt(mean(daily[j][i] for j in indices)) for i in (0, 1)]
        deltas.append(estimates[1] - estimates[0])
    deltas.sort()
    return [deltas[round(q * (REPLICATES - 1))] for q in (.025, .975)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the matched rows and original summary")
    args = parser.parse_args()
    saved = json.loads((args.results / "summary_0-5m.json").read_bytes())
    daily = sorted((read_day(path) for path in (args.results / "rows_0-5m").glob("*.csv.gz")),
                   key=lambda row: (row["lead"], row["day"]))
    assert len(daily) == len({(r["lead"], r["day"]) for r in daily}) == 104
    summary = {
        "status": "exploratory analysis of saved 2024 matched observations",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "block_weeks": BLOCK_LENGTH, "replicates": REPLICATES},
        "leads": {},
    }
    for lead in (1, 3):
        days = [row for row in daily if row["lead"] == lead]
        n = sum(row["matched_rows"] for row in days)
        archived = saved["glo12_matched_glo12_value"][str(lead)]
        assert len(days) == 52 and n == archived["matched_obs"]
        for model in ("njord", "glo12"):
            actual = math.sqrt(sum(day[f"{model}_sse"] for day in days) / n)
            assert math.isclose(actual, archived[f"rmse_{model}"], abs_tol=1e-10)
        result = {"matched_rows": n, "exact_duplicate_rows": sum(row["exact_duplicate_rows"] for row in days),
                  "coverage": {}, "weighting": {}}
        for label, keep in (("january", True), ("february_to_december", False)):
            part = [day for day in days if day["day"].startswith("2024-01") == keep]
            result["coverage"][label] = {
                "dates": len(part), "median_rows_per_date": median(day["matched_rows"] for day in part),
                "median_occupied_5_degree_cells": median(day["occupied_5_degree_cells"] for day in part),
            }
        for size in GRID_SIZES:
            njord, glo12 = [math.sqrt(mean(day["balanced_daily_mse"][str(size)][i] for day in days))
                            for i in (0, 1)]
            result["weighting"][str(size)] = {
                "njord_rmse": njord, "glo12_rmse": glo12, "glo12_minus_njord": glo12 - njord,
                "bootstrap_95_interval": bootstrap_delta(days, size),
            }
        summary["leads"][str(lead)] = result
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
