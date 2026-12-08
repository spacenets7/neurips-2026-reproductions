"""Recompute the Njord evidence bundle's score tables from its batch checkpoints."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VARIABLE = "sea_water_potential_temperature"
LEADS = (1, 3, 5, 7, 10)
PAPER_NJORD = (0.470, 0.519, 0.844, 0.836, 0.912)
PAPER_GLO12 = (0.491, 0.570, 0.865, 0.881, 0.961)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_scope(folder, runner_sha, weeks):
    batches = folder / "batches"
    manifest = json.loads((batches / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["runner_sha256"] == runner_sha
    starts = [datetime.fromisoformat(value).date() for value in manifest["initializations"]]
    leads = manifest["lead_count"]
    assert len(starts) == weeks and leads == 10
    expected_starts = [datetime(2024, 1, 3).date() + timedelta(weeks=i) for i in range(weeks)]
    assert starts == expected_starts
    days = [starts[0] + timedelta(days=i) for i in range((starts[-1] - starts[0]).days + leads + 1)]
    batch_days = manifest["batch_days"]
    expected = [
        f"{days[i]:%Y%m%d}-{days[min(i + batch_days, len(days)) - 1]:%Y%m%d}.json"
        for i in range(0, len(days), batch_days)
    ]
    assert set(expected) == {p.name for p in batches.glob("*.json") if p.name != "manifest.json"}

    sse, counts, lead_batches = defaultdict(list), Counter(), defaultdict(list)
    for name in expected:
        rows = json.loads((batches / name).read_text(encoding="utf-8"))
        seen = set()
        for row in rows:
            key = row["variable"], row["depth_bin"], row["lead_day"]
            assert key[0] == VARIABLE and 0 <= key[2] < leads and key not in seen
            assert type(row["count"]) is int and row["count"] > 0
            assert math.isfinite(row["squared_error_sum"]) and row["squared_error_sum"] >= 0
            seen.add(key)
            sse[key].append(row["squared_error_sum"])
            counts[key] += row["count"]
            if key[1] == "0-5m":
                lead_batches[key[2] + 1].append(name.removesuffix(".json"))

    aggregate = read_csv(folder / "class4_temperature_counts.csv")
    by_key = {(r["variable"], r["depth_bin"], int(r["lead_day"])): r for r in aggregate}
    assert len(aggregate) == len(by_key) and set(counts) == set(by_key)
    scores = {}
    for key, count in counts.items():
        total = math.fsum(sse[key])
        score = math.sqrt(total / count)
        row = by_key[key]
        assert int(row["count"]) == count
        assert math.isclose(float(row["squared_error_sum"]), total, rel_tol=1e-12)
        assert math.isclose(float(row["rmsd"]), score, rel_tol=1e-12)
        scores[key] = score

    matrix_scores = {}
    for row in read_csv(folder / "class4_temperature.csv"):
        label = row.pop("")
        depth = label.rsplit("{", 1)[1].rstrip("}")
        for column, value in row.items():
            if value:
                lead = int(column.removeprefix("Lead day ")) - 1
                matrix_scores[VARIABLE, depth, lead] = float(value)
    assert set(matrix_scores) == set(scores)
    assert all(math.isclose(matrix_scores[k], v, rel_tol=1e-12) for k, v in scores.items())

    table = read_csv(folder / "table11.csv")
    assert tuple(int(r["lead_day"]) for r in table) == LEADS
    for index, row in enumerate(table):
        lead = int(row["lead_day"])
        key = VARIABLE, "0-5m", lead - 1
        assert int(row["valid_observations"]) == counts[key]
        assert math.isclose(float(row["reproduced_njord_c"]), scores[key], rel_tol=1e-12)
        if weeks == 52:
            assert float(row["paper_njord_c"]) == PAPER_NJORD[index]
            assert float(row["paper_glo12_c"]) == PAPER_GLO12[index]
            assert round(scores[key], 3) == PAPER_NJORD[index]
            assert scores[key] < PAPER_GLO12[index] and row["njord_is_lower"] == "True"
    return len(expected), scores, counts, lead_batches, manifest


def main():
    runner_sha = hashlib.sha256((ROOT / "run_class4_batched.py").read_bytes()).hexdigest()
    outputs = ROOT / "vm-run" / "outputs"
    runs = {
        name: verify_scope(outputs / name, runner_sha, weeks)
        for name, weeks in (("pilot-1", 1), ("pilot-2", 2), ("full", 52))
    }
    assert (ROOT / "reference" / "class4_temperature.csv").is_file()
    original_reference = read_csv(ROOT / "reference" / "class4_temperature.csv")
    assert len(original_reference) == 5
    for row in original_reference:
        depth = row.pop("").rsplit("{", 1)[1].rstrip("}")
        for column, value in row.items():
            key = VARIABLE, depth, int(column.removeprefix("Lead day ")) - 1
            assert math.isclose(float(value), runs["pilot-1"][1][key], rel_tol=1e-10, abs_tol=1e-10)
    assert len(runs["pilot-1"][1]) == len(runs["pilot-2"][1]) == 50
    assert len({(run[4]["forecast_metadata_sha256"], run[4]["observations_base"]) for run in runs.values()}) == 1
    # All three scopes use the first initialization's observations for leads 1–3.
    for lead in (1, 2, 3):
        key = VARIABLE, "0-5m", lead - 1
        assert len({run[2][key] for run in runs.values()}) == 1
        assert all(run[3][lead] == ["20240103-20240106"] for run in runs.values())
        assert len({run[1][key] for run in runs.values()}) == 1

    full_batches, scores, counts, _, manifest = runs["full"]
    assert full_batches == 92
    print("Verified", full_batches, "full-year checkpoints, all score cells and all observation counts.")
    print("Lead  RMSE (°C)  Valid observations   Paper Njord   Paper GLO12")
    for lead, njord, glo in zip(LEADS, PAPER_NJORD, PAPER_GLO12):
        key = VARIABLE, "0-5m", lead - 1
        print(f"{lead:>4}  {scores[key]:>9.5f}  {counts[key]:>18,}  {njord:>12.3f}  {glo:>12.3f}")
    print("Leads 1–3 have identical scores and counts in the 1-, 2-, and 52-week runs.")
    print(f"Forecast metadata SHA-256: {manifest['forecast_metadata_sha256']}")


if __name__ == "__main__":
    main()
