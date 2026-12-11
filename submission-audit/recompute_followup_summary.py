"""Recompute the key submission comparisons from the saved run rows."""

import csv
import json
import math
import statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def saved(name):
    return json.loads((ROOT / name).read_bytes())


def spectral():
    source = "followup/2605.01136/"
    primary = rows(source + "main/pairs.csv")
    supplement = rows(source + "supplement_S1/pairs.csv")
    grouped = defaultdict(list)
    for row in primary:
        assert row["ncomp_dense"] == "1" and float(row["max_initial_gap"]) == 0
        grouped[row["family"], row["model"], float(row["target_eps"])].append(row)
    assert len(primary) == 408 and len(supplement) == 480 and len(grouped) == 24
    for row in rows(source + "main/cell_summary_target_grid.csv"):
        group = grouped[row["family"], row["model"], float(row["target_eps"])]
        assert math.isclose(statistics.mean(float(r["final_rel_gap"]) for r in group), float(row["final_gap_mean"]))
        assert math.isclose(statistics.mean(float(r["eps_emp"]) for r in group), float(row["eps_emp_mean"]))
    example = [
        [target, statistics.mean(float(r["eps_emp"]) for r in grouped["SBM", "one-layer", target])]
        for target in (0.18, 0.26, 0.36, 0.72)
    ]
    return {"primary_pairs": len(primary), "supplement_pairs": len(supplement), "sbm_one_layer_target_and_measured": example}


def gist():
    source = "followup/2603.16849/"
    law = {"coord": Fraction(1, 23), "rot": Fraction(5, 16)}
    exact = rows(source + "results/e2_exact_quadrature.csv")
    assert len(exact) == 6 and all(row["pass"] == "True" for row in exact)
    for row in exact:
        if row["law"] == "iid_li":
            continue
        expected = float(law[row["pair"]]) if row["law"] == "fixed_support" else 1 / (math.pi + 1)
        assert abs(float(row["released_cross"]) - expected) < 1e-5
    seeds = rows(source + "results/e3_seed_level.csv")
    expected = {(law, stream, pair, seed, width)
                for law, stream in (("sparse", "nested"), ("sparse", "direct"), ("gaussian", "nested"))
                for pair in ("coord", "rot") for seed in range(8101, 8141) for width in (256, 1024, 4096, 16384)}
    keys = {(row["law"], row["stream"], row["pair"], int(row["seed"]), int(row["r"])) for row in seeds}
    assert len(seeds) == len(keys) == len(expected) and keys == expected
    paper = [row for row in rows(source + "prior_audit/results/step3/figure3_digitized.csv")
             if row["r"] == "256" and row["projection"] in ("gaussian", "sparse_fastrp")]
    assert len(paper) == 2
    return {"controlled_populations": ["1/23", "5/16", "1/(1+pi)"], "seed_level_rows": len(seeds),
            "figure_3_digitized_at_width_256": {row["projection"]: float(row["mean_rel_frob_err"]) for row in paper}}


def treewalker():
    source = "followup/2610.03939/"
    for round_id in range(1, 6):
        log = (ROOT / f"{source}rounds/tw-main-r{round_id}/validate.log").read_text(encoding="utf-8")
        checks = [json.loads(line.removeprefix("oracle: ")) for line in log.splitlines() if line.startswith("oracle: ")]
        assert len(checks) == 16 and all(c["status"] == "pass" and c["output_vs_predict"]["mismatches"] == 0 for c in checks)
    data = rows(source + "main/main_cells.csv")
    cells = {(int(r["k"]), int(r["G"])): float(r["speedup_geo_mean"]) for r in data}
    assert len(cells) == 16 and min(cells.values()) > 1
    features, sizes = (1, 2, 4, 8), (4, 16, 64, 128)
    assert all(cells[k, b] > cells[k, a] for k in features for a, b in zip(sizes, sizes[1:]))
    assert all(cells[b, g] < cells[a, g] for g in sizes for a, b in zip(features, features[1:]))
    row = next(r for r in data if r["k"] == "2" and r["G"] == "128")
    return {"linux_oracle_checks": 80, "linux_speedups": [min(cells.values()), max(cells.values())],
            "k2_group128": [cells[2, 128], float(row["speedup_lo"]), float(row["speedup_hi"])]}


def rmogp():
    source = "followup/2510.26401/"
    main = rows(source + "out/main/main_40_69.csv")
    table = {(r["scenario"], int(r["split"]), r["method"]): r for r in main}
    assert len(main) == len(table) == 180
    result = {}
    for scenario in ("none", "uniform", "asymmetric"):
        first, second = [], []
        for split in range(40, 70):
            m, r = (table[scenario, split, method] for method in ("MOGP", "R-MOGP"))
            assert all(m[key] == r[key] for key in ("x_train_sha", "x_test_sha", "y_train_sha", "y_test_sha"))
            first.append(float(m["rmse"]))
            second.append(float(r["rmse"]))
        gaps = [r - m for r, m in zip(second, first, strict=True)]
        mean = statistics.mean(gaps)
        recorded = saved(source + "out/summary/summary.json")["scenarios"][scenario]
        assert math.isclose(mean, recorded["primary"]["mean_gap"], abs_tol=1e-12)
        wins = sum(gap < 0 for gap in gaps)
        assert wins == (15 if scenario == "none" else 30)
        result[scenario] = {"means": [statistics.mean(first), statistics.mean(second)], "robust_wins": wins}
        if scenario == "none":
            half_width = 1.6991270265 * statistics.stdev(gaps) / math.sqrt(len(gaps))
            interval = [mean - half_width, mean + half_width]
            assert all(abs(a - b) < 1e-10 for a, b in zip(interval, recorded["primary"]["t_ci90"], strict=True))
            assert all(-0.01 < x < 0.01 for x in interval)
            result[scenario]["paired_90_percent_interval"] = interval
    raw = rows("papers/2510.26401/local/results/energy_efficiency.csv")
    default_means = [
        round(statistics.mean(float(r["rmse"]) for r in raw if r["scenario"] == "none" and r["method"] == name), 3)
        for name in ("MOGP", "R-MOGP")
    ]
    assert default_means == [0.122, 0.132]
    result["default_clean_means"] = default_means
    return result


def njord():
    source = "followup/2605.15470/results/main/"
    report = saved(source + "summary_0-5m.json")
    scores = rows(source + "per_init_0-5m.csv")
    matched = rows(source + "glo12_matched_per_init_glo12_value.csv")
    result = {}
    for lead in ("1", "3"):
        current = [r for r in scores if r["lead"] == lead]
        shared = [r for r in matched if r["lead"] == lead]
        assert len(current) == len(shared) == len({r["init"] for r in current}) == 52
        n = sum(int(r["count"]) for r in current)
        rmse = math.sqrt(sum(float(r["squared_error_sum"]) for r in current) / n)
        count = sum(int(r["matched"]) for r in shared)
        a, b = (
            math.sqrt(sum(float(r[method]) for r in shared) / count)
            for method in ("sse_njord", "sse_glo12")
        )
        reference = report["glo12_matched_glo12_value"][lead]
        assert math.isclose(rmse, report["leads"][lead]["rmse"])
        assert count == reference["matched_obs"] and math.isclose(b - a, reference["delta_glo12_minus_njord"])
        assert b > a
        result[lead] = {"all_initializations": len(current), "njord_rmse": rmse, "matched_n": count, "glo12_minus_njord": b - a}
    return result


if __name__ == "__main__":
    checks = {f.__name__: f() for f in (spectral, gist, treewalker, rmogp, njord)}
    (OUT / "recomputed-results.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    for name, result in checks.items():
        print(name, json.dumps(result))
