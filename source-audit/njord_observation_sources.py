"""Compare shallow temperature coverage in the original and newer OceanBench archives."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
import gzip
import json
import sys
from pathlib import Path
from statistics import mean, median
from urllib.request import urlopen

import aiohttp
import fsspec
import numpy as np
import zarr

ARCHIVE = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public"
TEMPERATURE = "sea_water_potential_temperature"
PILOT_DATES = ("2024-01-04", "2024-01-25", "2024-02-01", "2024-02-08")


def count_rows(store):
    depth = store["depth"][:]
    finite = np.isfinite(store[TEMPERATURE][:])
    # The pinned Class IV scorer assigns -1 <= depth < 1 to "surface"
    # before retaining the remaining 0–5 m records in the 0–5 m bin.
    surface = finite & (depth >= -1) & (depth < 1)
    shallow = finite & (depth >= 1) & (depth < 5)
    return surface, shallow, {
        "total_rows": len(depth),
        "finite_temperature": int(finite.sum()),
        "surface_temperature": int(surface.sum()),
        "temperature_1_to_under_5m": int(shallow.sum()),
    }


def read_store(prefix, compact):
    locator = f"{ARCHIVE}/{prefix}/{compact}.zarr"
    mapping = fsspec.get_mapper(locator, client_kwargs={"timeout": aiohttp.ClientTimeout(total=30)})
    return zarr.open_consolidated(mapping, mode="r")


def matched_counts(path, expected_day):
    row_count = matched = 0
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["time"][:10] != expected_day:
                raise ValueError(f"Unexpected observation day in {path.name}")
            row_count += 1
            try:
                fields = [float(row[k]) for k in ("observation_value", "njord_value", "glo12_value")]
            except ValueError:
                continue
            matched += int(np.isfinite(fields).all())
    return {"archive_scorer_selected": row_count, "matched_njord_and_glo12": matched}


def key(time, lat, lon, depth):
    return (str(time)[:19].replace("T", " "), round(float(lat), 5), round(float(lon), 5), round(float(depth), 4))


def link_sources(store, mask, legacy_csv):
    # Collisions remain unassigned unless all temperature-matching rows give
    # the same source and platform. Record coverage alongside source counts.
    lookup = defaultdict(list)
    arrays = [store[k][:][mask] for k in ("time", "latitude", "longitude", "depth",
                                         TEMPERATURE, "platform_source", "platform_code")]
    for t, lat, lon, dep, temp, source, platform in zip(*arrays):
        lookup[key(t, lat, lon, dep)].append((float(temp), str(source), str(platform)))

    old_matched = ambiguous = unmatched = 0
    source_counts, platform_counts = Counter(), Counter()
    profile_depths = defaultdict(set)
    with gzip.open(legacy_csv, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                obs, njord, glo12 = (float(row[k]) for k in ("observation_value", "njord_value", "glo12_value"))
            except ValueError:
                continue
            if not np.isfinite([obs, njord, glo12]).all():
                continue
            old_matched += 1
            ids = {
                (source, platform) for temp, source, platform in lookup[key(
                    row["time"], row["latitude"], row["longitude"], row["depth"])]
                if abs(obs - temp) <= 1e-4
            }
            if len(ids) == 1:
                source, platform = ids.pop()
                source_counts[source] += 1
                if platform and platform.lower() not in {"unknown", "nan"}:
                    platform_counts[platform] += 1
                    profile_depths[(platform, row["time"])].add(round(float(row["depth"]), 4))
            elif ids:
                ambiguous += 1
            else:
                unmatched += 1
    assert old_matched == sum(source_counts.values()) + ambiguous + unmatched
    return {
        "matched_legacy_rows": old_matched,
        "linked_legacy_rows": sum(source_counts.values()),
        "ambiguous": ambiguous, "unlinked": unmatched,
        "counts_by_v2_platform_source": dict(source_counts.most_common()),
        "distinct_platform_codes": len(platform_counts),
        "distinct_platform_time_pairs": len(profile_depths),
        "mean_unique_depths_per_platform_time": mean(map(len, profile_depths.values())) if profile_depths else None,
        "median_unique_depths_per_platform_time": median(map(len, profile_depths.values())) if profile_depths else None,
    }


def compare_day(day, matched_dir):
    compact = date.fromisoformat(day).strftime("%Y%m%d")
    old = read_store("observations2024", compact)
    _, _, old_counts = count_rows(old)
    old_counts.update({
        "source": old.attrs.get("source"),
        "platform_columns": sorted(k for k in old.array_keys() if "platform" in k),
    })
    local, = sorted(matched_dir.glob(f"{compact}_*.csv.gz"))
    old_counts.update(matched_counts(local, day))
    if old_counts["archive_scorer_selected"] > old_counts["temperature_1_to_under_5m"]:
        raise ValueError(f"Saved rows exceed the source-bin count on {day}")

    new = read_store("observations2024-v2", compact)
    surface, shallow, new_counts = count_rows(new)
    provenance = new["platform_source"][:]
    for name, mask in (("surface_rows_by_source", surface), ("rows_1_to_under_5m_by_source", shallow)):
        labels, counts = np.unique(provenance[mask], return_counts=True)
        new_counts[name] = {str(label): int(n) for label, n in zip(labels, counts)}
        assert sum(new_counts[name].values()) == int(mask.sum())
    linked = link_sources(new, shallow, local)
    assert linked["matched_legacy_rows"] == old_counts["matched_njord_and_glo12"]
    manifest_url = f"{ARCHIVE}/observations2024-v2/{compact}.manifest.json"
    with urlopen(manifest_url, timeout=20) as response:
        manifest = json.load(response)
    new_counts.update({
        "basis": new.attrs.get("obs_basis_version"),
        "manifest_url": manifest_url,
        "row_counts_before_policy": manifest["row_counts_before_policy"],
        "row_counts_after_policy": manifest["row_counts_after_policy"],
    })
    print(f"{day}: source archives and saved scores checked", flush=True, file=sys.stderr)
    return {"date": day, "original": old_counts, "newer_basis": new_counts, "legacy_to_v2_linkage": linked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-dir", type=Path, required=True)
    parser.add_argument("--days", nargs="+", default=PILOT_DATES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda day: compare_day(day, args.matched_dir), args.days))
    report = {
        "scope": "Four-day exploratory audit. Row linkage uses time, rounded coordinates and depth, plus 0.0001 degree Celsius temperature agreement. Unlinked or ambiguous rows remain unassigned.",
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
