"""Score the Njord temperature ensemble mean in resumable observation-date batches."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

from oceanbench.core import classIV_support
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.references import observations as observations_source
from oceanbench.core.regions import GLOBAL_REGION_NAME, subset_dataset_to_region
from oceanbench.core.remote_http import require_remote_dataset_dimensions, with_remote_http_retries

from reproduce import (
    DAY, LEAD, LEADS, OBSERVATIONS_MIRROR, PAPER_GLO12, PAPER_NJORD, TEMPERATURE,
    score as reference_score,
    validate_chunks,
)


TIME = Dimension.TIME.key()
OBS = "observations"
SOURCE_OBS = "obs"
GROUP = ["variable", "depth_bin", "lead_day"]


def assign_first_day(times, first_days, lead_count):
    """Select the earliest eligible run, as in OceanBench's overlap selector."""
    valid_from = first_days + np.timedelta64(1, "D")
    valid_until = valid_from + np.timedelta64(lead_count, "D")
    indices = np.searchsorted(valid_until, times, side="right")
    eligible = (indices < len(first_days)) & (times >= valid_from[np.minimum(indices, len(first_days) - 1)])
    return eligible, first_days[indices[eligible]]


def batch_statistics(challenger, urls):
    first_days = challenger[DAY].values
    lead_count = challenger.sizes[LEAD]
    key = TEMPERATURE.key()
    with xr.open_mfdataset(
        urls, engine="zarr", decode_cf=False, parallel=False,
        concat_dim=SOURCE_OBS, combine="nested",
    ) as source:
        require_remote_dataset_dimensions(source, [SOURCE_OBS], "observation batch open")
        observations = observations_source._assign_standard_names(source.rename({SOURCE_OBS: OBS}))
        times = pd.to_datetime(observations[TIME].values).to_numpy()
        eligible, assignments = assign_first_day(times, first_days, lead_count)
        observations = observations.isel({OBS: eligible}).assign_coords({
            TIME: (OBS, times[eligible]),
            DAY: (OBS, assignments),
        })
        try:
            frame = classIV_support.create_class4_observations_dataframe(observations, key, key, lead_count)
        finally:
            # The pinned implementation caches tables by dataset ID. Release each
            # batch so memory stays bounded and a recycled ID cannot reuse old data.
            classIV_support._CLASS4_OBSERVATIONS_CACHE.clear()

    if frame.empty:
        return []
    frame["model_value"] = np.nan
    model = classIV_support.prepare_class4_model_variable(challenger[key], key)
    for first_day, rows in frame.groupby("first_day", sort=False):
        # Load a single initialization once. Its forecast chunks hold all ten leads.
        week = model.sel({DAY: [first_day]}).load()
        frame.loc[rows.index, "model_value"] = classIV_support.interpolate_class4_model_to_observations(week, rows)
        del week
    stats = classIV_support.compute_class4_rmsd_table(frame, key)
    stats["squared_error_sum"] = stats["rmsd"].pow(2) * stats["count"]
    return stats.drop(columns="rmsd").to_dict("records")


def write_checkpoint(path, data):
    """Atomically publish a completed checkpoint, even if a run is interrupted."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def stream_scores(challenger, observation_url, output, batch_days, run_metadata):
    first_days = challenger[DAY].values
    lead_count = challenger.sizes[LEAD]
    if np.any(first_days[1:] <= first_days[:-1]):
        raise ValueError("Forecast initialization dates must be strictly increasing.")
    days = pd.date_range(first_days[0], first_days[-1] + np.timedelta64(lead_count, "D"), freq="D")
    batch_dir = output / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest = batch_dir / "manifest.json"
    config = {
        **run_metadata,
        "initializations": [pd.Timestamp(day).isoformat() for day in first_days],
        "lead_count": lead_count,
        "batch_days": batch_days,
    }
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Checkpoint inputs differ in {output}. Use a new output directory.")
    else:
        write_checkpoint(manifest, config)

    all_stats = []
    for offset in range(0, len(days), batch_days):
        batch = days[offset:offset + batch_days]
        label = f"{batch[0]:%Y%m%d}-{batch[-1]:%Y%m%d}"
        checkpoint = batch_dir / f"{label}.json"
        if checkpoint.is_file():
            records = json.loads(checkpoint.read_text(encoding="utf-8"))
            print(f"{label}: resumed", flush=True)
        else:
            print(f"{label}: reading and scoring", flush=True)
            urls = [observation_url(day) for day in batch]
            records = with_remote_http_retries(
                f"Njord observation batch {label}", lambda: batch_statistics(challenger, urls)
            )
            write_checkpoint(checkpoint, records)
            print(f"{label}: saved {sum(row['count'] for row in records):,} matched observations", flush=True)
        all_stats.extend(records)
    if not all_stats:
        raise ValueError("No usable temperature observations in the selected forecast windows.")
    totals = pd.DataFrame(all_stats).groupby(GROUP, as_index=False)[["squared_error_sum", "count"]].sum()
    totals["rmsd"] = np.sqrt(totals["squared_error_sum"] / totals["count"])
    return totals, classIV_support.format_class4_results(totals, lead_count)


def score_store(store, weeks, observation_url, output, batch_days, run_metadata):
    with xr.open_zarr(store, consolidated=True, chunks={}) as source:
        if source.sizes[DAY] != 52 or not np.array_equal(source[LEAD].values, np.arange(10)):
            raise ValueError("Expected 52 Njord initializations and forecast leads numbered 0–9.")
        validate_chunks(store, range(weeks), source.sizes["depth"])
        source = source[["thetao"]].isel({DAY: slice(None, weeks)})
        if pd.Timestamp(source[DAY].values[0]) != pd.Timestamp("2024-01-03"):
            raise ValueError("Unexpected first forecast initialization date.")
        temperature = rename_dataset_with_standard_names(source)
        if TEMPERATURE.key() not in temperature:
            temperature = source.rename({"thetao": TEMPERATURE.key()})
        challenger = subset_dataset_to_region(temperature, GLOBAL_REGION_NAME)
        return stream_scores(challenger, observation_url, output, batch_days, run_metadata)


def assert_scores_match(actual, expected):
    if set(actual.index) != set(expected.index) or set(actual.columns) != set(expected.columns):
        raise ValueError("Reference and batched results have different rows or forecast leads.")
    expected = expected.reindex(index=actual.index, columns=actual.columns)
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)
    print(f"Parity passed for {actual.size} OceanBench temperature results (including empty bins).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("data/njord_forecasts.zarr"))
    parser.add_argument("--output", type=Path, default=Path("outputs/batched"))
    parser.add_argument("--weeks", type=int, choices=range(1, 53), default=52, metavar="1–52")
    parser.add_argument("--batch-days", type=int, default=4)
    parser.add_argument("--observations-base", default=OBSERVATIONS_MIRROR)
    parser.add_argument("--expected", type=Path, help="Saved legacy Class IV temperature CSV to compare.")
    parser.add_argument("--check-reference", action="store_true", help="Repeat the legacy scorer for a 1–2 week parity check.")
    args = parser.parse_args()
    if args.batch_days < 1:
        parser.error("--batch-days must be positive.")
    if args.check_reference and args.weeks > 2:
        parser.error("Use --check-reference with --weeks 1 or 2 to keep the legacy check bounded.")
    base = args.observations_base.rstrip("/")

    def observation_url(day):
        return f"{base}/{pd.Timestamp(day):%Y%m%d}.zarr"

    metadata = {
        "store": str(args.store.resolve()),
        "forecast_metadata_sha256": hashlib.sha256((args.store / ".zmetadata").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "observations_base": base,
    }
    print(f"Scoring {args.weeks} initialization weeks in batches of {args.batch_days} days from {base}", flush=True)
    with dask.config.set(scheduler="synchronous"):
        totals, table = score_store(args.store, args.weeks, observation_url, args.output, args.batch_days, metadata)
        if args.expected:
            assert_scores_match(table, pd.read_csv(args.expected, index_col=0))
        if args.check_reference:
            previous_url = observations_source.observation_path
            try:
                observations_source.observation_path = observation_url
                assert_scores_match(table, reference_score(args.store, args.weeks))
            finally:
                observations_source.observation_path = previous_url
                classIV_support._CLASS4_OBSERVATIONS_CACHE.clear()

    table.to_csv(args.output / "class4_temperature.csv")
    totals.to_csv(args.output / "class4_temperature_counts.csv", index=False)
    near_surface = table.loc[table.index.str.endswith("{0-5m}")]
    values = [near_surface[f"Lead day {lead}"].iloc[0] for lead in LEADS]
    if not np.isfinite(values).all():
        raise ValueError("One or more Table 11 leads has no valid 0–5 m temperature score.")
    lead_counts = totals[totals["depth_bin"] == "0-5m"].set_index("lead_day")["count"]
    comparison = pd.DataFrame({
        "lead_day": LEADS, "reproduced_njord_c": values,
        "valid_observations": [int(lead_counts[lead - 1]) for lead in LEADS],
    })
    if args.weeks == 52:
        comparison["paper_njord_c"] = PAPER_NJORD
        comparison["paper_glo12_c"] = PAPER_GLO12
        comparison["njord_is_lower"] = comparison["reproduced_njord_c"] < comparison["paper_glo12_c"]
    comparison.to_csv(args.output / "table11.csv", index=False)
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
