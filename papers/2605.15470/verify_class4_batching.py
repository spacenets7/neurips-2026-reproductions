"""Offline parity check for the batched Njord scorer and pinned OceanBench."""

from pathlib import Path
from tempfile import TemporaryDirectory

import dask
import numpy as np
import pandas as pd
import xarray as xr

from oceanbench.core import classIV_support
from oceanbench.core.classIV import rmsd_class4_validation
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.references import observations as observations_source

from run_class4_batched import DAY, LEAD, SOURCE_OBS, TEMPERATURE, assert_scores_match, stream_scores


def main():
    first_days = pd.to_datetime(["2024-01-03", "2024-01-10"])
    days = pd.date_range(first_days[0], first_days[-1] + pd.Timedelta(days=10))
    lat, lon, depth, time = [value.key() for value in (Dimension.LATITUDE, Dimension.LONGITUDE, Dimension.DEPTH, Dimension.TIME)]
    key = TEMPERATURE.key()
    rng = np.random.default_rng(4125)
    challenger = xr.Dataset({
        key: ((DAY, LEAD, depth, lat, lon), rng.normal(size=(2, 10, 6, 4, 4))),
    }, coords={
        DAY: first_days, LEAD: np.arange(10), depth: [0.5, 3., 5., 20., 110., 550.],
        lat: [-2., -1., 1., 2.], lon: [-2., -1., 1., 2.],
    })

    with TemporaryDirectory() as temp, dask.config.set(scheduler="synchronous"):
        root = Path(temp)

        def obs_path(day):
            return str(root / f"{pd.Timestamp(day):%Y%m%d}.zarr")

        for day in days:
            observation_values = rng.normal(size=12)
            observation_values[0] = np.nan
            columns = {
                lat: rng.uniform(-1.5, 1.5, size=12),
                lon: rng.uniform(-1.5, 1.5, size=12),
                time: (day + pd.to_timedelta(np.arange(12)*2, unit="h")).strftime("%Y-%m-%dT%H:%M:%S").to_numpy(dtype="U19"),
                depth: np.tile([0.5, 2., 8., 110., 290., 400.], 2),
                key: observation_values,
            }
            for variable in (
                Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID, Variable.SEA_WATER_SALINITY,
                Variable.EASTWARD_SEA_WATER_VELOCITY, Variable.NORTHWARD_SEA_WATER_VELOCITY,
            ):
                columns[variable.key()] = np.zeros(12)
            xr.Dataset({name: ((SOURCE_OBS,), values) for name, values in columns.items()}).to_zarr(
                obs_path(day), mode="w", consolidated=True
            )

        previous = observations_source.observation_path
        try:
            observations_source.observation_path = obs_path
            with observations_source.observations(challenger) as obs:
                expected = rmsd_class4_validation(challenger, obs, variables=[TEMPERATURE])
                frame = classIV_support.create_class4_observations_dataframe(obs, key, key, 10)
                frame["model_value"] = classIV_support.interpolate_class4_model_to_observations(challenger[key], frame)
                expected_counts = classIV_support.compute_class4_rmsd_table(frame, key).set_index(
                    ["variable", "depth_bin", "lead_day"]
                )["count"].sort_index()
            classIV_support._CLASS4_OBSERVATIONS_CACHE.clear()
        finally:
            observations_source.observation_path = previous

        # Compare independently chunked runs and prove a complete run can resume
        # without reopening any observation stores.
        for batch_size in (4, 7):
            dest = root / f"batch-{batch_size}"
            meta = {"fixture": "two overlapping synthetic weekly forecasts"}
            totals, actual = stream_scores(challenger, obs_path, dest, batch_size, meta)
            assert_scores_match(actual, expected)
            actual_counts = totals.set_index(["variable", "depth_bin", "lead_day"])["count"].sort_index()
            pd.testing.assert_series_equal(actual_counts, expected_counts)

            def fail_if_reopened(day):
                raise AssertionError(f"Checkpoint reopened observation store {day}.")

            resumed_totals, resumed = stream_scores(challenger, fail_if_reopened, dest, batch_size, meta)
            pd.testing.assert_frame_equal(resumed_totals, totals)
            pd.testing.assert_frame_equal(resumed, actual)
    print("Passed overlapping windows, batch sizes 4 and 7, exact counts, and checkpoint replay.")


if __name__ == "__main__":
    main()
