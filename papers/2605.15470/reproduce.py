"""Score the released Njord ensemble mean on OceanBench Class IV temperature."""

import argparse
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

from oceanbench.core.classIV import rmsd_class4_validation
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Variable
from oceanbench.core.references import observations as observations_source
from oceanbench.core.regions import GLOBAL_REGION_NAME, subset_dataset_to_region


DAY = "first_day_datetime"
LEAD = "lead_day_index"
LEADS = (1, 3, 5, 7, 10)
PAPER_NJORD = (0.470, 0.519, 0.844, 0.836, 0.912)
PAPER_GLO12 = (0.491, 0.570, 0.865, 0.881, 0.961)
TEMPERATURE = Variable.SEA_WATER_POTENTIAL_TEMPERATURE
OBSERVATIONS_MIRROR = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/observations2024"


def validate_chunks(store, selected, depth_count):
    expected = [
        store / "thetao" / f"{week}.0.{depth}.0.0"
        for week in selected
        for depth in range(depth_count)
    ]
    missing = [path.name for path in expected if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing temperature chunks, first missing: {missing[:5]}")


def score(store, weeks):
    with xr.open_zarr(store, consolidated=True, chunks={}) as source:
        if source.sizes[DAY] != 52 or source.sizes[LEAD] != 10:
            raise ValueError(f"Unexpected Njord evaluation dimensions: {dict(source.sizes)}")
        if not np.array_equal(source[LEAD].values, np.arange(10)):
            raise ValueError("The forecast lead coordinate must run from 0 to 9.")
        validate_chunks(store, range(weeks), source.sizes["depth"])
        source = source[["thetao"]].isel({DAY: slice(0, weeks)})
        if pd.Timestamp(source[DAY].values[0]) != pd.Timestamp("2024-01-03"):
            raise ValueError("Unexpected first forecast initialization date.")

        temperature = rename_dataset_with_standard_names(source)
        if TEMPERATURE.key() not in temperature:
            temperature = source.rename({"thetao": TEMPERATURE.key()})
        challenger = subset_dataset_to_region(temperature, GLOBAL_REGION_NAME)
        print(f"Initialization weeks: {weeks}. Opening OceanBench observations.", flush=True)
        with observations_source.observations(challenger) as obs:
            obs = subset_dataset_to_region(obs, GLOBAL_REGION_NAME)
            return rmsd_class4_validation(challenger, obs, variables=[TEMPERATURE])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("data/njord_forecasts.zarr"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--sample", action="store_true", help="Score the 2024-01-03 initialization only.")
    parser.add_argument("--observations-base", default=OBSERVATIONS_MIRROR)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.observations_base.rstrip("/")
    print(f"OceanBench observations source: {base}", flush=True)

    def observation_path(day):
        return f"{base}/{pd.Timestamp(day):%Y%m%d}.zarr"

    observations_source.observation_path = observation_path
    with dask.config.set(scheduler="synchronous"):
        table = score(args.store, 1 if args.sample else 52)
    table.to_csv(args.output / "class4_temperature.csv")
    row = table.loc[table.index.str.endswith("{0-5m}")]
    values = [row[f"Lead day {lead}"].iloc[0] for lead in LEADS]
    if not np.isfinite(values).all():
        raise ValueError("One or more lead days has no valid 0-5 m temperature score.")
    comparison = pd.DataFrame({"lead_day": LEADS, "reproduced_njord_c": values})
    if not args.sample:
        comparison["paper_njord_c"] = PAPER_NJORD
        comparison["paper_glo12_c"] = PAPER_GLO12
        comparison["njord_is_lower"] = comparison["reproduced_njord_c"] < comparison["paper_glo12_c"]
    comparison.to_csv(args.output / "table11.csv", index=False)
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

