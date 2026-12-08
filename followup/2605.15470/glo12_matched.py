"""Interpolate GLO12 forecasts to the exact 0-5 m observation rows scored for Njord.

Input: per-(obs_date, init) row files written by overlap_scorer.py --rows-dir (observation value, Njord
model value, time/lat/lon/depth, first_day, lead_day). Output: the same rows plus
  * glo12_value          -- OceanBench convention: lead_day_index k == position k on the GLO12 'time' axis
                            (this is how oceanbench.core.challenger_datasets.glo12() builds the challenger);
  * glo12_value_shift1   -- sensitivity: GLO12 time-axis position k+1. In the GLO12 stores position 0 is
                            valid at <init> 12:00, while OceanBench pairs lead_day_index 0 with observations
                            on <init>+1 day. NaN for lead 10 (no position 10).
GLO12 source: OceanBench CloudFerro mirror (same bucket as the observation mirror used for Table 11):
  https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/GLO12/<YYYYMMDD>.zarr
Only GLO12 depth levels 0 and 1 (0.494 m, 47.37 m) are read. For every observation shallower than the
second level, OceanBench's bracket vertical interpolation uses only these two levels, so the result is
identical to reading all 21 levels (asserted per file). Horizontal/vertical interpolation is the pinned
OceanBench classIV_support code.
"""

import argparse
import resource
import time
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

from oceanbench.core import classIV_support
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Variable
from oceanbench.core.remote_http import with_remote_http_retries

GLO12 = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/GLO12/{}.zarr"
KEY = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
DAY, LEAD = "first_day_datetime", "lead_day_index"


def glo12_slice(init, position, lead_day):
    def _open():
        ds = xr.open_dataset(GLO12.format(pd.Timestamp(init).strftime("%Y%m%d")), engine="zarr",
                             consolidated=True)
        if ds.sizes.get("time") != 10:
            raise ValueError(f"GLO12 store does not have 10 time steps: {dict(ds.sizes)}")
        depths = ds["depth"].values
        sub = ds[["thetao"]].isel(time=[position], depth=[0, 1]).load()
        ds.close()
        return sub, depths

    for attempt in range(6):  # the mirror occasionally fails transiently; retry any error
        try:
            sub, depths = with_remote_http_retries(f"GLO12 {init} t{position}", _open)
            break
        except Exception as error:
            if attempt == 5:
                raise
            print(f"  retry {attempt} GLO12 {init} t{position}: {type(error).__name__}: {error}", flush=True)
            time.sleep(10 * 2 ** attempt)
    sub = rename_dataset_with_standard_names(sub)
    if KEY not in sub:
        sub = sub.rename({"thetao": KEY})
    da = sub[KEY].rename({"time": LEAD}).assign_coords({LEAD: [lead_day]}).expand_dims({DAY: [np.datetime64(init, "ns")]})
    return da.transpose(DAY, LEAD, "depth", "latitude", "longitude"), depths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-shift", action="store_true", help="Skip the shift-by-one sensitivity column")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.rows_dir.glob("*.csv.gz")):
        out = args.output / path.name
        if out.is_file():
            print(f"{path.name}: resumed", flush=True)
            continue
        t0 = time.time()
        rows = pd.read_csv(path, parse_dates=["time", "first_day"])
        if rows.empty:
            rows.assign(glo12_value=[], glo12_value_shift1=[]).to_csv(out, index=False)
            continue
        assert rows["first_day"].nunique() == 1 and rows["lead_day"].nunique() == 1
        init = rows["first_day"].iloc[0].to_datetime64()
        lead_day = int(rows["lead_day"].iloc[0])
        frame = rows.rename(columns={"model_value": "njord_value"})
        for column, position in (("glo12_value", lead_day), ("glo12_value_shift1", lead_day + 1)):
            if column == "glo12_value_shift1" and (args.no_shift or position > 9):
                frame[column] = np.nan
                continue
            da, depths = glo12_slice(init, position, lead_day)
            if not (frame["depth"].max() < depths[1]):
                raise AssertionError("Row deeper than GLO12 level 1; two-level read would not be exact")
            frame[column] = classIV_support.interpolate_class4_model_to_observations(da, frame)
            del da
        frame.to_csv(out, index=False, float_format="%.9g")
        both = frame.dropna(subset=["njord_value", "glo12_value"])
        print(f"{path.name}: {len(frame)} rows, njord valid {frame['njord_value'].notna().sum()}, "
              f"glo12 valid {frame['glo12_value'].notna().sum()}, matched {len(both)}, "
              f"{time.time()-t0:.1f}s rss_peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB",
              flush=True)


if __name__ == "__main__":
    with dask.config.set(scheduler="synchronous"):
        main()
