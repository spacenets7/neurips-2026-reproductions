"""Overlap-aware Njord Class IV temperature scorer (follow-up to arXiv 2605.15470, Table 11).

Scores observation-date x forecast-initialization cells separately. Two policies:

* ``earliest``: replays the pinned OceanBench selector (each observation goes to the
  earliest eligible initialization among all 52), using the published
  ``assign_first_day`` from ``papers/2605.15470/run_class4_batched.py``.
* ``all``: every initialization whose 10-day window contains the observation date is
  scored separately. A (observation, initialization) pair has exactly one lead, so each
  forecast-observation pair is used once per lead.

Selection, depth binning, horizontal/vertical interpolation and the RMSD table are the
pinned OceanBench functions (``oceanbench.core.classIV_support``), called exactly as the
published batched scorer calls them. The published scorer and checkpoints are only read.

Each completed cell set is written atomically to ``<output>/cells/<policy>/<obs>_<init>.json``
so runs resume. Optionally, per-observation 0-5 m rows (inputs to a matched GLO12
comparison) are written to ``<rows-dir>/<policy>/<obs>_<init>.csv.gz``.
"""

import argparse
import hashlib
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

PAPER_DIR = Path(__file__).resolve().parents[2] / "papers" / "2605.15470"
sys.path.insert(0, str(PAPER_DIR))

from oceanbench.core import classIV_support  # noqa: E402
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names  # noqa: E402
from oceanbench.core.dataset_utils import Dimension  # noqa: E402
from oceanbench.core.references import observations as observations_source  # noqa: E402
from oceanbench.core.regions import GLOBAL_REGION_NAME, subset_dataset_to_region  # noqa: E402
from oceanbench.core.remote_http import with_remote_http_retries  # noqa: E402

from reproduce import OBSERVATIONS_MIRROR  # noqa: E402  (published, read-only)
from run_class4_batched import DAY, LEAD, OBS, SOURCE_OBS, TEMPERATURE, assign_first_day  # noqa: E402

TIME = Dimension.TIME.key()
KEY = TEMPERATURE.key()
ONE_DAY = np.timedelta64(1, "D")
ROW_COLUMNS = ["time", "latitude", "longitude", "depth", "first_day", "lead_day", "depth_bin",
               "observation_value", "model_value"]


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def open_challenger(store):
    """Same preparation as the published score_store (standard names, global region)."""
    source = xr.open_zarr(store, consolidated=True, chunks={})
    if source.sizes[DAY] != 52 or not np.array_equal(source[LEAD].values, np.arange(10)):
        raise ValueError("Expected 52 Njord initializations and forecast leads numbered 0-9.")
    source = source[["thetao"]]
    temperature = rename_dataset_with_standard_names(source)
    if KEY not in temperature:
        temperature = source.rename({"thetao": KEY})
    return subset_dataset_to_region(temperature, GLOBAL_REGION_NAME)


def load_observation_day(url):
    """Open one daily observation store exactly as the published batch_statistics does."""
    def _open():
        with xr.open_mfdataset([url], engine="zarr", decode_cf=False, parallel=False,
                               concat_dim=SOURCE_OBS, combine="nested") as source:
            return source.load()
    source = with_remote_http_retries(f"observation day {url}", _open)
    observations = observations_source._assign_standard_names(source.rename({SOURCE_OBS: OBS}))
    times = pd.to_datetime(observations[TIME].values).to_numpy()
    return observations, times


def assignments(policy, times, first_days, lead_count, inits_available):
    """Yield (init, mask) pairs for one observation day."""
    if policy == "earliest":
        eligible, assigned = assign_first_day(times, first_days, lead_count)
        index = np.flatnonzero(eligible)
        for init in np.unique(assigned):
            if init in inits_available:
                mask = np.zeros(len(times), bool)
                mask[index[assigned == init]] = True
                yield init, mask
    elif policy == "all":
        for init in first_days:
            mask = (times >= init + ONE_DAY) & (times < init + ONE_DAY + lead_count * ONE_DAY)
            if mask.any() and init in inits_available:
                yield init, mask
    else:
        raise ValueError(policy)


def score_cell(observations, times, mask, init, model_init, lead_count, lead_filter):
    obs = observations.isel({OBS: mask}).assign_coords({
        TIME: (OBS, times[mask]),
        DAY: (OBS, np.full(int(mask.sum()), init)),
    })
    try:
        frame = classIV_support.create_class4_observations_dataframe(obs, KEY, KEY, lead_count)
    finally:
        classIV_support._CLASS4_OBSERVATIONS_CACHE.clear()
    if lead_filter is not None:
        frame = frame[frame["lead_day"].isin(lead_filter)]
    if frame.empty:
        return [], frame
    leads_here = sorted(frame["lead_day"].unique())
    missing = set(leads_here) - set(model_init[LEAD].values.tolist())
    if missing:
        raise ValueError(f"Model leads {missing} not loaded for init {init}")
    frame = frame.copy()
    frame["model_value"] = classIV_support.interpolate_class4_model_to_observations(
        model_init.sel({LEAD: leads_here}), frame)
    stats = classIV_support.compute_class4_rmsd_table(frame, KEY)
    stats["squared_error_sum"] = stats["rmsd"].pow(2) * stats["count"]
    valid = frame.dropna(subset=["model_value", "observation_value"])
    direct = (valid.assign(se=(valid["model_value"] - valid["observation_value"]) ** 2)
              .groupby(["depth_bin", "lead_day"])["se"].sum())
    stats["squared_error_sum_direct"] = [direct[(b, l)] for b, l in zip(stats["depth_bin"], stats["lead_day"])]
    return stats.drop(columns="rmsd").to_dict("records"), frame


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policy", choices=["earliest", "all"], required=True)
    p.add_argument("--inits", type=int, nargs="+", required=True, help="0-based init indices to score")
    p.add_argument("--obs-dates", nargs="*", default=None,
                   help="YYYY-MM-DD observation dates; default: dates implied by --leads for each init")
    p.add_argument("--leads", type=int, nargs="*", default=None,
                   help="1-based leads to keep (default: all 10)")
    p.add_argument("--rows-dir", type=Path, default=None, help="Write per-observation 0-5 m rows here")
    p.add_argument("--observations-base", default=OBSERVATIONS_MIRROR)
    p.add_argument("--timing-log", type=Path, default=None)
    args = p.parse_args()
    base = args.observations_base.rstrip("/")
    lead_filter = None if args.leads is None else [lead - 1 for lead in args.leads]

    challenger = open_challenger(args.store)
    first_days = challenger[DAY].values
    lead_count = challenger.sizes[LEAD]
    inits_available = set(first_days[args.inits])
    if args.obs_dates:
        obs_dates = [np.datetime64(d) for d in args.obs_dates]
    else:
        if lead_filter is None:
            raise SystemExit("--obs-dates required when --leads is not given")
        obs_dates = sorted({first_days[i] + (l + 1) * ONE_DAY for i in args.inits for l in lead_filter})

    out_dir = args.output / "cells" / args.policy
    out_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "published_runner_sha256": hashlib.sha256((PAPER_DIR / "run_class4_batched.py").read_bytes()).hexdigest(),
        "forecast_metadata_sha256": hashlib.sha256((args.store / ".zmetadata").read_bytes()).hexdigest(),
        "observations_base": base,
        "policy": args.policy,
        "leads": args.leads,
    }
    model = classIV_support.prepare_class4_model_variable(challenger[KEY], KEY)
    loaded = {}

    def model_for(init):
        if init not in loaded:
            loaded.clear()
            sel = model.sel({DAY: [init]})
            if lead_filter is not None:
                sel = sel.isel({LEAD: lead_filter})
            t = time.time()
            loaded[init] = sel.load()
            print(f"  loaded init {pd.Timestamp(init):%Y-%m-%d} leads {sel[LEAD].values.tolist()} "
                  f"in {time.time()-t:.1f}s rss_peak={peak_rss_mb():.0f}MB", flush=True)
        return loaded[init]

    for day in obs_dates:
        day = np.datetime64(day, "ns")
        label = pd.Timestamp(day).strftime("%Y%m%d")
        candidate = [init for init in first_days if init in inits_available
                     and init + ONE_DAY <= day < init + (lead_count + 1) * ONE_DAY]
        todo = [init for init in candidate
                if not (out_dir / f"{label}_{pd.Timestamp(init):%Y%m%d}.json").is_file()]
        if not todo:
            print(f"{label}: resumed", flush=True)
            continue
        t0 = time.time()
        observations, times = load_observation_day(f"{base}/{label}.zarr")
        t_obs = time.time() - t0
        print(f"{label}: {len(times):,} obs loaded in {t_obs:.1f}s", flush=True)
        for init, mask in assignments(args.policy, times, first_days, lead_count, inits_available):
            init_label = pd.Timestamp(init).strftime("%Y%m%d")
            path = out_dir / f"{label}_{init_label}.json"
            if path.is_file():
                continue
            lead_expected = int((day - init) / ONE_DAY) - 1
            if lead_filter is not None and lead_expected not in lead_filter:
                continue
            t1 = time.time()
            records, frame = score_cell(observations, times, mask, init, model_for(init), lead_count, lead_filter)
            leads_seen = sorted({r["lead_day"] for r in records})
            if leads_seen and leads_seen != [lead_expected]:
                raise AssertionError(f"{label}/{init_label}: leads {leads_seen} != {lead_expected}")
            if args.rows_dir is not None and not frame.empty:
                rows = frame[frame["depth_bin"] == "0-5m"][ROW_COLUMNS]
                rows_path = args.rows_dir / args.policy / f"{label}_{init_label}.csv.gz"
                rows_path.parent.mkdir(parents=True, exist_ok=True)
                rows.to_csv(rows_path, index=False, float_format="%.9g")
            payload = {
                **run_meta,
                "obs_date": pd.Timestamp(day).strftime("%Y-%m-%d"),
                "init": pd.Timestamp(init).strftime("%Y-%m-%d"),
                "lead_day_index": lead_expected,
                "lead": lead_expected + 1,
                "selected_observations": int(mask.sum()),
                "seconds_score": round(time.time() - t1, 2),
                "seconds_obs_load": round(t_obs, 2),
                "records": records,
            }
            atomic_write(path, json.dumps(payload, allow_nan=False))
            n05 = sum(r["count"] for r in records if r["depth_bin"] == "0-5m")
            print(f"  {label} <- init {init_label} lead {lead_expected+1}: {int(mask.sum()):,} selected, "
                  f"{n05} valid 0-5m, {time.time()-t1:.1f}s, rss_peak={peak_rss_mb():.0f}MB", flush=True)
            if args.timing_log:
                with open(args.timing_log, "a") as log:
                    log.write(json.dumps({"obs_date": payload["obs_date"], "init": payload["init"],
                                          "policy": args.policy, "obs_load_s": t_obs,
                                          "score_s": payload["seconds_score"],
                                          "peak_rss_mb": peak_rss_mb()}) + "\n")
        del observations, times


if __name__ == "__main__":
    with dask.config.set(scheduler="synchronous"):
        main()
