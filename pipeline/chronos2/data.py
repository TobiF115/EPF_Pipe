"""Chronos-2 input series from the pipeline caches (shared by research and operations).

Only pandas/numpy, so it imports in both environments. All series are on a
regular 15-minute UTC grid:

* ``price`` / ``load_fc`` / ``exaa``: ENTSO-E day-ahead price, load forecast
  and EXAA price caches (``timestamp,<column>`` CSV files)
* ``wind_c0..4``: 10 m wind speed per cluster (hourly ICON values, linear in
  time within each run), ``rad_c0..4``: direct + diffuse radiation
* ``weather_issue``: start of the ICON run of every timestamp (UTC); ERA5
  rows have none and are flagged in ``weather_era5``
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

CLUSTERS = 5
WEATHER = tuple(f"wind_c{c}" for c in range(CLUSTERS)) + tuple(f"rad_c{c}" for c in range(CLUSTERS))
CLUSTER_COLUMNS = [f"cluster_{c}" for c in range(CLUSTERS)]


def read_market(path: Path, column: str) -> pd.Series:
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index, utc=True)
    series = frame[column].astype("float64").sort_index()
    return series[~series.index.duplicated(keep="last")]


def read_weather(weather_dir: Path, variable: str, runs: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """One ICON field, one run per delivery day.

    ``runs=None`` requires the store to hold a single run per delivery day;
    otherwise the first run of ``runs`` present for a delivery day is used.
    """
    frame = pd.read_parquet(Path(weather_dir) / f"{variable}.parquet")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["run_hour"] = frame["run_hour"].astype(str).str.zfill(2)
    if runs is None:
        counts = frame.groupby("delivery_date")[["issue_date", "run_hour"]].nunique()
        if (counts > 1).any().any():
            raise ValueError(f"{variable}: more than one ICON run per delivery day.")
    else:
        order = {str(run).zfill(2): rank for rank, run in enumerate(runs)}
        frame = frame[frame["run_hour"].isin(order)]
        rank = frame["run_hour"].map(order)
        best = rank.groupby(frame["delivery_date"]).transform("min")
        frame = frame[rank == best]
    return frame.set_index("timestamp").sort_index()


def weather_block(weather_dir: Path, runs: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """15-minute wind speed and radiation per cluster plus the run start."""
    u10 = read_weather(weather_dir, "u10", runs)
    v10 = read_weather(weather_dir, "v10", runs)
    direct = read_weather(weather_dir, "ASWDIR_S", runs)
    diffuse = read_weather(weather_dir, "ASWDIFD_S", runs)

    # Hourly instantaneous wind: speed per cluster, linear between full hours
    # of the same run (never across the boundary of two delivery days).
    speed = np.hypot(u10[CLUSTER_COLUMNS], v10[CLUSTER_COLUMNS].reindex(u10.index))
    speed.columns = [f"wind_c{c}" for c in range(CLUSTERS)]
    speed["delivery_date"] = u10["delivery_date"]
    wind_parts = []
    for _, block in speed.groupby("delivery_date"):
        hourly = block.drop(columns="delivery_date")
        quarter = pd.date_range(hourly.index.min(), hourly.index.max() + pd.Timedelta(minutes=45), freq="15min")
        wind_parts.append(hourly.reindex(quarter).interpolate(method="time", limit_direction="both"))
    wind = pd.concat(wind_parts)

    radiation = direct[CLUSTER_COLUMNS] + diffuse[CLUSTER_COLUMNS].reindex(direct.index)
    radiation.columns = [f"rad_c{c}" for c in range(CLUSTERS)]
    block = wind.join(radiation, how="outer")
    issue = pd.to_datetime(direct["issue_date"].astype(str)) + pd.to_timedelta(direct["run_hour"].astype(int), unit="h")
    block["weather_issue"] = issue.dt.tz_localize("UTC")
    return block


def combine_weather(icon: pd.DataFrame, era5: Optional[pd.DataFrame], grid: pd.DatetimeIndex) -> pd.DataFrame:
    """ICON forecasts where stored, ERA5 reanalysis only where no ICON run exists."""
    icon = icon.reindex(grid)
    columns = [c for c in icon.columns if c != "weather_issue"]
    frame = pd.DataFrame(index=grid)
    if era5 is not None and not era5.empty:
        era5 = era5.reindex(grid)
        use_era5 = icon["rad_c0"].isna() & era5["rad_c0"].notna()
        frame[columns] = icon[columns].where(~use_era5, era5[columns])
    else:
        use_era5 = pd.Series(False, index=grid)
        frame[columns] = icon[columns]
    frame["weather_issue"] = icon["weather_issue"]
    frame["weather_era5"] = use_era5.astype("float32")
    return frame
