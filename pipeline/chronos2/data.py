"""Chronos-2 input series from the pipeline caches (shared by research and operations).

Only pandas/numpy, so it imports in both environments. All series are on a
regular 15-minute UTC grid:

* ``price`` / ``load_fc`` / ``exaa`` / ``fcr``: ENTSO-E day-ahead price, load
  forecast, EXAA price and FCR capacity price caches (``timestamp,<column>``
  CSV files; ``fcr`` from ``pipeline.fcr``, EUR/MW/h per 4-hour block)
* ``wind_c0..4``: 10 m wind speed per cluster (hourly ICON values, linear in
  time within each run), ``rad_c0..4``: direct + diffuse radiation
* ``weather_issue``: start of the ICON run of every timestamp (UTC); ERA5
  rows have none and are flagged in ``weather_era5``
* ``weekday_0..6`` / ``is_holiday``: calendar dummies of the local
  (Europe/Berlin) delivery day, as in the LEAR features (Monday = 0,
  nationwide German public holidays); known for every future step
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

CLUSTERS = 5
WEATHER = tuple(f"wind_c{c}" for c in range(CLUSTERS)) + tuple(f"rad_c{c}" for c in range(CLUSTERS))
CLUSTER_COLUMNS = [f"cluster_{c}" for c in range(CLUSTERS)]
CALENDAR = tuple(f"weekday_{d}" for d in range(7)) + ("is_holiday",)
CALENDAR_TZ = "Europe/Berlin"


def calendar_covariates(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Weekday and holiday dummies (float32) of the local delivery day of every timestamp."""
    import holidays

    local = pd.DatetimeIndex(index).tz_convert(CALENDAR_TZ)
    weekday = np.asarray(local.weekday)
    frame = pd.DataFrame(
        {f"weekday_{d}": (weekday == d).astype(np.float32) for d in range(7)}, index=index
    )
    days = local.date
    german = holidays.Germany(years=sorted({d.year for d in days}))
    frame["is_holiday"] = np.fromiter((d in german for d in days), dtype=np.float32, count=len(days))
    return frame


def read_market(path: Path, column: str) -> pd.Series:
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index, utc=True)
    series = frame[column].astype("float64").sort_index()
    return series[~series.index.duplicated(keep="last")]


def _run_start(frame: pd.DataFrame) -> pd.Series:
    start = pd.to_datetime(frame["issue_date"].astype(str)) + pd.to_timedelta(frame["run_hour"].astype(int), unit="h")
    return start.dt.tz_localize("UTC")


def read_weather(
    weather_dir: Path,
    variable: str,
    runs: Optional[Sequence[str]] = None,
    *,
    published_by: Optional[pd.Timestamp] = None,
    ready_after: pd.Timedelta = pd.Timedelta(0),
) -> pd.DataFrame:
    """One ICON field, one run per delivery day.

    ``runs=None`` requires the store to hold a single run per delivery day;
    otherwise the first run of ``runs`` present for a delivery day is used.
    With ``published_by``, runs complete later (run start + ``ready_after``)
    are dropped first, so an older run of the same day can take their place.
    """
    frame = pd.read_parquet(Path(weather_dir) / f"{variable}.parquet")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["run_hour"] = frame["run_hour"].astype(str).str.zfill(2)
    if published_by is not None:
        frame = frame[_run_start(frame) + ready_after <= published_by]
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


def weather_block(
    weather_dir: Path,
    runs: Optional[Sequence[str]] = None,
    *,
    published_by: Optional[pd.Timestamp] = None,
    ready_after: Optional[pd.Timedelta] = None,
) -> pd.DataFrame:
    """15-minute wind speed and radiation per cluster plus the run start.

    With ``ready_after`` the block also carries ``weather_ready`` (run start +
    ``ready_after``), the time the run counts as published.
    """
    ready = ready_after if ready_after is not None else pd.Timedelta(0)
    kwargs = {"published_by": published_by, "ready_after": ready}
    u10 = read_weather(weather_dir, "u10", runs, **kwargs)
    v10 = read_weather(weather_dir, "v10", runs, **kwargs)
    direct = read_weather(weather_dir, "ASWDIR_S", runs, **kwargs)
    diffuse = read_weather(weather_dir, "ASWDIFD_S", runs, **kwargs)
    if direct.empty or u10.empty:
        columns = [*WEATHER, "weather_issue"] + (["weather_ready"] if ready_after is not None else [])
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))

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
    block["weather_issue"] = _run_start(direct)
    if ready_after is not None:
        block["weather_ready"] = block["weather_issue"] + ready_after
    return block


def prefer(primary: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    """``primary`` where it has complete weather, ``fallback`` at the other timestamps."""
    complete = primary.dropna(subset=list(WEATHER))
    extra = fallback.dropna(subset=list(WEATHER))
    extra = extra.loc[extra.index.difference(complete.index)]
    if extra.empty:
        return complete
    if complete.empty:
        return extra
    return pd.concat([complete, extra]).sort_index()


def combine_weather(icon: pd.DataFrame, era5: Optional[pd.DataFrame], grid: pd.DatetimeIndex) -> pd.DataFrame:
    """ICON forecasts where stored, ERA5 reanalysis only where no ICON run exists."""
    icon = icon.reindex(grid)
    meta = [c for c in ("weather_issue", "weather_ready") if c in icon.columns]
    columns = [c for c in icon.columns if c not in meta]
    frame = pd.DataFrame(index=grid)
    if era5 is not None and not era5.empty:
        era5 = era5.reindex(grid)
        use_era5 = icon["rad_c0"].isna() & era5["rad_c0"].notna()
        frame[columns] = icon[columns].where(~use_era5, era5[columns])
    else:
        use_era5 = pd.Series(False, index=grid)
        frame[columns] = icon[columns]
    for column in meta:
        frame[column] = icon[column]
    frame["weather_era5"] = use_era5.astype("float32")
    return frame
