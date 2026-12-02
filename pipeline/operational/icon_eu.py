"""ICON-EU weather for the D-2/D-3 submission slots.

ICON-D2 reaches only 48 h ahead, so at D-2/D-3 12:00 the delivery day is
covered by ICON-EU (00/06/12/18 UTC runs, +120 h; hourly output to +78 h,
3-hourly afterwards). ICON-EU carries the same four fields as the ICON-D2
pipeline and is reduced to the same consolidated history format, so the
existing weather features (``build_dwd_features``) apply unchanged:

* grid: regular lat-lon 0.0625 deg. Each ICON-EU point is mapped to the
  nearest point of the 0.02 deg ICON-D2 clustering (``data/clustering``) and
  inherits its cluster; points outside the clustered area are ignored.
* wind (``U_10M``/``V_10M``, instantaneous): linear interpolation in time to
  the hourly stamps of the delivery day (only needed beyond +78 h).
* radiation (``ASWDIR_S``/``ASWDIFD_S``, mean since the run start): converted
  to the mean flux of each output interval and distributed to quarter-hours
  in proportion to the top-of-atmosphere insolation of the cluster centroid
  (exact for the interval energy, removes the 1 h/3 h step shape). Stamps
  mark the interval start, as in the ICON-D2 history.

Histories live in ``ICON_EU_DATA_ROOT/lead_d{h}/c{C}`` (default
``data/icon_eu``), one directory per horizon because the consolidated format
keys rows by (delivery day, run hour) without the issue day.
"""

from __future__ import annotations

import bz2
import os
import shutil
import tempfile
from datetime import date, datetime, time, timedelta, timezone as dt_timezone
from pathlib import Path
from typing import Sequence
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from pipeline.dwd_icon_downloader import download_file
from pipeline.dwd_history import (
    METADATA_COLUMNS,
    consolidated_delivery_available,
    update_history,
    validate_delivery_tables,
)
from pipeline.operational.config import OperationalConfig
from pipeline.operational.dwd import _Links, verify_bz2_grib

ICON_EU_URL = "https://opendata.dwd.de/weather/nwp/icon-eu/grib"
# history field -> (directory, file token)
ICON_EU_FIELDS = {
    "u10": ("u_10m", "U_10M"),
    "v10": ("v_10m", "V_10M"),
    "ASWDIR_S": ("aswdir_s", "ASWDIR_S"),
    "ASWDIFD_S": ("aswdifd_s", "ASWDIFD_S"),
}
ICON_EU_LEADS = (*range(0, 79), *range(81, 121, 3))
CLUSTER_GRID_STEP = 0.02
# Bounding box of the ICON-D2 clustering (Germany plus buffer).
_BBOX = {"lat": (46.5, 55.7), "lon": (5.0, 16.0)}


# ====================================================================
# Paths and lead selection
# ====================================================================
def icon_eu_root(config: OperationalConfig) -> Path:
    value = Path(os.getenv("ICON_EU_DATA_ROOT", "data/icon_eu"))
    return value if value.is_absolute() else config.repo_root / value


def icon_eu_cluster_dir(config: OperationalConfig, horizon_days: int, clusters: int) -> Path:
    return icon_eu_root(config) / f"lead_d{horizon_days}" / f"c{clusters}"


def _run_start(issue_date: date, run_hour: str) -> datetime:
    return datetime.combine(issue_date, time(int(run_hour)), dt_timezone.utc)


def _delivery_bounds(target_date: date, tz: str) -> tuple[datetime, datetime]:
    zone = ZoneInfo(tz)
    start = datetime.combine(target_date, time(0), zone).astimezone(dt_timezone.utc)
    end = datetime.combine(target_date + timedelta(days=1), time(0), zone).astimezone(dt_timezone.utc)
    return start, end


def needed_leads(issue_date: date, run_hour: str, target_date: date, tz: str) -> list[int]:
    """Leads bracketing the delivery day (one output step on each side)."""
    run = _run_start(issue_date, run_hour)
    start, end = _delivery_bounds(target_date, tz)
    valid = {lead: run + timedelta(hours=lead) for lead in ICON_EU_LEADS}
    before = [lead for lead, t in valid.items() if t <= start]
    after = [lead for lead, t in valid.items() if t >= end]
    if not before or not after:
        raise ValueError(
            f"ICON-EU {issue_date} {run_hour} UTC does not cover delivery {target_date}."
        )
    return [lead for lead in ICON_EU_LEADS if max(before) <= lead <= min(after)]


# ====================================================================
# Download
# ====================================================================
def _base_url() -> str:
    return os.getenv("ICON_EU_OPEN_DATA_URL", ICON_EU_URL).rstrip("/")


def _filename(issue_date: date, run_hour: str, lead: int, token: str) -> str:
    return (
        f"icon-eu_europe_regular-lat-lon_single-level_"
        f"{issue_date:%Y%m%d}{run_hour}_{lead:03d}_{token}.grib2.bz2"
    )


def raw_dir(config: OperationalConfig, issue_date: date, run_hour: str) -> Path:
    return config.dwd_raw_archive / "icon-eu" / f"{issue_date:%Y%m%d}{run_hour}"


def remote_run_complete(
    config: OperationalConfig, issue_date: date, run_hour: str, leads: Sequence[int]
) -> bool:
    """True if all needed files of the run are listed on the DWD server."""
    for directory, token in ICON_EU_FIELDS.values():
        url = f"{_base_url()}/{run_hour}/{directory}/"
        response = requests.get(url, timeout=config.dwd_request_timeout_seconds)
        response.raise_for_status()
        parser = _Links()
        parser.feed(response.text)
        names = {href.rsplit("/", 1)[-1] for href in parser.values}
        if any(_filename(issue_date, run_hour, lead, token) not in names for lead in leads):
            return False
    return True


def download_icon_eu(
    config: OperationalConfig,
    issue_date: date,
    run_hour: str,
    leads: Sequence[int],
) -> Path:
    """Download (and verify) the needed lead files of one ICON-EU run."""
    root = raw_dir(config, issue_date, run_hour)
    for directory, token in ICON_EU_FIELDS.values():
        for lead in leads:
            name = _filename(issue_date, run_hour, lead, token)
            destination = root / directory / name
            url = urljoin(f"{_base_url()}/{run_hour}/{directory}/", name)
            last_error: Exception | None = None
            for _ in range(max(1, config.dwd_download_attempts)):
                try:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    download_file(
                        url,
                        destination,
                        request_timeout=(15, config.dwd_request_timeout_seconds),
                        max_attempts=1,
                    )
                    verify_bz2_grib(destination)
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001 - retried, then re-raised
                    last_error = exc
                    destination.unlink(missing_ok=True)
            if last_error is not None:
                raise RuntimeError(f"ICON-EU download failed for {url}: {last_error}") from last_error
    return root


# ====================================================================
# Aggregation to clusters
# ====================================================================
def _cluster_lookup(cluster_file: Path) -> tuple[pd.Series, np.ndarray]:
    """(cluster id by rounded (lon, lat), centroid lat/lon per cluster)."""
    table = pd.read_parquet(cluster_file)
    keys = pd.MultiIndex.from_arrays([table["lon"].round(2), table["lat"].round(2)])
    lookup = pd.Series(table["cluster_id"].to_numpy(dtype=int), index=keys)
    lookup = lookup[~lookup.index.duplicated()]
    centroids = table.groupby("cluster_id")[["lat", "lon"]].mean().sort_index().to_numpy()
    return lookup, centroids


def _assignment(lat: np.ndarray, lon: np.ndarray, lookup: pd.Series) -> np.ndarray:
    """Cluster id (or -1) for every point of the cropped ICON-EU grid."""
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    snap = lambda v: np.round(np.round(v / CLUSTER_GRID_STEP) * CLUSTER_GRID_STEP, 2)  # noqa: E731
    keys = pd.MultiIndex.from_arrays([snap(lon_grid.ravel()), snap(lat_grid.ravel())])
    return lookup.reindex(keys).fillna(-1).to_numpy(dtype=int).reshape(lat_grid.shape)


def _read_field(path: Path, tmpdir: Path):
    import xarray as xr  # local import: only the weather pipeline needs cfgrib

    grib = tmpdir / path.name.removesuffix(".bz2")
    with bz2.open(path, "rb") as source, grib.open("wb") as target:
        shutil.copyfileobj(source, target)
    try:
        with xr.open_dataset(grib, engine="cfgrib", backend_kwargs={"indexpath": ""}) as ds:
            name = list(ds.data_vars)[0]
            field = ds[name]
            lat = ds["latitude"].to_numpy()
            lon = ds["longitude"].to_numpy()
            lat_sel = (lat >= _BBOX["lat"][0]) & (lat <= _BBOX["lat"][1])
            lon_sel = (lon >= _BBOX["lon"][0]) & (lon <= _BBOX["lon"][1])
            values = np.asarray(field.to_numpy(), dtype=float)[np.ix_(lat_sel, lon_sel)]
            valid = pd.Timestamp(np.atleast_1d(ds["valid_time"].to_numpy())[0]).tz_localize("UTC")
            step_type = str(field.attrs.get("GRIB_stepType", "")).lower()
        return lat[lat_sel], lon[lon_sel], values, valid, step_type
    finally:
        grib.unlink(missing_ok=True)


def _cluster_means(values: np.ndarray, assignment: np.ndarray, n_clusters: int) -> np.ndarray:
    flat_values = values.ravel()
    flat_ids = assignment.ravel()
    means = np.full(n_clusters, np.nan)
    for cluster in range(n_clusters):
        selected = flat_values[flat_ids == cluster]
        if selected.size:
            means[cluster] = np.nanmean(selected)
    return means


def cos_zenith(times_utc: pd.DatetimeIndex, lat_deg: float, lon_deg: float) -> np.ndarray:
    """Cosine of the solar zenith angle (NOAA approximation), clipped at 0."""
    times = pd.DatetimeIndex(times_utc).tz_convert("UTC")
    day_of_year = times.dayofyear.to_numpy()
    hours = (times.hour + times.minute / 60 + times.second / 3600).to_numpy()
    gamma = 2 * np.pi / 365 * (day_of_year - 1 + (hours - 12) / 24)
    decl = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
    )
    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    solar_minutes = hours * 60 + eqtime + 4 * lon_deg
    hour_angle = np.deg2rad(solar_minutes / 4 - 180)
    lat = np.deg2rad(lat_deg)
    value = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return np.clip(value, 0.0, None)


def _quarter_hour_flux(
    valid_times: pd.DatetimeIndex,
    mean_since_start: np.ndarray,
    run_start: pd.Timestamp,
    centroids: np.ndarray,
) -> pd.DataFrame:
    """Quarter-hour mean fluxes (stamp = interval start) from run-mean fields."""
    seconds = np.asarray((valid_times - run_start).total_seconds(), dtype=float)
    energy = mean_since_start * seconds[:, None]  # J/m^2 since the run start
    rows: dict[pd.Timestamp, np.ndarray] = {}
    for k in range(1, len(valid_times)):
        span = seconds[k] - seconds[k - 1]
        interval_mean = (energy[k] - energy[k - 1]) / span
        starts = pd.date_range(valid_times[k - 1], valid_times[k], freq="15min", inclusive="left")
        midpoints = starts + pd.Timedelta(minutes=7.5)
        weights = np.column_stack([cos_zenith(midpoints, lat, lon) for lat, lon in centroids])
        totals = weights.sum(axis=0)
        shares = np.where(totals > 0, weights / np.where(totals > 0, totals, 1.0), 1.0 / len(starts))
        quarter = np.clip(interval_mean[None, :] * len(starts) * shares, 0.0, None)
        for index, stamp in enumerate(starts):
            rows[stamp] = quarter[index]
    frame = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    frame.columns = [f"cluster_{c}" for c in range(frame.shape[1])]
    return frame


def aggregate_icon_eu(
    run_dir: Path,
    issue_date: date,
    run_hour: str,
    target_date: date,
    leads: Sequence[int],
    cluster_file: Path,
    tz: str,
) -> dict[str, pd.DataFrame]:
    """History tables (all four fields) of one delivery day from one run."""
    lookup, centroids = _cluster_lookup(cluster_file)
    n_clusters = len(centroids)
    run_start = pd.Timestamp(_run_start(issue_date, run_hour))
    start, end = _delivery_bounds(target_date, tz)
    hourly = pd.date_range(start, end, freq="1h", inclusive="left")
    quarter = pd.date_range(start, end, freq="15min", inclusive="left")
    assignment = None
    tables: dict[str, pd.DataFrame] = {}
    with tempfile.TemporaryDirectory(prefix="icon_eu_") as tmp:
        for field, (directory, token) in ICON_EU_FIELDS.items():
            stamps, series = [], []
            for lead in leads:
                path = run_dir / directory / _filename(issue_date, run_hour, lead, token)
                lat, lon, values, valid, step_type = _read_field(path, Path(tmp))
                if assignment is None:
                    assignment = _assignment(lat, lon, lookup)
                    missing = sorted(set(range(n_clusters)) - set(np.unique(assignment)))
                    if missing:
                        raise ValueError(f"ICON-EU grid covers no point of clusters {missing}.")
                stamps.append(valid)
                series.append(_cluster_means(values, assignment, n_clusters))
            valid_times = pd.DatetimeIndex(stamps)
            data = np.vstack(series)
            if field in ("u10", "v10"):
                x = valid_times.asi8.astype(float)
                grid = hourly.asi8.astype(float)
                values = np.column_stack([np.interp(grid, x, data[:, c]) for c in range(n_clusters)])
                frame = pd.DataFrame(values, index=hourly, columns=[f"cluster_{c}" for c in range(n_clusters)])
            else:
                if step_type and not any(token_ in step_type for token_ in ("avg", "acc", "mean")):
                    raise ValueError(f"Unexpected ICON-EU stepType {step_type!r} for {field}.")
                frame = _quarter_hour_flux(valid_times, data, run_start, centroids).reindex(quarter)
            if not np.isfinite(frame.to_numpy(dtype=float)).all():
                raise ValueError(f"ICON-EU {field} incomplete for delivery {target_date}.")
            frame.insert(0, "timestamp", frame.index)
            frame.insert(0, "run_hour", str(run_hour).zfill(2))
            frame.insert(0, "issue_date", issue_date.isoformat())
            frame.insert(0, "delivery_date", target_date.isoformat())
            tables[field] = frame.reset_index(drop=True).loc[
                :, [*METADATA_COLUMNS, *[f"cluster_{c}" for c in range(n_clusters)]]
            ]
    validate_delivery_tables(tables, delivery_date=target_date, run_hour=run_hour, timezone=tz)
    return tables


# ====================================================================
# Operational entry point
# ====================================================================
def icon_eu_delivery_available(
    config: OperationalConfig, target_date: date, horizon_days: int, run_hour: str, clusters: int = 5
) -> bool:
    return consolidated_delivery_available(
        icon_eu_cluster_dir(config, horizon_days, clusters),
        delivery_date=target_date,
        run_hour=run_hour,
        timezone=config.timezone,
    )


def prepare_target_icon_eu(
    config: OperationalConfig,
    target_date: date,
    *,
    horizon_days: int,
    issue_date: date,
    run_hour: str,
    clusters: Sequence[int] = (5,),
    force: bool = False,
    delete_raw: bool = True,
) -> dict[str, object]:
    """Download, aggregate and append one ICON-EU run for one delivery day."""
    pending = [
        c for c in clusters
        if force or not icon_eu_delivery_available(config, target_date, horizon_days, run_hour, c)
    ]
    leads = needed_leads(issue_date, run_hour, target_date, config.timezone)
    if pending:
        run_dir = download_icon_eu(config, issue_date, run_hour, leads)
        for cluster in pending:
            tables = aggregate_icon_eu(
                run_dir, issue_date, run_hour, target_date, leads,
                config.repo_root / "data" / "clustering" / f"icon_d2_clustering_c{cluster}.parquet",
                config.timezone,
            )
            update_history(
                icon_eu_cluster_dir(config, horizon_days, cluster), tables, timezone=config.timezone
            )
            print(
                f"ICON-EU {issue_date} {run_hour} UTC -> delivery {target_date} "
                f"(D-{horizon_days}), C={cluster}: {len(leads)} leads aggregated",
                flush=True,
            )
        if delete_raw:
            shutil.rmtree(run_dir, ignore_errors=True)
    return {
        "model": "ICON-EU",
        "issue_date": issue_date.isoformat(),
        "run_hour": run_hour,
        "leads": [min(leads), max(leads)],
        "clusters": list(clusters),
        "updated": pending,
    }


__all__ = [
    "ICON_EU_FIELDS",
    "aggregate_icon_eu",
    "cos_zenith",
    "download_icon_eu",
    "icon_eu_cluster_dir",
    "icon_eu_delivery_available",
    "needed_leads",
    "prepare_target_icon_eu",
    "remote_run_complete",
]
