"""ICON-D2 / ICON-EU from the versioned DWD open-data tree (``weather/nwp/v1``).

In December 2026 DWD switched off the old layout
(``weather/nwp/icon-d2/grib/<hh>/<var>/icon-d2_germany_regular-lat-lon_...
.grib2.bz2``). The new tree has one uncompressed GRIB2 file per parameter,
run and output step, on the native icosahedral grid only::

    <base>/<model>/p/<PARAM>/r/<YYYY-MM-DD>T<HH>:00/s/PT<hhh>H<mm>M.grib2

The regular 0.02 deg lat-lon product, on which the cluster definitions
(``data/clustering/icon_d2_clustering_c<C>.parquet``) are built, is gone.
Each clustered lat-lon point is therefore mapped to its nearest grid cell
(cell centres from the time-invariant ``CLAT``/``CLON`` fields), and a
cluster mean is the mean over its lat-lon points, as before: the old
product was DWD's interpolation of the same icosahedral field.

ICON-D2 output is written as the daily processed folder of
``preprocessing/aggregate_icon_d2.py`` (same field names, UTC valid times,
radiation converted from mean-since-run-start to the flux of the interval
ending at the stamp), so the history update downstream is unchanged.
"""

from __future__ import annotations

import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone as dt_timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from pipeline.dwd_history import append_daily_output
from pipeline.dwd_processed import write_processed_parquet
from pipeline.operational.config import OperationalConfig

V1_URL = "https://opendata.dwd.de/weather/nwp/v1/m"
# history field -> v1 parameter
FIELDS = {"u10": "U_10M", "v10": "V_10M", "ASWDIR_S": "ASWDIR_S", "ASWDIFD_S": "ASWDIFD_S"}
SOLAR_FIELDS = ("ASWDIR_S", "ASWDIFD_S")
DOWNLOAD_WORKERS = 8
_STEP = re.compile(r"^PT(\d{3})H(\d{2})M\.grib2$")
_LINK = re.compile(r'href="([^"]+)"')


def base_url() -> str:
    return (os.getenv("DWD_OPEN_DATA_V1_URL") or V1_URL).strip().rstrip("/")


def run_start(issue_date: date, run_hour: str) -> datetime:
    return datetime.combine(issue_date, time(int(run_hour)), dt_timezone.utc)


def step_dir_url(model: str, param: str, issue_date: date, run_hour: str) -> str:
    stamp = f"{issue_date:%Y-%m-%d}T{int(run_hour):02d}%3A00"
    return f"{base_url()}/{model}/p/{param}/r/{stamp}/s/"


def step_name(minutes: int) -> str:
    return f"PT{minutes // 60:03d}H{minutes % 60:02d}M.grib2"


def delivery_bounds(target_date: date, tz: str) -> tuple[datetime, datetime]:
    zone = ZoneInfo(tz)
    start = datetime.combine(target_date, time(0), zone).astimezone(dt_timezone.utc)
    end = datetime.combine(target_date + timedelta(days=1), time(0), zone).astimezone(dt_timezone.utc)
    return start, end


# ====================================================================
# Listing and download
# ====================================================================
def listed_steps(
    config: OperationalConfig, model: str, param: str, issue_date: date, run_hour: str
) -> set[int]:
    """Output steps (minutes after the run start) listed on the server."""
    response = requests.get(
        step_dir_url(model, param, issue_date, run_hour),
        timeout=config.dwd_request_timeout_seconds,
    )
    if response.status_code == 404:
        return set()
    response.raise_for_status()
    steps: set[int] = set()
    for href in _LINK.findall(response.text):
        match = _STEP.match(href.rsplit("/", 1)[-1])
        if match:
            steps.add(int(match.group(1)) * 60 + int(match.group(2)))
    return steps


def missing_steps(
    config: OperationalConfig,
    model: str,
    issue_date: date,
    run_hour: str,
    needed: Mapping[str, Sequence[int]],
) -> dict[str, list[int]]:
    """Needed steps per field that the server does not list (yet)."""
    gaps: dict[str, list[int]] = {}
    for field, steps in needed.items():
        listed = listed_steps(config, model, FIELDS[field], issue_date, run_hour)
        absent = sorted(set(steps) - listed)
        if absent:
            gaps[field] = absent
    return gaps


def _verify_grib(path: Path) -> None:
    size = path.stat().st_size if path.is_file() else 0
    if size < 8:
        raise ValueError(f"Missing or empty GRIB file: {path}")
    with path.open("rb") as handle:
        head = handle.read(4)
        handle.seek(-4, os.SEEK_END)
        tail = handle.read(4)
    if head != b"GRIB" or tail != b"7777":
        raise ValueError(f"Truncated or invalid GRIB file: {path}")


def _download(url: str, destination: Path, config: OperationalConfig) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None
    for _ in range(max(1, config.dwd_download_attempts)):
        try:
            with requests.get(url, stream=True, timeout=(15, config.dwd_request_timeout_seconds)) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        handle.write(chunk)
            _verify_grib(partial)
            os.replace(partial, destination)
            return destination
        except (requests.RequestException, OSError, ValueError) as exc:
            last_error = exc
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"DWD download failed for {url}: {last_error}") from last_error


def download_steps(
    config: OperationalConfig,
    model: str,
    issue_date: date,
    run_hour: str,
    needed: Mapping[str, Sequence[int]],
    directory: Path,
) -> dict[str, dict[int, Path]]:
    """Download the needed steps of every field in parallel."""
    jobs: list[tuple[str, int, str, Path]] = []
    for field, steps in needed.items():
        url = step_dir_url(model, FIELDS[field], issue_date, run_hour)
        for minutes in steps:
            jobs.append((field, minutes, url + step_name(minutes), directory / field / step_name(minutes)))
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        list(pool.map(lambda job: _download(job[2], job[3], config), jobs))
    paths: dict[str, dict[int, Path]] = {field: {} for field in needed}
    for field, minutes, _, path in jobs:
        paths[field][minutes] = path
    print(f"{model.upper()} {issue_date} {run_hour} UTC: downloaded {len(jobs)} files", flush=True)
    return paths


# ====================================================================
# GRIB reading and grid mapping
# ====================================================================
@dataclass(frozen=True)
class Field:
    values: np.ndarray
    grid_uuid: str
    step_type: str
    valid_time: pd.Timestamp  # UTC, end of the averaging interval for "avg"


def read_field(path: Path) -> Field:
    import eccodes  # local import: only the weather pipeline needs ecCodes

    with path.open("rb") as handle:
        message = eccodes.codes_grib_new_from_file(handle)
        if message is None:
            raise ValueError(f"No GRIB message in {path}")
        try:
            if eccodes.codes_get(message, "gridType") != "unstructured_grid":
                raise ValueError(f"Unexpected grid type in {path}")
            eccodes.codes_set(message, "missingValue", 9.0e20)
            values = np.asarray(eccodes.codes_get_values(message), dtype=float)
            values[values >= 9.0e20] = np.nan
            uuid = str(eccodes.codes_get(message, "uuidOfHGrid"))
            step_type = str(eccodes.codes_get(message, "stepType")).lower()
            valid = pd.Timestamp(
                f"{eccodes.codes_get(message, 'validityDate'):08d}"
                f"{eccodes.codes_get(message, 'validityTime'):04d}",
                tz="UTC",
            )
        finally:
            eccodes.codes_release(message)
    return Field(values, uuid, step_type, valid)


def _grid_cache_dir(config: OperationalConfig) -> Path:
    return config.dwd_raw_archive / "v1_grids"


def grid_coordinates(
    config: OperationalConfig, model: str, issue_date: date, run_hour: str, uuid: str
) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre latitude/longitude in degrees, cached per grid UUID."""
    cache = _grid_cache_dir(config) / f"{model}_{uuid}.npz"
    if cache.is_file():
        with np.load(cache) as data:
            return data["lat"], data["lon"]
    coords = {}
    with tempfile.TemporaryDirectory(prefix=f"{model}_grid_") as tmp:
        for name in ("CLAT", "CLON"):
            url = step_dir_url(model, name, issue_date, run_hour) + step_name(0)
            field = read_field(_download(url, Path(tmp) / f"{name}.grib2", config))
            if field.grid_uuid != uuid:
                raise ValueError(f"{model} {name} grid {field.grid_uuid} differs from data grid {uuid}.")
            values = field.values
            if np.nanmax(np.abs(values)) <= np.pi + 1e-6:  # radians
                values = np.rad2deg(values)
            coords[name] = values
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, lat=coords["CLAT"], lon=coords["CLON"])
    return coords["CLAT"], coords["CLON"]


def _unit_vectors(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_r, lon_r = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack([np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)])


@dataclass(frozen=True)
class ClusterMap:
    cells: np.ndarray       # nearest grid cell of every clustered lat-lon point
    clusters: np.ndarray    # cluster id of every clustered lat-lon point
    n_clusters: int

    def means(self, values: np.ndarray) -> np.ndarray:
        sampled = values[self.cells]
        valid = np.isfinite(sampled)
        sums = np.bincount(self.clusters[valid], weights=sampled[valid], minlength=self.n_clusters)
        counts = np.bincount(self.clusters[valid], minlength=self.n_clusters)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def build_cluster_map(lat: np.ndarray, lon: np.ndarray, cluster_file: Path, max_km: float) -> ClusterMap:
    from scipy.spatial import cKDTree

    table = pd.read_parquet(cluster_file, columns=["lat", "lon", "cluster_id"])
    tree = cKDTree(_unit_vectors(lat, lon))
    distance, cells = tree.query(_unit_vectors(table["lat"].to_numpy(), table["lon"].to_numpy()))
    distance_km = distance * 6371.0
    if float(distance_km.max()) > max_km:
        raise ValueError(
            f"{cluster_file.name}: a clustered point is {distance_km.max():.1f} km from the "
            f"nearest grid cell (limit {max_km} km); the grid does not cover the clusters."
        )
    clusters = table["cluster_id"].to_numpy(dtype=int)
    return ClusterMap(np.asarray(cells, dtype=np.int64), clusters, int(clusters.max()) + 1)


@lru_cache(maxsize=16)
def _cached_cluster_map(grid_file: str, cluster_file: str, max_km: float) -> ClusterMap:
    with np.load(grid_file) as data:
        return build_cluster_map(data["lat"], data["lon"], Path(cluster_file), max_km)


def cluster_map(
    config: OperationalConfig,
    model: str,
    issue_date: date,
    run_hour: str,
    uuid: str,
    clusters: int,
    max_km: float,
) -> ClusterMap:
    grid_coordinates(config, model, issue_date, run_hour, uuid)
    grid_file = _grid_cache_dir(config) / f"{model}_{uuid}.npz"
    cluster_file = config.repo_root / "data" / "clustering" / f"icon_d2_clustering_c{clusters}.parquet"
    return _cached_cluster_map(str(grid_file), str(cluster_file), max_km)


def cluster_series(
    config: OperationalConfig,
    model: str,
    issue_date: date,
    run_hour: str,
    paths: Mapping[int, Path],
    cluster_counts: Sequence[int],
    max_km: float,
) -> tuple[dict[int, pd.DataFrame], str]:
    """Cluster means per step for every cluster count: ({C: frame by valid time}, stepType)."""
    rows: dict[int, list[np.ndarray]] = {c: [] for c in cluster_counts}
    stamps: list[pd.Timestamp] = []
    step_types: set[str] = set()
    expected_start = pd.Timestamp(run_start(issue_date, run_hour))
    for minutes, path in sorted(paths.items()):
        field = read_field(path)
        expected_valid = expected_start + pd.Timedelta(minutes=minutes)
        if field.valid_time != expected_valid:
            raise ValueError(f"{path}: valid time {field.valid_time} != expected {expected_valid}.")
        stamps.append(field.valid_time)
        step_types.add(field.step_type)
        for count in cluster_counts:
            mapping = cluster_map(config, model, issue_date, run_hour, field.grid_uuid, count, max_km)
            rows[count].append(mapping.means(field.values))
    if len(step_types) != 1:
        raise ValueError(f"Mixed GRIB stepTypes {sorted(step_types)} in one {model} field.")
    index = pd.DatetimeIndex(stamps)
    frames = {
        count: pd.DataFrame(
            np.vstack(rows[count]), index=index,
            columns=[f"cluster_{c}" for c in range(len(rows[count][0]))],
        )
        for count in cluster_counts
    }
    return frames, step_types.pop()


def interval_flux(frame: pd.DataFrame, run_start_utc: pd.Timestamp) -> pd.DataFrame:
    """Mean-since-run-start fields -> mean flux of the interval ending at each stamp.

    The first stamp only anchors the energy and is dropped (unless it is the
    run start, where the accumulated energy is zero by definition).
    """
    seconds = np.asarray((frame.index - run_start_utc).total_seconds(), dtype=float)
    energy = frame.to_numpy(dtype=float) * seconds[:, None]
    span = np.diff(seconds)
    if np.any(span <= 0):
        raise ValueError("Radiation steps must be strictly increasing.")
    flux = np.diff(energy, axis=0) / span[:, None]
    return pd.DataFrame(np.clip(flux, 0.0, None), index=frame.index[1:], columns=frame.columns)


# ====================================================================
# ICON-D2 (D-1 slots and the daily LEAR/SQRA pipeline)
# ====================================================================
ICON_D2 = "icon-d2"
ICON_D2_MAX_KM = 3.0  # cells are ~2.2 km apart


def icon_d2_needed_steps(issue_date: date, run_hour: str, target_date: date, tz: str) -> dict[str, list[int]]:
    """Wind: hourly delivery stamps; radiation: quarter-hours from start to end."""
    start, end = delivery_bounds(target_date, tz)
    origin = run_start(issue_date, run_hour)
    first = int((start - origin).total_seconds() // 60)
    last = int((end - origin).total_seconds() // 60)
    if first < 0 or last > 48 * 60:
        raise ValueError(f"ICON-D2 {issue_date} {run_hour} UTC does not cover delivery {target_date}.")
    wind = list(range(first, last, 60))
    solar = list(range(first, last + 1, 15))
    return {"u10": wind, "v10": wind, "ASWDIR_S": solar, "ASWDIFD_S": solar}


def icon_d2_remote_complete(
    config: OperationalConfig, issue_date: date, run_hour: str, target_date: date
) -> bool:
    needed = icon_d2_needed_steps(issue_date, run_hour, target_date, config.timezone)
    gaps = missing_steps(config, ICON_D2, issue_date, run_hour, needed)
    if gaps:
        summary = ", ".join(f"{field}: {len(steps)} steps" for field, steps in gaps.items())
        print(f"ICON-D2 {issue_date} {run_hour} UTC not complete yet ({summary} missing)", flush=True)
    return not gaps


def prepare_icon_d2(
    config: OperationalConfig,
    *,
    issue_date: date,
    run_hour: str,
    target_date: date,
    clusters: Iterable[int],
) -> None:
    """Download one ICON-D2 run and append the delivery day to every cluster history."""
    cluster_counts = tuple(sorted(set(int(c) for c in clusters)))
    needed = icon_d2_needed_steps(issue_date, run_hour, target_date, config.timezone)
    origin = pd.Timestamp(run_start(issue_date, run_hour))
    with tempfile.TemporaryDirectory(prefix="icon_d2_v1_") as tmp:
        paths = download_steps(config, ICON_D2, issue_date, run_hour, needed, Path(tmp) / "raw")
        frames: dict[int, dict[str, pd.DataFrame]] = {c: {} for c in cluster_counts}
        metadata: dict[str, dict] = {}
        for field, field_paths in paths.items():
            by_count, step_type = cluster_series(
                config, ICON_D2, issue_date, run_hour, field_paths, cluster_counts, ICON_D2_MAX_KM
            )
            solar = field in SOLAR_FIELDS
            if solar and step_type not in ("avg", "accum", "acc", "mean"):
                raise ValueError(f"Unexpected ICON-D2 stepType {step_type!r} for {field}.")
            for count, frame in by_count.items():
                frame = interval_flux(frame, origin) if solar else frame
                frame.index = frame.index.tz_convert("UTC").tz_localize(None)
                frame.index.name = "timestamp"
                frames[count][field] = frame
            metadata[field] = {
                "source": f"{base_url()}/{ICON_D2}/p/{FIELDS[field]}",
                "field_name": field,
                "step_type": step_type,
                "transformation": "interval flux" if solar else "raw",
                "grid": "icosahedral, nearest cell per clustered 0.02 deg point",
            }
        for count in cluster_counts:
            daily = Path(tmp) / f"c{count}" / f"dwd_icon_daily_{issue_date:%Y%m%d}_{run_hour}"
            write_processed_parquet(
                daily, frames[count], variable_metadata=metadata,
                issue_date=issue_date.strftime("%Y%m%d"), run_hour=run_hour,
            )
            append_daily_output(
                config.icon_cluster_dir(count), daily, issue_date=issue_date,
                run_hour=run_hour, delivery_date=target_date, timezone=config.timezone,
            )
            print(f"ICON-D2 {issue_date} {run_hour} UTC -> delivery {target_date}, C={count}", flush=True)


__all__ = [
    "FIELDS",
    "ClusterMap",
    "base_url",
    "build_cluster_map",
    "cluster_series",
    "download_steps",
    "icon_d2_needed_steps",
    "icon_d2_remote_complete",
    "interval_flux",
    "listed_steps",
    "missing_steps",
    "prepare_icon_d2",
    "read_field",
    "step_dir_url",
    "step_name",
]
