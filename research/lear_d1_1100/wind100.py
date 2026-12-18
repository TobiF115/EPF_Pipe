"""Collect ICON-D2 wind at 100 m above ground per cluster (C = 1, 5, 12).

ICON-D2 has no 100 m single-level wind on opendata.dwd.de (only U_10M /
V_10M). The 100 m wind is interpolated from the model-level fields
``U``/``V`` (level type 150, ``.../p/U/lvt1/150/lv1/<level>/...``) with the
level heights from ``HHL`` (half-level heights, time-invariant):

    z_k = (HHL_k + HHL_{k+1}) / 2 - HHL_66        full level k above ground

Per cell the two levels around 100 m are interpolated linearly in ln(z)
(log wind profile), u and v separately; then the cluster means are taken
exactly like for U_10M (nearest grid cell of every clustered 0.02 deg point).

DWD keeps only the last ~24 h of runs, so this has to run every day (e.g.
right after ``scripts/prepare_dwd_data.py``); there is no way to fill the
history backwards. Output (same schema as ``data/icon/c*/u10.parquet``):

    data/icon_wind100/c{1,5,12}/{u100,v100}.parquet

    ..\\..\\forecast\\Scripts\\python.exe wind100.py                 # 06 UTC run of today -> tomorrow
    ..\\..\\forecast\\Scripts\\python.exe wind100.py --issue 2026-12-09 --run 06
"""

from __future__ import annotations

import argparse
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from data import CLUSTERING, OUT, REPO, TZ  # noqa: F401  (sys.path)
from pipeline.operational import dwd_v1
from pipeline.operational.config import load_operational_config

MODEL = dwd_v1.ICON_D2
HEIGHT_M = 100.0
HHL_LEVELS = range(58, 67)      # half levels 58..66 -> full levels 58..65 (~10 m .. ~500 m)
CLUSTER_FILES = {
    1: CLUSTERING / "icon_d2_clustering_c1.parquet",
    5: CLUSTERING / "icon_d2_clustering_c5.parquet",
    12: OUT / "icon_d2_clustering_c12.parquet",
}
DEST = REPO / "data" / "icon_wind100"


def level_url(param: str, level: int, issue: date, run_hour: str, minutes: int) -> str:
    stamp = f"{issue:%Y-%m-%d}T{int(run_hour):02d}%3A00"
    return (f"{dwd_v1.base_url()}/{MODEL}/p/{param}/lvt1/150/lv1/{level}/r/{stamp}/s/"
            f"{dwd_v1.step_name(minutes)}")


def full_level_heights(config, issue: date, run_hour: str, tmp: Path) -> tuple[dict[int, np.ndarray], str]:
    """Height above ground of full levels 58..65 per cell, and the grid UUID."""
    half = {}
    uuid = None
    for lv in HHL_LEVELS:
        f = dwd_v1.read_field(dwd_v1._download(level_url("HHL", lv, issue, run_hour, 0), tmp / f"HHL_{lv}.grib2", config))
        half[lv], uuid = f.values, f.grid_uuid
    ground = half[max(HHL_LEVELS)]
    return {k: (half[k] + half[k + 1]) / 2 - ground for k in list(HHL_LEVELS)[:-1]}, uuid


def bracket(heights: dict[int, np.ndarray], cells: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Per cell the upper level of the pair (upper, upper + 1) around 100 m, and the levels to download.

    Levels are terrain-following and compressed over high ground (Dec 2026,
    German cells: level 62 at 71-129 m, 61 at 95-187 m, 63 at 50-79 m), so
    the pair differs between cells: upper = the lowest level still >= 100 m,
    lower = the level below it (< 100 m by construction).
    """
    candidates = sorted(heights)[:-1]  # small index = high up; the lowest level (65, ~10 m) is never "upper"
    upper = np.full(heights[candidates[0]].shape, -1)
    for lv in candidates:  # top -> bottom: the last level >= 100 m wins
        upper = np.where(heights[lv] >= HEIGHT_M, lv, upper)
    if np.any(upper[cells] < 0):
        raise ValueError("A clustered cell has no model level above 100 m.")
    used = sorted(set(upper[cells].tolist()))
    return upper, sorted(set(used) | {lv + 1 for lv in used})


def collect(issue: date, run_hour: str, target: date) -> dict[int, dict[str, pd.DataFrame]]:
    config = load_operational_config(REPO)
    hours = dwd_v1.icon_d2_needed_steps(issue, run_hour, target, TZ)["u10"]
    origin = pd.Timestamp(dwd_v1.run_start(issue, run_hour))
    with tempfile.TemporaryDirectory(prefix="icon_d2_w100_") as t:
        tmp = Path(t)
        heights, uuid = full_level_heights(config, issue, run_hour, tmp)
        lat, lon = dwd_v1.grid_coordinates(config, MODEL, issue, run_hour, uuid)
        maps = {c: dwd_v1.build_cluster_map(lat, lon, path, dwd_v1.ICON_D2_MAX_KM) for c, path in CLUSTER_FILES.items()}
        cells = np.unique(np.concatenate([m.cells for m in maps.values()]))
        upper, levels = bracket(heights, cells)
        safe = np.where(upper < 0, levels[0], upper)
        z_u = np.choose(np.searchsorted(levels, safe), [heights[lv] for lv in levels])
        z_l = np.choose(np.searchsorted(levels, safe + 1), [heights[lv] for lv in levels])
        weight = (np.log(HEIGHT_M) - np.log(z_l)) / (np.log(z_u) - np.log(z_l))  # 0 at lower, 1 at upper
        share = {lv: float(np.mean(upper[cells] == lv)) for lv in sorted(set(upper[cells].tolist()))}
        print(f"100 m: upper level share {share}, levels {levels}, "
              f"weight range {weight[cells].min():.2f}..{weight[cells].max():.2f}")

        jobs = [(p, lv, m) for p in ("U", "V") for lv in levels for m in hours]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=dwd_v1.DOWNLOAD_WORKERS) as pool:
            files = list(pool.map(
                lambda j: dwd_v1._download(level_url(j[0], j[1], issue, run_hour, j[2]), tmp / f"{j[0]}_{j[1]}_{j[2]}.grib2", config),
                jobs))
        fields = {j: dwd_v1.read_field(f) for j, f in zip(jobs, files)}

        out: dict[int, dict[str, pd.DataFrame]] = {c: {} for c in maps}
        for p, name in (("U", "u100"), ("V", "v100")):
            stamps, rows = [], {c: [] for c in maps}
            for m in hours:
                expected = origin + pd.Timedelta(minutes=m)
                per_level = []
                for lv in levels:
                    f = fields[(p, lv, m)]
                    if f.grid_uuid != uuid or f.valid_time != expected:
                        raise ValueError(f"{p} level {lv} step {m} min: grid or valid time mismatch.")
                    per_level.append(f.values)
                hi = np.choose(np.searchsorted(levels, safe), per_level)
                lo = np.choose(np.searchsorted(levels, safe + 1), per_level)
                value = lo + weight * (hi - lo)
                stamps.append(expected)
                for c, cmap in maps.items():
                    rows[c].append(cmap.means(value))
            for c in maps:
                frame = pd.DataFrame(np.vstack(rows[c]), columns=[f"cluster_{k}" for k in range(maps[c].n_clusters)])
                frame.insert(0, "timestamp", pd.DatetimeIndex(stamps))
                frame.insert(0, "run_hour", run_hour)
                frame.insert(0, "issue_date", issue.isoformat())
                frame.insert(0, "delivery_date", target.isoformat())
                out[c][name] = frame
    return out


def append(tables: dict[int, dict[str, pd.DataFrame]]) -> None:
    key = ["delivery_date", "run_hour", "timestamp"]
    for c, fields in tables.items():
        folder = DEST / f"c{c}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, new in fields.items():
            path = folder / f"{name}.parquet"
            if path.exists():
                old = pd.read_parquet(path)
                old["timestamp"] = pd.to_datetime(old["timestamp"], utc=True)
                drop = old.set_index(["delivery_date", "run_hour"]).index.isin(
                    new.set_index(["delivery_date", "run_hour"]).index)
                new = pd.concat([old.loc[~drop], new], ignore_index=True)
            new = new.drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)
            tmp = path.with_suffix(".tmp")
            new.to_parquet(tmp, index=False)
            tmp.replace(path)
        print(f"C={c:>2}: {path.parent} -> {new['delivery_date'].nunique()} delivery days")


if __name__ == "__main__":
    today = datetime.now(ZoneInfo(TZ)).date()
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", type=date.fromisoformat, default=today, help="UTC issue day of the run")
    parser.add_argument("--run", default="06")
    parser.add_argument("--target", type=date.fromisoformat, default=None, help="delivery day (default issue + 1)")
    args = parser.parse_args()
    if not CLUSTER_FILES[12].exists():
        raise SystemExit("Run data.py first (writes the C=12 clustering).")
    append(collect(args.issue, args.run, args.target or args.issue + timedelta(days=1)))
