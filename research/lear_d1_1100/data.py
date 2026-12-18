"""Inputs of the fast LEAR prototype for the D-1 11:00 slot (ICON-D2 only).

Information set at the 10:30 task (deadline D-1 11:00), as for ``d1_1100``:
EPEX prices up to D-1 (lags D-1, D-2, D-7), the ENTSO-E day-ahead load of D,
ICON-D2 06 UTC of D-1 (wind 10 m as hourly speed, direct and diffuse
radiation per quarter-hour), weekday and holiday dummies. No ERA5, no EXAA.

Weather histories (``data/icon/c{1,5,25}``) are read from the working tree
and, for delivery days missing there, from ``upstream/main`` (in memory; the
tracked histories are not changed).

C = 12 does not exist as a DWD history. It is built as a union of the C = 25
clusters: KMeans(12) on the 25 cluster centroids, weighted by their point
counts. A cluster mean of such a union is the point-count weighted mean of
the C = 25 means, so the C = 12 history is exact (no raw GRIBs needed) and
equals what the DWD pull would produce with ``icon_d2_clustering_c12.parquet``.
"""

from __future__ import annotations

import io
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from pipeline.dwd_history import FORECAST_FIELDS, read_history_tables  # noqa: E402
from pipeline.lear.lear_model import (  # noqa: E402
    build_dwd_features,
    build_load_features,
    build_price_features,
    build_temporal_features,
    build_y_matrix,
    merge_all_features,
)

TZ = "Europe/Berlin"
RUN_HOUR = "06"  # ICON-D2 run of the 11:00 slot (winter and summer)
CLUSTERING = REPO / "data" / "clustering"
OUT = REPO / "research" / "lear_d1_1100" / "out"
SOURCE_CLUSTERS = (1, 5, 25)


# ---------------------------------------------------------------- weather
def _git_show(spec: str) -> bytes | None:
    try:
        return subprocess.run(
            ["git", "show", spec], cwd=REPO, check=True, capture_output=True
        ).stdout
    except subprocess.CalledProcessError:
        return None


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["delivery_date"] = frame["delivery_date"].astype(str)
    frame["issue_date"] = frame["issue_date"].astype(str)
    frame["run_hour"] = frame["run_hour"].astype(str).str.zfill(2)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def history_tables(clusters: int, remote: str = "upstream/main") -> dict[str, pd.DataFrame]:
    """Local history, completed with delivery days only ``remote`` has."""
    local = {f: _normalise(t) for f, t in read_history_tables(REPO / "data" / "icon" / f"c{clusters}").items()}
    out = {}
    for field in FORECAST_FIELDS:
        frame = local[field]
        raw = _git_show(f"{remote}:data/icon/c{clusters}/{field}.parquet")
        if raw is not None:
            extra = _normalise(pd.read_parquet(io.BytesIO(raw)))
            key = ["delivery_date", "run_hour"]
            have = set(map(tuple, frame[key].drop_duplicates().to_numpy()))
            extra = extra[[tuple(r) not in have for r in extra[key].to_numpy()]]
            frame = pd.concat([frame, extra], ignore_index=True)
        out[field] = frame.sort_values(["delivery_date", "run_hour", "timestamp"]).reset_index(drop=True)
    return out


def c12_mapping(seed: int = 42) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """C=25 -> C=12 label map (ordered north to south), C=25 point counts, C=12 point file."""
    c25 = pd.read_parquet(CLUSTERING / "icon_d2_clustering_c25.parquet")
    stats = c25.groupby("cluster_id").agg(lat=("lat", "mean"), lon=("lon", "mean"), n=("lat", "size"))
    stats = stats.reindex(range(25))
    km = KMeans(n_clusters=12, random_state=seed, n_init=20)
    raw = km.fit_predict(stats[["lon", "lat"]].to_numpy(), sample_weight=stats["n"].to_numpy())
    # order like the repository's clusterings: by centroid latitude, north -> south
    order = np.argsort(-km.cluster_centers_[:, 1])
    relabel = np.empty_like(order)
    relabel[order] = np.arange(12)
    mapping = relabel[raw]
    points = c25.assign(cluster_id=mapping[c25["cluster_id"].to_numpy()])
    return mapping, stats["n"].to_numpy(dtype=float), points


def aggregate(tables: dict[str, pd.DataFrame], mapping: np.ndarray, weights: np.ndarray) -> dict[str, pd.DataFrame]:
    """Point-weighted means of source clusters -> target clusters."""
    n_target = int(mapping.max()) + 1
    out = {}
    for field, frame in tables.items():
        src = frame[[f"cluster_{i}" for i in range(len(mapping))]].to_numpy(dtype=float)
        agg = np.empty((len(frame), n_target))
        for k in range(n_target):
            sel = mapping == k
            agg[:, k] = src[:, sel] @ weights[sel] / weights[sel].sum()
        meta = frame[["delivery_date", "issue_date", "run_hour", "timestamp"]].reset_index(drop=True)
        out[field] = pd.concat([meta, pd.DataFrame(agg, columns=[f"cluster_{k}" for k in range(n_target)])], axis=1)
    return out


def verify_aggregation(c25: dict[str, pd.DataFrame], c1: dict[str, pd.DataFrame], weights: np.ndarray) -> float:
    """Max abs. difference between the stored C=1 history and C=25 aggregated to one cluster."""
    derived = aggregate(c25, np.zeros(25, dtype=int), weights)
    worst = 0.0
    for field in FORECAST_FIELDS:
        key = ["delivery_date", "run_hour", "timestamp"]
        m = derived[field].merge(c1[field], on=key, suffixes=("_d", "_s"))
        worst = max(worst, float(np.nanmax(np.abs(m["cluster_0_d"] - m["cluster_0_s"]))))
    return worst


WIND100 = REPO / "data" / "icon_wind100"  # written daily by wind100.py


def weather_tables(clusters: int, wind: str = "10m") -> dict[str, pd.DataFrame]:
    """ICON-D2 histories; ``wind="100m"`` swaps u10/v10 for the collected 100 m wind.

    The 100 m history only starts with the first ``wind100.py`` run (DWD keeps
    ~24 h), so only delivery days present in both are kept.
    """
    if clusters in SOURCE_CLUSTERS:
        tables = history_tables(clusters)
    elif clusters == 12:
        mapping, weights, _ = c12_mapping()
        tables = aggregate(history_tables(25), mapping, weights)
    else:
        raise ValueError(f"No weather history for C={clusters}.")
    if wind == "10m":
        return tables
    if wind != "100m":
        raise ValueError("wind must be '10m' or '100m'.")
    for src, dst in (("u100", "u10"), ("v100", "v10")):
        path = WIND100 / f"c{clusters}" / f"{src}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run wind100.py daily to collect it.")
        tables[dst] = _normalise(pd.read_parquet(path))
    key = ["delivery_date", "run_hour"]
    days = set(map(tuple, tables["u10"][key].drop_duplicates().to_numpy()))
    return {f: t[[tuple(r) in days for r in t[key].to_numpy()]].reset_index(drop=True) for f, t in tables.items()}


def weather_features(tables: dict[str, pd.DataFrame], run_hour: str = RUN_HOUR) -> pd.DataFrame:
    """Same transformation as ``load_consolidated_dwd`` + ``build_dwd_features``."""
    selected = {}
    for field, frame in tables.items():
        sub = frame.loc[frame["run_hour"] == run_hour].copy()
        cols = sorted((c for c in sub.columns if c.startswith("cluster_")), key=lambda c: int(c.rsplit("_", 1)[1]))
        prefix = {"ASWDIR_S": "ASWDIR", "ASWDIFD_S": "ASWDIFD"}.get(field, field)
        sub = sub.rename(columns={c: f"{prefix}_{c}" for c in cols})
        sub["timestamp"] = sub["timestamp"].dt.tz_convert(TZ)
        selected[field] = sub[["timestamp", *[f"{prefix}_{c}" for c in cols]]]

    def merge(a: str, b: str) -> pd.DataFrame:
        return selected[a].merge(selected[b], on="timestamp", how="inner").sort_values("timestamp").set_index("timestamp")

    return build_dwd_features(merge("u10", "v10"), merge("ASWDIR_S", "ASWDIFD_S"), target_tz=TZ)


# ----------------------------------------------------------------- market
def read_market(name: str) -> pd.DataFrame:
    path = REPO / "data" / "market" / "entsoe" / f"{name}.csv"
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(TZ)
    frame.index.name = "timestamp"
    return frame.sort_index()


def design(clusters: int, wind: str = "10m") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily feature matrix X (one row per delivery day) and target Y (96 MTUs)."""
    prices = read_market("prices_da")
    load = read_market("load_forecast")
    weather = weather_features(weather_tables(clusters, wind))
    daily_index = prices.index.normalize().unique().sort_values()
    X, _ = merge_all_features(
        df_weather_features=weather,
        df_price_features=build_price_features(df_prices=prices),
        df_load_features=build_load_features(load),
        df_time_features=build_temporal_features(daily_index),
    )
    Y = build_y_matrix(prices, X.index)
    ok = X.notna().all(axis=1) & Y.notna().all(axis=1)
    return X.loc[ok], Y.loc[ok]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mapping, weights, points = c12_mapping()
    points.to_parquet(OUT / "icon_d2_clustering_c12.parquet", index=False)
    print("C=25 -> C=12:", mapping.tolist())
    print("C=12 point counts:", np.bincount(points["cluster_id"]).tolist())
    err = verify_aggregation(history_tables(25), history_tables(1), weights)
    print(f"check C=25 aggregated to C=1 vs stored C=1 history: max |diff| = {err:.2e}")
    for c in (1, 5, 12):
        X, Y = design(c)
        print(f"C={c:>2}: X {X.shape}, days {X.index.min().date()} .. {X.index.max().date()}")
