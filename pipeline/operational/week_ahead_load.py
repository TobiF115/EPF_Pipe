"""ENTSO-E week-ahead total load forecast (article 6.1.C, process type A31).

The only load information published for D at D-2/D-3: one minimum and one
maximum per delivery day. Published once per week for the following week, so
the coverage on the ENTSO-E platform typically ends on the Sunday of the
current week until the next week is released (observed: on a Tuesday it
reached the coming Sunday). Days that are not yet published stay missing;
the slot pipeline then substitutes the D-7 values.

Cache: ``<load cache dir>/load_week_ahead.csv`` with one row per delivery day
(local date) and the columns ``load_wa_max`` and ``load_wa_min`` in MW.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from pipeline.operational.locking import interprocess_lock

COLUMNS = ("load_wa_max", "load_wa_min")
CACHE_NAME = "load_week_ahead.csv"
CHUNK_DAYS = 90


def fetch_load_week_ahead(
    first_day: date,
    last_day: date,
    *,
    api_key: str,
    timezone: str,
    country_code: str = "DE_LU",
) -> pd.DataFrame:
    """Daily week-ahead min/max load forecasts for ``first_day .. last_day``."""
    from entsoe import EntsoePandasClient  # imported lazily like the other fetchers

    client = EntsoePandasClient(api_key=api_key)
    frame = client.query_load_forecast(
        country_code,
        start=pd.Timestamp(first_day, tz=timezone),
        end=pd.Timestamp(last_day + timedelta(days=1), tz=timezone),
        process_type="A31",
    )
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Unexpected week-ahead load response.")
    rename = {}
    for column in frame.columns:
        lowered = str(column).lower()
        if "max" in lowered:
            rename[column] = "load_wa_max"
        elif "min" in lowered:
            rename[column] = "load_wa_min"
    frame = frame.rename(columns=rename)
    if set(COLUMNS) - set(frame.columns):
        raise ValueError(f"Week-ahead load lacks min/max columns: {list(frame.columns)}")
    frame = frame[list(COLUMNS)].astype(float)
    frame.index = pd.DatetimeIndex(frame.index).tz_convert(timezone).normalize()
    frame = frame[~frame.index.duplicated(keep="last")]
    days = pd.date_range(first_day, last_day, freq="D", tz=timezone)
    return frame.loc[frame.index.isin(days)]


def _read_cache(path: Path, timezone: str) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=list(COLUMNS), dtype=float)
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(timezone).normalize()
    return frame[list(COLUMNS)].astype(float)


def load_week_ahead(
    cache_dir: Path,
    first_day: date,
    last_day: date,
    *,
    api_key: str,
    timezone: str,
    fetcher=fetch_load_week_ahead,
) -> pd.DataFrame:
    """Cached week-ahead min/max per day; unpublished days are NaN.

    Missing days are requested again on every call (in 90-day chunks); a
    failed request leaves them missing instead of failing the run.
    """
    path = Path(cache_dir) / CACHE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(first_day, last_day, freq="D", tz=timezone)
    with interprocess_lock(path.with_suffix(".lock"), timeout_seconds=15 * 60,
                           description="week-ahead load cache"):
        cache = _read_cache(path, timezone)
        missing = [d for d in days if d not in cache.index or cache.loc[d].isna().any()]
        if missing:
            start = missing[0].date()
            frames = []
            while start <= missing[-1].date():
                end = min(start + timedelta(days=CHUNK_DAYS - 1), missing[-1].date())
                try:
                    frames.append(fetcher(start, end, api_key=api_key, timezone=timezone))
                except Exception as exc:  # noqa: BLE001 - unpublished days raise NoMatchingDataError
                    print(f"Week-ahead load {start} .. {end} unavailable: {type(exc).__name__}", flush=True)
                start = end + timedelta(days=1)
            if frames:
                new = pd.concat(frames)
                cache = pd.concat([cache.drop(index=new.index, errors="ignore"), new]).sort_index()
                temporary = path.with_suffix(".tmp")
                cache.to_csv(temporary)
                temporary.replace(path)
    return cache.reindex(days)


__all__ = ["COLUMNS", "fetch_load_week_ahead", "load_week_ahead"]
