"""FCR capacity prices of the German balancing reserve auction (regelleistung.net).

The FCR cooperation auctions the capacity of delivery day D on D-1 (gate
closure 08:00); the results list six 4-hour products per day (NEGPOS_00_04 ..
NEGPOS_20_24, local German time). The German settlement price
(``GERMANY_SETTLEMENTCAPACITY_PRICE_[EUR/MW]``) holds for the whole block in
EUR/MW; ``fcr`` is that price divided by 4 (EUR/MW per hour), repeated for
every quarter-hour of its block (blocks follow the local clock, so on DST
days the first block has 3 or 5 hours).

The results are public on regelleistung.net without a token, one Excel file
per delivery day; a day whose auction has not been published yet comes back
as a file without rows. No official publication time is documented; the
2018 planning of the FCR cooperation names D-1 08:30, which
``FCR_PUBLISHED`` uses for the leakage checks.

    python -m pipeline.fcr --start 2025-01-01 --end 2026-12-08   # fill the cache
"""

from __future__ import annotations

import argparse
import io
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

FCR_URL = "https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/resultsoverview"
PRICE_COLUMN = "GERMANY_SETTLEMENTCAPACITY_PRICE_[EUR/MW]"
BLOCK_HOURS = 4
CACHE_NAME = "fcr_capacity.csv"
FCR_PUBLISHED = (timedelta(days=-1), (8, 30))   # results of day X: X-1 08:30 Europe/Berlin
_PRODUCT = re.compile(r"^NEGPOS_(\d{2})_(\d{2})$")


class FcrUnavailableError(RuntimeError):
    """The FCR results of a delivery day are not published (yet)."""


def download_day(day: date, *, timeout: float = 60.0, session=None) -> pd.DataFrame:
    """Raw result rows of one delivery day (empty if not published yet)."""
    import requests

    getter = session or requests
    response = getter.get(
        FCR_URL,
        params={"date": day.isoformat(), "exportFormat": "xlsx", "market": "CAPACITY", "productTypes": "FCR"},
        timeout=timeout,
    )
    response.raise_for_status()
    return pd.read_excel(io.BytesIO(response.content), engine="openpyxl")


def day_series(day: date, raw: pd.DataFrame, target_tz: str) -> pd.Series:
    """Quarter-hourly ``fcr`` (EUR/MW/h) of one local delivery day from its six blocks."""
    if raw.empty:
        raise FcrUnavailableError(f"FCR results for {day} are not published.")
    if (pd.to_datetime(raw["DATE_FROM"]).dt.date != day).any():
        raise ValueError(f"FCR file for {day} contains other delivery days.")
    # A block without a German price ("-", e.g. 28./29.10.2025, when the
    # common price reached 750-3382 EUR/MW) stays missing: Chronos-2 masks it
    # in the context, and a target day with a gap runs the model without FCR.
    german = pd.to_numeric(raw[PRICE_COLUMN], errors="coerce")
    prices = {}
    for name, price in zip(raw["PRODUCTNAME"].astype(str), german):
        match = _PRODUCT.match(name.strip())
        if not match:
            raise ValueError(f"Unexpected FCR product {name!r} on {day}.")
        start, end = int(match.group(1)), int(match.group(2))
        if end - start != BLOCK_HOURS or start % BLOCK_HOURS:
            raise ValueError(f"Unexpected FCR block {name!r} on {day}.")
        if not np.isfinite(price):
            print(f"FCR {day} {name}: no German price, left missing", flush=True)
        prices[start // BLOCK_HOURS] = float(price) / BLOCK_HOURS
    if sorted(prices) != list(range(24 // BLOCK_HOURS)):
        raise ValueError(f"FCR results for {day} are incomplete: {sorted(prices)}.")
    first = pd.Timestamp(day, tz=target_tz)
    index = pd.date_range(first, pd.Timestamp(day + timedelta(days=1), tz=target_tz),
                          freq="15min", inclusive="left", name="timestamp")
    blocks = np.asarray(index.hour) // BLOCK_HOURS
    return pd.Series([prices[b] for b in blocks], index=index, name="fcr")


def fetch_fcr(
    start_day: pd.Timestamp,
    end_day: pd.Timestamp,
    *,
    target_tz: str = "Europe/Berlin",
    pause_seconds: float = 0.2,
) -> pd.DataFrame:
    """``fcr`` for the local delivery days ``start_day .. end_day``.

    Unpublished days are left out (the cache keeps them missing); network
    or format errors are raised.
    """
    import requests

    first = pd.Timestamp(start_day).tz_convert(target_tz).date()
    last = pd.Timestamp(end_day).tz_convert(target_tz).date()
    parts = []
    with requests.Session() as session:
        day = first
        while day <= last:
            for attempt in range(3):
                try:
                    raw = download_day(day, session=session)
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(5)
            try:
                parts.append(day_series(day, raw, target_tz))
            except FcrUnavailableError:
                pass
            day += timedelta(days=1)
            if day <= last and pause_seconds:
                time.sleep(pause_seconds)
    if not parts:
        return pd.DataFrame(columns=["fcr"], index=pd.DatetimeIndex([], tz=target_tz, name="timestamp"))
    return pd.concat(parts).sort_index().to_frame()


def cache_path(market_root: Path) -> Path:
    return Path(market_root) / "fcr" / CACHE_NAME


def main(argv: Optional[list[str]] = None) -> int:
    from pipeline.market_cache import load_or_fetch_frame

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, default=cache_path(Path("data/market")))
    parser.add_argument("--timezone", default="Europe/Berlin")
    args = parser.parse_args(argv)
    frame = load_or_fetch_frame(
        args.cache, pd.Timestamp(args.start, tz=args.timezone), pd.Timestamp(args.end, tz=args.timezone),
        lambda start, end: fetch_fcr(start, end, target_tz=args.timezone),
        timezone=args.timezone, allow_incomplete=True,
    )
    known = frame["fcr"].dropna()
    print(f"{args.cache}: {known.index.min()} .. {known.index.max()}, "
          f"{int(frame['fcr'].isna().sum())} missing quarter-hours")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
