"""Build the Chronos-2 input table from the caches the pipeline already keeps.

Sources (no new downloads):

* ``data/market/entsoe/prices_da.csv``     DE-LU day-ahead price (target)
* ``data/market/entsoe/load_forecast.csv`` ENTSO-E day-ahead load forecast
* ``data/market/exaa/prices_exaa.csv``     EXAA DE day-ahead price (auction
  10:15 on D-1, used as known future covariate by the ``exaa`` configs)
* ``data/market/fcr/fcr_capacity.csv``      German FCR capacity price per
  4-hour block in EUR/MW/h (auction D-1 08:00, ``*_fcr`` configs; filled by
  ``python -m pipeline.fcr --start ... --end ...`` in the pipeline environment)
* ``data/icon/c5/{u10,v10,ASWDIR_S,ASWDIFD_S}.parquet``
  ICON-D2 06 UTC run of D-1 for delivery day D, five spatial clusters (also
  on days for which the operational slots stored further runs)

The result is one regular 15-minute UTC grid stored as float32 Parquet with
the columns ``price``, ``load_fc``, ``exaa``, ``fcr``, ``wind_c0..4`` (10 m
wind speed, hourly values linearly interpolated to 15 minutes) and ``rad_c0..4`` (direct plus
diffuse short-wave radiation). ``weather_issue`` keeps the ICON-D2 run of
every timestamp so the forecast script can check its publication time.
Gaps of up to four quarter-hours are interpolated linearly and logged;
longer gaps stay NaN.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.chronos2.data import CLUSTERS, combine_weather, read_market, weather_block  # noqa: E402

MAX_INTERPOLATED_STEPS = 4
ICON_RUNS = ("06", "03", "00", "09")   # run per delivery day: 06 UTC, others only if it is missing
DEFAULT_OUTPUT = REPO_ROOT / "data" / "chronos2" / "dataset.parquet"


def _interpolate(frame: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """Fill gaps of at most MAX_INTERPOLATED_STEPS inside each column."""
    for column in frame.columns:
        series = frame[column]
        missing = series.isna()
        if not missing.any():
            continue
        runs = (missing != missing.shift()).cumsum()
        lengths = missing.groupby(runs).transform("sum")
        inside = series.ffill().notna() & series.bfill().notna()
        fill = missing & (lengths <= MAX_INTERPOLATED_STEPS) & inside
        if fill.any():
            filled = series.interpolate(method="time", limit_area="inside")
            frame.loc[fill, column] = filled[fill]
            for _, block in series[fill].groupby(runs[fill]):
                log.append(f"{column}: interpolated {len(block)} step(s) from {block.index[0]}")
    return frame


CUT_IN, RATED = 3.0, 12.0   # m/s, simple wind-turbine power-curve proxy
HUB_FACTOR = 10 ** (1 / 7)  # 10 m -> ~100 m hub height (power law, alpha = 1/7)


def build_dataset(repo_root: Path = REPO_ROOT) -> tuple[pd.DataFrame, list[str]]:
    log: list[str] = []
    price = read_market(repo_root / "data/market/entsoe/prices_da.csv", "price_da")
    load = read_market(repo_root / "data/market/entsoe/load_forecast.csv", "load_fc")
    exaa = read_market(repo_root / "data/market/exaa/prices_exaa.csv", "price_exaa")
    fcr_path = repo_root / "data/market/fcr/fcr_capacity.csv"
    fcr = read_market(fcr_path, "fcr") if fcr_path.is_file() else None
    icon = weather_block(repo_root / "data/icon/c5", ICON_RUNS)
    era5 = weather_block(repo_root / "data/era5_icon/c5")

    start = min(price.index.min(), load.index.min())
    end = max(price.index.max(), load.index.max(), icon.index.max())
    grid = pd.date_range(start, end, freq="15min", tz="UTC", name="timestamp")
    frame = pd.DataFrame(index=grid)
    frame["price"] = price.reindex(grid)
    frame["load_fc"] = load.reindex(grid)
    frame["exaa"] = exaa.reindex(grid)
    frame["fcr"] = fcr.reindex(grid) if fcr is not None else np.nan

    # ICON-D2 forecasts where stored; ERA5 reanalysis only for past days
    # without a stored run (history for long contexts and fine-tuning). ERA5
    # rows get no weather_issue; forecast.py only admits them in the context
    # and only when they lie well before the forecast time.
    weather = combine_weather(icon, era5, grid)
    for column in weather.columns:
        frame[column] = weather[column]

    value_columns = [c for c in frame.columns if c != "weather_issue"]
    frame[value_columns] = _interpolate(frame[value_columns].copy(), log)

    # Derived covariates: power-curve proxy of the wind speed and totals.
    for c in range(CLUSTERS):
        v = HUB_FACTOR * frame[f"wind_c{c}"].clip(lower=0)
        frame[f"wind_pow_c{c}"] = ((v.clip(CUT_IN, RATED) ** 3 - CUT_IN ** 3) / (RATED ** 3 - CUT_IN ** 3))
    frame["wind_pow_total"] = frame[[f"wind_pow_c{c}" for c in range(CLUSTERS)]].mean(axis=1, skipna=False)
    frame["rad_total"] = frame[[f"rad_c{c}" for c in range(CLUSTERS)]].mean(axis=1, skipna=False)

    value_columns = [c for c in frame.columns if c != "weather_issue"]
    frame[value_columns] = frame[value_columns].astype("float32")
    return frame, log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    frame, log = build_dataset()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output)
    (args.output.with_suffix(".interpolation.log")).write_text("\n".join(log) + "\n", encoding="utf-8")
    weather = frame["rad_c0"].dropna().index
    print(f"{args.output}: {len(frame)} rows {frame.index.min()} .. {frame.index.max()}")
    print(f"price  {frame['price'].dropna().index.min()} .. {frame['price'].dropna().index.max()}")
    print(f"load   {frame['load_fc'].dropna().index.min()} .. {frame['load_fc'].dropna().index.max()}")
    print(f"exaa   {frame['exaa'].dropna().index.min()} .. {frame['exaa'].dropna().index.max()}")
    print(f"fcr    {frame['fcr'].dropna().index.min()} .. {frame['fcr'].dropna().index.max()}")
    print(f"weather {weather.min()} .. {weather.max()}")
    print(f"interpolated gaps: {len(log)} (see {args.output.with_suffix('.interpolation.log').name})")


if __name__ == "__main__":
    main()
