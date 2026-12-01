"""Slot-specific feature matrices for the custom-loss LSTMs.

The network, its skip mask and the frozen scaler identify the price lags by
column name (``price_d1``, ``price_d2``, ``price_d7``). Here these names
denote *roles* rather than fixed lags:

* ``price_d1``: the most recent delivery day with known prices, ``D - h``
* ``price_d2``: the day before it, ``D - h - 1``
* ``price_d7``: the same weekday one week earlier, ``D - 7``
* ``price_da_7d_mean``: mean of the seven known days ``D - h - 6 .. D - h``

with ``h`` the slot horizon (1 on D-1, 2 on D-2, 3 on D-3). For ``h = 1``
this is exactly the feature set of the existing D-1 12:00 models. The skip
branch (d1 window +/-8 MTUs, d2/d7 same MTU) thus links each output to the
latest known profile, whatever its age.

EXAA (``exaa_d0``) is added only when the slot uses it. Load: the 96-MTU
day-ahead forecast (``load_d0``) for modes ``required``/``optional``, the
daily week-ahead minimum and maximum (``load_wa_max_d0``, ``load_wa_min_d0``)
for mode ``week_ahead``, nothing for ``none``.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from pipeline.lear.lear_model import (
    build_daily_mtu_matrix,
    build_load_features,
    build_temporal_features,
    build_y_matrix,
    merge_all_features,
)
from pipeline.lstm_custom_loss.slots.spec import SlotSpec
from pipeline.mlp.LSTM_exaa_enriched import SEVEN_DAY_AVERAGE_PRICE_COLUMN

PRICE_LAG_ROLES = ("price_d1", "price_d2", "price_d7")


def price_lags(horizon_days: int) -> dict[str, int]:
    """Role name -> lag in days for a slot horizon."""
    if horizon_days < 1 or horizon_days + 1 >= 7:
        raise ValueError("Slot horizons must lie between 1 and 5 days.")
    return {"price_d1": horizon_days, "price_d2": horizon_days + 1, "price_d7": 7}


def _daily_matrix(series: pd.Series, name: str, daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    matrix = build_daily_mtu_matrix(series.sort_index(), name)
    if matrix.index.tz != daily_index.tz:
        matrix.index = matrix.index.tz_convert(daily_index.tz)
    # Calendar-day rows so that shift(k) means "k days earlier".
    full = pd.date_range(
        min(matrix.index.min(), daily_index.min()),
        max(matrix.index.max(), daily_index.max()),
        freq="D",
    )
    return matrix.reindex(full)


def build_price_block(
    prices: pd.DataFrame,
    exaa: Optional[pd.DataFrame],
    daily_index: pd.DatetimeIndex,
    horizon_days: int,
    *,
    use_exaa: bool,
) -> pd.DataFrame:
    """Role-named EPEX lags, optional target-day EXAA and the seven-day mean."""
    daily = _daily_matrix(prices["price_da"], "price_da", daily_index)
    blocks = []
    for role, lag in price_lags(horizon_days).items():
        shifted = daily.shift(lag)
        shifted.columns = [f"{role}_mtu_{int(c):02d}" for c in shifted.columns]
        blocks.append(shifted)
    if use_exaa:
        if exaa is None:
            raise ValueError("This slot requires EXAA prices.")
        exaa_daily = _daily_matrix(exaa["price_exaa"], "price_exaa", daily_index)
        exaa_daily.columns = [f"exaa_d0_mtu_{int(c):02d}" for c in exaa_daily.columns]
        blocks.append(exaa_daily)

    values = daily.to_numpy(dtype=float)
    daily_mean = pd.Series(
        np.where(np.isfinite(values).all(axis=1), values.mean(axis=1), np.nan),
        index=daily.index,
    )
    blocks.append(
        daily_mean.rolling(window=7, min_periods=7)
        .mean()
        .shift(horizon_days)
        .rename(SEVEN_DAY_AVERAGE_PRICE_COLUMN)
        .to_frame()
    )
    result = pd.concat(blocks, axis=1).reindex(daily_index)
    result.index.name = "date"
    return result


def build_slot_matrices(
    spec: SlotSpec,
    *,
    prices: pd.DataFrame,
    exaa: Optional[pd.DataFrame],
    load: Optional[pd.DataFrame],
    weather: pd.DataFrame,
    first_feature_date: date,
    target_date: date,
    timezone: str,
    mask_unknown_targets: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily feature matrix X and 96-MTU target matrix Y for one slot.

    Every price lag is at least ``horizon_days``, so no feature row uses a
    price that is unknown at its own deadline. With ``mask_unknown_targets``
    (operational runs), targets after ``target_date - horizon_days`` are set
    to NaN; pretraining passes ``False`` because ``target_date`` is then
    simply the last historical day.
    """
    daily_index = pd.date_range(first_feature_date, target_date, freq="D", tz=timezone)
    if spec.load_mode == "none":
        load_block = pd.DataFrame(index=daily_index)
    elif spec.load_mode == "week_ahead":
        if load is None:
            raise ValueError(f"Slot {spec.name} requires the week-ahead load forecast.")
        load_block = load.copy()
        if load_block.index.tz != daily_index.tz:
            load_block.index = load_block.index.tz_convert(daily_index.tz)
        load_block = load_block.reindex(daily_index)[["load_wa_max", "load_wa_min"]]
        load_block.columns = ["load_wa_max_d0", "load_wa_min_d0"]
    else:
        if load is None:
            raise ValueError(f"Slot {spec.name} requires the ENTSO-E load forecast.")
        load_block = build_load_features(load)
        if load_block.index.tz != daily_index.tz:
            load_block.index = load_block.index.tz_convert(daily_index.tz)
        load_block = load_block.reindex(daily_index)
    load_block.index.name = "date"
    weather_block = weather.reindex(daily_index)
    X, _ = merge_all_features(
        weather_block,
        build_price_block(prices, exaa, daily_index, spec.horizon_days, use_exaa=spec.use_exaa),
        load_block,
        build_temporal_features(daily_index),
        dropna=False,
    )
    # Same column order as the D-1 12:00 models (seven-day mean last).
    X = X[[c for c in X.columns if c != SEVEN_DAY_AVERAGE_PRICE_COLUMN] + [SEVEN_DAY_AVERAGE_PRICE_COLUMN]]
    Y = build_y_matrix(prices, X.index)
    if mask_unknown_targets:
        # Only realised prices up to the last known day may serve as targets.
        last_known = pd.Timestamp(target_date - timedelta(days=spec.horizon_days), tz=timezone)
        Y.loc[Y.index > last_known] = np.nan
    return X, Y


def fill_missing_target_load(
    X: pd.DataFrame,
    target_date: date,
    *,
    proxy_lag_days: int = 7,
) -> Optional[str]:
    """Replace a missing target-day load forecast by the D-7 forecast (same weekday).

    Covers the day-ahead (``load_d0_*``) and week-ahead (``load_wa_*``) columns.
    Returns a description of the substitution, or ``None`` if the target-day
    forecast is complete. Used by slots whose deadline may precede the
    ENTSO-E publication (load modes ``optional`` and ``week_ahead``).
    """
    load_columns = [c for c in X.columns if c.startswith(("load_d0_", "load_wa_"))]
    if not load_columns:
        return None
    rows = [i for i in X.index if pd.Timestamp(i).date() == target_date]
    proxy_rows = [
        i for i in X.index if pd.Timestamp(i).date() == target_date - timedelta(days=proxy_lag_days)
    ]
    if not rows:
        raise ValueError(f"No feature row for target day {target_date}.")
    current = X.loc[rows[0], load_columns].to_numpy(dtype=float)
    if np.isfinite(current).all():
        return None
    if not proxy_rows or not np.isfinite(X.loc[proxy_rows[0], load_columns].to_numpy(dtype=float)).all():
        raise ValueError(
            f"Target-day load forecast for {target_date} is unpublished and the "
            f"D-{proxy_lag_days} proxy is incomplete as well."
        )
    X.loc[rows[0], load_columns] = X.loc[proxy_rows[0], load_columns].to_numpy(dtype=float)
    return f"load forecast of {target_date - timedelta(days=proxy_lag_days)} (D-{proxy_lag_days})"


__all__ = [
    "PRICE_LAG_ROLES",
    "build_price_block",
    "build_slot_matrices",
    "fill_missing_target_load",
    "price_lags",
]
