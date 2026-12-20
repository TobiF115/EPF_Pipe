"""Pretrained LightGBM price models for the D-3 / D-2 12:00 slots.

One model per slot, trained once and stored in
``results/operational/lightgbm/<slot>/`` (five seeds, the forecast is their
mean). Target: the price of every delivery quarter-hour. One row per
(delivery day, MTU) with

* MTU index, weekday, holiday flag;
* C5 weather of that quarter-hour (10 m wind of its hour, direct and diffuse
  radiation) and the day's mean wind / radiation per cluster;
* the weather change D vs D-h: daily mean wind / radiation per cluster and
  wind of the quarter-hour, each minus the same value of D-h;
* prices of D-h at the same MTU and at +-4 / +-8 MTUs, of D-h-1 and of D-7
  at the same MTU (the slot LSTM's price lags, without the 7-day average).

Weather per timestamp from the first source that has it: ICON-EU at the
slot's lead (the slot's run first, then 06/00/12/18Z of D-h), ICON-D2
06/09/03/00Z of D-1, ERA5. Training (``--train``) needs the full history,
including ERA5 for the days before the ICON-D2 store starts (2026-05-23), so
it runs on the development machine; the VM only forecasts.

Backtest 2026-12-01 .. 12-18, trained once on the 365 days ending 2026-11-28
(research/lstm_d2_d3/lightgbm_once.py), average daily RMSE: D-2 56.5,
D-3 64.1 EUR/MWh (fine-tuned Chronos-2 83.1 / 84.4, LSTM ensemble with median
level 75.3 / 82.1).

Submitted as 0.4 x LightGBM + 0.3 x the slot's LSTM ensemble + 0.3 x Chronos-2 (whose ICON-EU
wind is scaled to the ICON-D2 level, see ``slot_runner.icon_eu_wind_factors``);
LightGBM itself keeps the raw ICON-EU it was trained on. Backtest with the VM
stores, 2026-12-04/05 .. 12-18, pooled RMSE (without the 12-04 spike) in
EUR/MWh for LightGBM weight 1 / 0.7 / 0.5: D-2 48.8 / 47.7 / 49.4 (with it
68.2 / 70.8 / 74.1), D-3 55.7 / 54.4 / 55.2 (LightGBM + LSTMs only).
``ENSEMBLE_WEIGHTS_<SLOT>=lightgbm,lstm,chronos2`` overrides 0.4,0.3,0.3.

A model that fails gives its weight to the others in proportion
(``slot_runner._with_lightgbm``); only all three failing fails the slot.
``LIGHTGBM_D2_D3=false`` switches the slots back to Chronos-2 alone.

    python -m pipeline.lightgbm_slots --train --slot d2_1200 d3_1200 --train-end 2026-12-18
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from pipeline.dwd_history import load_consolidated_dwd
from pipeline.lear.lear_model import build_daily_mtu_matrix, build_dwd_features
from pipeline.lstm_custom_loss.slots import SlotSpec, get_slot
from pipeline.lstm_custom_loss.slots.features import build_slot_matrices, price_lags
from pipeline.operational import icon_eu
from pipeline.operational import runner as base
from pipeline.operational.config import OperationalConfig, load_operational_config

SLOTS = ("d2_1200", "d3_1200")
MODEL_ROOT = Path("results/operational/lightgbm")
TRAIN_DAYS = 365
ROUNDS = 300
SEEDS = (0, 1, 2, 3, 4)
PARAMS = {
    "objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 40,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "verbose": -1, "deterministic": True, "force_row_wise": True, "num_threads": 4,
}
ICON_EU_RUNS = ("06", "00", "12", "18")
ICON_D2_RUNS = ("06", "09", "03", "00")
SEVEN_DAY_AVERAGE_COLUMN = "average_da_price_last_7d"
CLUSTERS = range(5)


def enabled_for(slot: str) -> bool:
    flag = os.getenv("LIGHTGBM_D2_D3", "true").strip().lower()
    return slot in SLOTS and flag not in ("0", "false", "no", "off")


DEFAULT_WEIGHTS = {"lightgbm": 0.4, "lstm": 0.3, "chronos2": 0.3}


def ensemble_weights(slot: str) -> dict[str, float]:
    """Weights of LightGBM, LSTMs and Chronos-2 for the slot.

    ``ENSEMBLE_WEIGHTS_<SLOT>=lightgbm,lstm,chronos2`` (e.g. ``0.4,0.3,0.3``)
    overrides the default; the weights are normalised to sum 1.
    """
    name = f"ENSEMBLE_WEIGHTS_{slot.upper()}"
    value = os.getenv(name, "").strip()
    if not value:
        return dict(DEFAULT_WEIGHTS)
    parts = [float(part) for part in value.split(",")]
    if len(parts) != 3 or any(not 0.0 <= w for w in parts) or sum(parts) <= 0:
        raise ValueError(f"{name} must be three non-negative weights lightgbm,lstm,chronos2.")
    total = sum(parts)
    return {key: w / total for key, w in zip(DEFAULT_WEIGHTS, parts)}


def model_dir(repo_root: Path, slot: str) -> Path:
    return Path(repo_root) / MODEL_ROOT / slot


def model_ready(repo_root: Path, slot: str) -> bool:
    directory = model_dir(repo_root, slot)
    return (directory / "model.json").is_file() and all(
        (directory / f"seed_{seed}.txt").is_file() for seed in SEEDS
    )


# ---------------------------------------------------------------- weather
def _history_features(cluster_dir: Path, start_issue: date, end_issue: date, run_hour: str, tz: str) -> pd.DataFrame:
    try:
        hourly, quarter = load_consolidated_dwd(
            cluster_dir, start_issue_date=start_issue, end_issue_date=end_issue,
            required_run=run_hour, skipped_issue_dates=(), target_tz=tz,
        )
        return build_dwd_features(hourly, quarter, target_tz=tz)
    except (ValueError, FileNotFoundError, KeyError):
        return pd.DataFrame()


def weather_per_timestamp(
    config: OperationalConfig,
    spec: SlotSpec,
    first_day: date,
    last_day: date,
    *,
    preferred_run: Optional[str] = None,
) -> tuple[pd.DataFrame, dict[date, dict]]:
    """Daily wide C5 weather; every value from the first source that has it."""
    h, tz = spec.horizon_days, config.timezone
    sources: list[tuple[str, pd.DataFrame]] = []
    directory = icon_eu.icon_eu_cluster_dir(config, h, 5)
    for run in dict.fromkeys([r for r in (preferred_run, *ICON_EU_RUNS) if r]):
        frame = _history_features(directory, first_day - timedelta(days=h + 1), last_day - timedelta(days=h), run, tz)
        sources.append((f"ICON-EU {run}Z D-{h}", frame))
    for run in ICON_D2_RUNS:
        frame = _history_features(config.icon_cluster_dir(5), first_day - timedelta(days=1),
                                  last_day - timedelta(days=1), run, tz)
        sources.append((f"ICON-D2 {run}Z D-1", frame))
    era5_root = base._lstm_era5_weather_root(config)
    era5 = pd.DataFrame()
    if (era5_root / "c5" / "dwd_history.json").is_file():
        try:
            era5 = base._load_weather_features(replace(config, icon_data_root=era5_root), 5, first_day, last_day)
        except (ValueError, FileNotFoundError):
            era5 = pd.DataFrame()
    sources.append(("ERA5", era5))
    columns = next((f.columns for _, f in sources if not f.empty), None)
    if columns is None:
        raise ValueError("No weather features available (ICON-EU, ICON-D2 or ERA5).")
    rows, report = [], {}
    for day in pd.date_range(first_day, last_day, freq="D", tz=tz):
        row = pd.Series(np.nan, index=columns, dtype=float)
        used: Counter = Counter()
        for label, frame in sources:
            if frame.empty or day not in frame.index:
                continue
            values = frame.loc[day].reindex(columns).astype(float)
            fill = row.isna() & values.notna()
            if fill.any():
                row[fill] = values[fill]
                used[label] += int(fill.sum())
            if row.notna().all():
                break
        report[day.date()] = {"sources": dict(used), "missing": int(row.isna().sum())}
        rows.append(row.rename(day))
    return pd.DataFrame(rows), report


# ---------------------------------------------------------------- rows
def daily_prices(prices: pd.DataFrame) -> pd.DataFrame:
    matrix = build_daily_mtu_matrix(prices["price_da"].sort_index(), "price_da")
    matrix.index = [pd.Timestamp(i).date() for i in matrix.index]
    return matrix


def _long_rows(X: pd.DataFrame) -> pd.DataFrame:
    out = []
    # dummies exist only for weekdays present in X (short forecast ranges)
    weekday = X.reindex(columns=[f"weekday_{k}" for k in range(7)], fill_value=0).to_numpy().argmax(axis=1)
    for i, (day, x) in enumerate(X.iterrows()):
        d1 = np.array([x[f"price_d1_mtu_{m:02d}"] for m in range(96)], dtype=float)
        base_row = {"date": day.date(), "weekday": weekday[i], "is_holiday": x["is_holiday"]}
        for c in CLUSTERS:
            base_row[f"wind_day_c{c}"] = np.mean([x[f"wind_speed_cluster_{c}_h{hh:02d}"] for hh in range(24)])
            base_row[f"rad_day_c{c}"] = np.mean([x[f"sw_dir_cluster_{c}_mtu{m:02d}"] + x[f"sw_dif_cluster_{c}_mtu{m:02d}"]
                                                 for m in range(96)])
        for m in range(96):
            row = dict(base_row, mtu=m)
            for c in CLUSTERS:
                row[f"wind_c{c}"] = x[f"wind_speed_cluster_{c}_h{m // 4:02d}"]
                row[f"dir_c{c}"] = x[f"sw_dir_cluster_{c}_mtu{m:02d}"]
                row[f"dif_c{c}"] = x[f"sw_dif_cluster_{c}_mtu{m:02d}"]
            row["price_d1"] = d1[m]
            for k in (-8, -4, 4, 8):
                row[f"price_d1_{k:+d}"] = d1[m + k] if 0 <= m + k < 96 else np.nan
            row["price_d2"] = x[f"price_d2_mtu_{m:02d}"]
            row["price_d7"] = x[f"price_d7_mtu_{m:02d}"]
            out.append(row)
    return pd.DataFrame(out)


def feature_rows(spec: SlotSpec, prices: pd.DataFrame, weather: pd.DataFrame, first_day: date,
                 last_day: date, tz: str) -> pd.DataFrame:
    """One row per (day, MTU) from ``first_day`` to ``last_day``; the weather change
    needs D-h, so only days from ``first_day + h`` have it."""
    h = spec.horizon_days
    assert set(price_lags(h).values()) == {h, h + 1, 7}
    X, _ = build_slot_matrices(spec, prices=prices, exaa=None, load=None, weather=weather,
                               first_feature_date=first_day, target_date=last_day, timezone=tz)
    X = X.drop(columns=[SEVEN_DAY_AVERAGE_COLUMN], errors="ignore")
    rows = _long_rows(X)
    day_cols = [f"wind_day_c{c}" for c in CLUSTERS] + [f"rad_day_c{c}" for c in CLUSTERS]
    per_day = rows.groupby("date")[day_cols].first()
    prev = per_day.reindex([d - timedelta(days=h) for d in per_day.index]).set_axis(per_day.index)
    rows = rows.join((per_day - prev).add_prefix("d_"), on="date")
    mtu_wind = rows.set_index(["date", "mtu"])[[f"wind_c{c}" for c in CLUSTERS]]
    prev_idx = pd.MultiIndex.from_arrays([[d - timedelta(days=h) for d in mtu_wind.index.get_level_values(0)],
                                          mtu_wind.index.get_level_values(1)])
    prev_wind = mtu_wind.reindex(prev_idx).to_numpy()
    for k, c in enumerate(CLUSTERS):
        rows[f"d_wind_c{c}"] = mtu_wind.iloc[:, k].to_numpy() - prev_wind[:, k]
    return rows


# ---------------------------------------------------------------- training
def train_slot(config: OperationalConfig, spec: SlotSpec, prices: pd.DataFrame, train_end: date) -> dict:
    """Fit the slot's model once on the ``TRAIN_DAYS`` delivery days ending ``train_end``."""
    import lightgbm as lgb

    h = spec.horizon_days
    first = train_end - timedelta(days=TRAIN_DAYS - 1)
    feature_first = first - timedelta(days=h + 7)
    weather, report = weather_per_timestamp(config, spec, feature_first, train_end, preferred_run="06")
    rows = feature_rows(spec, prices, weather, feature_first, train_end, config.timezone)
    daily = daily_prices(prices)
    rows["y"] = [daily.loc[d].iloc[m] if d in daily.index else np.nan for d, m in zip(rows["date"], rows["mtu"])]
    for column, lag in (("price_d1", h), ("price_d2", h + 1), ("price_d7", 7)):
        raw = [daily.loc[d - timedelta(days=lag)].iloc[m] for d, m in zip(rows["date"], rows["mtu"])]
        assert np.allclose(rows[column], raw, equal_nan=True), f"{spec.name}: {column} is not D-{lag}"
    train = rows[(rows["date"] >= first) & (rows["date"] <= train_end)].dropna(subset=["y"])
    if train["date"].nunique() != TRAIN_DAYS:
        raise ValueError(f"{spec.name}: {train['date'].nunique()} training days with prices, need {TRAIN_DAYS}")
    features = [c for c in rows.columns if c not in ("date", "y")]
    directory = model_dir(config.repo_root, spec.name)
    directory.mkdir(parents=True, exist_ok=True)
    importance: Counter = Counter()
    for seed in SEEDS:
        booster = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(train[features], train["y"]), num_boost_round=ROUNDS)
        booster.save_model(str(directory / f"seed_{seed}.txt"))
        importance.update(dict(zip(features, booster.feature_importance("gain"))))
    sources: Counter = Counter()
    for d in train["date"].unique():
        sources.update(report[d]["sources"])
    gain = pd.Series(importance) / sum(importance.values()) * 100
    meta = {
        "slot": spec.name,
        "horizon_days": h,
        "target": "price_da (EUR/MWh) per delivery quarter-hour",
        "train_window": [first.isoformat(), train_end.isoformat()],
        "train_days": int(train["date"].nunique()),
        "train_rows": int(len(train)),
        "features": features,
        "params": PARAMS,
        "rounds": ROUNDS,
        "seeds": list(SEEDS),
        "weather_values_by_source": dict(sources),
        "gain_pct": gain.sort_values(ascending=False).round(2).to_dict(),
        "lightgbm_version": lgb.__version__,
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (directory / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"LightGBM {spec.name}: trained on {first} .. {train_end} ({meta['train_days']} days), "
          f"weather values by source {dict(sources)} -> {directory}", flush=True)
    return meta


# ---------------------------------------------------------------- forecast
def load_booster(path: Path):
    """LightGBM cannot parse CRLF model files (git checkout on Windows): load as LF."""
    import lightgbm as lgb

    return lgb.Booster(model_str=Path(path).read_bytes().decode("utf-8").replace("\r\n", "\n"))


def forecast(
    config: OperationalConfig,
    spec: SlotSpec,
    prices: pd.DataFrame,
    target_date: date,
    index: pd.DatetimeIndex,
    *,
    preferred_run: Optional[str] = None,
) -> tuple[pd.DataFrame, dict]:
    """Point forecast (``y_pred``) of the target day on ``index`` (its 96 quarter-hours)."""
    directory = model_dir(config.repo_root, spec.name)
    if not model_ready(config.repo_root, spec.name):
        raise FileNotFoundError(f"No LightGBM model for {spec.name} in {directory}")
    if len(index) != 96:
        raise ValueError(f"LightGBM forecasts 96 quarter-hours, the target day has {len(index)}")
    if isinstance(index, pd.MultiIndex) and "mtu" in index.names:
        mtus = [int(m) for m in index.get_level_values("mtu")]
        if mtus != list(range(1, 97)):
            raise ValueError("Forecast index must hold the MTUs 1 .. 96 of the target day in order")
    meta = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    h = spec.horizon_days
    first = target_date - timedelta(days=h)
    weather, report = weather_per_timestamp(config, spec, first, target_date, preferred_run=preferred_run)
    target_report = report[target_date]
    if target_report["missing"] or not any(k.startswith("ICON") for k in target_report["sources"]):
        raise RuntimeError(f"Target-day forecast weather incomplete for {target_date}: {target_report}")
    rows = feature_rows(spec, prices, weather, first, target_date, config.timezone)
    rows = rows[rows["date"] == target_date].sort_values("mtu")
    if len(rows) != 96:
        raise RuntimeError(f"{len(rows)} feature rows for {target_date}, expected 96")
    features = meta["features"]
    required = [f for f in features if not f.startswith(("price_d1_", "d_"))]
    missing = [f for f in required if rows[f].isna().any()]
    if missing:
        raise RuntimeError(f"Missing LightGBM inputs for {target_date}: {missing[:10]}")
    preds = [load_booster(directory / f"seed_{seed}.txt").predict(rows[features]) for seed in meta["seeds"]]
    y_pred = np.mean(preds, axis=0)
    info = {
        "model_dir": str(directory),
        "train_window": meta["train_window"],
        "seeds": meta["seeds"],
        "target_weather": target_report,
        "d_minus_h_weather": report.get(first),
        "weather_change_missing": bool(rows[[f for f in features if f.startswith("d_")]].isna().any().any()),
        "mean_eur_per_mwh": float(y_pred.mean()),
    }
    return pd.DataFrame({"y_pred": y_pred}, index=index), info


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", action="store_true", required=True)
    parser.add_argument("--slot", nargs="+", choices=SLOTS, default=list(SLOTS))
    parser.add_argument("--train-end", type=date.fromisoformat, required=True,
                        help="last delivery day of the training window (its prices must be known)")
    args = parser.parse_args(argv)
    config = load_operational_config(Path(__file__).resolve().parents[1])
    frame = pd.read_csv(config.entsoe_price_cache_dir / "prices_da.csv", index_col=0)
    frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(config.timezone)
    prices = frame[~frame.index.duplicated(keep="last")].sort_index()[["price_da"]].astype(float)
    for slot in args.slot:
        train_slot(config, get_slot(slot), prices, args.train_end)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
