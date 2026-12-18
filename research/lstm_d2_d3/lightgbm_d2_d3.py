"""LightGBM for the D-2 / D-3 12:00 slots, compared with the LSTMs and Chronos-2.

Same information as the slot LSTMs (pipeline.lstm_custom_loss.slots.features),
except the 7-day average price:

* C5 weather: 10 m wind speed (hourly), direct and diffuse radiation (15 min)
* prices of D-h, D-h-1 and D-7 (roles price_d1 / price_d2 / price_d7)
* weekday dummies, holiday flag

One row per delivery quarter-hour: the weather of that quarter-hour, the daily
mean wind / radiation per cluster (same weather, aggregated), price_d1 at the
same MTU and +/-4 and +/-8 MTUs (as the LSTM skip window), price_d2 and
price_d7 at the same MTU, MTU index, weekday, holiday.

Weather per timestamp: every value comes from the first source that has it,
in the live order ICON-EU 06Z of D-h, other ICON-EU runs, ICON-D2 06/09/03/00Z
of D-1, ERA5. ICON-EU exists only from December on, so the training days use
ICON-D2 (and ERA5 where a timestamp is missing).

Training: the 60 delivery days 2026-10-02 .. 2026-11-30, fitted once
(L2 loss; trees by early stopping on the last 10 of them, then refit on all
60, mean of 5 seeds). Forecast: December.

    forecast/Scripts/python.exe research/lstm_d2_d3/lightgbm_d2_d3.py --weather icon-eu \
        --data research/lstm_d2_d3/vm_data
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt  # noqa: E402  (sets the data roots from --weather / --data)
from pipeline.operational import slot_runner as sr  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / ("lightgbm" + (f"_rounds{os.environ['LGB_ROUNDS']}" if os.environ.get("LGB_ROUNDS") else ""))
TRAIN_FIRST, TRAIN_LAST = date(2026, 10, 2), date(2026, 11, 30)
VALID_DAYS = 10
SEEDS = (0, 1, 2, 3, 4)
PARAMS = {
    "objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 40,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "verbose": -1, "deterministic": True, "force_row_wise": True, "num_threads": 4,
}


# ---------------------------------------------------------------- weather
def weather_sources(config, spec, first_day: date, last_day: date) -> list[tuple[str, pd.DataFrame]]:
    """Daily wide C5 frames in live priority order (as slot_runner.slot_weather)."""
    h, tz = spec.horizon_days, config.timezone
    sources = []
    directory = sr.icon_eu.icon_eu_cluster_dir(config, h, 5)
    for run in dict.fromkeys(["06", *sr.ICON_EU_HISTORY_RUNS]):
        frame = sr._history_features(directory, first_day - timedelta(days=h + 1),
                                     last_day - timedelta(days=h), run, tz)
        sources.append((f"ICON-EU {run}Z D-{h}", frame))
    for run in dict.fromkeys(["06", "09", *sr.ICON_D2_HISTORY_RUNS]):
        frame = sr._history_features(config.icon_cluster_dir(5), first_day - timedelta(days=1),
                                     last_day - timedelta(days=1), run, tz)
        sources.append((f"ICON-D2 {run}Z D-1", frame))
    era5_root = sr.base._lstm_era5_weather_root(config)
    try:
        era5 = sr.base._load_weather_features(replace(config, icon_data_root=era5_root), 5, first_day, last_day)
    except (ValueError, FileNotFoundError):
        era5 = pd.DataFrame()
    sources.append(("ERA5", era5))
    return sources


def weather_per_timestamp(config, spec, first_day: date, last_day: date) -> tuple[pd.DataFrame, dict]:
    """Every weather value from the first source that has it for that timestamp."""
    sources = weather_sources(config, spec, first_day, last_day)
    columns = next(f.columns for _, f in sources if not f.empty)
    rows, report = [], {}
    for day in pd.date_range(first_day, last_day, freq="D", tz=config.timezone):
        row = pd.Series(np.nan, index=columns, dtype=float)
        used = Counter()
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
def long_rows(X: pd.DataFrame, Y: pd.DataFrame) -> pd.DataFrame:
    """One row per (day, MTU) from the LSTM's daily wide matrices (7-day average dropped)."""
    out = []
    weekday = X[[f"weekday_{k}" for k in range(7)]].to_numpy().argmax(axis=1)
    for i, (day, x) in enumerate(X.iterrows()):
        d1 = np.array([x[f"price_d1_mtu_{m:02d}"] for m in range(96)], dtype=float)
        base = {"date": day.date(), "weekday": weekday[i], "is_holiday": x["is_holiday"]}
        for c in range(5):
            base[f"wind_day_c{c}"] = np.mean([x[f"wind_speed_cluster_{c}_h{hh:02d}"] for hh in range(24)])
            base[f"rad_day_c{c}"] = np.mean([x[f"sw_dir_cluster_{c}_mtu{m:02d}"] + x[f"sw_dif_cluster_{c}_mtu{m:02d}"]
                                             for m in range(96)])
        for m in range(96):
            row = dict(base, mtu=m)
            for c in range(5):
                row[f"wind_c{c}"] = x[f"wind_speed_cluster_{c}_h{m // 4:02d}"]
                row[f"dir_c{c}"] = x[f"sw_dir_cluster_{c}_mtu{m:02d}"]
                row[f"dif_c{c}"] = x[f"sw_dif_cluster_{c}_mtu{m:02d}"]
            row["price_d1"] = d1[m]
            for k in (-8, -4, 4, 8):
                row[f"price_d1_{k:+d}"] = d1[m + k] if 0 <= m + k < 96 else np.nan
            row["price_d2"] = x[f"price_d2_mtu_{m:02d}"]
            row["price_d7"] = x[f"price_d7_mtu_{m:02d}"]
            row["y"] = Y.loc[day].iloc[m] if day in Y.index else np.nan
            out.append(row)
    return pd.DataFrame(out)


def build_rows(config, spec, prices: pd.DataFrame, feature_first: date, last: date,
               delta_weather: bool) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Long rows (one per day and MTU) from ``feature_first`` to ``last``: features,
    actual price ``y``, D-h level ``level`` and ``y_change``; with ``delta_weather``
    also the weather changes D vs D-h (the absolute weather stays in)."""
    weather, report = weather_per_timestamp(config, spec, feature_first, last)
    X, Y = bt._build_slot_matrices(spec, prices=prices, exaa=None, load=None, weather=weather,
                                   first_feature_date=feature_first, target_date=last, timezone=bt.TZ)
    X = X.drop(columns=[bt.SEVEN_DAY_AVERAGE_PRICE_COLUMN])
    rows = long_rows(X, Y)
    # actual prices of every delivery day (Y leaves the last h-1 days empty)
    daily = bt.daily_prices(prices)
    rows["y"] = [daily.loc[d].iloc[m] if d in daily.index else np.nan for d, m in zip(rows["date"], rows["mtu"])]
    # price lags against the raw prices (roles D-h, D-h-1, D-7)
    for lag_col, lag in (("price_d1", spec.horizon_days), ("price_d2", spec.horizon_days + 1), ("price_d7", 7)):
        raw = [daily.loc[d - timedelta(days=lag)].iloc[m] for d, m in zip(rows["date"], rows["mtu"])]
        assert np.allclose(rows[lag_col], raw, equal_nan=True), f"{spec.name}: {lag_col} is not D-{lag}"
    # no leakage: lags are D-h, D-h-1, D-7 only
    assert set(bt.price_lags(spec.horizon_days).values()) == {spec.horizon_days, spec.horizon_days + 1, 7}
    h = spec.horizon_days
    # daily mean price of D-h (= mean of price_d1 over the day's MTUs)
    rows["level"] = rows.groupby("date")["price_d1"].transform("mean")
    assert np.allclose(rows["level"], [daily.loc[d - timedelta(days=h)].mean() for d in rows["date"]])
    rows["y_change"] = rows["y"] - rows["level"]
    if delta_weather:
        # weather of D-h as stored for that delivery day (published before D-h, so known at D-h 12:00)
        day_cols = [f"wind_day_c{c}" for c in range(5)] + [f"rad_day_c{c}" for c in range(5)]
        per_day = rows.groupby("date")[day_cols].first()
        prev = per_day.reindex([d - timedelta(days=h) for d in per_day.index]).set_axis(per_day.index)
        delta = (per_day - prev).add_prefix("d_")
        rows = rows.join(delta, on="date")
        mtu_wind = rows.set_index(["date", "mtu"])[[f"wind_c{c}" for c in range(5)]]
        prev_idx = pd.MultiIndex.from_arrays([[d - timedelta(days=h) for d in mtu_wind.index.get_level_values(0)],
                                              mtu_wind.index.get_level_values(1)])
        prev_wind = mtu_wind.reindex(prev_idx).to_numpy()
        for k, c in enumerate(range(5)):
            rows[f"d_wind_c{c}"] = mtu_wind.iloc[:, k].to_numpy() - prev_wind[:, k]
    return rows, report, daily


FEATURES = None  # set in main
TARGET = "y"  # "y_change" with --target change


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, dict]:
    days = sorted(train["date"].unique())
    valid_days = set(days[-VALID_DAYS:])
    fit, valid = train[~train["date"].isin(valid_days)], train[train["date"].isin(valid_days)]
    rounds = []
    for seed in SEEDS:
        booster = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(fit[FEATURES], fit[TARGET]),
                            num_boost_round=3000, valid_sets=[lgb.Dataset(valid[FEATURES], valid[TARGET])],
                            callbacks=[lgb.early_stopping(150, verbose=False)])
        rounds.append(booster.best_iteration)
    n_rounds = int(round(np.mean(rounds) * len(days) / (len(days) - VALID_DAYS)))
    if os.environ.get("LGB_ROUNDS"):  # sensitivity check: fixed number of trees
        n_rounds = int(os.environ["LGB_ROUNDS"])
    preds, importance = [], Counter()
    for seed in SEEDS:
        booster = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(train[FEATURES], train[TARGET]),
                            num_boost_round=n_rounds)
        preds.append(booster.predict(test[FEATURES]))
        importance.update(dict(zip(FEATURES, booster.feature_importance("gain"))))
    gain = pd.Series(importance) / sum(importance.values()) * 100
    return np.mean(preds, axis=0), {"early_stopping_rounds": rounds, "rounds": n_rounds,
                                     "gain_pct": gain.sort_values(ascending=False).round(2).to_dict()}


def fit_fixed(train: pd.DataFrame, test: pd.DataFrame, rounds: int, weight=None) -> np.ndarray:
    """Fixed number of trees, mean of the seeds (no early stopping)."""
    preds = []
    for seed in SEEDS:
        booster = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(train[FEATURES], train[TARGET], weight=weight),
                            num_boost_round=rounds)
        preds.append(booster.predict(test[FEATURES]))
    return np.mean(preds, axis=0)


def extreme_days(daily: pd.DataFrame, factor: float, lookback: int = 28) -> pd.Series:
    """Delivery days whose mean price exceeds ``factor`` x the median daily mean
    of the ``lookback`` days before (only earlier days define "typical")."""
    means = daily.mean(axis=1, skipna=False)
    means.index = pd.to_datetime(means.index)
    means = means.asfreq("D")
    typical = means.shift(1).rolling(lookback, min_periods=lookback // 2).median()
    flag = means > factor * typical
    flag.index = flag.index.date
    return flag


def rolling_forecast(rows: pd.DataFrame, test: pd.DataFrame, h: int, rounds: int, window: int = 60,
                     extreme: pd.Series | None = None, mode: str = "none",
                     extreme_weight: float = 0.2, drop_after: bool = False) -> tuple[np.ndarray, dict]:
    """Retrain for every target day on the ``window`` days ending at D-h.

    ``mode``: "none", "drop" (extreme days left out) or "downweight"
    (extreme days get ``extreme_weight``, all others 1). ``drop_after`` (with
    "drop"): also leave out the days whose last known day D-h was extreme
    (their change target starts from a spike level)."""
    out = pd.Series(np.nan, index=test.index)
    windows = {}
    for target in sorted(test["date"].unique()):
        last_known = target - timedelta(days=h)
        first = last_known - timedelta(days=window - 1)
        train = rows[(rows["date"] >= first) & (rows["date"] <= last_known)].dropna(subset=["y"])
        assert train["date"].nunique() == window and train["date"].max() <= last_known, (target, train["date"].nunique())
        flagged = sorted(d for d in train["date"].unique() if mode != "none" and bool(extreme.get(d, False)))
        after = sorted(d for d in train["date"].unique()
                       if drop_after and bool(extreme.get(d - timedelta(days=h), False)))
        weight = None
        if mode == "drop":
            train = train[~train["date"].isin(set(flagged) | set(after))]
        elif mode == "downweight":
            weight = np.where(train["date"].isin(flagged), extreme_weight, 1.0)
        mask = test["date"] == target
        out[mask] = fit_fixed(train, test[mask], rounds, weight)
        windows[str(target)] = {"window": f"{first} .. {last_known}", "extreme_days": [str(d) for d in flagged],
                                "after_extreme_days": [str(d) for d in after], "train_days": int(train["date"].nunique())}
        print(f"  {target}: trained on {first} .. {last_known} ({train['date'].nunique()} days); "
              f"extreme {[str(d) for d in flagged]}; D-h extreme {[str(d) for d in after]}", flush=True)
    return out.to_numpy(), windows


# ---------------------------------------------------------------- comparison
def reference_forecasts(slot: str) -> pd.DataFrame:
    """LSTM (7-day mean / median level) and Chronos-2 from the backtests:
    ICON-EU run where it forecast the day, else the ICON-D2 proxy run."""
    parts = []
    for mode, root in (("ICON-EU", bt.BASE_OUT / "icon_eu"), ("ICON-D2 proxy", bt.BASE_OUT)):
        f = pd.read_csv(root / "forecasts.csv", parse_dates=["target"])
        m = pd.read_csv(root / "level_median" / "forecasts.csv", parse_dates=["target"])
        f = f[f.slot == slot][["target", "mtu", "actual", "persistence", "lstm_ensemble", "chronos2"]]
        m = m[m.slot == slot][["target", "mtu", "lstm_ensemble"]].rename(columns={"lstm_ensemble": "lstm_median_level"})
        f = f.merge(m, on=["target", "mtu"], how="left").rename(columns={"lstm_ensemble": "lstm_deployed"})
        f["weather"] = mode
        parts.append(f)
    eu, proxy = parts
    proxy = proxy[~proxy["target"].isin(eu["target"].unique())]
    return pd.concat([eu, proxy]).sort_values(["target", "mtu"]).reset_index(drop=True)


def main() -> None:
    global FEATURES
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=date.fromisoformat, default=date(2026, 12, 1))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2026, 12, 18))
    parser.add_argument("--slots", nargs="+", default=list(bt.SLOTS))
    parser.add_argument("--rolling", action="store_true",
                        help="retrain every day on the 60 days ending at D-h (with --rounds trees)")
    parser.add_argument("--rounds", type=int, default=300, help="trees in --rolling mode")
    parser.add_argument("--window", type=int, default=60, help="training days in --rolling mode")
    parser.add_argument("--extreme", choices=("none", "drop", "downweight"), default="none",
                        help="treatment of days with mean price > factor x median of the 28 days before")
    parser.add_argument("--extreme-factor", type=float, default=1.5)
    parser.add_argument("--extreme-weight", type=float, default=0.2)
    parser.add_argument("--drop-after-extreme", action="store_true",
                        help="with --extreme drop: also drop days whose last known day D-h was extreme")
    parser.add_argument("--loss", choices=("l2", "huber"), default="l2")
    parser.add_argument("--target", choices=("price", "change"), default="price",
                        help="change: predict price(D, mtu) - daily mean price of D-h, then add it back")
    parser.add_argument("--delta-weather", action="store_true",
                        help="add weather changes D vs D-h (daily mean wind/radiation per cluster, wind per MTU)")
    parser.add_argument("--huber-delta", type=float, default=30.0,
                        help="Huber threshold in EUR/MWh (LightGBM alpha): squared below, linear above")
    args, _ = parser.parse_known_args()
    global OUT, TARGET
    if args.rolling:
        OUT = HERE / "out" / "lightgbm_rolling"
        if args.window != 60 or args.extreme != "none":
            OUT = OUT.parent / f"{OUT.name}_w{args.window}_{args.extreme}"
    if args.loss == "huber":
        PARAMS.update(objective="huber", alpha=args.huber_delta)
        OUT = OUT.parent / f"{OUT.name}_huber{args.huber_delta:g}"
    if args.target == "change":
        TARGET = "y_change"
        OUT = OUT.parent / f"{OUT.name}_change"
    if args.delta_weather:
        OUT = OUT.parent / f"{OUT.name}_dweather"
    if args.drop_after_extreme:
        assert args.rolling and args.extreme == "drop", "--drop-after-extreme needs --rolling --extreme drop"
        OUT = OUT.parent / f"{OUT.name}_dropafter"
    print(f"loss {PARAMS['objective']}" + (f", delta {args.huber_delta:g} EUR/MWh" if args.loss == "huber" else ""), flush=True)
    # 7 extra days so that D-h exists for the first training day (weather changes)
    feature_first = (min(args.first - timedelta(days=args.window + 3), TRAIN_FIRST) if args.rolling
                     else TRAIN_FIRST) - timedelta(days=7)

    config = replace(bt.load_operational_config(bt.REPO), icon_data_root=bt.MODE_OUT / "icon",
                     entsoe_price_cache_dir=bt.DATA / "data" / "market" / "entsoe")
    bt.build_icon_store(bt.MODE_OUT / "icon" / "c5")
    prices = bt.load_prices(config)
    OUT.mkdir(parents=True, exist_ok=True)
    frames, log = [], {}
    for slot in args.slots:
        spec = bt.get_slot(slot)
        rows, report, daily = build_rows(config, spec, prices, feature_first, args.last, args.delta_weather)
        FEATURES = [c for c in rows.columns if c not in ("date", "y", "y_change", "level")]
        train = rows[(rows["date"] >= TRAIN_FIRST) & (rows["date"] <= TRAIN_LAST)].dropna(subset=["y"])
        test = rows[(rows["date"] >= args.first) & (rows["date"] <= args.last)].copy()
        assert train["date"].nunique() == 60, train["date"].nunique()
        assert test[[f for f in FEATURES if not f.startswith("price_d1_")]].notna().all().all(), "test inputs missing"
        if args.rolling:
            test["lightgbm"] = fit_fixed(train, test, args.rounds)  # once on 10-02..11-30, same trees
            test["lightgbm_rolling"], windows = rolling_forecast(
                rows, test, spec.horizon_days, args.rounds, args.window,
                extreme_days(daily, args.extreme_factor), args.extreme, args.extreme_weight,
                args.drop_after_extreme)
            if args.target == "change":
                test["lightgbm_rolling"] += test["level"]
            info = {"rounds": args.rounds, "early_stopping_rounds": None, "gain_pct": {}, "windows": windows}
        else:
            test["lightgbm"], info = fit_predict(train, test)
        if args.target == "change":
            test["lightgbm"] += test["level"]

        ref = reference_forecasts(slot)
        test = test.rename(columns={"date": "target"})
        test["target"] = pd.to_datetime(test["target"])
        merged = ref.merge(test[["target", "mtu", "y"] + [c for c in ("lightgbm", "lightgbm_rolling") if c in test]], on=["target", "mtu"], how="inner")
        bad = ~np.isclose(merged["y"], merged["actual"])
        if bad.any():
            print(merged.loc[bad, ["target", "mtu", "weather", "y", "actual"]].head(20).to_string())
            print(merged.loc[bad].groupby(["target", "weather"]).size())
        assert not bad.any(), "actual prices differ"
        merged["slot"] = slot
        frames.append(merged.drop(columns="y"))
        sources_used = Counter()
        for d, r in report.items():
            if feature_first <= d < args.first or TRAIN_FIRST <= d <= TRAIN_LAST:
                sources_used.update(r["sources"])
        log[slot] = {**info, "train_weather_values_by_source": dict(sources_used),
                     "test_weather": {str(d): r for d, r in report.items() if d >= args.first}}
        print(f"\n{slot}: {info['rounds']} trees (early stopping {info['early_stopping_rounds']}); "
              f"training weather values by source {dict(sources_used)}")
        print("top features (gain %):", dict(list(info["gain_pct"].items())[:10]))

    result = pd.concat(frames, ignore_index=True)
    result.to_csv(OUT / "forecasts.csv", index=False)
    (OUT / "run.json").write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
    models = (["lightgbm_rolling"] if args.rolling else []) + ["lightgbm", "lstm_deployed", "lstm_median_level", "chronos2", "persistence"]
    pd.set_option("display.width", 250)
    for slot, part in result.groupby("slot"):
        daily = part.groupby("target").apply(lambda d: pd.Series(
            {"weather": d["weather"].iloc[0], "actual": d["actual"].mean(),
             **{m: np.sqrt(np.mean((d[m] - d["actual"]) ** 2)) for m in models},
             **{f"bias_{m}": (d[m] - d["actual"]).mean() for m in models if m.startswith("lightgbm")}}))
        daily.index = daily.index.strftime("%m-%d")
        print(f"\n=== {slot}: RMSE per day (EUR/MWh)")
        print(daily.to_string(float_format=lambda v: f"{v:.1f}"))
        for label, sel in (("all days", part), ("12-10..12-18", part[part.target >= "2026-12-10"]),
                           ("without 12-03/12-04", part[~part.target.isin(pd.to_datetime(["2026-12-03", "2026-12-04"]))])):
            g = sel.groupby("target")
            per_day = {m: g.apply(lambda d: np.sqrt(np.mean((d[m] - d["actual"]) ** 2))).mean() for m in models}
            pooled = {m: np.sqrt(np.mean((sel[m] - sel["actual"]) ** 2)) for m in models}
            bias = {m: (sel[m] - sel["actual"]).mean() for m in models}
            print(f"{label:20s} n={sel.target.nunique():2d}  avg daily RMSE " +
                  ", ".join(f"{m} {v:.1f}" for m, v in per_day.items()))
            print(f"{'':26s}pooled RMSE    " + ", ".join(f"{m} {v:.1f}" for m, v in pooled.items()))
            print(f"{'':26s}bias           " + ", ".join(f"{m} {v:+.1f}" for m, v in bias.items()))


if __name__ == "__main__":
    main()
