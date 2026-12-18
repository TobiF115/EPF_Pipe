"""LightGBM price models for the D-2 / D-3 12:00 slots, each trained once.

Target: the price itself. Inputs: the LSTM inputs without the 7-day average,
absolute weather of D plus the weather change D vs D-h. 300 trees, mean of 5
seeds. Each model is fitted once per slot, on days ending 2026-11-28 (the
latest delivery day known at D-h 12:00 for every December target of both
slots), and then forecasts all of December unchanged.

* icon: weather forecasts only. ICON-D2 06Z of D-1 exists from 2026-05-23, so
  training runs 2026-05-23 + h .. 2026-11-28 (the weather change needs D-h);
  days whose weather (D or D-h) has any ERA5 value are left out.
* year: the 365 days ending 2026-11-28; Dec 2025 .. May 2026 weather is ERA5
  (the actual weather, not a forecast).

Forecast inputs in December: ICON-EU at lead h (06Z of D-h), as live.

    forecast/Scripts/python.exe research/lstm_d2_d3/lightgbm_once.py --weather icon-eu \
        --data research/lstm_d2_d3/vm_data
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt  # noqa: E402  (sets the data roots from --weather / --data)
import lightgbm_d2_d3 as lg  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "lightgbm_once"
ICON_START = date(2026, 5, 23)
TRAIN_END = date(2026, 11, 28)
YEAR = 365
MODELS = ["lgb_icon", "lgb_year"]


def training_days(rows: pd.DataFrame, h: int, mode: str, era5_days: set[date]) -> tuple[pd.DataFrame, dict]:
    first = TRAIN_END - timedelta(days=YEAR - 1) if mode == "year" else ICON_START + timedelta(days=h)
    train = rows[(rows["date"] >= first) & (rows["date"] <= TRAIN_END)].dropna(subset=["y"])
    left_out = []
    if mode == "icon":
        left_out = sorted(d for d in train["date"].unique() if d in era5_days or d - timedelta(days=h) in era5_days)
        train = train[~train["date"].isin(left_out)]
    else:
        assert train["date"].nunique() == YEAR
    info = {"window": f"{first} .. {TRAIN_END}", "train_days": int(train["date"].nunique()),
            "left_out_era5": [str(d) for d in left_out]}
    print(f"  {mode}: {info['window']}, {info['train_days']} days"
          + (f", left out (ERA5) {info['left_out_era5']}" if mode == "icon" else ""), flush=True)
    return train, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=date.fromisoformat, default=date(2026, 12, 1))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2026, 12, 18))
    parser.add_argument("--slots", nargs="+", default=list(bt.SLOTS))
    parser.add_argument("--rounds", type=int, default=300)
    args, _ = parser.parse_known_args()
    assert args.first - timedelta(days=max(spec.horizon_days for spec in map(bt.get_slot, args.slots))) >= TRAIN_END
    lg.TARGET = "y"
    feature_first = TRAIN_END - timedelta(days=YEAR + 3 + 7)

    config = replace(bt.load_operational_config(bt.REPO), icon_data_root=bt.MODE_OUT / "icon",
                     entsoe_price_cache_dir=bt.DATA / "data" / "market" / "entsoe")
    bt.build_icon_store(bt.MODE_OUT / "icon" / "c5")
    prices = bt.load_prices(config)
    OUT.mkdir(parents=True, exist_ok=True)
    frames, log = [], {}
    for slot in args.slots:
        spec = bt.get_slot(slot)
        h = spec.horizon_days
        print(f"\n{slot}", flush=True)
        rows, report, _ = lg.build_rows(config, spec, prices, feature_first, args.last, delta_weather=True)
        lg.FEATURES = [c for c in rows.columns if c not in ("date", "y", "y_change", "level")]
        test = rows[(rows["date"] >= args.first) & (rows["date"] <= args.last)].copy()
        assert test[[f for f in lg.FEATURES if not f.startswith("price_d1_")]].notna().all().all(), "test inputs missing"
        era5_days = {d for d, r in report.items() if r["sources"].get("ERA5", 0) or r["missing"]}
        log[slot] = {}
        for mode in ("icon", "year"):
            train, info = training_days(rows, h, mode, era5_days)
            sources = Counter()
            for d in train["date"].unique():
                sources.update(report[d]["sources"])
            info["weather_values_by_source"] = dict(sources)
            print(f"    weather values by source {dict(sources)}", flush=True)
            test[f"lgb_{mode}"] = lg.fit_fixed(train, test, args.rounds)
            log[slot][mode] = info

        ref = lg.reference_forecasts(slot)
        test = test.rename(columns={"date": "target"})
        test["target"] = pd.to_datetime(test["target"])
        merged = ref.merge(test[["target", "mtu", "y", *MODELS]], on=["target", "mtu"], how="inner")
        assert np.allclose(merged["y"], merged["actual"]), "actual prices differ"
        merged["slot"] = slot
        frames.append(merged.drop(columns="y"))

    result = pd.concat(frames, ignore_index=True)
    result.to_csv(OUT / "forecasts.csv", index=False)
    (OUT / "run.json").write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
    models = [*MODELS, "lstm_median_level", "chronos2", "persistence"]
    pd.set_option("display.width", 250)
    for slot, part in result.groupby("slot"):
        daily = part.groupby("target").apply(lambda d: pd.Series(
            {"actual": d["actual"].mean(), **{m: np.sqrt(np.mean((d[m] - d["actual"]) ** 2)) for m in models}}))
        daily.index = daily.index.strftime("%m-%d")
        print(f"\n=== {slot}: RMSE per day (EUR/MWh)")
        print(daily.to_string(float_format=lambda v: f"{v:.1f}"))
        for label, sel in (("all days", part),
                           ("without 12-03/12-04", part[~part.target.isin(pd.to_datetime(["2026-12-03", "2026-12-04"]))]),
                           ("12-10..12-18", part[part.target >= "2026-12-10"])):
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
