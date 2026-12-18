"""Two LightGBM change models for the D-2 / D-3 12:00 slots and their 50/50 ensemble.

Both models predict the change price(D, mtu) - daily mean price of D-h and add
the D-h level back. Inputs: the LSTM inputs without the 7-day average, with
both the absolute weather of D and the weather change D vs D-h (daily mean
wind / radiation per cluster, wind per MTU). 300 trees, mean of 5 seeds.

A  pretrained: fitted once on the delivery days 2025-12-01 .. 2026-11-30, no
   day left out. The training end is capped at D-h, so the first December
   days use only prices known at D-h 12:00.
B  rolling: refitted for every target day on the 180 days ending at D-h,
   without the extreme days (mean > 1.5 x median of the 28 days before) and
   without the days whose D-h was extreme.
ensemble: 0.5 A + 0.5 B.

Post-spike fallback: when D-h itself was extreme, the change target starts
from a spike level and the change models fail (+200..+290 EUR/MWh). On those
days each model uses its price-target twin instead (same training days and
features, target = price; B's twin drops only the extreme days). Both the raw
change models and the versions with fallback are reported.

    forecast/Scripts/python.exe research/lstm_d2_d3/ensemble_d2_d3.py --weather icon-eu \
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
OUT = HERE / "out" / "ensemble_change"
A_FIRST, A_LAST = date(2025, 12, 1), date(2026, 11, 30)
MODELS = ["model_a", "model_b", "ensemble", "price_a", "price_b", "model_a_fb", "model_b_fb", "ensemble_fb"]


def pretrained_forecast(rows: pd.DataFrame, test: pd.DataFrame, h: int, rounds: int) -> tuple[np.ndarray, dict]:
    """Model A: one fit on A_FIRST .. min(A_LAST, D-h); one fit per distinct end."""
    out = pd.Series(np.nan, index=test.index)
    ends: dict[date, list[date]] = {}
    for target in sorted(test["date"].unique()):
        ends.setdefault(min(A_LAST, target - timedelta(days=h)), []).append(target)
    fits = {}
    for last, targets in ends.items():
        train = rows[(rows["date"] >= A_FIRST) & (rows["date"] <= last)].dropna(subset=["y"])
        assert train["date"].max() <= last and train["date"].min() == A_FIRST
        mask = test["date"].isin(targets)
        out[mask] = lg.fit_fixed(train, test[mask], rounds)
        fits[f"{A_FIRST} .. {last}"] = {"train_days": int(train["date"].nunique()), "targets": [str(t) for t in targets]}
        print(f"  A: trained on {A_FIRST} .. {last} ({train['date'].nunique()} days) for {[str(t) for t in targets]}",
              flush=True)
    return out.to_numpy(), fits


def summary(result: pd.DataFrame, models: list[str]) -> None:
    pd.set_option("display.width", 250)
    for slot, part in result.groupby("slot"):
        daily = part.groupby("target").apply(lambda d: pd.Series(
            {"actual": d["actual"].mean(), "D-h extreme": bool(d["dh_extreme"].iloc[0]),
             **{m: np.sqrt(np.mean((d[m] - d["actual"]) ** 2)) for m in models}}))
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=date.fromisoformat, default=date(2026, 12, 1))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2026, 12, 18))
    parser.add_argument("--slots", nargs="+", default=list(bt.SLOTS))
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--window", type=int, default=180)
    parser.add_argument("--extreme-factor", type=float, default=1.5)
    args, _ = parser.parse_known_args()
    lg.TARGET = "y_change"
    # 7 extra days so that D-h exists for the first training day (weather changes)
    feature_first = min(A_FIRST, args.first - timedelta(days=args.window + 3)) - timedelta(days=7)

    config = replace(bt.load_operational_config(bt.REPO), icon_data_root=bt.MODE_OUT / "icon",
                     entsoe_price_cache_dir=bt.DATA / "data" / "market" / "entsoe")
    bt.build_icon_store(bt.MODE_OUT / "icon" / "c5")
    prices = bt.load_prices(config)
    OUT.mkdir(parents=True, exist_ok=True)
    frames, log = [], {}
    for slot in args.slots:
        spec = bt.get_slot(slot)
        h = spec.horizon_days
        rows, report, daily = lg.build_rows(config, spec, prices, feature_first, args.last, delta_weather=True)
        lg.FEATURES = [c for c in rows.columns if c not in ("date", "y", "y_change", "level")]
        print("features:", len(lg.FEATURES), flush=True)
        test = rows[(rows["date"] >= args.first) & (rows["date"] <= args.last)].copy()
        assert test[[f for f in lg.FEATURES if not f.startswith("price_d1_")]].notna().all().all(), "test inputs missing"
        extreme = lg.extreme_days(daily, args.extreme_factor)

        print(f"\n{slot}: change target", flush=True)
        lg.TARGET = "y_change"
        test["model_a"], fits_a = pretrained_forecast(rows, test, h, args.rounds)
        test["model_b"], windows_b = lg.rolling_forecast(rows, test, h, args.rounds, args.window,
                                                         extreme, "drop", drop_after=True)
        test["model_a"] += test["level"]
        test["model_b"] += test["level"]
        print(f"{slot}: price target (fallback)", flush=True)
        lg.TARGET = "y"
        test["price_a"], _ = pretrained_forecast(rows, test, h, args.rounds)
        test["price_b"], _ = lg.rolling_forecast(rows, test, h, args.rounds, args.window, extreme, "drop")
        test["dh_extreme"] = [bool(extreme.get(d - timedelta(days=h), False)) for d in test["date"]]
        test["ensemble"] = 0.5 * test["model_a"] + 0.5 * test["model_b"]
        for m in ("a", "b"):
            test[f"model_{m}_fb"] = np.where(test["dh_extreme"], test[f"price_{m}"], test[f"model_{m}"])
        test["ensemble_fb"] = 0.5 * test["model_a_fb"] + 0.5 * test["model_b_fb"]

        ref = lg.reference_forecasts(slot)
        test = test.rename(columns={"date": "target"})
        test["target"] = pd.to_datetime(test["target"])
        merged = ref.merge(test[["target", "mtu", "y", "dh_extreme", *MODELS]],
                           on=["target", "mtu"], how="inner")
        assert np.allclose(merged["y"], merged["actual"]), "actual prices differ"
        merged["slot"] = slot
        frames.append(merged.drop(columns="y"))

        a_days = [d for d in report if A_FIRST <= d <= A_LAST]
        sources = Counter()
        for d in a_days:
            sources.update(report[d]["sources"])
        missing = {str(d): report[d]["missing"] for d in a_days if report[d]["missing"]}
        log[slot] = {"model_a_fits": fits_a, "model_b_windows": windows_b,
                     "model_a_weather_values_by_source": dict(sources), "model_a_days_with_missing_weather": missing}
        print(f"{slot}: model A training weather values by source {dict(sources)}; "
              f"days with missing values {len(missing)}", flush=True)

    result = pd.concat(frames, ignore_index=True)
    result.to_csv(OUT / "forecasts.csv", index=False)
    (OUT / "run.json").write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
    summary(result, [*MODELS, "lstm_median_level", "chronos2", "persistence"])


if __name__ == "__main__":
    main()
