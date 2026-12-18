"""Backtest of the fast LEAR (C = 1, 5, 12) against Chronos-2 at D-1 11:00.

Per cluster count two rolling runs over the same days:

* ``ref``  daily 5-fold LassoLarsCV (the operational LEAR, D = 56)
* ``fast`` CV only every 7 days; in between LassoLars with the median CV
  alpha of the last 14 days per MTU. Its alpha pool is seeded with the
  14 warm-up days of ``ref`` (as the stored coef_records would be).

Chronos-2 = ``results/chronos2/finetuned_full`` (the deployed 11:00 model,
median). Ensemble = 0.7 x Chronos + 0.3 x LEAR (point).

    ..\\..\\forecast\\Scripts\\python.exe backtest.py              # run + evaluate
    ..\\..\\forecast\\Scripts\\python.exe backtest.py --evaluate   # evaluate only
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from data import OUT, REPO, TZ, design
from lear_fast import FastLearConfig, rolling_forecast

sys.path.insert(0, str(REPO))
from evaluation.evaluation_core import GW  # noqa: E402

CLUSTERS = (1, 5, 12)
WARMUP_START = "2026-09-17"
EVAL_START, EVAL_END = "2026-10-01", "2026-12-07"
CHRONOS = REPO / "results" / "chronos2" / "finetuned_full" / "forecast.csv"
W_CHRONOS = 0.7


def run(clusters: int) -> None:
    X, Y = design(clusters)
    days = pd.date_range(WARMUP_START, EVAL_END, freq="D", tz=TZ)
    days = days[days.isin(X.index)]
    warm = days[days < pd.Timestamp(EVAL_START, tz=TZ)]
    test = days[days >= pd.Timestamp(EVAL_START, tz=TZ)]

    for name, cfg in (("ref", FastLearConfig(cv_every=1)), ("fast", FastLearConfig(cv_every=7))):
        target = OUT / f"lear_c{clusters}_{name}"
        if (target / "forecast.csv").exists():
            print(f"skip {target.name} (exists)")
            continue
        target.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if name == "ref":
            fc, al, rt = rolling_forecast(X, Y, days, cfg, label=f"C{clusters} ref ")
        else:
            seed = pd.read_csv(OUT / f"lear_c{clusters}_ref" / "alphas.csv", parse_dates=["forecast_day"])
            seed["forecast_day"] = pd.to_datetime(seed["forecast_day"], utc=True).dt.tz_convert(TZ)
            seed = seed.loc[seed["forecast_day"].isin(warm)]
            fc, al, rt = rolling_forecast(X, Y, test, cfg, alpha_history=seed, label=f"C{clusters} fast")
        fc.to_csv(target / "forecast.csv")
        al.to_csv(target / "alphas.csv", index=False)
        rt.to_csv(target / "runtime.csv", index=False)
        print(f"{target.name}: {time.perf_counter() - t0:.0f}s, X {X.shape}")


# ---------------------------------------------------------------- evaluate
def _read(path) -> pd.Series:
    f = pd.read_csv(path, parse_dates=["delivery_date"]).set_index(["delivery_date", "mtu"])
    return f


def evaluate() -> None:
    ch = _read(CHRONOS)
    frame = pd.DataFrame({"chronos2": ch["y_pred"]})
    runtime_rows = []
    for c in CLUSTERS:
        for name in ("ref", "fast"):
            path = OUT / f"lear_c{c}_{name}" / "forecast.csv"
            if not path.exists():
                continue
            f = _read(path)
            frame[f"lear_c{c}_{name}"] = f["y_pred"]
            frame["y_true"] = frame.get("y_true", pd.Series(dtype=float)).combine_first(f["y_true"])
            rt = pd.read_csv(OUT / f"lear_c{c}_{name}" / "runtime.csv", parse_dates=["day"])
            rt = rt.loc[rt["day"] >= EVAL_START]
            runtime_rows.append({
                "model": f"lear_c{c}_{name}", "s/day mean": rt["seconds"].mean(),
                "s/day CV days": rt.loc[rt["cv"], "seconds"].mean(),
                "s/day fixed days": rt.loc[~rt["cv"], "seconds"].mean() if (~rt["cv"]).any() else np.nan,
                "CV days": int(rt["cv"].sum()), "days": len(rt),
            })
    lear_cols = [c for c in frame.columns if c.startswith("lear_")]
    for col in lear_cols:
        frame[f"ens70_{col}"] = W_CHRONOS * frame["chronos2"] + (1 - W_CHRONOS) * frame[col]

    frame = frame.dropna()  # common days of every model
    days = frame.index.get_level_values(0).unique()
    full = frame.groupby(level=0).size()
    frame = frame.loc[full[full == 96].index]
    days = frame.index.get_level_values(0).unique()

    rows = []
    err_all = {}
    for col in [c for c in frame.columns if c != "y_true"]:
        e = frame[col] - frame["y_true"]
        err_all[col] = e
        rows.append({
            "model": col, "RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(e.abs().mean()),
            "Bias": float(e.mean()),
            "RMSE Oct": float(np.sqrt((e[e.index.get_level_values(0).month == 10] ** 2).mean())),
            "RMSE Nov-Dec": float(np.sqrt((e[e.index.get_level_values(0).month >= 11] ** 2).mean())),
            "RMSE w/o 3.12.": float(np.sqrt((e[e.index.get_level_values(0) != pd.Timestamp("2026-12-03")] ** 2).mean())),
        })
    table = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

    # Giacomini-White (squared loss): p < 0.05 -> row model significantly better than Chronos-2
    y = frame["y_true"].to_numpy().reshape(-1, 96)
    ch_ = frame["chronos2"].to_numpy().reshape(-1, 96)
    gw = {}
    for col in table["model"]:
        if col == "chronos2":
            continue
        p = frame[col].to_numpy().reshape(-1, 96)
        gw[col] = (float(GW(y, p, ch_, norm=2)), float(GW(y, ch_, p, norm=2)))
    table["GW p (better than Chronos)"] = table["model"].map(lambda m: gw.get(m, (np.nan,))[0])
    table["GW p (worse than Chronos)"] = table["model"].map(lambda m: gw.get(m, (np.nan, np.nan))[1])

    # fast vs ref: accuracy cost of the reused alpha
    cost = []
    for c in CLUSTERS:
        a, b = f"lear_c{c}_fast", f"lear_c{c}_ref"
        if a in frame and b in frame:
            cost.append({"C": c, "RMSE ref": np.sqrt(((frame[b] - frame.y_true) ** 2).mean()),
                         "RMSE fast": np.sqrt(((frame[a] - frame.y_true) ** 2).mean()),
                         "mean |fast-ref|": (frame[a] - frame[b]).abs().mean(),
                         "corr fast/ref": np.corrcoef(frame[a], frame[b])[0, 1]})
    runtime = pd.DataFrame(runtime_rows)
    if len(runtime):
        ref = runtime.set_index("model")["s/day mean"]
        runtime["speed-up vs ref"] = runtime["model"].map(
            lambda m: ref.get(m.replace("_fast", "_ref"), np.nan) / ref.get(m, np.nan) if m.endswith("_fast") else np.nan)

    pd.set_option("display.width", 200)
    print(f"\nCommon days: {len(days)} ({days.min().date()} .. {days.max().date()}), "
          f"missing in window: {sorted(set(pd.date_range(EVAL_START, days.max())) - set(days))}")
    print("\n" + table.round(3).to_string(index=False))
    if cost:
        print("\n" + pd.DataFrame(cost).round(3).to_string(index=False))
    if len(runtime):
        print("\n" + runtime.round(2).to_string(index=False))
    table.to_csv(OUT / "metrics.csv", index=False)
    runtime.to_csv(OUT / "runtime_summary.csv", index=False)
    frame.to_csv(OUT / "all_forecasts.csv")

    # ensemble weight sweep (for information only: chosen ex post)
    sweep = []
    for col in lear_cols:
        for w in np.round(np.arange(0, 1.01, 0.1), 1):
            e = w * frame["chronos2"] + (1 - w) * frame[col] - frame["y_true"]
            sweep.append({"lear": col, "w_chronos": w, "RMSE": float(np.sqrt((e ** 2).mean()))})
    sweep = pd.DataFrame(sweep).pivot(index="w_chronos", columns="lear", values="RMSE")
    sweep.to_csv(OUT / "weight_sweep.csv")
    print("\nRMSE by Chronos weight (ex post, information only):\n" + sweep.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--clusters", type=int, nargs="*", default=list(CLUSTERS))
    args = parser.parse_args()
    if not args.evaluate:
        for c in args.clusters:
            run(c)
    evaluate()
