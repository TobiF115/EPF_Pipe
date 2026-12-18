"""Walk-forward December backtest of the D-2/D-3 12:00 slots (LSTM ensemble vs Chronos-2).

    forecast\\Scripts\\python.exe research/lstm_d2_d3/backtest.py --pretrain --chronos
    forecast\\Scripts\\python.exe research/lstm_d2_d3/backtest.py --first 2026-12-01 --last 2026-12-09
    # with the VM's weather and prices (archive unpacked to vm_data/, see README)
    forecast\\Scripts\\python.exe research/lstm_d2_d3/backtest.py --weather icon-eu \\
        --data research/lstm_d2_d3/vm_data --pretrain --chronos [--level median]

Everything runs through the operational code: ``execute_slot_pretrain`` (ERA5
pretraining), the members' ``advance_state``/``forecast_state`` (daily
updates, median bias correction), ``slot_weather`` and ``build_slot_matrices``.
Models live in ``out/models`` (``LSTM_CL_DIR``), so the operational models in
``results/operational`` are not touched.

Leakage: for target D of a slot with horizon h, the price series is cut after
delivery day D-h before the matrices are built, and an audit checks that the
price-lag roles of the target row equal the raw prices of D-h, D-h-1, D-7 and
that the seven-day mean covers D-h-6 .. D-h.

Weather (``--weather``):

* ``icon-eu`` (as live): the VM stores the ICON-EU run every D-2/D-3 slot used
  (``data/icon_eu/lead_d{h}/c5``). The LSTMs take the weather exactly as
  ``slot_weather`` does live (ICON-EU 06Z of D-h, then ICON-D2 06/09Z of D-1,
  then ERA5), Chronos-2 the live ICON-D2/ICON-EU stores with the real
  publication times. Target days without stored ICON-EU are skipped.
* ``proxy`` (default; for machines without ICON-EU history, DWD keeps runs
  only ~24 h): the target day uses ICON-D2 06Z of D-1 instead of ICON-EU of
  D-h, for the LSTMs and Chronos-2 alike (slightly better weather than live).

``--data DIR`` reads ``DIR/data/icon/c5``, ``DIR/data/icon_eu`` and
``DIR/data/market/entsoe/prices_da.csv`` (e.g. the unpacked VM archive)
instead of this repository's files. The ICON-D2 history is completed in
memory with delivery days only ``upstream/main`` has (no tracked file changes).
Days without actual prices or without target-day weather are skipped; all
models are scored on the same days.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
# Price-level feature (``average_da_price_last_7d``) of the seven known days
# D-h-6 .. D-h: "mean" (operational) or "median" of the seven daily means.
# Read before the pipeline import, because the model directory depends on it.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--level", choices=("mean", "median"), default="mean")
_pre.add_argument("--weather", choices=("proxy", "icon-eu"), default="proxy")
_pre.add_argument("--data", type=Path, default=REPO)
_pre.add_argument("--bias", choices=("median", "mean", "off"), default="median")
_pre.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
_known = _pre.parse_known_args()[0]
LEVEL, WEATHER, DATA, BIAS = _known.level, _known.weather, _known.data.resolve(), _known.bias
BASE_OUT = _known.out.resolve()
MODE_OUT = BASE_OUT if WEATHER == "proxy" else BASE_OUT / "icon_eu"
MODEL_OUT = MODE_OUT if LEVEL == "mean" else MODE_OUT / f"level_{LEVEL}"
# the bias correction does not change the models: same checkpoints, own results
OUT = MODEL_OUT if BIAS == "median" else MODEL_OUT / f"bias_{BIAS}"
ICON_EU_ROOT = DATA / "data" / "icon_eu"
sys.path.insert(0, str(REPO))
os.environ["LSTM_CL_DIR"] = str(MODEL_OUT / "models")
# proxy: hide ICON-EU so every day falls back to ICON-D2 of D-1
os.environ["ICON_EU_DATA_ROOT"] = str(ICON_EU_ROOT if WEATHER == "icon-eu" else OUT / "no_icon_eu")

from pipeline.dwd_history import FORECAST_FIELDS, read_history_tables, update_history  # noqa: E402
from pipeline.lstm_custom_loss.common import CustomLossLSTMConfig  # noqa: E402
from pipeline.lstm_custom_loss.slots import get_slot, slot_members  # noqa: E402
from pipeline.lstm_custom_loss.slots.features import build_slot_matrices as _build_slot_matrices  # noqa: E402
from pipeline.lstm_custom_loss.slots.features import price_lags  # noqa: E402
from pipeline.mlp.LSTM_exaa_enriched import SEVEN_DAY_AVERAGE_PRICE_COLUMN  # noqa: E402
from pipeline.operational import slot_runner  # noqa: E402
from pipeline.lear.lear_model import build_daily_mtu_matrix  # noqa: E402
from pipeline.operational.config import load_operational_config  # noqa: E402
from pipeline.lstm_custom_loss.slots.spec import ICON_D2_READY_AFTER, ICON_EU_READY_AFTER  # noqa: E402
from pipeline.operational.slot_runner import (  # noqa: E402
    ICON_D2_HISTORY_RUNS,
    ICON_EU_HISTORY_RUNS,
    execute_slot_pretrain,
    member_store,
    slot_weather,
)

TZ = "Europe/Berlin"


def seven_day_level(prices: pd.DataFrame, index: pd.DatetimeIndex, horizon_days: int) -> pd.Series:
    """Median of the daily mean prices of D-h-6 .. D-h (as build_price_block, median instead of mean)."""
    daily = build_daily_mtu_matrix(prices["price_da"].sort_index(), "price_da")
    if daily.index.tz != index.tz:
        daily.index = daily.index.tz_convert(index.tz)
    daily = daily.reindex(pd.date_range(min(daily.index.min(), index.min()),
                                        max(daily.index.max(), index.max()), freq="D"))
    values = daily.to_numpy(dtype=float)
    means = pd.Series(np.where(np.isfinite(values).all(axis=1), values.mean(axis=1), np.nan), index=daily.index)
    return means.rolling(window=7, min_periods=7).median().shift(horizon_days).reindex(index)


def build_slot_matrices(spec, **kwargs):
    """Operational slot matrices; with ``--level median`` the 7-day level is the median."""
    X, Y = _build_slot_matrices(spec, **kwargs)
    if LEVEL == "median":
        X[SEVEN_DAY_AVERAGE_PRICE_COLUMN] = seven_day_level(kwargs["prices"], X.index, spec.horizon_days).to_numpy()
    return X, Y


slot_runner.build_slot_matrices = build_slot_matrices  # pretraining uses the same feature
SLOTS = ("d2_1200", "d3_1200")
CHRONOS_PY = REPO / "research" / "chronos2" / ".venv" / "Scripts" / "python.exe"
CHRONOS_CONTEXT = 2048  # operational inference context (15-min steps)


# ---------------------------------------------------------------- data
def load_prices(config) -> pd.DataFrame:
    """The ENTSO-E price cache as stored (no download)."""
    frame = pd.read_csv(config.entsoe_price_cache_dir / "prices_da.csv", index_col=0)
    frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(TZ)
    frame.index.name = "timestamp"
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame[["price_da"]].astype(float)


def _git_show(spec: str) -> bytes | None:
    try:
        return subprocess.run(["git", "show", spec], cwd=REPO, check=True, capture_output=True).stdout
    except subprocess.CalledProcessError:
        return None


def build_icon_store(target: Path) -> list[str]:
    """ICON-D2 C5 history of ``--data`` plus delivery days only upstream/main has."""
    local = read_history_tables(DATA / "data" / "icon" / "c5")
    target.mkdir(parents=True, exist_ok=True)
    update_history(target, local, timezone=TZ)
    extra = {}
    for field in FORECAST_FIELDS:
        raw = _git_show(f"upstream/main:data/icon/c5/{field}.parquet")
        frame = pd.read_parquet(io.BytesIO(raw)) if raw else local[field].iloc[:0]
        frame["delivery_date"] = frame["delivery_date"].astype(str)
        frame["run_hour"] = frame["run_hour"].astype(str).str.zfill(2)
        have = set(zip(local[field]["delivery_date"].astype(str), local[field]["run_hour"].astype(str).str.zfill(2)))
        extra[field] = frame[[k not in have for k in zip(frame["delivery_date"], frame["run_hour"])]]
    added = sorted(set(extra["u10"]["delivery_date"]))
    if added:
        update_history(target, extra, timezone=TZ)
    return added


def daily_prices(prices: pd.DataFrame) -> pd.DataFrame:
    matrix = build_daily_mtu_matrix(prices["price_da"].sort_index(), "price_da")
    matrix.index = [pd.Timestamp(i).date() for i in matrix.index]
    return matrix


# ---------------------------------------------------------------- audit
def audit_row(X: pd.DataFrame, daily: pd.DataFrame, target: date, h: int) -> dict:
    """Check the price-lag roles of the target row against the raw prices."""
    row = X.loc[[i for i in X.index if pd.Timestamp(i).date() == target]].iloc[0]
    checks = {}
    for role, lag in price_lags(h).items():
        values = row[[f"{role}_mtu_{m:02d}" for m in range(96)]].to_numpy(dtype=float)
        expected = daily.loc[target - timedelta(days=lag)].to_numpy(dtype=float)
        assert np.allclose(values, expected), f"{target}: {role} != prices of D-{lag}"
        checks[role] = str(target - timedelta(days=lag))
    days = [target - timedelta(days=k) for k in range(h, h + 7)]
    level = (np.median if LEVEL == "median" else np.mean)([daily.loc[d].mean() for d in days])
    assert np.isclose(row["average_da_price_last_7d"], float(level)), f"{target}: 7-day {LEVEL} window wrong"
    checks["average_da_price_last_7d"] = f"{min(days)} .. {max(days)}"
    return checks


# ---------------------------------------------------------------- LSTM
def lstm_forecasts(config, slot: str, prices: pd.DataFrame, targets: list[date], log: list) -> pd.DataFrame:
    spec = get_slot(slot)
    h = spec.horizon_days
    cl = CustomLossLSTMConfig.from_env()
    if BIAS != "off":
        cl = replace(cl, bias_statistic=BIAS)
    members = slot_members(slot)
    stores = {name: member_store(config, module) for name, module in members}
    daily = daily_prices(prices)
    rows = []
    for target in targets:
        last_known = target - timedelta(days=h)
        cut = prices[prices.index < pd.Timestamp(last_known + timedelta(days=1), tz=TZ)]
        first_day = min(m.first_required_feature_day(stores[n], target, cl) for n, m in members)
        if WEATHER == "icon-eu":
            # exactly as live: ICON-EU 06Z of D-h, then ICON-D2 06/09Z of D-1, then ERA5
            weather, sources = slot_weather(config, spec, first_day, target, preferred_run="06")
            required = "ICON-EU"
        else:
            # proxy: every day (target included) takes the first ICON-D2 run of
            # D-1 among 06/09/03/00 UTC, then ERA5
            weather, sources = slot_weather(
                config, replace(spec, weather_model="icon-d2"), first_day, target, preferred_run="06"
            )
            required = "ICON-D2"
        if not str(sources.get(target, "missing")).startswith(required):
            print(f"{slot} {target}: SKIPPED, target-day weather {sources.get(target, 'missing')} "
                  f"(needs {required})", flush=True)
            log.append({"slot": slot, "target": str(target), "skipped": f"no {required} weather"})
            continue
        X, Y = build_slot_matrices(
            spec, prices=cut, exaa=None, load=None, weather=weather,
            first_feature_date=first_day, target_date=target, timezone=TZ,
        )
        checks = audit_row(X, daily, target, h)
        meta = {first_day + timedelta(days=k): {"weather_source": sources.get(first_day + timedelta(days=k), "missing")}
                for k in range((target - first_day).days)}
        preds = {}
        for name, module in members:
            state, _ = module.advance_state(stores[name], X, Y, target, cl, day_metadata=meta)
            assert state.covers_through <= last_known
            # off: no known days in Y -> no residuals -> plain c + s * sinh(yhat)
            Y_bias = Y.iloc[0:0] if BIAS == "off" else Y
            forecast, info = module.forecast_state(state, X, Y_bias, target, cl)
            assert BIAS != "off" or info["bias_correction_days"] == 0
            preds[name] = forecast["y_pred"].to_numpy(dtype=float)
        log.append({"slot": slot, "target": str(target), "last_known_prices": str(last_known),
                    "target_weather": sources.get(target), "lags": checks,
                    "bias_correction_days": info["bias_correction_days"]})
        print(f"{slot} {target}: weather {sources.get(target)}, lags {checks}", flush=True)
        for mtu in range(96):
            rows.append({"slot": slot, "target": target, "mtu": mtu,
                         **{f"lstm_{n}": preds[n][mtu] for n in preds}})
    frame = pd.DataFrame(rows, columns=["slot", "target", "mtu", *[f"lstm_{n}" for n, _ in members]])
    frame["lstm_ensemble"] = frame[[f"lstm_{n}" for n, _ in members]].mean(axis=1)
    return frame


# ---------------------------------------------------------------- Chronos-2
def chronos_forecast(config, slot: str, target: date, icon_dir: Path) -> np.ndarray:
    """Chronos-2 point forecast of one target day; NaN if its inputs are missing."""
    spec = get_slot(slot)
    forecast_time = datetime.combine(spec.issue_day(target), time(11, 30), ZoneInfo(TZ))
    cache = "chronos" if CHRONOS_CONTEXT == 2048 else f"chronos_ctx{CHRONOS_CONTEXT}"
    out = MODE_OUT / cache / f"{slot}_{target}.csv"
    if not out.is_file():
        command = [
            str(CHRONOS_PY), "-m", "pipeline.chronos2.infer",
            "--model-dir", str(REPO / "results/operational/chronos2" / slot / "model"),
            "--covariates", "weather_calendar", "--horizon-days", str(spec.horizon_days),
            "--target-date", str(target), "--forecast-time", forecast_time.isoformat(),
            "--price-csv", str(config.entsoe_price_cache_dir / "prices_da.csv"),
            "--icon-dir", str(icon_dir), "--runs", *ICON_D2_HISTORY_RUNS,
            "--era5-dir", str(REPO / "data/era5_icon/c5"), "--output", str(out),
            "--context-steps", str(CHRONOS_CONTEXT),
        ]
        if WEATHER == "icon-eu":
            # as live (slot_runner._with_chronos): ICON-D2 where a run was published
            # at the forecast time, otherwise the ICON-EU stores lead_d1 .. lead_dh
            stores = [ICON_EU_ROOT / f"lead_d{k}" / "c5" for k in range(1, spec.horizon_days + 1)]
            command += [
                "--icon-ready-minutes", f"{ICON_D2_READY_AFTER.total_seconds() / 60:g}",
                "--icon-eu-dir", *[str(d) for d in stores if (d / "u10.parquet").is_file()],
                "--icon-eu-runs", *ICON_EU_HISTORY_RUNS,
                "--icon-eu-ready-minutes", f"{ICON_EU_READY_AFTER.total_seconds() / 60:g}",
            ]
        else:
            # ICON-D2 06Z of D-1 stands in for ICON-EU of D-h: runs count as
            # published 48 h before their start. Prices keep the real
            # publication rule and leakage check.
            command += ["--icon-ready-minutes", str(-48 * 60)]
        out.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(command, cwd=REPO, capture_output=True, text=True,
                              encoding="utf-8", errors="replace",
                              env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        if done.returncode:
            print(f"Chronos-2 {slot} {target}: SKIPPED, {done.stderr.strip().splitlines()[-1]}", flush=True)
            return np.full(96, np.nan)
    frame = pd.read_csv(out)
    return frame["y_pred"].to_numpy(dtype=float)


# ---------------------------------------------------------------- metrics
def metrics(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    out = []
    for (slot, target), day in frame.groupby(["slot", "target"]):
        row = {"slot": slot, "target": target, "actual_mean": day["actual"].mean()}
        for m in models:
            err = day[m] - day["actual"]
            row[f"{m}_rmse"] = float(np.sqrt(np.mean(err**2)))
            row[f"{m}_mae"] = float(np.mean(np.abs(err)))
            row[f"{m}_bias"] = float(np.mean(err))
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", type=date.fromisoformat, default=date(2026, 12, 1))
    parser.add_argument("--last", type=date.fromisoformat,
                        help="default: last day with complete actual prices")
    parser.add_argument("--slots", nargs="+", default=list(SLOTS))
    parser.add_argument("--pretrain", action="store_true", help="pretrain fresh models first")
    parser.add_argument("--chronos", action="store_true", help="also run Chronos-2 (chronos venv)")
    parser.add_argument("--level", choices=("mean", "median"), default="mean",
                        help="7-day price level feature (outputs in .../level_median for median)")
    parser.add_argument("--weather", choices=("proxy", "icon-eu"), default="proxy",
                        help="target-day weather: ICON-D2 of D-1 (proxy) or the stored ICON-EU (as live)")
    parser.add_argument("--data", type=Path, default=REPO,
                        help="directory with data/icon/c5, data/icon_eu, data/market/entsoe (e.g. VM archive)")
    parser.add_argument("--bias", choices=("median", "mean", "off"), default="median",
                        help="LSTM bias correction (outputs in .../bias_<x> unless median)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out",
                        help="output root instead of research/lstm_d2_d3/out (models, forecasts, metrics)")
    args = parser.parse_args()

    icon_root = MODE_OUT / "icon"
    added = build_icon_store(icon_root / "c5")
    print(f"Data: {DATA}; weather mode {WEATHER}; bias correction {BIAS}; ICON-D2 C5 + upstream days {added}", flush=True)
    config = replace(
        load_operational_config(REPO), icon_data_root=icon_root,
        entsoe_price_cache_dir=DATA / "data" / "market" / "entsoe",
    )
    prices = load_prices(config)
    daily = daily_prices(prices)
    complete = [d for d in daily.index if np.isfinite(daily.loc[d].to_numpy(dtype=float)).all()]
    last = args.last or max(complete)
    targets = [d for d in (args.first + timedelta(days=k) for k in range((last - args.first).days + 1))
               if d in complete]
    print(f"Targets with actual prices: {targets[0]} .. {targets[-1]} ({len(targets)} days)", flush=True)

    frames, log = [], []
    for slot in args.slots:
        spec = get_slot(slot)
        if args.pretrain:
            for _, module in slot_members(slot):
                store = member_store(config, module)
                for p in (store.root / "checkpoints").glob("covers_*"):
                    p.unlink()
            execute_slot_pretrain(config, spec)
        frame = lstm_forecasts(config, slot, prices, targets, log)
        if frame.empty:
            print(f"{slot}: no target day with the required weather", flush=True)
            continue
        days = list(dict.fromkeys(frame["target"]))
        frame["actual"] = [daily.loc[t].iloc[m] for t, m in zip(frame["target"], frame["mtu"])]
        frame["persistence"] = [daily.loc[t - timedelta(days=spec.horizon_days)].iloc[m]
                                for t, m in zip(frame["target"], frame["mtu"])]
        if args.chronos:
            frame["chronos2"] = np.concatenate([chronos_forecast(config, slot, t, icon_root / "c5") for t in days])
            frame["blend_50_50"] = 0.5 * frame["lstm_ensemble"] + 0.5 * frame["chronos2"]
        frames.append(frame)

    forecasts = pd.concat(frames, ignore_index=True)
    # score every model on the same days (drop days a model could not forecast)
    incomplete = forecasts[forecasts.isna().any(axis=1)][["slot", "target"]].drop_duplicates()
    if len(incomplete):
        print("Dropped (a model had no forecast): " + ", ".join(f"{s} {t}" for s, t in incomplete.to_numpy()))
        keys = set(map(tuple, incomplete.to_numpy()))
        forecasts = forecasts[[k not in keys for k in zip(forecasts["slot"], forecasts["target"])]]
    OUT.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(OUT / "forecasts.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(log, indent=2, default=str) + "\n", encoding="utf-8")
    models = [c for c in forecasts.columns if c.startswith(("lstm_", "chronos2", "blend", "persistence"))]
    table = metrics(forecasts, models)
    table.to_csv(OUT / "metrics_daily.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.1f}".format):
        for slot, part in table.groupby("slot"):
            print(f"\n=== {slot}: RMSE per day (EUR/MWh)")
            print(part[["target", "actual_mean", *[f"{m}_rmse" for m in models]]].to_string(index=False))
            sub = forecasts[forecasts["slot"] == slot]
            print("mean of daily RMSE: " + ", ".join(f"{m} {part[f'{m}_rmse'].mean():.1f}" for m in models))
            print("pooled RMSE:        " + ", ".join(
                f"{m} {np.sqrt(np.mean((sub[m] - sub['actual'])**2)):.1f}" for m in models))
            print("mean bias:          " + ", ".join(f"{m} {part[f'{m}_bias'].mean():+.1f}" for m in models))


if __name__ == "__main__":
    main()
