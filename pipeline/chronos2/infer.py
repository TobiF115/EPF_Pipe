"""One Chronos-2 forecast for one delivery day (runs in the Chronos environment).

    <chronos python> -m pipeline.chronos2.infer --model-dir DIR --covariates exaa \
        --target-date 2026-12-04 --forecast-time 2026-12-03T11:20:00+01:00 \
        --price-csv ... --load-csv ... --exaa-csv ... --icon-dir ... --era5-dir ... \
        --runs 09 06 03 00 --output forecast_chronos2.csv

Inputs are read from the pipeline caches (which the slot run has just
updated), so the operational forecast sees exactly what the LSTMs see. Every
value fed to the model must have been published at ``--forecast-time`` (the
time of the run, or the deadline when a past day is recomputed): prices of
day X at X-1 12:45, the load forecast at X-1 10:00, EXAA at X-1 11:15, the
FCR capacity price (``*_fcr`` sets, ``pipeline.fcr``) at X-1 08:30, ICON runs
``--icon-ready-minutes`` after their start, ERA5 (context only) six days
after real time. Weekday and holiday dummies (``weather_calendar``) follow
from the calendar. Writes ``--output`` (``delivery_date, mtu, y_pred, q0.010
... q0.990``, 96 local MTUs) and the same path with ``.json`` (run metadata).

``--horizon-days h`` (D-2/D-3 slots): prices are known through D-h, so the
model forecasts the h days D-h+1 .. D and only D is written. The weather of
those days comes from the ICON-D2 store (``--icon-dir``) where a run was
published in time, otherwise from the ICON-EU stores (``--icon-eu-dir``,
complete ``--icon-eu-ready-minutes`` after the run start).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.chronos2.data import (  # noqa: E402
    CALENDAR,
    WEATHER,
    calendar_covariates,
    combine_weather,
    prefer,
    read_market,
    weather_block,
)
from pipeline.delivery_index import make_delivery_index  # noqa: E402
from pipeline.fcr import FCR_PUBLISHED  # noqa: E402
from pipeline.lear.lear_model import build_daily_mtu_matrix  # noqa: E402

TZ = "Europe/Berlin"
QUANTILE_LEVELS = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                   0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
COVARIATE_SETS = {
    "full": ("load_fc", *WEATHER),
    "exaa": ("load_fc", *WEATHER, "exaa"),
    # D-1 07:00/09:00, D-2/D-3 12:00: no load forecast is published before these deadlines
    "weather_calendar": (*WEATHER, *CALENDAR),
    # D-1 11:00 / 09:00 plus the FCR capacity price of the target day (auction on D-1 08:00)
    "full_fcr": ("load_fc", *WEATHER, "fcr"),
    "weather_calendar_fcr": (*WEATHER, *CALENDAR, "fcr"),
}
# Value of delivery day X is public at X + offset, clock (Europe/Berlin).
PRICE_PUBLISHED = (timedelta(days=-1), (12, 45))
LOAD_PUBLISHED = (timedelta(days=-1), (10, 0))
EXAA_PUBLISHED = (timedelta(days=-1), (11, 15))
ERA5_LATENCY = timedelta(days=6)


def published_at(index: pd.DatetimeIndex, rule) -> pd.DatetimeIndex:
    days = index.tz_convert(TZ).normalize().tz_localize(None) + rule[0]
    return pd.DatetimeIndex(days + pd.Timedelta(hours=rule[1][0], minutes=rule[1][1])).tz_localize(
        TZ, ambiguous="NaT", nonexistent="shift_forward"
    )


def delivery_bounds(day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    return start, end


def build_inputs(args: argparse.Namespace) -> tuple[dict, pd.DatetimeIndex, dict]:
    """Model input for the target day; raises if anything is missing or too new."""
    forecast_time = pd.Timestamp(args.forecast_time)
    if forecast_time.tzinfo is None:
        raise ValueError("--forecast-time needs a UTC offset.")
    covariates = COVARIATE_SETS[args.covariates]
    horizon = args.horizon_days
    if horizon < 1:
        raise ValueError("--horizon-days must be at least 1.")
    start, _ = delivery_bounds(args.target_date - timedelta(days=horizon - 1))
    _, end = delivery_bounds(args.target_date)
    first = start - pd.Timedelta(minutes=15 * args.context_steps)
    grid = pd.date_range(first, end, freq="15min", inclusive="left", name="timestamp")
    context_index, future_index = grid[grid < start], grid[grid >= start]

    frame = pd.DataFrame(index=grid)
    frame["price"] = read_market(args.price_csv, "price_da").reindex(grid)
    if "load_fc" in covariates:
        if args.load_csv is None:
            raise ValueError("--load-csv is required for these covariates.")
        frame["load_fc"] = read_market(args.load_csv, "load_fc").reindex(grid)
    if "exaa" in covariates:
        frame["exaa"] = read_market(args.exaa_csv, "price_exaa").reindex(grid)
    if "fcr" in covariates:
        if args.fcr_csv is None:
            raise ValueError("--fcr-csv is required for these covariates.")
        frame["fcr"] = read_market(args.fcr_csv, "fcr").reindex(grid)
    if any(c in CALENDAR for c in covariates):
        frame = frame.join(calendar_covariates(grid))
    # Only runs published at the forecast time; per delivery day the first of
    # --runs among them (ICON-D2), then the ICON-EU stores in the given order.
    icon = weather_block(
        args.icon_dir, args.runs, published_by=forecast_time,
        ready_after=pd.Timedelta(minutes=args.icon_ready_minutes),
    )
    for directory in args.icon_eu_dir or ():
        if (Path(directory) / "u10.parquet").is_file():
            icon = prefer(icon, weather_block(
                directory, args.icon_eu_runs, published_by=forecast_time,
                ready_after=pd.Timedelta(minutes=args.icon_eu_ready_minutes),
            ))
    era5 = weather_block(args.era5_dir) if args.era5_dir and (Path(args.era5_dir) / "u10.parquet").is_file() else None
    weather = combine_weather(icon, era5, grid)
    frame = frame.join(weather)
    context, future = frame.loc[context_index], frame.loc[future_index]

    # Completeness: the forecast days must be fully known, the context may have
    # gaps (Chronos-2 masks missing values) but must end with a known price.
    days = f"{args.target_date}" if horizon == 1 else f"{future_index[0].tz_convert(TZ).date()} .. {args.target_date}"
    for column in covariates:
        if future[column].isna().any():
            raise ValueError(f"{column} incomplete for {days}.")
    if future["weather_era5"].max() > 0 or future["weather_issue"].isna().any():
        raise ValueError(f"No ICON forecast for {days}.")
    if context["price"].iloc[-96:].isna().any():
        raise ValueError("Prices of the last day before the forecast days are incomplete.")

    # Leakage checks: everything was published at the forecast time.
    known = context["price"].notna()
    assert published_at(context_index[known], PRICE_PUBLISHED).max() <= forecast_time, "price after forecast time"
    for column, rule in (("load_fc", LOAD_PUBLISHED), ("exaa", EXAA_PUBLISHED), ("fcr", FCR_PUBLISHED)):
        if column in covariates:
            used = frame.index[frame[column].notna()]
            assert published_at(used, rule).max() <= forecast_time, f"{column} after forecast time"
    assert frame["weather_ready"].dropna().max() <= forecast_time, "ICON run after forecast time"
    era5_rows = context_index[context["weather_era5"] > 0]
    if len(era5_rows):
        assert era5_rows.max() + ERA5_LATENCY <= forecast_time, "ERA5 value too recent"

    inputs = {
        "target": context["price"].to_numpy(np.float32),
        "past_covariates": {c: context[c].to_numpy(np.float32) for c in covariates},
        "future_covariates": {c: future[c].to_numpy(np.float32) for c in covariates},
    }
    target_issue = future["weather_issue"].iloc[-1]
    info = {
        "forecast_time": forecast_time.isoformat(),
        "context_start_utc": first.isoformat(),
        "horizon_days": horizon,
        "target_weather_run_utc": target_issue.isoformat(),
        "forecast_day_weather_runs_utc": {
            str(day.date()): pd.Timestamp(issue).isoformat()
            for day, issue in future["weather_issue"].groupby(future_index.tz_convert(TZ).normalize()).first().items()
        },
        "context_missing_share": {
            c: round(float(context[c].isna().mean()), 4) for c in ("price", *covariates)
        },
        "context_era5_share": round(float(context["weather_era5"].mean()), 4),
    }
    return inputs, future_index, info


def to_mtus(values: pd.DataFrame, target_day: date) -> pd.DataFrame:
    """UTC steps of one delivery day -> 96 local-clock MTUs (project convention)."""
    local = values.copy()
    local.index = local.index.tz_convert(TZ)
    columns = {}
    for column in local.columns:
        daily = build_daily_mtu_matrix(local[column], column)
        rows = daily[np.asarray([d.date() == target_day for d in daily.index])]
        if len(rows) != 1:
            raise ValueError(f"{target_day}: expected one local delivery day, got {len(rows)}.")
        columns[column] = rows.iloc[0].to_numpy()
    frame = pd.DataFrame(columns, index=make_delivery_index([target_day]))
    if frame.isna().any().any():
        raise ValueError(f"{target_day}: incomplete MTU mapping.")
    return frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--covariates", choices=sorted(COVARIATE_SETS), required=True)
    parser.add_argument("--target-date", type=date.fromisoformat, required=True)
    parser.add_argument("--forecast-time", required=True, help="ISO time with offset")
    parser.add_argument("--price-csv", type=Path, required=True)
    parser.add_argument("--load-csv", type=Path, help="required for the full and exaa covariates")
    parser.add_argument("--exaa-csv", type=Path)
    parser.add_argument("--fcr-csv", type=Path, help="FCR capacity price cache (pipeline.fcr)")
    parser.add_argument("--icon-dir", type=Path, required=True)
    parser.add_argument("--era5-dir", type=Path)
    parser.add_argument("--runs", nargs="+", default=["06", "09", "03", "00"],
                        help="ICON run preference per delivery day")
    parser.add_argument("--icon-ready-minutes", type=float, default=85)
    parser.add_argument("--icon-eu-dir", type=Path, nargs="*",
                        help="ICON-EU stores for forecast days without a published ICON-D2 run")
    parser.add_argument("--icon-eu-runs", nargs="+", default=["06", "00", "12", "18"])
    parser.add_argument("--icon-eu-ready-minutes", type=float, default=205)
    parser.add_argument("--horizon-days", type=int, default=1,
                        help="days from the last known prices to the target day (D-2: 2)")
    parser.add_argument("--context-steps", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.covariates == "exaa" and args.exaa_csv is None:
        raise SystemExit("--exaa-csv is required for --covariates exaa")
    started = time.perf_counter()
    inputs, future_index, info = build_inputs(args)

    import psutil
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(psutil.cpu_count(logical=False) or 1)
    loaded = time.perf_counter()
    pipeline = Chronos2Pipeline.from_pretrained(str(args.model_dir), device_map="cpu", dtype=torch.float32)
    load_seconds = time.perf_counter() - loaded
    predicted = time.perf_counter()
    with torch.no_grad():
        quantiles, mean = pipeline.predict_quantiles(
            [inputs], prediction_length=len(future_index), quantile_levels=QUANTILE_LEVELS
        )
    predict_seconds = time.perf_counter() - predicted
    values = pd.DataFrame(
        quantiles[0][0].numpy(), index=future_index, columns=[f"q{level:.3f}" for level in QUANTILE_LEVELS]
    )
    frame = to_mtus(values, args.target_date)
    frame.insert(0, "y_pred", frame["q0.500"])
    if np.any(np.diff(frame[[f"q{level:.3f}" for level in QUANTILE_LEVELS]].to_numpy(), axis=1) < 0):
        raise RuntimeError("Chronos-2 returned crossing quantiles.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output)
    info.update({
        "model_dir": str(args.model_dir),
        "covariates_set": args.covariates,
        "covariates": list(COVARIATE_SETS[args.covariates]),
        "context_steps": args.context_steps,
        "target_date": args.target_date.isoformat(),
        "model_load_seconds": round(load_seconds, 2),
        "predict_seconds": round(predict_seconds, 2),
        "total_seconds": round(time.perf_counter() - started, 2),
        "mean_eur_per_mwh": float(frame["y_pred"].mean()),
        "finished_at": datetime.now().astimezone().isoformat(),
    })
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
