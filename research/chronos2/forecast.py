"""Rolling zero-shot Chronos-2 forecasts for DE-LU day-ahead prices (15 minutes).

For every delivery day T the forecast is made on T-1 at the config's
``forecast_clock`` (Europe/Berlin): 10:15 for the models without EXAA (all
their inputs are public by then), 11:15 for the EXAA models (EXAA prices are
on ENTSO-E by then). One model call per day, resumable: days
with an existing output file are skipped.

    research/chronos2/.venv/Scripts/python.exe research/chronos2/forecast.py \
        --config main --start 2026-10-01 --end 2026-11-24

Information set (checked by an assert for every value fed to the model):

* price up to the end of T-1 (published after the auction on T-2, ~12:45)
* ENTSO-E day-ahead load forecast for the context and for T (published by
  10:00 on T-1 at the latest; the cache keeps no publication time, so the
  legal deadline is used)
* ICON-D2 C5 weather of the 06 UTC run of the day before each delivery day,
  complete ~1 h 25 min after the run start
* EXAA prices for the context and for T (``exaa`` configs; auction 10:15 on
  T-1, on ENTSO-E by 11:15)
* weekday and holiday dummies (``*_cal_*`` configs; calendar, always known)
* German FCR capacity price for the context and for T (``*_fcr`` configs;
  auction on T-1 08:00, results assumed public at 08:30)

Configs with ``horizon_days = h > 1`` (D-2/D-3 slots) are made on T-h at
``forecast_clock``: the context ends with the prices of T-h, the model
forecasts the h days T-h+1 .. T and only T is kept. The dataset has no
historical ICON-EU forecasts, so their future weather is the stored ICON-D2
run of the day before each delivery day (``weather_proxy``: published after
the forecast time, a stand-in for the ICON-EU run the operational slot uses;
the price, calendar and context checks stay in force).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.chronos2.data import CALENDAR, calendar_covariates  # noqa: E402
from pipeline.delivery_index import make_delivery_index  # noqa: E402
from pipeline.fcr import FCR_PUBLISHED  # noqa: E402
from pipeline.lear.lear_model import build_daily_mtu_matrix  # noqa: E402

TZ = "Europe/Berlin"
QUANTILE_LEVELS = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                   0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
DATASET = REPO_ROOT / "data" / "chronos2" / "dataset.parquet"
RESULTS = REPO_ROOT / "results" / "chronos2"

# Publication rules (Europe/Berlin): value of delivery day X is public at ...
PRICE_PUBLISHED = (timedelta(days=-1), (12, 45))   # X-1 12:45 (SDAC results)
LOAD_PUBLISHED = (timedelta(days=-1), (10, 0))     # X-1 10:00 (legal deadline)
EXAA_PUBLISHED = (timedelta(days=-1), (11, 15))    # X-1 11:15 (on ENTSO-E after the 10:15 auction)
ICON_D2_READY_AFTER = timedelta(hours=1, minutes=25)
ERA5_LATENCY = timedelta(days=6)                     # ERA5T appears ~5 days after real time

WEATHER = [f"wind_c{c}" for c in range(5)] + [f"rad_c{c}" for c in range(5)]
WEATHER_POWER = [f"wind_pow_c{c}" for c in range(5)] + [f"rad_c{c}" for c in range(5)]
COMPACT = ("load_fc", "wind_pow_total", "rad_total")
WITH_EXAA = ("load_fc", *WEATHER, "exaa")
WEATHER_CALENDAR = (*WEATHER, *CALENDAR)
FULL_FCR = ("load_fc", *WEATHER, "fcr")
WEATHER_CALENDAR_FCR = (*WEATHER_CALENDAR, "fcr")


@dataclass(frozen=True)
class RunConfig:
    model: str = "amazon/chronos-2"
    context_steps: int = 8192          # 2048 hours
    covariates: tuple[str, ...] = ("load_fc", *WEATHER)
    calendar: bool = False
    hourly: bool = False               # aggregate to hourly means (longer history per step)
    forecast_clock: tuple[int, int] = (10, 15)  # on T-h, Europe/Berlin
    horizon_days: int = 1              # forecast made on T-h, prices known through T-h
    weather_proxy: bool = False        # future weather may be published after the forecast time
    note: str = ""

    @property
    def freq(self) -> str:
        return "1h" if self.hourly else "15min"


CONFIGS = {
    "main": RunConfig(note="2048 h context, load + ICON-D2 wind/radiation"),
    "no_covariates": RunConfig(covariates=(), note="price only"),
    "context_1024h": RunConfig(context_steps=4096, note="1024 h context"),
    "context_512h": RunConfig(context_steps=2048, note="512 h context (4096 h exceeds the model limit of 8192 steps)"),
    "calendar": RunConfig(calendar=True, note="main + hour/weekday/holiday"),
    "small": RunConfig(model="autogluon/chronos-2-small", note="main with chronos-2-small"),
    # Covariate preprocessing
    "power_curve": RunConfig(covariates=("load_fc", *WEATHER_POWER), note="wind as power-curve proxy"),
    "compact": RunConfig(covariates=COMPACT, note="load + total wind power + total radiation"),
    "load_only": RunConfig(covariates=("load_fc",), note="load forecast only"),
    # Longer history: hourly steps, 8192 h = 341 days (ERA5 weather before May 2026)
    "hourly_long": RunConfig(context_steps=8192, covariates=COMPACT, hourly=True,
                             note="hourly, 8192 h context, compact covariates"),
    "hourly_2048h": RunConfig(context_steps=2048, covariates=COMPACT, hourly=True,
                              note="hourly, 2048 h context (resolution effect only)"),
    # Same preprocessing variants with the best zero-shot context (512 h)
    "compact_512h": RunConfig(context_steps=2048, covariates=COMPACT, note="compact covariates, 512 h"),
    "power_curve_512h": RunConfig(context_steps=2048, covariates=("load_fc", *WEATHER_POWER),
                                  note="power-curve wind per cluster, 512 h"),
    "context_256h": RunConfig(context_steps=1024, note="256 h context"),
    # Fine-tuned (research/chronos2/finetune.py), compared with compact_512h
    "finetuned": RunConfig(model=str(RESULTS / "finetuned" / "model"), context_steps=2048, covariates=COMPACT,
                           note="LoRA fine-tuned (context 512 steps, 200 steps) on 2025-01..2026-08, compact, 512 h"),
    # compared with context_512h
    "finetuned_full": RunConfig(model=str(RESULTS / "finetuned_full" / "model"), context_steps=2048,
                                note="LoRA fine-tuned (lr 1e-4, context 512 steps, 200 steps), load + raw weather, 512 h"),
    # Same as context_512h / finetuned_full plus the EXAA price, forecast at 11:15
    "exaa_512h": RunConfig(context_steps=2048, covariates=WITH_EXAA, forecast_clock=(11, 15),
                           note="512 h, load + raw weather + EXAA, zero-shot, forecast at 11:15"),
    "finetuned_exaa": RunConfig(model=str(RESULTS / "finetuned_exaa" / "model"), context_steps=2048,
                                covariates=WITH_EXAA, forecast_clock=(11, 15),
                                note="LoRA fine-tuned like finetuned_full, plus EXAA, forecast at 11:15"),
    # Chronos-only slots D-1 07:00/09:00, D-2/D-3 12:00: weather + weekday/holiday dummies, no load
    "weather_512h": RunConfig(context_steps=2048, covariates=WEATHER, note="zero-shot, raw weather only, no load"),
    "weather_cal_512h": RunConfig(context_steps=2048, covariates=WEATHER_CALENDAR,
                                  note="zero-shot, raw weather + weekday/holiday, no load"),
    "finetuned_cal_h1": RunConfig(model=str(RESULTS / "finetuned_cal_h1" / "model"), context_steps=2048,
                                  covariates=WEATHER_CALENDAR,
                                  note="LoRA like finetuned_full, raw weather + weekday/holiday, no load, D-1"),
    "finetuned_cal_h2": RunConfig(model=str(RESULTS / "finetuned_cal_h2" / "model"), context_steps=2048,
                                  covariates=WEATHER_CALENDAR, forecast_clock=(12, 0), horizon_days=2,
                                  weather_proxy=True,
                                  note="as finetuned_cal_h1, forecast on D-2 12:00 (ICON-D2 as weather proxy)"),
    "finetuned_cal_h3": RunConfig(model=str(RESULTS / "finetuned_cal_h3" / "model"), context_steps=2048,
                                  covariates=WEATHER_CALENDAR, forecast_clock=(12, 0), horizon_days=3,
                                  weather_proxy=True,
                                  note="as finetuned_cal_h1, forecast on D-3 12:00 (ICON-D2 as weather proxy)"),
    # D-1 11:00 / 09:00 plus the FCR capacity price of T (compared with finetuned_full / finetuned_cal_h1)
    "finetuned_full_fcr": RunConfig(model=str(RESULTS / "finetuned_full_fcr" / "model"), context_steps=2048,
                                    covariates=FULL_FCR,
                                    note="LoRA like finetuned_full, load + raw weather + FCR capacity price"),
    "finetuned_cal_fcr_h1": RunConfig(model=str(RESULTS / "finetuned_cal_fcr_h1" / "model"), context_steps=2048,
                                      covariates=WEATHER_CALENDAR_FCR,
                                      note="LoRA like finetuned_cal_h1, plus FCR capacity price, D-1"),
}


class PeakRss:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(0.05)

    def __enter__(self) -> "PeakRss":
        self.peak = self.process.memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def local_time(day: date, clock: tuple[int, int]) -> pd.Timestamp:
    return pd.Timestamp(datetime(day.year, day.month, day.day, *clock)).tz_localize(TZ)


def delivery_bounds(day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    return start, end


def published_at(index: pd.DatetimeIndex, rule: tuple[timedelta, tuple[int, int]]) -> pd.DatetimeIndex:
    """Publication time of every timestamp under a 'day X public at X+offset clock' rule."""
    days = index.tz_convert(TZ).normalize().tz_localize(None) + rule[0]
    return pd.DatetimeIndex(days + pd.Timedelta(hours=rule[1][0], minutes=rule[1][1])).tz_localize(
        TZ, ambiguous="NaT", nonexistent="shift_forward"
    )


def calendar_features(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    import holidays

    local = index.tz_convert(TZ)
    de = holidays.Germany(years=sorted(set(local.year)))
    angle = 2 * np.pi * (local.hour * 4 + local.minute // 15) / 96
    return {
        "hour_sin": np.sin(angle).astype(np.float32),
        "hour_cos": np.cos(angle).astype(np.float32),
        "weekend": (local.weekday >= 5).astype(np.float32),
        "holiday": np.array([d in de for d in local.date], dtype=np.float32),
    }


def build_inputs(data: pd.DataFrame, target_day: date, config: RunConfig) -> tuple[dict, pd.DatetimeIndex, pd.Timestamp]:
    """Model input for one delivery day, with the leakage checks.

    The returned index covers all forecast days T-h+1 .. T (h = horizon_days).
    """
    h = config.horizon_days
    forecast_time = local_time(target_day - timedelta(days=h), config.forecast_clock)
    start, _ = delivery_bounds(target_day - timedelta(days=h - 1))
    _, end = delivery_bounds(target_day)
    context_index = data.index[data.index < start][-config.context_steps:]
    future_index = data.index[(data.index >= start) & (data.index < end)]
    expected = pd.date_range(start, end, freq=config.freq, inclusive="left").as_unit(data.index.unit)
    if len(future_index) != len(expected) or not (future_index == expected).all():
        raise ValueError(f"{target_day}: dataset does not cover the forecast days.")
    if len(context_index) < config.context_steps:
        raise ValueError(f"{target_day}: only {len(context_index)} context steps available.")

    context = data.loc[context_index]
    future = data.loc[future_index]

    # Leakage asserts: every value is published before the forecast time.
    known = context["price"].notna()
    assert context_index.max() < start, "context reaches into the delivery day"
    assert published_at(context_index[known], PRICE_PUBLISHED).max() <= forecast_time, "price after forecast time"
    inputs: dict = {"target": context["price"].to_numpy(np.float32)}
    past: dict[str, np.ndarray] = {}
    fut: dict[str, np.ndarray] = {}
    if any(c in CALENDAR for c in config.covariates):
        context = context.join(calendar_covariates(context_index))
        future = future.join(calendar_covariates(future_index))
    for column in config.covariates:
        if column in CALENDAR:
            pass
        elif column == "load_fc":
            used = context_index.union(future_index)
            assert published_at(used, LOAD_PUBLISHED).max() <= forecast_time, "load forecast after forecast time"
        elif column == "exaa":
            if future[column].isna().any() or context[column].isna().any():
                raise ValueError(f"{target_day}: EXAA prices incomplete.")
            used = context_index.union(future_index)
            assert published_at(used, EXAA_PUBLISHED).max() <= forecast_time, "EXAA after forecast time"
        elif column == "fcr":
            if future[column].isna().any():
                raise ValueError(f"{target_day}: FCR capacity prices incomplete.")
            used = context_index.union(future_index)
            assert published_at(used, FCR_PUBLISHED).max() <= forecast_time, "FCR after forecast time"
        else:
            if future[column].isna().any() or future["weather_era5"].max() > 0:
                raise ValueError(f"{target_day}: no ICON-D2 forecast for the delivery day.")
            issues = context["weather_issue"] if config.weather_proxy else pd.concat(
                [context["weather_issue"], future["weather_issue"]]
            )
            issues = issues.dropna()
            assert (issues + ICON_D2_READY_AFTER).max() <= forecast_time, "ICON-D2 run after forecast time"
            era5_rows = context_index[context["weather_era5"] > 0]
            if len(era5_rows):
                assert era5_rows.max() + ERA5_LATENCY <= forecast_time, "ERA5 value too recent"
        past[column] = context[column].to_numpy(np.float32)
        fut[column] = future[column].to_numpy(np.float32)
    if config.calendar:
        for name, values in calendar_features(context_index).items():
            past[name] = values
        for name, values in calendar_features(future_index).items():
            fut[name] = values
    if past:
        inputs["past_covariates"] = past
        inputs["future_covariates"] = fut
    return inputs, future_index, forecast_time


def to_mtus(values: pd.DataFrame, target_day: date) -> pd.DataFrame:
    """UTC steps of one delivery day -> 96 local-clock MTUs (project convention)."""
    if len(values) < 90:  # hourly forecast: every quarter-hour gets its hour's value
        start, end = delivery_bounds(target_day)
        quarter = pd.date_range(start, end, freq="15min", inclusive="left").as_unit(values.index.unit)
        values = values.reindex(quarter, method="ffill")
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


def run(config_name: str, first: date, last: date) -> None:
    config = CONFIGS[config_name]
    out_dir = RESULTS / config_name
    day_dir = out_dir / "days"
    day_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(DATASET)
    if config.hourly:
        values = data.drop(columns=["weather_issue"]).resample("1h").mean()
        values["weather_issue"] = data["weather_issue"].resample("1h").max()
        data = values

    from chronos import Chronos2Pipeline

    torch.set_num_threads(psutil.cpu_count(logical=False) or 1)
    pipeline = Chronos2Pipeline.from_pretrained(config.model, device_map="cpu", dtype=torch.float32)
    (out_dir / "config.json").write_text(json.dumps({
        "config": config_name, **config.__dict__, "covariates": list(config.covariates),
        "quantile_levels": QUANTILE_LEVELS, "forecast_clock": f"T-{config.horizon_days} {config.forecast_clock[0]:02d}:{config.forecast_clock[1]:02d} Europe/Berlin",
        "torch_threads": torch.get_num_threads(),
    }, indent=2) + "\n", encoding="utf-8")

    runtime_path = out_dir / "runtime.csv"
    day = first
    while day <= last:
        path = day_dir / f"{day.isoformat()}.parquet"
        if path.exists():
            day += timedelta(days=1)
            continue
        try:
            inputs, future_index, forecast_time = build_inputs(data, day, config)
        except ValueError as exc:
            print(f"{day}: skipped ({exc})", flush=True)
            day += timedelta(days=1)
            continue
        with PeakRss() as rss, torch.no_grad():
            started = time.perf_counter()
            quantiles, mean = pipeline.predict_quantiles(
                [inputs], prediction_length=len(future_index), quantile_levels=QUANTILE_LEVELS
            )
            seconds = time.perf_counter() - started
        q = quantiles[0][0].numpy()          # (steps, quantiles)
        values = pd.DataFrame(q, index=future_index, columns=[f"q{level:.3f}" for level in QUANTILE_LEVELS])
        values["mean"] = mean[0][0].numpy()
        values = values[values.index >= delivery_bounds(day)[0]]   # keep only T
        frame = to_mtus(values, day)
        frame.insert(0, "y_pred", frame["q0.500"])
        frame.reset_index().to_parquet(path, index=False)
        row = pd.DataFrame([{
            "delivery_date": day.isoformat(), "forecast_time": forecast_time.isoformat(),
            "seconds": round(seconds, 3), "peak_rss_gib": round(rss.peak / 2**30, 3),
        }])
        row.to_csv(runtime_path, mode="a", header=not runtime_path.exists(), index=False)
        print(f"{day}: {seconds:.1f} s, peak {rss.peak / 2**30:.2f} GiB, mean price {frame['y_pred'].mean():.1f}", flush=True)
        day += timedelta(days=1)

    files = sorted(day_dir.glob("*.parquet"))
    if files:
        combined = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        combined.to_csv(out_dir / "forecast.csv", index=False)
        print(f"{config_name}: {len(files)} days -> {out_dir / 'forecast.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", default=["main"], choices=sorted(CONFIGS))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 10, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 24))
    args = parser.parse_args()
    for name in args.config:
        print(f"=== {name}: {CONFIGS[name].note}", flush=True)
        run(name, args.start, args.end)


if __name__ == "__main__":
    main()
