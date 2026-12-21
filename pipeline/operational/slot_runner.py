"""Custom-loss LSTM ensembles for all Energy Arena submission slots.

``python run_slot.py --slot d1_0700``                       one slot
``python run_slot.py --slot d3_1200 d2_1200 d1_1200``       noon batch (11:15)
``python run_slot.py --slot d2_1200 --pretrain``            one-off ERA5 pretraining
``python run_slot.py --list``                               slots and inputs

Every slot owns three members (pretrained only, rolling window, adaptive)
and submits the mean of their point forecasts plus pooled persistence
residual quantiles (persistence lag = slot horizon). Inputs per slot:
``pipeline/lstm_custom_loss/slots/spec.py``. The D-1 11:00 and 12:00 slots
submit a fine-tuned Chronos-2 model with load forecast (12:00: + EXAA), at
11:00 mixed with the LSTMs (Chronos weight 0.7), at 12:00 alone (weight 1;
``CHRONOS2_WEIGHT_<SLOT>`` changes the weights); D-3/D-2 12:00 and D-1
07:00/09:00 submit a fine-tuned Chronos-2 model alone (weather +
weekday/holiday dummies). ``pipeline/chronos2/ensemble.py``; in the
Chronos-only slots the LSTMs are submitted only if Chronos fails.
D-3/D-2 12:00 submit 0.4 x the pretrained LightGBM price model
(``pipeline/lightgbm_slots.py``) + 0.3 x the slot's LSTMs (ICON-EU wind
scaled to the ICON-D2 level) + 0.3 x Chronos-2 (median) with
persistence-residual quantiles around it (``ENSEMBLE_WEIGHTS_<SLOT>``). A
model that fails passes its weight to the others in proportion; all three
failing fails the slot. ``LIGHTGBM_D2_D3=false``: Chronos-2 alone as before.

Several slots in one call run one after the other, each independently (a
failure does not stop the others; the exit code is 1 if any failed). A slot
whose newest planned weather run is not complete yet is moved to the end and
waits for it, but never beyond ``deadline - LSTM_SLOT_PROCESSING_MARGIN``.
Slots with EXAA poll for it until 15 minutes before the deadline and fall
back to the ``d1_1100`` models (same inputs without EXAA) if it never comes.

All slots submit to the DE-LU challenges ``ENERGY_ARENA_POINT_CHALLENGE_ID``
and ``ENERGY_ARENA_QUANTILE_CHALLENGE_ID`` (2/8) for their own target day;
Energy Arena accepts submissions up to 7 days ahead, evaluates the latest one
before the deadline and distinguishes information-cutoff tracks by
submission time. Optional per-slot overrides:
``ENERGY_ARENA_POINT_CHALLENGE_ID_<SLOT>``/``..._QUANTILE_..._<SLOT>``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time as time_module
import traceback
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone as dt_timezone
from functools import partial
from pathlib import Path
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from pipeline import lightgbm_slots
from pipeline.chronos2 import ensemble as chronos_ensemble
from pipeline.market_cache import load_or_fetch_frame
from pipeline.delivery_index import make_delivery_index, validate_delivery_index
from pipeline.fcr import CACHE_NAME as FCR_CACHE_NAME
from pipeline.fcr import fetch_fcr
from pipeline.dwd_history import consolidated_delivery_available, load_consolidated_dwd
from pipeline.lear.lear_model import (
    build_dwd_features,
    fetch_load_forecast,
    fetch_prices,
    fetch_prices_exaa,
)
from pipeline.lstm_custom_loss.common import MODEL_ROOT as LSTM_CL_MODEL_ROOT
from pipeline.lstm_custom_loss.common import CustomLossLSTMConfig, ModelStore
from pipeline.lstm_custom_loss.common import pretrain_state as custom_loss_pretrain_state
from pipeline.lstm_custom_loss.slots import SLOTS, SlotSpec, get_slot, slot_members
from pipeline.lstm_custom_loss.slots.features import build_slot_matrices
from pipeline.lstm_custom_loss.slots.spec import (
    ICON_D2_READY_AFTER,
    ICON_EU_READY_AFTER,
    processing_margin,
)
from pipeline.operational import icon_eu
from pipeline.operational import runner as base
from pipeline.operational.config import OperationalConfig, load_operational_config
from pipeline.operational import dwd_v1
from pipeline.operational.energy_arena import (
    ArenaTargets,
    atomic_write_json,
    build_point_payload,
    build_quantile_payload,
    resolve_targets,
)
from pipeline.operational.locking import interprocess_lock
from pipeline.operational.prepare_dwd import prepare_target_dwd

ICON_D2_HISTORY_RUNS = ("06", "09", "03", "00")
ICON_EU_HISTORY_RUNS = ("06", "00", "12", "18")
EXAA_FALLBACK_SLOT = "d1_1100"
EXAA_STOP_BEFORE_DEADLINE = timedelta(minutes=15)
# FCR capacity prices (Chronos-2 FCR models): polled until 15 min before the
# deadline, then the slot's Chronos model without FCR runs.
FCR_STOP_BEFORE_DEADLINE = timedelta(minutes=15)
FCR_RETRY_SECONDS = 60
FCR_CONTEXT_DAYS = 23   # covers the 2048-step (21.3-day) Chronos context


class ExaaUnavailableError(RuntimeError):
    """Target-day EXAA prices were not published in time."""


# ====================================================================
# Model stores and paths
# ====================================================================
def member_store(config: OperationalConfig, module) -> ModelStore:
    """Store of one member; ``LSTM_CL_DIR`` relocates all slots together."""
    base_root = Path(os.getenv("LSTM_CL_DIR") or LSTM_CL_MODEL_ROOT)
    base_root = base_root if base_root.is_absolute() else config.repo_root / base_root
    return ModelStore(base_root / Path(module.MODEL_DIR).relative_to(LSTM_CL_MODEL_ROOT))


def slot_output_dir(config: OperationalConfig, spec: SlotSpec) -> Path:
    return config.repo_root / "results" / "operational" / "mlp" / "lstm_custom_loss" / spec.name


def _now() -> datetime:
    return datetime.now().astimezone()


# ====================================================================
# Weather: preparation of the newest run and per-day source selection
# ====================================================================
def _icon_d2_remote_complete(
    config: OperationalConfig, issue_date: date, run_hour: str, target_date: date
) -> bool:
    try:
        return dwd_v1.icon_d2_remote_complete(config, issue_date, run_hour, target_date)
    except Exception as exc:  # noqa: BLE001 - listing or network error
        print(f"ICON-D2 {issue_date} {run_hour} UTC not usable yet: {base._exception_summary(exc)}", flush=True)
        return False


def planned_weather_run(spec: SlotSpec, target_date: date, tz: str) -> tuple[date, str, datetime]:
    """Newest run usable before the deadline and its nominal completion (UTC)."""
    runs = spec.weather_runs(target_date, tz=tz)
    if not runs:
        raise RuntimeError(f"No {spec.weather_model} run covers {target_date} before the deadline.")
    issue, hour = runs[0]
    ready = ICON_D2_READY_AFTER if spec.weather_model == "icon-d2" else ICON_EU_READY_AFTER
    return issue, hour, datetime.combine(issue, time(int(hour)), dt_timezone.utc) + ready


def prepare_slot_weather(
    config: OperationalConfig,
    spec: SlotSpec,
    target_date: date,
    *,
    now: Optional[datetime] = None,
    force_download: bool = False,
) -> tuple[date, str]:
    """Make the newest usable run for the target day available; return it."""
    candidates = spec.weather_runs(target_date, tz=config.timezone, now=now)
    if not candidates:
        raise RuntimeError(f"No {spec.weather_model} run covers {target_date} before the deadline.")
    errors = []
    for issue_date, run_hour in candidates:
        try:
            if spec.weather_model == "icon-d2":
                if issue_date != target_date - timedelta(days=1):
                    continue
                ready = consolidated_delivery_available(
                    config.icon_cluster_dir(5), delivery_date=target_date,
                    run_hour=run_hour, timezone=config.timezone,
                )
                if force_download or not ready:
                    if not _icon_d2_remote_complete(config, issue_date, run_hour, target_date):
                        continue
                    prepare_target_dwd(
                        replace(config, dwd_operational_run_hour=run_hour),
                        target_date,
                        force_download=force_download,
                        delete_raw=config.delete_dwd_raw_after_preprocess,
                        clusters=(5,),
                    )
            else:
                ready = icon_eu.icon_eu_delivery_available(
                    config, target_date, spec.horizon_days, run_hour
                )
                if force_download or not ready:
                    leads = icon_eu.needed_leads(issue_date, run_hour, target_date, config.timezone)
                    if not icon_eu.remote_run_complete(config, issue_date, run_hour, leads):
                        print(f"ICON-EU {issue_date} {run_hour} UTC not complete yet", flush=True)
                        continue
                    icon_eu.prepare_target_icon_eu(
                        config, target_date, horizon_days=spec.horizon_days,
                        issue_date=issue_date, run_hour=run_hour, force=force_download,
                        delete_raw=config.delete_dwd_raw_after_preprocess,
                    )
            print(
                f"Weather for {target_date}: {spec.weather_model.upper()} "
                f"{issue_date} {run_hour} UTC",
                flush=True,
            )
            return issue_date, run_hour
        except Exception as exc:  # noqa: BLE001 - fall back to the next older run
            errors.append(f"{issue_date} {run_hour}: {base._exception_summary(exc)}")
            print(f"WARNING: weather run {issue_date} {run_hour} UTC failed: {errors[-1]}", flush=True)
    raise RuntimeError(
        f"No {spec.weather_model} run could be prepared for {target_date}: " + "; ".join(errors)
    )


def _history_features(
    cluster_dir: Path, start_issue: date, end_issue: date, run_hour: str, tz: str
) -> pd.DataFrame:
    try:
        hourly, quarter = load_consolidated_dwd(
            cluster_dir, start_issue_date=start_issue, end_issue_date=end_issue,
            required_run=run_hour, skipped_issue_dates=(), target_tz=tz,
        )
        return build_dwd_features(hourly, quarter, target_tz=tz)
    except (ValueError, FileNotFoundError, KeyError):
        return pd.DataFrame()


# ICON-EU wind level correction (LSTMs only; Chronos-2 reads the stores itself).
# At lead 2/3 days ICON-EU forecasts ~8 % / ~15 % less 10 m wind than ICON-D2
# 06Z of D-1 (VM stores, delivery days 2026-12-05 .. 19; radiation agrees), and
# the LSTMs - trained on ERA5 / ICON-D2 - read that as expensive hours. Backtest
# 2026-12-09/10 .. 18 (research/lstm_d2_d3/wind_adjust.py): RMSE D-2 50.4 -> 39.1,
# D-3 74.2 -> 54.0, bias +36/+58 -> +22/+33 EUR/MWh.
WIND_ADJUST_WINDOW_DAYS = 28
WIND_ADJUST_MIN_DAYS = 3
WIND_ADJUST_CLIP = (0.8, 1.5)
_WIND_COLUMN = re.compile(r"^wind_speed_cluster_(\d+)_h\d{2}$")


def icon_eu_wind_adjust_enabled() -> bool:
    return os.getenv("LSTM_ICON_EU_WIND_ADJUST", "true").strip().lower() not in ("0", "false", "no", "off")


def _wind_columns(frame: pd.DataFrame) -> dict[str, list[str]]:
    clusters: dict[str, list[str]] = {}
    for column in frame.columns:
        match = _WIND_COLUMN.match(str(column))
        if match:
            clusters.setdefault(match.group(1), []).append(column)
    return clusters


def _first_per_day(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Rows of the first frame that has a complete day (frames in priority order).

    A run missing for a day comes back as an all-NaN row: drop incomplete rows
    first, as ``slot_weather`` does, so the next run can fill the day.
    """
    frames = [f.dropna(how="any") for f in frames if not f.empty]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames)
    return combined[~combined.index.duplicated(keep="first")].sort_index()


def icon_eu_wind_factors(
    config: OperationalConfig,
    spec: SlotSpec,
    days: Sequence[pd.Timestamp],
    runs: Sequence[str],
) -> pd.DataFrame:
    """Wind speed factor per delivery day (rows) and cluster (columns).

    Factor of day d: sum of the daily mean wind speeds of ICON-D2 06Z of D-1
    over sum of those of ICON-EU at the slot's lead, over the delivery days
    d - h - WINDOW < d' <= d - h with both (ICON-D2 06Z of d' is issued on
    d' - 1, before the deadline on d - h). Fewer than WIND_ADJUST_MIN_DAYS
    such days -> 1; clipped to WIND_ADJUST_CLIP.
    """
    tz, h = config.timezone, spec.horizon_days
    days = sorted(days)
    first = days[0].date() - timedelta(days=WIND_ADJUST_WINDOW_DAYS + h + 1)
    last = days[-1].date() - timedelta(days=h)
    directory = icon_eu.icon_eu_cluster_dir(config, h, 5)
    eu = _first_per_day([
        _history_features(directory, first - timedelta(days=h), last - timedelta(days=h), run, tz)
        for run in runs
    ])
    d2 = _history_features(config.icon_cluster_dir(5), first - timedelta(days=1), last - timedelta(days=1), "06", tz)
    if eu.empty or d2.empty:
        return pd.DataFrame(1.0, index=pd.DatetimeIndex(days), columns=[])
    clusters = _wind_columns(eu)
    eu_mean = pd.DataFrame({c: eu[cols].mean(axis=1) for c, cols in clusters.items()})
    d2_mean = pd.DataFrame({c: d2.reindex(columns=cols).mean(axis=1) for c, cols in clusters.items()})
    pairs = eu_mean.join(d2_mean, how="inner", lsuffix="_eu", rsuffix="_d2").dropna()
    rows = {}
    for day in days:
        upper = day - pd.Timedelta(days=h)
        past = pairs[(pairs.index <= upper) & (pairs.index > upper - pd.Timedelta(days=WIND_ADJUST_WINDOW_DAYS))]
        if len(past) < WIND_ADJUST_MIN_DAYS:
            rows[day] = pd.Series(1.0, index=list(clusters))
        else:
            ratio = {c: past[f"{c}_d2"].sum() / past[f"{c}_eu"].sum() for c in clusters}
            rows[day] = pd.Series(ratio).clip(*WIND_ADJUST_CLIP)
    return pd.DataFrame(rows).T


def _scale_wind(frame: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """ICON-EU features with every cluster's wind speed times its day factor."""
    if frame.empty or factors.empty or not len(factors.columns):
        return frame
    frame = frame.copy()
    for cluster, columns in _wind_columns(frame).items():
        if cluster in factors.columns:
            scale = factors[cluster].reindex(frame.index).fillna(1.0).to_numpy()
            frame[columns] = frame[columns].to_numpy(dtype=float) * scale[:, None]
    return frame


def slot_weather(
    config: OperationalConfig,
    spec: SlotSpec,
    first_day: date,
    target_date: date,
    *,
    preferred_run: Optional[str] = None,
) -> tuple[pd.DataFrame, dict[date, str]]:
    """C5 weather features per delivery day from the best available source.

    Priority: the slot's own model (preferred run first), then ICON-D2 runs
    of D-1 (training days before the slot's history started), then ERA5.
    """
    tz = config.timezone
    sources: list[tuple[str, pd.DataFrame]] = []
    if spec.weather_model == "icon-eu":
        directory = icon_eu.icon_eu_cluster_dir(config, spec.horizon_days, 5)
        eu_runs = [run for run in dict.fromkeys([preferred_run, *ICON_EU_HISTORY_RUNS]) if run is not None]
        factors = pd.DataFrame()
        if icon_eu_wind_adjust_enabled():
            factors = icon_eu_wind_factors(
                config, spec, list(pd.date_range(first_day, target_date, freq="D", tz=tz)), eu_runs
            )
            if len(factors.columns):
                target_factor = factors.iloc[-1]
                print(
                    f"ICON-EU wind x{target_factor.mean():.3f} for {target_date} (clusters "
                    + ", ".join(f"{float(v):.3f}" for v in target_factor) + ")",
                    flush=True,
                )
        for run in eu_runs:
            frame = _history_features(
                directory, first_day - timedelta(days=spec.horizon_days + 1),
                target_date - timedelta(days=spec.horizon_days), run, tz,
            )
            sources.append((f"ICON-EU {run}Z D-{spec.horizon_days}", _scale_wind(frame, factors)))
        d2_runs: Sequence[str] = ("06", "09")
    else:
        d2_runs = tuple(dict.fromkeys([r for r in (preferred_run,) if r] + list(ICON_D2_HISTORY_RUNS)))
    for run in d2_runs:
        frame = _history_features(
            config.icon_cluster_dir(5), first_day - timedelta(days=1),
            target_date - timedelta(days=1), run, tz,
        )
        sources.append((f"ICON-D2 {run}Z D-1", frame))
    era5_root = base._lstm_era5_weather_root(config)
    if (era5_root / "c5" / "dwd_history.json").is_file():
        try:
            era5 = base._load_weather_features(replace(config, icon_data_root=era5_root), 5, first_day, target_date)
        except (ValueError, FileNotFoundError):
            era5 = pd.DataFrame()
        sources.append(("ERA5", era5))

    columns = next((frame.columns for _, frame in sources if not frame.empty), None)
    if columns is None:
        raise ValueError("No weather features available (ICON-EU, ICON-D2 or ERA5).")
    rows, chosen = [], {}
    for day in pd.date_range(first_day, target_date, freq="D", tz=tz):
        for label, frame in sources:
            if frame.empty or day not in frame.index:
                continue
            row = frame.loc[[day]].reindex(columns=columns)
            if np.isfinite(row.to_numpy(dtype=float)).all():
                rows.append(row)
                chosen[day.date()] = label
                break
    combined = pd.concat(rows).sort_index() if rows else pd.DataFrame(columns=columns)
    return combined, chosen


# ====================================================================
# Market data
# ====================================================================
def _exaa_attempts(config: OperationalConfig, spec: SlotSpec, target_date: date) -> int:
    """Poll EXAA every ``MARKET_DATA_RETRY_SECONDS`` until 15 min before the deadline."""
    stop = spec.deadline_at(target_date, config.timezone) - EXAA_STOP_BEFORE_DEADLINE
    remaining = (stop - _now()).total_seconds()
    step = max(config.market_data_retry_seconds, 1)
    return max(1, int(remaining // step) + 1)


def load_slot_market_data(
    config: OperationalConfig,
    spec: SlotSpec,
    *,
    start_date: date,
    target_date: date,
    pretraining: bool = False,
) -> tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """EPEX through D-h, EXAA (if used) and load (if used) through D."""
    tz = config.timezone
    start = base._timestamp(start_date, tz)
    target = base._timestamp(target_date, tz)
    last_known = target_date if pretraining else target_date - timedelta(days=spec.horizon_days)
    retry = config.market_data_retry_seconds

    def fetcher(function, label):
        if pretraining:
            return base._chunked_fetch(function, config)
        return base._daywise_fallback(
            partial(function, api_key=config.entsoe_api_key, target_tz=tz), label
        )

    def prices_with_last_known() -> pd.DataFrame:
        frame = load_or_fetch_frame(
            config.entsoe_price_cache_dir / "prices_da.csv", start,
            base._timestamp(last_known, tz), fetcher(fetch_prices, "ENTSO-E prices"),
            timezone=tz, allow_incomplete=True,
        )
        if pretraining:
            return frame
        return base._require_complete_delivery_day(frame, last_known, tz, f"EPEX prices ({last_known})")

    prices = base._fetch_retry("ENTSO-E prices", prices_with_last_known, retry_seconds=retry)

    exaa = None
    if spec.use_exaa:
        def exaa_frame() -> pd.DataFrame:
            frame = load_or_fetch_frame(
                config.exaa_price_cache_dir / "prices_exaa.csv", start, target,
                fetcher(fetch_prices_exaa, "EXAA prices"), timezone=tz, allow_incomplete=True,
            )
            if pretraining:
                return frame
            return base._require_complete_delivery_day(frame, target_date, tz, "EXAA prices")

        attempts = 3 if pretraining else _exaa_attempts(config, spec, target_date)
        try:
            exaa = base._fetch_retry("EXAA prices", exaa_frame, attempts=attempts, retry_seconds=retry)
        except RuntimeError as exc:
            raise ExaaUnavailableError(str(exc)) from exc

    load = None
    if spec.load_mode != "none":
        def load_frame(require_target: bool) -> pd.DataFrame:
            frame = load_or_fetch_frame(
                config.entsoe_load_cache_dir / "load_forecast.csv", start, target,
                fetcher(fetch_load_forecast, "ENTSO-E load forecast"),
                timezone=tz, allow_incomplete=True,
            )
            if require_target:
                base._require_complete_delivery_day(frame, target_date, tz, "ENTSO-E load forecast")
            return frame

        if spec.load_mode == "required" and not pretraining:
            load = base._fetch_retry(
                "ENTSO-E load forecast", lambda: load_frame(True),
                attempts=config.fundamental_load_download_attempts, retry_seconds=retry,
            )
        else:
            # Pretraining: historical gaps stay NaN and those days are skipped.
            load =base._fetch_retry("ENTSO-E load forecast", lambda: load_frame(False), retry_seconds=retry)
    return prices, exaa, load


def fcr_cache_file(config: OperationalConfig) -> Path:
    """FCR cache next to the other market caches (``data/market/fcr``)."""
    return config.exaa_price_cache_dir.parent / "fcr" / FCR_CACHE_NAME


def load_fcr(config: OperationalConfig, spec: SlotSpec, target_date: date) -> Path:
    """Update the FCR cache for the Chronos context and the target day; return its path.

    The target day must be complete; it is polled every ``FCR_RETRY_SECONDS``
    until ``FCR_STOP_BEFORE_DEADLINE`` before the slot deadline. Context days
    may stay missing (Chronos-2 masks them).
    """
    tz = config.timezone
    path = fcr_cache_file(config)
    start = base._timestamp(target_date - timedelta(days=FCR_CONTEXT_DAYS), tz)
    target = base._timestamp(target_date, tz)

    def frame() -> pd.DataFrame:
        cached = load_or_fetch_frame(
            path, start, target, lambda first, last: fetch_fcr(first, last, target_tz=tz),
            timezone=tz, allow_incomplete=True,
        )
        return base._require_complete_delivery_day(cached, target_date, tz, "FCR capacity prices")

    stop = spec.deadline_at(target_date, tz) - FCR_STOP_BEFORE_DEADLINE
    attempts = max(1, int((stop - _now()).total_seconds() // FCR_RETRY_SECONDS) + 1)
    base._fetch_retry("FCR capacity prices", frame, attempts=attempts, retry_seconds=FCR_RETRY_SECONDS)
    return path


# ====================================================================
# Pretraining
# ====================================================================
def execute_slot_pretrain(
    config: OperationalConfig,
    spec: SlotSpec,
    *,
    start_date: date = base.LSTM_ERA5_PRETRAIN_START_DATE,
) -> dict[str, object]:
    """Pretrain the slot's LSTM once on ERA5 and store it for all three members."""
    era5_dir = base._lstm_era5_weather_root(config) / "c5"
    era5_first, era5_last = base._history_date_range(era5_dir)
    first_day = max(start_date, era5_first)
    print(f"LSTM_CL {spec.name} pretraining on ERA5 {first_day} .. {era5_last}", flush=True)
    prices, exaa, load = load_slot_market_data(
        config, spec, start_date=first_day - timedelta(days=8), target_date=era5_last,
        pretraining=True,
    )
    weather = base._load_weather_features(
        replace(config, icon_data_root=era5_dir.parent), 5, first_day, era5_last
    )
    X, Y = build_slot_matrices(
        spec, prices=prices, exaa=exaa, load=load, weather=weather,
        first_feature_date=first_day, target_date=era5_last, timezone=config.timezone,
        mask_unknown_targets=False,
    )
    cl_config = CustomLossLSTMConfig.from_env()
    state = custom_loss_pretrain_state(
        X, Y, cl_config,
        metadata={
            "weather_source": "ERA5",
            "weather_root": str(era5_dir),
            "slot": spec.name,
            "horizon_days": spec.horizon_days,
            "use_exaa": spec.use_exaa,
            "load_mode": spec.load_mode,
        },
    )
    model_dirs = {}
    for name, module in slot_members(spec.name):
        store = member_store(config, module)
        store.save_pretrained(state)
        model_dirs[name] = str(store.root)
    print(
        f"LSTM_CL {spec.name} pretrained on {state.metadata['pretrain_days']} days "
        f"({state.metadata['input_channels']} LSTM channels); saved for {', '.join(model_dirs)}",
        flush=True,
    )
    return {
        "model": f"LSTM_custom_loss_{spec.name}",
        "action": "pretrain",
        "model_dirs": model_dirs,
        **{k: v for k, v in state.metadata.items() if k != "config"},
    }


# ====================================================================
# Daily forecast and submission
# ====================================================================
def execute_slot_pipeline(
    config: OperationalConfig,
    spec: SlotSpec,
    targets: ArenaTargets,
    *,
    submit: bool,
    force_download: bool = False,
    force_submit: bool = False,
    now: Optional[datetime] = None,
    submission_stream: Optional[str] = None,
    output_spec: Optional[SlotSpec] = None,
) -> dict[str, object]:
    """Update the slot's three LSTMs, forecast, and submit their mean.

    ``submission_stream``/``output_spec`` let another slot's models submit
    for this slot (EXAA fallback of D-1 12:00).
    """
    output_spec = output_spec or spec
    stream = submission_stream or spec.submission_stream
    target_date = targets.target_date
    horizon = spec.horizon_days
    cl_config = CustomLossLSTMConfig.from_env()
    members = slot_members(spec.name)
    stores = {name: member_store(config, module) for name, module in members}
    # D-3/D-2 12:00: LightGBM + LSTMs + Chronos-2, each the others' fallback;
    # Chronos-2 slots (D-1): Chronos-2 alone if the LSTMs fail
    paired = lightgbm_slots.enabled_for(spec.name) and output_spec.name == spec.name
    lstm_optional = paired or chronos_ensemble.enabled_for(spec.name)
    lstm_error: Optional[str] = None
    first_day: Optional[date] = None
    try:
        missing = [name for name, store in stores.items() if not store.has_pretrained()]
        if missing:
            raise RuntimeError(
                f"No pretrained model for {spec.name}: {', '.join(missing)}. "
                f"Run `python run_slot.py --slot {spec.name} --pretrain` first."
            )
        first_day = min(
            module.first_required_feature_day(stores[name], target_date, cl_config)
            for name, module in members
        )
    except Exception as exc:  # noqa: BLE001 - the other models alone
        if not lstm_optional:
            raise
        lstm_error = base._exception_summary(exc)
    # Market data first: EXAA may be polled for a while, newer weather can
    # appear meanwhile. LightGBM needs the prices from D-h-8 on.
    price_start = target_date - timedelta(days=horizon + 9)
    if first_day is not None:
        price_start = min(price_start, first_day - timedelta(days=8))
    prices, exaa, load = load_slot_market_data(
        config, spec, start_date=price_start, target_date=target_date
    )
    issue_date, run_hour = prepare_slot_weather(
        config, spec, target_date, now=now or _now(), force_download=force_download
    )

    output_dir = slot_output_dir(config, output_spec)
    stem = f"forecast_{target_date.isoformat()}_lstm_custom_loss_{output_spec.name}"
    forecast: Optional[pd.DataFrame] = None
    quantile_forecast: Optional[pd.DataFrame] = None
    quantile_metadata: dict = {}
    member_info: dict[str, dict] = {}
    target_source = "missing"
    if lstm_error is None:
        try:
            forecast, quantile_forecast, quantile_metadata, member_info, target_source = _lstm_forecast(
                config, spec, targets, cl_config, members, stores, prices, exaa, load,
                first_day, run_hour, output_dir, stem,
            )
        except Exception as exc:  # noqa: BLE001 - the other models alone
            if not lstm_optional:
                raise
            lstm_error = base._exception_summary(exc)
    if lstm_error is not None:
        print(f"WARNING: LSTMs failed, submitting the other models: {lstm_error}", flush=True)

    ensemble_info: dict[str, object] = {"used": False, "reason": "not configured for this slot"}
    lightgbm_info: dict[str, object] = {"used": False, "reason": "not configured for this slot"}
    if paired:
        def chronos_runner():
            chronos, info, model, _ = _run_slot_chronos(
                config, spec, target_date, run_hour, output_dir, stem,
                forecast_time=now or _now(), issue_date=issue_date,
            )
            return chronos, {"model": model.slot, "covariates": model.covariates, **info}

        forecast, quantile_forecast, lightgbm_info = _with_lightgbm(
            config, spec, target_date, run_hour, prices, output_dir, stem, forecast, quantile_forecast,
            quantiles=targets.quantile.quantiles, lstm_error=lstm_error,
            chronos_runner=chronos_runner if chronos_ensemble.enabled_for(spec.name) else None,
        )
        ensemble_info = {"used": "chronos2" in lightgbm_info["weights_applied"],
                         "reason": "part of the LightGBM/LSTM/Chronos-2 ensemble"}
        quantile_metadata = lightgbm_info.get("quantile_method", quantile_metadata)
        if lstm_error is not None:
            target_source = str(lightgbm_info.get("target_weather", "missing"))
    elif chronos_ensemble.enabled_for(spec.name):
        forecast, quantile_forecast, ensemble_info = _with_chronos(
            config, spec, target_date, run_hour, output_dir, stem, forecast, quantile_forecast,
            forecast_time=now or _now(), issue_date=issue_date,
            quantiles=targets.quantile.quantiles, lstm_error=lstm_error,
        )
        if lstm_error is not None:
            quantile_metadata = {"method": "Chronos-2 quantiles (LSTMs failed)"}
    point_payload = build_point_payload(forecast, targets.point)
    quantile_payload = build_quantile_payload(quantile_forecast, targets.quantile)

    base._atomic_frame(output_dir / f"{stem}.csv", forecast, index=True)
    base._atomic_frame(output_dir / f"{stem}_quantiles.csv", quantile_forecast, index=True)
    atomic_write_json(
        output_dir / f"{stem}.json",
        {
            "target_date": target_date.isoformat(),
            "slot": output_spec.name,
            "models": spec.name,
            "deadline": output_spec.deadline_at(target_date, config.timezone).isoformat(),
            "inputs": {
                "price_lags_days": [horizon, horizon + 1, 7],
                "exaa": spec.use_exaa,
                "load_mode": spec.load_mode,
                "weather_model": spec.weather_model,
                "weather_run": f"{issue_date} {run_hour} UTC",
                "target_day_weather": target_source,
            },
            "members": member_info,
            "lstm_error": lstm_error,
            "chronos2_ensemble": ensemble_info,
            "lightgbm": lightgbm_info,
            "config": cl_config.to_dict(),
            "quantile_method": quantile_metadata,
            "submission_requested": submit,
            "point_challenge": targets.point.challenge_id,
            "quantile_challenge": targets.quantile.challenge_id,
            "forecast_summary_eur_per_mwh": {
                "min": float(forecast["y_pred"].min()),
                "mean": float(forecast["y_pred"].mean()),
                "max": float(forecast["y_pred"].max()),
            },
        },
    )
    for target, payload in ((targets.point, point_payload), (targets.quantile, quantile_payload)):
        atomic_write_json(
            base._payload_path(config, stream, target.challenge_id, target.target_start),
            payload,
        )
    submissions: dict[str, object] = {}
    if submit:
        submissions = base._submit_arena_payloads(
            config, stream,
            (("point", targets.point, point_payload), ("quantile", targets.quantile, quantile_payload)),
            force_submit=force_submit, context=f"custom-loss LSTM {output_spec.label}",
        )
    else:
        print(f"Submission disabled; {output_spec.name} payloads were saved locally.", flush=True)
    return {
        "slot": output_spec.name,
        "models": spec.name,
        "target_start": targets.target_start.isoformat(),
        "weather_run": f"{spec.weather_model} {issue_date} {run_hour} UTC",
        "members": {name: info["state_covers_through"] for name, info in member_info.items()},
        "forecast_mean_eur_per_mwh": float(forecast["y_pred"].mean()),
        "chronos2_ensemble": ensemble_info.get("used", False),
        "lightgbm": lightgbm_info.get("used", False),
        "forecast": str(output_dir / f"{stem}.csv"),
        "submissions": submissions,
    }


def _lstm_forecast(
    config: OperationalConfig,
    spec: SlotSpec,
    targets: ArenaTargets,
    cl_config: CustomLossLSTMConfig,
    members,
    stores: dict,
    prices: pd.DataFrame,
    exaa: Optional[pd.DataFrame],
    load: Optional[pd.DataFrame],
    first_day: date,
    run_hour: str,
    output_dir: Path,
    stem: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict[str, dict], str]:
    """Update the slot's LSTMs and forecast their mean with persistence-residual quantiles."""
    target_date = targets.target_date
    weather, sources = slot_weather(config, spec, first_day, target_date, preferred_run=run_hour)
    target_source = sources.get(target_date, "missing")
    if not target_source.startswith(("ICON-D2", "ICON-EU")):
        raise RuntimeError(f"Target-day forecast weather is missing for {target_date} ({target_source}).")
    X, Y = build_slot_matrices(
        spec, prices=prices, exaa=exaa, load=load, weather=weather,
        first_feature_date=first_day, target_date=target_date, timezone=config.timezone,
    )
    day_metadata = {
        first_day + timedelta(days=k): {
            "weather_source": sources.get(first_day + timedelta(days=k), "missing")
        }
        for k in range((target_date - first_day).days)
    }
    member_forecasts: dict[str, pd.DataFrame] = {}
    member_info: dict[str, dict] = {}
    for name, module in members:
        state, updates = module.advance_state(
            stores[name], X, Y, target_date, cl_config, day_metadata=day_metadata
        )
        for update in updates:
            print(
                f"LSTM_CL {spec.name} {name} update covers {update['covers_through']}: "
                f"{update['kind']}" + (f" ({update['reason']})" if update.get("reason") else ""),
                flush=True,
            )
        forecast, forecast_info = module.forecast_state(state, X, Y, target_date, cl_config)
        validate_delivery_index(forecast.index, require_complete_days=True)
        member_forecasts[name] = forecast
        member_info[name] = {
            "state_covers_through": state.covers_through.isoformat(),
            "updates_this_run": [
                {k: u.get(k) for k in ("covers_through", "kind", "reason") if u.get(k)}
                for u in updates
            ],
            **forecast_info,
            "mean_eur_per_mwh": float(forecast["y_pred"].mean()),
        }
        base._atomic_frame(output_dir / f"{stem}_{name}.csv", forecast, index=True)
        print(f"LSTM_CL {spec.name} {name}: mean forecast {forecast['y_pred'].mean():.2f} EUR/MWh", flush=True)

    first_member = next(iter(member_forecasts.values()))
    forecast = pd.DataFrame(
        {
            "y_pred": np.mean([f["y_pred"].to_numpy(dtype=float) for f in member_forecasts.values()], axis=0),
            "y_true": first_member["y_true"].to_numpy(dtype=float),
        },
        index=first_member.index,
    )
    validate_delivery_index(forecast.index, require_complete_days=True)
    if not np.isfinite(forecast["y_pred"].to_numpy(dtype=float)).all():
        raise ValueError("LSTM forecast has non-finite values.")
    quantile_forecast, quantile_metadata = base.build_operational_persistence_quantile_fallback(
        prices, target_date, lag=spec.horizon_days, point_forecast=forecast,
        quantiles=targets.quantile.quantiles,
    )
    return forecast, quantile_forecast, quantile_metadata, member_info, target_source


def _icon_d2_published(config: OperationalConfig, day: date, forecast_time: datetime) -> bool:
    """True if the ICON-D2 store holds a run of ``day`` that was complete at ``forecast_time``."""
    for run in ICON_D2_HISTORY_RUNS:
        start = datetime.combine(day - timedelta(days=1), time(int(run)), dt_timezone.utc)
        if start + ICON_D2_READY_AFTER > forecast_time:
            continue
        try:
            if consolidated_delivery_available(
                config.icon_cluster_dir(5), delivery_date=day, run_hour=run, timezone=config.timezone,
            ):
                return True
        except (ValueError, FileNotFoundError, KeyError):
            return False
    return False


def prepare_forecast_day_weather(
    config: OperationalConfig,
    spec: SlotSpec,
    target_date: date,
    issue_date: date,
    run_hour: str,
    forecast_time: datetime,
) -> list[Path]:
    """Weather of the days between the last known prices and the target day (D-2/D-3).

    Chronos-2 forecasts every day from D-h+1 to D. A day X uses the stored
    ICON-D2 run of X-1 if one was complete at ``forecast_time`` (the D-1 slots
    of the same morning store it), otherwise the slot's ICON-EU run, kept in
    ``lead_d{k}`` with k = X - (D-h) like the D-k slot's own target day (so
    D-3 and D-2 share the D-1 day of the noon batch). Returns the ICON-EU
    stores, nearest lead first.
    """
    stores = []
    for k in range(1, spec.horizon_days):
        day = spec.issue_day(target_date) + timedelta(days=k)
        stores.append(icon_eu.icon_eu_cluster_dir(config, k, 5))
        if _icon_d2_published(config, day, forecast_time):
            continue
        if icon_eu.icon_eu_delivery_available(config, day, k, run_hour):
            continue
        icon_eu.prepare_target_icon_eu(
            config, day, horizon_days=k, issue_date=issue_date, run_hour=run_hour,
            delete_raw=config.delete_dwd_raw_after_preprocess,
        )
    stores.append(icon_eu.icon_eu_cluster_dir(config, spec.horizon_days, 5))
    return stores


def _same_mtus(a: pd.Index, b: pd.Index) -> bool:
    def key(index: pd.Index) -> list[tuple[str, int]]:
        return [(pd.Timestamp(d).date().isoformat(), int(m)) for d, m in index]

    return key(a) == key(b)


def _with_lightgbm(
    config: OperationalConfig,
    spec: SlotSpec,
    target_date: date,
    run_hour: str,
    prices: pd.DataFrame,
    output_dir: Path,
    stem: str,
    forecast: Optional[pd.DataFrame],
    quantile_forecast: Optional[pd.DataFrame],
    *,
    quantiles: Sequence[float],
    lstm_error: Optional[str] = None,
    chronos_runner=None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Weighted mean of LightGBM, the LSTMs and Chronos-2 (D-3/D-2 12:00).

    Weights ``lightgbm_slots.ensemble_weights`` (default 0.4 / 0.3 / 0.3). Each
    model runs on its own; the weights of those that fail (or have weight 0)
    go to the others in proportion, so any one model is a fallback for the
    rest; if all fail the slot fails. ``chronos_runner()`` returns the
    Chronos-2 forecast and its info (None: no Chronos-2). Quantiles: pooled
    persistence residuals around the submitted point forecast. Every model's
    forecast is kept next to it (``*_lstm*.csv``, ``*_lightgbm.csv``,
    ``*_chronos2.csv``).
    """
    index = forecast.index if forecast is not None else make_delivery_index([target_date])
    weights = lightgbm_slots.ensemble_weights(spec.name)
    points: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    info: dict = {}
    if forecast is not None:
        points["lstm"] = forecast["y_pred"].to_numpy(dtype=float)
    else:
        errors["lstm"] = lstm_error or "no LSTM forecast"
    if weights["lightgbm"] > 0:
        try:
            lightgbm_point, info = lightgbm_slots.forecast(
                config, spec, prices, target_date, index, preferred_run=run_hour
            )
            points["lightgbm"] = lightgbm_point["y_pred"].to_numpy(dtype=float)
            base._atomic_frame(output_dir / f"{stem}_lightgbm.csv", lightgbm_point, index=True)
        except Exception as exc:  # noqa: BLE001 - the other models are still valid
            errors["lightgbm"] = base._exception_summary(exc)
            print(f"WARNING: LightGBM failed: {errors['lightgbm']}", flush=True)
    chronos_info: dict = {}
    if chronos_runner is not None and weights["chronos2"] > 0:
        try:
            chronos, chronos_info = chronos_runner()
            if not _same_mtus(chronos.index, index):
                raise ValueError("Chronos-2 and LSTM/LightGBM forecasts cover different MTUs.")
            points["chronos2"] = chronos["y_pred"].to_numpy(dtype=float)
        except Exception as exc:  # noqa: BLE001 - the other models are still valid
            errors["chronos2"] = base._exception_summary(exc)
            print(f"WARNING: Chronos-2 failed: {errors['chronos2']}", flush=True)
    for name in list(points):
        if not np.isfinite(points[name]).all():
            errors[name] = "non-finite values"
            del points[name]
    used = {name: weights[name] for name in points if weights[name] > 0}
    if not used:
        raise RuntimeError(f"No model with a forecast and a positive weight for {spec.name}: {errors}")
    total = sum(used.values())
    applied = {name: w / total for name, w in used.items()}
    means = {name: float(values.mean()) for name, values in points.items()}
    if set(applied) == {"lstm"}:
        print(f"WARNING: only the LSTMs left for {spec.name}, submitting them: {errors}", flush=True)
        return forecast, quantile_forecast, {
            "used": False, "submitted": "lstm", "error": errors.get("lightgbm"), "errors": errors,
            "weights_configured": weights, "weights_applied": applied, "means_eur_per_mwh": means,
            "chronos2": chronos_info,
        }
    point = pd.DataFrame(
        {
            "y_pred": sum(applied[name] * points[name] for name in applied),
            "y_true": forecast["y_true"].to_numpy(dtype=float) if forecast is not None else np.nan,
        },
        index=index,
    )
    validate_delivery_index(point.index, require_complete_days=True)
    point_quantiles, quantile_metadata = base.build_operational_persistence_quantile_fallback(
        prices, target_date, lag=spec.horizon_days, point_forecast=point, quantiles=quantiles,
    )
    if forecast is not None:
        base._atomic_frame(output_dir / f"{stem}_lstm.csv", forecast, index=True)
        base._atomic_frame(output_dir / f"{stem}_lstm_quantiles.csv", quantile_forecast, index=True)
    print(
        f"{spec.name} ensemble: "
        + ", ".join(f"{name} {means[name]:.2f} x {applied.get(name, 0.0):.2f}" for name in points)
        + (f"; failed: {', '.join(errors)}" if errors else "")
        + f" -> submitted mean {point['y_pred'].mean():.2f} EUR/MWh",
        flush=True,
    )
    return point, point_quantiles, {
        "used": "lightgbm" in applied,
        "submitted": "+".join(sorted(applied)),
        **info,
        "weights_configured": weights,
        "weights_applied": applied,
        "means_eur_per_mwh": means,
        "errors": errors,
        "quantile_method": quantile_metadata,
        "lstm_error": lstm_error,
        "chronos2": chronos_info,
    }


def _run_slot_chronos(
    config: OperationalConfig,
    spec: SlotSpec,
    target_date: date,
    run_hour: str,
    output_dir: Path,
    stem: str,
    *,
    forecast_time: datetime,
    issue_date: Optional[date] = None,
) -> tuple[pd.DataFrame, dict, chronos_ensemble.ChronosModel, Optional[str]]:
    """Run the slot's Chronos-2 model; return (forecast, info, model, FCR fallback). Raises on failure."""
    model = chronos_ensemble.SLOT_MODELS[spec.name]
    fcr_fallback = None
    fcr_csv = None
    if model.uses_fcr:
        try:
            fcr_csv = load_fcr(config, spec, target_date)
        except Exception as exc:  # noqa: BLE001 - run the model without FCR
            if model.fallback is None:
                raise
            fcr_fallback = base._exception_summary(exc)
            print(
                f"WARNING: FCR capacity prices unavailable ({fcr_fallback}); "
                f"Chronos-2 {model.fallback.slot} without FCR",
                flush=True,
            )
            model = model.fallback
    if model.horizon_days != spec.horizon_days:
        raise ValueError(
            f"Chronos-2 model {model.slot} forecasts {model.horizon_days} day(s), slot needs {spec.horizon_days}."
        )
    if spec.weather_model == "icon-eu":
        icon_eu_dirs = prepare_forecast_day_weather(
            config, spec, target_date, issue_date or spec.issue_day(target_date), run_hour,
            forecast_time,
        )
        icon_runs = ICON_D2_HISTORY_RUNS
        icon_eu_runs = tuple(dict.fromkeys([run_hour, *ICON_EU_HISTORY_RUNS]))
    else:
        icon_eu_dirs, icon_eu_runs = [], ()
        icon_runs = tuple(dict.fromkeys([run_hour, *ICON_D2_HISTORY_RUNS]))
    chronos, info = chronos_ensemble.run_chronos(
        repo_root=config.repo_root,
        slot=spec.name,
        target_date=target_date,
        forecast_time=forecast_time,
        price_csv=config.entsoe_price_cache_dir / "prices_da.csv",
        load_csv=config.entsoe_load_cache_dir / "load_forecast.csv",
        exaa_csv=config.exaa_price_cache_dir / "prices_exaa.csv" if spec.use_exaa else None,
        icon_dir=config.icon_cluster_dir(5),
        era5_dir=base._lstm_era5_weather_root(config) / "c5",
        runs=icon_runs,
        icon_ready_minutes=ICON_D2_READY_AFTER.total_seconds() / 60,
        output_csv=output_dir / f"{stem}_chronos2.csv",
        icon_eu_dirs=icon_eu_dirs,
        icon_eu_runs=icon_eu_runs,
        icon_eu_ready_minutes=ICON_EU_READY_AFTER.total_seconds() / 60,
        fcr_csv=fcr_csv,
        model=model,
    )
    return chronos, info, model, fcr_fallback


def _with_chronos(
    config: OperationalConfig,
    spec: SlotSpec,
    target_date: date,
    run_hour: str,
    output_dir: Path,
    stem: str,
    forecast: Optional[pd.DataFrame],
    quantile_forecast: Optional[pd.DataFrame],
    *,
    forecast_time: datetime,
    issue_date: Optional[date] = None,
    quantiles: Sequence[float] = (),
    lstm_error: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Combine the LSTM forecast with Chronos-2; on any Chronos failure keep the LSTMs.

    Ensemble slots average both, Chronos-only slots (weight 1) submit
    Chronos-2. The LSTM-only forecast is kept next to it (``*_lstm*.csv``).
    Without an LSTM forecast (``forecast`` None, they failed) Chronos-2 is
    submitted alone with its quantiles at ``quantiles``; if it fails too the
    slot fails.
    """
    lstm_available = forecast is not None
    if lstm_available:
        base._atomic_frame(output_dir / f"{stem}_lstm.csv", forecast, index=True)
        base._atomic_frame(output_dir / f"{stem}_lstm_quantiles.csv", quantile_forecast, index=True)
    else:
        # Chronos-2 alone: weight 1 on a zero placeholder reuses combine's checks.
        index = make_delivery_index([target_date])
        forecast = pd.DataFrame({"y_pred": 0.0, "y_true": np.nan}, index=index)
        quantile_forecast = pd.DataFrame(
            {f"q{level:.3f}": 0.0 for level in sorted(quantiles)}, index=index
        )
    model = chronos_ensemble.SLOT_MODELS[spec.name]
    fcr_fallback = None
    try:
        weight = chronos_ensemble.chronos_weight(spec.name) if lstm_available else 1.0
        chronos, info, model, fcr_fallback = _run_slot_chronos(
            config, spec, target_date, run_hour, output_dir, stem,
            forecast_time=forecast_time, issue_date=issue_date,
        )
        only_until = chronos_ensemble.chronos_only_until_hour()
        weights = chronos_ensemble.mtu_weights(forecast.index, weight, only_until)
        point, quantiles = chronos_ensemble.combine(forecast, quantile_forecast, chronos, weights)
    except Exception as exc:  # noqa: BLE001 - the LSTM forecast is still valid
        if not lstm_available:
            raise RuntimeError(
                f"LSTMs ({lstm_error}) and Chronos-2 ({base._exception_summary(exc)}) both failed."
            ) from exc
        print(f"WARNING: Chronos-2 failed, submitting the LSTMs only: {base._exception_summary(exc)}", flush=True)
        return forecast, quantile_forecast, {"used": False, "model": model.slot, "error": base._exception_summary(exc)}
    print(
        f"Chronos-2 {model.slot} ({model.covariates}, {model.horizon_days} day(s)): mean "
        f"{chronos['y_pred'].mean():.2f} EUR/MWh in {info.get('total_seconds', float('nan')):.0f} s; "
        + (
            "submitted alone" if weight == 1.0 else
            f"Chronos weight {weight:.2f} (1.00 before {only_until:02d}:00)"
        )
        + f" -> mean {point['y_pred'].mean():.2f} EUR/MWh",
        flush=True,
    )
    return point, quantiles, {
        "used": True,
        "model": model.slot,
        "covariates": model.covariates,
        "horizon_days": model.horizon_days,
        "chronos_only": model.chronos_only,
        "fcr_fallback": fcr_fallback,
        "weight_chronos2": weight,
        "weight_lstm": 1 - weight,
        "chronos2_only_until_hour": only_until,
        "combination": (
            "Chronos-2 median and quantiles alone (LSTMs only as fallback)" if model.chronos_only else
            "weighted mean of point (LSTM mean, Chronos median) and of each quantile; "
            "Chronos alone in the delivery hours before chronos2_only_until_hour"
        ),
        "lstm_mean_eur_per_mwh": float(forecast["y_pred"].mean()) if lstm_available else None,
        "lstm_error": lstm_error,
        "chronos2_mean_eur_per_mwh": float(chronos["y_pred"].mean()),
        "chronos2": info,
    }


def run_slot_with_fallback(config: OperationalConfig, spec: SlotSpec, targets: ArenaTargets, **kwargs):
    """Run a slot; if its EXAA never arrives, submit the d1_1100 models instead."""
    try:
        return execute_slot_pipeline(config, spec, targets, **kwargs)
    except ExaaUnavailableError as exc:
        fallback = get_slot(EXAA_FALLBACK_SLOT)
        print(
            f"WARNING: {exc}. Submitting the {fallback.label} models (same inputs without "
            f"EXAA) for {spec.label}.",
            flush=True,
        )
        with interprocess_lock(
            config.output_root / "locks" / f"lstm_cl_{fallback.name}.lock",
            description=f"pipeline lstm_cl_{fallback.name}",
        ):
            result = execute_slot_pipeline(
                config, fallback, targets, submission_stream=spec.submission_stream,
                output_spec=spec, **kwargs,
            )
        result["exaa_fallback"] = str(exc)
        return result


# ====================================================================
# Targets, batch execution and CLI
# ====================================================================
def resolve_slot_targets(
    config: OperationalConfig,
    spec: SlotSpec,
    *,
    target_date: Optional[date],
    submit: bool,
    now: datetime,
) -> ArenaTargets:
    """Resolve the challenges for the slot's own target day.

    All slots submit to the same DE-LU challenges (default 2/8): Energy Arena
    accepts submissions from 7 days before a deadline, evaluates the latest
    valid one, and separates information-cutoff tracks by submission time.
    ``ENERGY_ARENA_*_CHALLENGE_ID_<SLOT>`` can override the IDs per slot.
    The submission deadline is the earlier of the challenge deadline and the
    slot's own deadline, so a late run never submits into a later track.
    """
    point_override, quantile_override = spec.challenge_ids()
    point_id = point_override or config.arena_point_challenge_id
    quantile_id = quantile_override or config.arena_quantile_challenge_id
    expected = target_date or spec.default_target(now, config.timezone)
    targets = resolve_targets(
        api_base=config.arena_api_base_url,
        point_challenge_id=point_id,
        quantile_challenge_id=quantile_id,
        api_key=config.arena_api_key,
        requested_target_date=expected,
    )
    slot_deadline = spec.deadline_at(expected, config.timezone)

    def capped(challenge):
        return replace(challenge, deadline=min(challenge.deadline, slot_deadline))

    return ArenaTargets(point=capped(targets.point), quantile=capped(targets.quantile))


def _wait_for_weather(config: OperationalConfig, spec: SlotSpec, target_date: date) -> None:
    """Sleep until the planned weather run should be complete (bounded by the deadline)."""
    _, hour, ready = planned_weather_run(spec, target_date, config.timezone)
    latest = spec.deadline_at(target_date, config.timezone) - processing_margin()
    wake = min(ready + timedelta(minutes=2), latest)
    seconds = (wake - _now()).total_seconds()
    if seconds > 0:
        print(
            f"{spec.name}: waiting {seconds / 60:.0f} min for {spec.weather_model.upper()} "
            f"{hour} UTC (until {wake.astimezone():%H:%M})",
            flush=True,
        )
        time_module.sleep(seconds)


EXAA_EXPECTED_BEFORE_DEADLINE = timedelta(minutes=25)  # conservative; ENTSO-E has EXAA at ~11:15


def order_slots(config: OperationalConfig, specs: Sequence[SlotSpec], now: datetime) -> list[SlotSpec]:
    """Order by the time each slot's newest inputs are expected to be complete.

    Weather: nominal completion of the planned run. EXAA slots additionally
    wait for EXAA (expected ~25 min before the deadline), so they go last and
    cannot delay slots that are ready earlier.
    """
    def key(spec: SlotSpec):
        target = spec.default_target(now, config.timezone)
        _, _, ready = planned_weather_run(spec, target, config.timezone)
        if spec.use_exaa:
            ready = max(ready, spec.deadline_at(target, config.timezone) - EXAA_EXPECTED_BEFORE_DEADLINE)
        return (max(ready, now), spec.use_exaa, -spec.horizon_days)
    return sorted(specs, key=key)


def _print_slots(config: OperationalConfig, now: datetime) -> None:
    for spec in SLOTS.values():
        target = spec.default_target(now, config.timezone)
        runs = spec.weather_runs(target, tz=config.timezone)
        point_override, quantile_override = spec.challenge_ids()
        point_id = point_override or config.arena_point_challenge_id
        quantile_id = quantile_override or config.arena_quantile_challenge_id
        print(
            f"{spec.name:8s} {spec.label:10s} target {target}  lags d-{spec.horizon_days},"
            f"d-{spec.horizon_days + 1},d-7  EXAA={'yes' if spec.use_exaa else 'no '}  "
            f"load={spec.load_mode:10s} weather={spec.weather_model} "
            f"{runs[0][0]} {runs[0][1]}Z  challenges={point_id or '-'}/{quantile_id or '-'}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slot", nargs="+", choices=tuple(SLOTS), metavar="SLOT",
                        help=f"one or more of: {', '.join(SLOTS)}")
    parser.add_argument("--list", action="store_true", help="Show all slots and their inputs.")
    parser.add_argument("--pretrain", action="store_true", help="Pretrain the slots once on ERA5.")
    parser.add_argument(
        "--pretrain-start", type=date.fromisoformat, default=base.LSTM_ERA5_PRETRAIN_START_DATE
    )
    parser.add_argument("--target-date", type=date.fromisoformat,
                        help="Only with a single slot (testing).")
    parser.add_argument("--no-submit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wait", action="store_true",
                        help="Do not wait for planned weather runs (use what is complete now).")
    parser.add_argument(
        "--start-at", type=lambda v: datetime.strptime(v, "%H:%M").time(), metavar="HH:MM",
        help="Wait until this time in TARGET_TIMEZONE (Europe/Berlin) before starting; "
             "lets a scheduler in another time zone fire early (e.g. across DST shifts).",
    )
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-submit", action="store_true")
    return parser


def _run_logged(config: OperationalConfig, stream: str, argv, action) -> dict:
    """Run one slot under its lock with its own replace-on-run log file."""
    config.output_root.mkdir(parents=True, exist_ok=True)
    log_path = base.pipeline_log_path(config, stream)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Pipeline log: {base._display_path(config, log_path)}", flush=True)
    lock_path = config.output_root / "locks" / f"{stream.removesuffix('_pretrain')}.lock"
    with interprocess_lock(lock_path, description=f"pipeline {stream}"):
        with log_path.open("w", encoding="utf-8") as log:
            original_stdout, original_stderr = sys.stdout, sys.stderr
            sys.stdout = base._Tee(original_stdout, log)
            sys.stderr = base._Tee(original_stderr, log)
            try:
                print(f"started_at={_now().isoformat()}")
                print(f"command={base._redacted_command(list(argv or sys.argv[1:]))}")
                summary = action()
                print(json.dumps(summary, indent=2, default=str))
                print(f"completed_at={_now().isoformat()}")
                print("status=success")
                return summary
            except BaseException:
                print(f"failed_at={_now().isoformat()}")
                print("status=failed")
                traceback.print_exc()
                raise
            finally:
                sys.stdout, sys.stderr = original_stdout, original_stderr


def main(argv: Optional[Sequence[str]] = None, repo_root: Optional[Path] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    config = load_operational_config(root)
    if args.start_at and not (args.list or args.dry_run):
        wait_until_local_start(args.start_at, config.timezone)
    start = _now()
    if args.list:
        _print_slots(config, start)
        return 0
    if not args.slot:
        parser.error("--slot is required (or use --list)")
    specs = [get_slot(name) for name in dict.fromkeys(args.slot)]
    if args.target_date and len(specs) > 1:
        parser.error("--target-date requires a single slot")

    failures: dict[str, str] = {}
    if args.pretrain:
        for spec in specs:
            if args.dry_run:
                for name, module in slot_members(spec.name):
                    print(f"{spec.name} {name}: {member_store(config, module).root}")
                continue
            try:
                _run_logged(
                    config, f"lstm_cl_{spec.name}_pretrain", argv,
                    lambda spec=spec: execute_slot_pretrain(config, spec, start_date=args.pretrain_start),
                )
            except Exception as exc:  # noqa: BLE001 - continue with the other slots
                failures[spec.name] = base._exception_summary(exc)
        return _report(failures, len(specs))

    submit = config.submit_to_arena and not args.no_submit
    ordered = specs if len(specs) == 1 else order_slots(config, specs, start)
    if len(ordered) > 1:
        print("Slot order: " + ", ".join(s.name for s in ordered), flush=True)
    for spec in ordered:
        try:
            now = _now()
            targets = resolve_slot_targets(config, spec, target_date=args.target_date, submit=submit, now=now)
            if args.dry_run:
                print(f"\n{spec.label} ({spec.name}), deadline {spec.deadline_at(targets.target_date, config.timezone)}")
                print(f"  target {targets.target_start.isoformat()}  challenges {targets.point.challenge_id}/{targets.quantile.challenge_id}")
                runs = spec.weather_runs(targets.target_date, tz=config.timezone)
                print("  weather candidates: " + ", ".join(f"{spec.weather_model} {i} {h}Z" for i, h in runs[:4]))
                for name, module in slot_members(spec.name):
                    store = member_store(config, module)
                    state = "pretrained" if store.has_pretrained() else "MISSING (run --pretrain)"
                    print(f"  {name}: {store.root} [{state}]")
                if chronos_ensemble.enabled_for(spec.name):
                    model = chronos_ensemble.SLOT_MODELS[spec.name]
                    for role, candidate in (("chronos2", model), ("  without FCR", model.fallback)):
                        if candidate is None:
                            continue
                        directory = chronos_ensemble.model_dir(config.repo_root, candidate.slot)
                        ready = (directory / "adapter_config.json").is_file()
                        print(
                            f"  {role}: {directory} ({candidate.covariates}) [{'ok' if ready else 'MISSING'}]"
                            + (f", weight {chronos_ensemble.chronos_weight(spec.name):.2f}"
                               if candidate is model and not lightgbm_slots.enabled_for(spec.name) else "")
                        )
                if lightgbm_slots.enabled_for(spec.name):
                    ready = lightgbm_slots.model_ready(config.repo_root, spec.name)
                    print(
                        f"  lightgbm: {lightgbm_slots.model_dir(config.repo_root, spec.name)} "
                        f"[{'ok' if ready else 'MISSING'}]"
                    )
                    weights = lightgbm_slots.ensemble_weights(spec.name)
                    print(
                        "  submitted: " + " + ".join(f"{w:.2f} {name}" for name, w in weights.items())
                        + " (a failing model's weight goes to the others)"
                    )
                print(f"  submit: {submit}")
                continue
            if not args.no_wait and args.target_date is None:
                _wait_for_weather(config, spec, targets.target_date)
            _run_logged(
                config, f"lstm_cl_{spec.name}", argv,
                lambda spec=spec, targets=targets: run_slot_with_fallback(
                    config, spec, targets, submit=submit, force_download=args.force_download,
                    force_submit=args.force_submit,
                    now=None if args.target_date is None else datetime.combine(
                        spec.issue_day(args.target_date), spec.deadline, start.tzinfo
                    ),
                ),
            )
        except Exception as exc:  # noqa: BLE001 - every slot is independent
            failures[spec.name] = base._exception_summary(exc)
            print(f"ERROR {spec.name}: {failures[spec.name]}", flush=True)
    return _report(failures, len(ordered))


MAX_START_WAIT = timedelta(hours=3)


def wait_until_local_start(start_at: time, tz: str, now: Optional[datetime] = None) -> float:
    """Sleep until ``start_at`` on today's date in ``tz``; return the seconds waited.

    A scheduler in another time zone (e.g. a VM on Pacific time) fires at the
    earliest local equivalent of the Berlin start time; the difference to
    Berlin changes when the US and EU switch daylight saving time on
    different dates, and this wait absorbs it. Starts that are already late
    run immediately; waits longer than three hours indicate a misconfigured
    trigger and are refused.
    """
    zone = ZoneInfo(tz)
    current = (now or _now()).astimezone(zone)
    start = datetime.combine(current.date(), start_at, zone)
    seconds = (start - current).total_seconds()
    if seconds <= 0:
        return 0.0
    if seconds > MAX_START_WAIT.total_seconds():
        raise RuntimeError(
            f"--start-at {start_at:%H:%M} ({tz}) is {seconds / 3600:.1f} h away; check the task trigger."
        )
    print(f"Waiting {seconds / 60:.0f} min until {start_at:%H:%M} {tz}", flush=True)
    time_module.sleep(seconds)
    return seconds


def _report(failures: dict[str, str], total: int) -> int:
    if failures:
        print(f"{len(failures)} of {total} slot(s) failed: " + "; ".join(f"{k}: {v}" for k, v in failures.items()))
        return 1
    return 0


__all__ = [
    "ExaaUnavailableError",
    "execute_slot_pipeline",
    "execute_slot_pretrain",
    "load_slot_market_data",
    "main",
    "member_store",
    "order_slots",
    "prepare_slot_weather",
    "resolve_slot_targets",
    "run_slot_with_fallback",
    "slot_weather",
]
