"""Chronos-2 in the submission slots (pipeline environment).

* D-1 11:00 and 12:00: Chronos-2 (load forecast + ICON-D2, at 12:00 also
  EXAA) with weight 0.7 at 11:00 (0.3 the slot's LSTMs) and 1 at 12:00 by
  default; ``CHRONOS2_WEIGHT_<SLOT>`` changes the weight. With weight 1 the
  LSTMs are only the fallback.
* D-3 12:00, D-2 12:00, D-1 07:00 and D-1 09:00: Chronos-2 alone (weight 1;
  the LSTMs are only the fallback if Chronos-2 fails). These models see the
  slot's weather (ICON-D2, at D-2/D-3 ICON-EU) and weekday/holiday dummies,
  no load forecast (not published before these deadlines), and forecast the
  ``horizon_days`` days from the last known prices to the target day.
* FCR capacity price (``*_fcr`` covariates, ``pipeline.fcr``): supported but
  not used by any slot (it did not improve the 09:00/11:00 backtest, see
  research/chronos2/README.md). A slot model with FCR needs a ``fallback``
  without it: the FCR auction of the target day closes on D-1 08:00, and if
  its results are not public before the slot's cut-off, the fallback runs.

The slot's LSTM forecast (mean of three members, persistence residual
quantiles) and the fine-tuned Chronos-2 forecast are averaged per MTU: the
point forecast is the weighted mean of the LSTM point and the Chronos median,
every quantile the weighted mean of both quantiles at the same level
(Vincentisation, so the quantiles cannot cross). Chronos-2 gets a per-slot
weight (default 0.7 at 11:00, 1 = Chronos-2 alone elsewhere) and the whole forecast in the
delivery hours before ``CHRONOS2_ONLY_UNTIL_HOUR`` (default 6, i.e.
00:00-06:00, where the LSTMs are weak). Chronos-2 runs in its own environment
(``CHRONOS2_PYTHON``) via ``python -m pipeline.chronos2.infer``.

Settings (environment / ``.env``):

* ``CHRONOS2_ENSEMBLE``        ``true`` (default) / ``false``
* ``CHRONOS2_WEIGHT_D1_1100``  weight of Chronos-2 at 11:00, 0..1 (default 0.7;
                               also used by the 12:00 slot's no-EXAA fallback)
* ``CHRONOS2_WEIGHT_D1_1200``  weight of Chronos-2 at 12:00, 0..1 (default 1)
* ``CHRONOS2_WEIGHT``          one weight for both ensemble slots (overrides the
                               defaults, not the per-slot variables; not used by
                               the Chronos-only slots)
* ``CHRONOS2_WEIGHT_<SLOT>``   e.g. ``CHRONOS2_WEIGHT_D2_1200``: also changes a
                               Chronos-only slot (default 1)
* ``CHRONOS2_ONLY_UNTIL_HOUR``  Chronos-2 alone from 00:00 to this local hour
                               (default 6; 0 = never)
* ``CHRONOS2_PYTHON``          interpreter of the Chronos environment
                               (default ``research/chronos2/.venv``)
* ``CHRONOS2_TIMEOUT_SECONDS`` limit of one Chronos run (default 600)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

MODEL_ROOT = Path("results/operational/chronos2")
MTUS_PER_HOUR = 4
CHRONOS_LEVELS = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                  0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)


@dataclass(frozen=True)
class ChronosModel:
    slot: str               # model directory results/operational/chronos2/<slot>
    covariates: str         # covariate set of pipeline.chronos2.infer
    horizon_days: int = 1   # days from the last known prices to the target day
    chronos_only: bool = False
    fallback: Optional["ChronosModel"] = None   # same slot without FCR if FCR is unavailable

    @property
    def uses_fcr(self) -> bool:
        return self.covariates.endswith("_fcr")

    @property
    def uses_load(self) -> bool:
        return not self.covariates.startswith("weather_calendar")


# Which Chronos-2 model serves which slot.
SLOT_MODELS = {
    "d1_1100": ChronosModel("d1_1100", "full"),   # load + ICON-D2 weather
    "d1_1200": ChronosModel("d1_1200", "exaa"),   # ... + EXAA
    # Chronos-only slots: ICON weather + weekday/holiday dummies, one model per
    # horizon. D-1 07:00 and 09:00 have the same training data (they differ
    # only in the ICON-D2 run used live), so they share the 1-day model.
    "d1_0700": ChronosModel("d1_0700_0900", "weather_calendar", 1, chronos_only=True),
    "d1_0900": ChronosModel("d1_0700_0900", "weather_calendar", 1, chronos_only=True),
    "d2_1200": ChronosModel("d2_1200", "weather_calendar", 2, chronos_only=True),
    "d3_1200": ChronosModel("d3_1200", "weather_calendar", 3, chronos_only=True),
}


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be true or false.")


def enabled_for(slot: str) -> bool:
    return slot in SLOT_MODELS and _flag("CHRONOS2_ENSEMBLE", True)


# Chronos-2 weight per slot. 11:00: 0.7 since 2026-12-09, together with the
# median bias correction of the LSTMs (CustomLossLSTMConfig.bias_statistic),
# which removed most of their upward bias; on 24 days 14.11.-9.12. (without
# 3.12.) RMSE 42.3 vs 45.0 for Chronos-2 alone (with the 00-06 rule).
# 1 from 2026-12-07 to 12-09 (before: 0.8 at 11:00, 0.6 at 12:00): with the
# mean correction the LSTMs missed the 2026-12-05 drop by +101 EUR/MWh.
DEFAULT_WEIGHTS = {"d1_1100": 0.7, "d1_1200": 1.0}
DEFAULT_WEIGHTS.update({slot: 1.0 for slot, model in SLOT_MODELS.items() if model.chronos_only})
DEFAULT_WEIGHT = 1.0


def chronos_weight(slot: Optional[str] = None) -> float:
    """``CHRONOS2_WEIGHT_<SLOT>``, else ``CHRONOS2_WEIGHT``, else the slot default.

    Chronos-only slots ignore ``CHRONOS2_WEIGHT`` (it tunes the ensembles).
    """
    chronos_only = slot in SLOT_MODELS and SLOT_MODELS[slot].chronos_only
    names = ([f"CHRONOS2_WEIGHT_{slot.upper()}"] if slot else []) + ([] if chronos_only else ["CHRONOS2_WEIGHT"])
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            break
    else:
        name, value = "default", str(DEFAULT_WEIGHTS.get(slot or "", DEFAULT_WEIGHT))
    weight = float(value)
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"Chronos-2 weight ({name}) must be between 0 and 1.")
    return weight


def chronos_only_until_hour() -> int:
    value = os.getenv("CHRONOS2_ONLY_UNTIL_HOUR", "").strip()
    hour = int(value) if value else 6
    if not 0 <= hour <= 24:
        raise ValueError("CHRONOS2_ONLY_UNTIL_HOUR must be between 0 and 24.")
    return hour


def mtu_weights(index: pd.MultiIndex, weight: float, only_until_hour: int) -> np.ndarray:
    """Chronos weight per MTU: ``weight``, 1 for local delivery hours < ``only_until_hour``."""
    mtus = np.asarray(index.get_level_values("mtu"), dtype=int)
    return np.where(mtus <= only_until_hour * MTUS_PER_HOUR, 1.0, weight)


def chronos_python(repo_root: Path) -> Path:
    configured = os.getenv("CHRONOS2_PYTHON", "").strip()
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else repo_root / path
    venv = repo_root / "research" / "chronos2" / ".venv"
    return venv / ("Scripts/python.exe" if sys.platform.startswith("win") else "bin/python")


def model_dir(repo_root: Path, slot: str) -> Path:
    return repo_root / MODEL_ROOT / slot / "model"


def run_chronos(
    *,
    repo_root: Path,
    slot: str,
    target_date: date,
    forecast_time: datetime,
    price_csv: Path,
    load_csv: Optional[Path],
    exaa_csv: Optional[Path],
    icon_dir: Path,
    era5_dir: Optional[Path],
    runs: Sequence[str],
    icon_ready_minutes: float,
    output_csv: Path,
    icon_eu_dirs: Sequence[Path] = (),
    icon_eu_runs: Sequence[str] = (),
    icon_eu_ready_minutes: Optional[float] = None,
    fcr_csv: Optional[Path] = None,
    model: Optional[ChronosModel] = None,
) -> tuple[pd.DataFrame, dict]:
    """Run ``pipeline.chronos2.infer`` in the Chronos environment; return its forecast.

    ``model`` overrides the slot's model (its FCR fallback).
    """
    model = model or SLOT_MODELS[slot]
    python = chronos_python(repo_root)
    if not python.is_file():
        raise FileNotFoundError(f"Chronos-2 interpreter not found: {python} (set CHRONOS2_PYTHON).")
    directory = model_dir(repo_root, model.slot)
    if not (directory / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No Chronos-2 model in {directory}.")
    command = [
        str(python), "-m", "pipeline.chronos2.infer",
        "--model-dir", str(directory), "--covariates", model.covariates,
        "--target-date", target_date.isoformat(), "--forecast-time", forecast_time.isoformat(),
        "--price-csv", str(price_csv),
        "--icon-dir", str(icon_dir), "--runs", *runs,
        "--icon-ready-minutes", f"{icon_ready_minutes:g}", "--output", str(output_csv),
        "--horizon-days", str(model.horizon_days),
    ]
    if model.uses_load:
        if load_csv is None:
            raise ValueError(f"The {model.covariates} Chronos-2 model needs the load cache.")
        command += ["--load-csv", str(load_csv)]
    if icon_eu_dirs:
        command += ["--icon-eu-dir", *map(str, icon_eu_dirs)]
        if icon_eu_runs:
            command += ["--icon-eu-runs", *icon_eu_runs]
        if icon_eu_ready_minutes is not None:
            command += ["--icon-eu-ready-minutes", f"{icon_eu_ready_minutes:g}"]
    if model.covariates == "exaa":
        if exaa_csv is None:
            raise ValueError("The EXAA Chronos-2 model needs the EXAA cache.")
        command += ["--exaa-csv", str(exaa_csv)]
    if model.uses_fcr:
        if fcr_csv is None:
            raise ValueError(f"The {model.covariates} Chronos-2 model needs the FCR cache.")
        command += ["--fcr-csv", str(fcr_csv)]
    if era5_dir is not None:
        command += ["--era5-dir", str(era5_dir)]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    timeout = float(os.getenv("CHRONOS2_TIMEOUT_SECONDS", "") or 600)
    completed = subprocess.run(
        command, cwd=str(repo_root), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    if completed.returncode != 0:
        tail = "\n".join((completed.stderr or completed.stdout).strip().splitlines()[-8:])
        raise RuntimeError(f"Chronos-2 exited with code {completed.returncode}:\n{tail}")
    forecast = pd.read_csv(output_csv, parse_dates=["delivery_date"]).set_index(["delivery_date", "mtu"])
    info = json.loads(output_csv.with_suffix(".json").read_text(encoding="utf-8"))
    return forecast, info


def quantiles_at(chronos: pd.DataFrame, levels: Sequence[float]) -> pd.DataFrame:
    """Chronos quantiles at the requested levels (linear between native levels)."""
    native = np.array(CHRONOS_LEVELS)
    values = chronos[[f"q{level:.3f}" for level in native]].to_numpy(dtype=float)
    out = {}
    for level in levels:
        if not native[0] <= level <= native[-1]:
            raise ValueError(f"Quantile {level} lies outside the Chronos-2 levels {native[0]}..{native[-1]}.")
        out[f"q{level:.3f}"] = np.array([np.interp(level, native, row) for row in values])
    return pd.DataFrame(out, index=chronos.index)


def combine(
    lstm_point: pd.DataFrame,
    lstm_quantiles: pd.DataFrame,
    chronos: pd.DataFrame,
    weight: Union[float, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weighted LSTM/Chronos point and quantile forecasts on the LSTM index.

    ``weight`` is the Chronos weight, one value or one per MTU.
    """
    def key(index: pd.MultiIndex) -> list[tuple[str, int]]:
        return [(pd.Timestamp(d).date().isoformat(), int(m)) for d, m in index]

    if key(chronos.index) != key(lstm_point.index) or key(lstm_quantiles.index) != key(lstm_point.index):
        raise ValueError("Chronos-2 and LSTM forecasts cover different MTUs.")
    columns = [c for c in lstm_quantiles.columns if c.startswith("q")]
    levels = [float(c[1:]) for c in columns]
    chronos_q = quantiles_at(chronos, levels)
    weight = np.broadcast_to(np.asarray(weight, dtype=float), (len(lstm_point),))
    if np.any((weight < 0) | (weight > 1)):
        raise ValueError("Chronos-2 weights must lie between 0 and 1.")

    point = lstm_point.copy()
    point["y_pred"] = (1 - weight) * lstm_point["y_pred"].to_numpy(dtype=float) + weight * chronos["y_pred"].to_numpy(dtype=float)
    quantiles = lstm_quantiles.copy()
    for column in columns:
        quantiles[column] = (1 - weight) * lstm_quantiles[column].to_numpy(dtype=float) + weight * chronos_q[column].to_numpy()
    values = quantiles[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(point["y_pred"].to_numpy(dtype=float)).all():
        raise ValueError("Ensemble forecast contains non-finite values.")
    if np.any(np.diff(values, axis=1) < 0):
        raise ValueError("Ensemble quantiles cross.")
    return point, quantiles
