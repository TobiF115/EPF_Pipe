"""LSTM + Chronos-2 ensemble of the D-1 11:00 and 12:00 slots (pipeline environment).

The slot's LSTM forecast (mean of three members, persistence residual
quantiles) and the fine-tuned Chronos-2 forecast are averaged per MTU: the
point forecast is the weighted mean of the LSTM point and the Chronos median,
every quantile the weighted mean of both quantiles at the same level
(Vincentisation, so the quantiles cannot cross). Chronos-2 gets a per-slot
weight (default 0.8 at 11:00, 0.6 at 12:00) and the whole forecast in the
delivery hours before ``CHRONOS2_ONLY_UNTIL_HOUR`` (default 6, i.e.
00:00-06:00, where the LSTMs are weak). Chronos-2 runs in its own environment
(``CHRONOS2_PYTHON``) via ``python -m pipeline.chronos2.infer``.

Settings (environment / ``.env``):

* ``CHRONOS2_ENSEMBLE``        ``true`` (default) / ``false``
* ``CHRONOS2_WEIGHT_D1_1100``  weight of Chronos-2 at 11:00, 0..1 (default 0.8;
                               also used by the 12:00 slot's no-EXAA fallback)
* ``CHRONOS2_WEIGHT_D1_1200``  weight of Chronos-2 at 12:00, 0..1 (default 0.6)
* ``CHRONOS2_WEIGHT``          one weight for both slots (overrides the defaults,
                               not the per-slot variables)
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
    slot: str          # slot whose models are used (EXAA fallback: d1_1100)
    covariates: str    # covariate set of pipeline.chronos2.infer


# Which Chronos-2 model joins which slot's LSTMs.
SLOT_MODELS = {
    "d1_1100": ChronosModel("d1_1100", "full"),   # load + ICON-D2 weather
    "d1_1200": ChronosModel("d1_1200", "exaa"),   # ... + EXAA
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


# Chronos-2 weight per slot. Without EXAA the LSTMs lean on the last known
# prices and missed the 2026-12-05 drop by +101 EUR/MWh at 11:00 (Chronos +3);
# with EXAA at 12:00 the gap was smaller (+41 vs +14).
DEFAULT_WEIGHTS = {"d1_1100": 0.8, "d1_1200": 0.6}
DEFAULT_WEIGHT = 0.6


def chronos_weight(slot: Optional[str] = None) -> float:
    """``CHRONOS2_WEIGHT_<SLOT>``, else ``CHRONOS2_WEIGHT``, else the slot default."""
    names = ([f"CHRONOS2_WEIGHT_{slot.upper()}"] if slot else []) + ["CHRONOS2_WEIGHT"]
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
    load_csv: Path,
    exaa_csv: Optional[Path],
    icon_dir: Path,
    era5_dir: Optional[Path],
    runs: Sequence[str],
    icon_ready_minutes: float,
    output_csv: Path,
) -> tuple[pd.DataFrame, dict]:
    """Run ``pipeline.chronos2.infer`` in the Chronos environment; return its forecast."""
    model = SLOT_MODELS[slot]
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
        "--price-csv", str(price_csv), "--load-csv", str(load_csv),
        "--icon-dir", str(icon_dir), "--runs", *runs,
        "--icon-ready-minutes", f"{icon_ready_minutes:g}", "--output", str(output_csv),
    ]
    if model.covariates == "exaa":
        if exaa_csv is None:
            raise ValueError("The EXAA Chronos-2 model needs the EXAA cache.")
        command += ["--exaa-csv", str(exaa_csv)]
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
