"""D-1 10:00: model 2, custom-loss LSTM with daily rolling-window fine-tuning.

Same update rule as ``pipeline/lstm_custom_loss/rolling_window.py`` (fine-tune
on the last ``window_days`` complete days after each new delivery day),
adapted to this slot (horizon 1 day(s), see ``../spec.py``): at the
deadline prices are known through D-1, so the state for target D covers
D-1 and the window ends there.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from pipeline.lstm_custom_loss.common import (
    CustomLossLSTMConfig,
    ModelState,
    ModelStore,
    advance,
)
from pipeline.lstm_custom_loss.common import forecast_state as _forecast_state
from pipeline.lstm_custom_loss.rolling_window import rolling_update_state
from pipeline.lstm_custom_loss.slots.spec import get_slot

SLOT = get_slot("d1_1000")
MEMBER = "rolling_window"
MODEL_NAME = "lstm_cl_rolling_d1_1000"
MODEL_DIR = SLOT.model_dir(MEMBER)


def advance_state(
    store: ModelStore,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    target_date: date,
    config: CustomLossLSTMConfig = CustomLossLSTMConfig(),
    *,
    day_metadata=None,
) -> tuple[ModelState, list[dict]]:
    return advance(
        store, X, Y, target_date, config, rolling_update_state,
        day_metadata=day_metadata, horizon_days=SLOT.horizon_days,
    )


def first_required_feature_day(
    store: ModelStore,
    target_date: date,
    config: CustomLossLSTMConfig = CustomLossLSTMConfig(),
) -> date:
    state = store.load_latest(not_after=target_date - timedelta(days=SLOT.horizon_days))
    first_update = state.covers_through + timedelta(days=1)
    return min(
        first_update - timedelta(days=config.window_days - 1),
        target_date - timedelta(days=config.bias_window_days),
    )


def forecast_state(
    state: ModelState,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    target_date: date,
    config: CustomLossLSTMConfig = CustomLossLSTMConfig(),
) -> tuple[pd.DataFrame, dict]:
    return _forecast_state(state, X, Y, target_date, config, horizon_days=SLOT.horizon_days)


__all__ = ["MEMBER", "MODEL_DIR", "MODEL_NAME", "SLOT", "advance_state",
           "first_required_feature_day", "forecast_state", "rolling_update_state"]
