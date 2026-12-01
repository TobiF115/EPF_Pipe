"""D-1 08:00: model 3, custom-loss LSTM with validated single-day updates.

Same update rule as ``pipeline/lstm_custom_loss/adaptive.py`` (train a
candidate on the new day, accept it only if the RMSE on the previous
``validation_days`` improves), adapted to this slot (horizon 1 day(s), see
``../spec.py``): the newest day that can be learned before the deadline is
D-1.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from pipeline.lstm_custom_loss.adaptive import adaptive_update_state
from pipeline.lstm_custom_loss.common import (
    CustomLossLSTMConfig,
    ModelState,
    ModelStore,
    advance,
)
from pipeline.lstm_custom_loss.common import forecast_state as _forecast_state
from pipeline.lstm_custom_loss.slots.spec import get_slot

SLOT = get_slot("d1_0800")
MEMBER = "adaptive"
MODEL_NAME = "lstm_cl_adaptive_d1_0800"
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
        store, X, Y, target_date, config, adaptive_update_state,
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
        first_update - timedelta(days=config.validation_days),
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


__all__ = ["MEMBER", "MODEL_DIR", "MODEL_NAME", "SLOT", "adaptive_update_state",
           "advance_state", "first_required_feature_day", "forecast_state"]
