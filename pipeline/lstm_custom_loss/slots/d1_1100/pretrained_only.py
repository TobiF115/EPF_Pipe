"""D-1 11:00: model 1, custom-loss LSTM pretrained once on ERA5, never updated.

Same model as ``pipeline/lstm_custom_loss/pretrained_only.py``, adapted to
this slot's information set (horizon 1 day(s), see ``../spec.py``): the
bias correction may only use delivery days up to D-1.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from pipeline.lstm_custom_loss.common import CustomLossLSTMConfig, ModelState, ModelStore
from pipeline.lstm_custom_loss.common import forecast_state as _forecast_state
from pipeline.lstm_custom_loss.slots.spec import get_slot

SLOT = get_slot("d1_1100")
MEMBER = "pretrained_only"
MODEL_NAME = "lstm_cl_pretrained_d1_1100"
MODEL_DIR = SLOT.model_dir(MEMBER)


def advance_state(
    store: ModelStore,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    target_date: date,
    config: CustomLossLSTMConfig = CustomLossLSTMConfig(),
    **_: object,
) -> tuple[ModelState, list[dict]]:
    """No updates: always the pretrained state."""
    state = store.load_pretrained()
    last_known = target_date - timedelta(days=SLOT.horizon_days)
    if state.covers_through > last_known:
        raise ValueError(
            f"The pretrained model covers {state.covers_through}, after {last_known}."
        )
    return state, []


def first_required_feature_day(
    store: ModelStore,
    target_date: date,
    config: CustomLossLSTMConfig = CustomLossLSTMConfig(),
) -> date:
    return target_date - timedelta(days=config.bias_window_days)


def forecast_state(
    state: ModelState,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    target_date: date,
    config: CustomLossLSTMConfig = CustomLossLSTMConfig(),
) -> tuple[pd.DataFrame, dict]:
    return _forecast_state(state, X, Y, target_date, config, horizon_days=SLOT.horizon_days)


__all__ = ["MEMBER", "MODEL_DIR", "MODEL_NAME", "SLOT", "advance_state",
           "first_required_feature_day", "forecast_state"]
