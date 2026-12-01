"""D-1 12:00: model 3, adaptive (existing pipeline, ``run_pipeline.py --lstm-cl-daily``).

Identical to ``pipeline/lstm_custom_loss/adaptive.py`` and its model
directory, so the running D-1 12:00 submission is unaffected.
"""

from pipeline.lstm_custom_loss.adaptive import *  # noqa: F401,F403
from pipeline.lstm_custom_loss.adaptive import (  # noqa: F401
    MODEL_DIR,
    MODEL_NAME,
    advance_state,
    first_required_feature_day,
    forecast_state,
)
from pipeline.lstm_custom_loss.slots.spec import get_slot

SLOT = get_slot("d1_1200")
MEMBER = "adaptive"
assert MODEL_DIR == SLOT.model_dir(MEMBER)
