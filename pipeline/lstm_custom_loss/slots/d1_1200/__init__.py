"""D-1 12:00 submission slot: three custom-loss LSTMs (see ``../spec.py``).

* EPEX lags (roles d1/d2/d7): D-1, D-2, D-7; seven-day mean ending D-1
* target-day EXAA: yes
* ENTSO-E day-ahead load: required
* weather: ICON-D2, newest run complete before the deadline
* models: results/operational/mlp/lstm_custom_loss/<member>
"""

from pipeline.lstm_custom_loss.slots.d1_1200 import adaptive, pretrained_only, rolling_window
from pipeline.lstm_custom_loss.slots.spec import get_slot

SLOT = get_slot("d1_1200")
MEMBERS = (
    ("pretrained_only", pretrained_only),
    ("rolling_window", rolling_window),
    ("adaptive", adaptive),
)
