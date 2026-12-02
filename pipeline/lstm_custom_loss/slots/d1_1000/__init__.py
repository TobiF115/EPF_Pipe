"""D-1 10:00 submission slot: three custom-loss LSTMs (see ``../spec.py``).

* EPEX lags (roles d1/d2/d7): D-1, D-2, D-7; seven-day mean ending D-1
* target-day EXAA: no (published after the deadline)
* ENTSO-E day-ahead load: no (published only by 10:00 on D-1)
* weather: ICON-D2, newest run complete before the deadline
* models: results/operational/mlp/lstm_custom_loss/d1_1000/<member>
"""

from pipeline.lstm_custom_loss.slots.d1_1000 import adaptive, pretrained_only, rolling_window
from pipeline.lstm_custom_loss.slots.spec import get_slot

SLOT = get_slot("d1_1000")
MEMBERS = (
    ("pretrained_only", pretrained_only),
    ("rolling_window", rolling_window),
    ("adaptive", adaptive),
)
