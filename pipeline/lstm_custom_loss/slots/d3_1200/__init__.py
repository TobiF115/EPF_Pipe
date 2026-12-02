"""D-3 12:00 submission slot: three custom-loss LSTMs (see ``../spec.py``).

* EPEX lags (roles d1/d2/d7): D-3, D-4, D-7; seven-day mean ending D-3
* target-day EXAA: no (published after the deadline)
* ENTSO-E load: no (day-ahead load published only on D-1)
* weather: ICON-EU, newest run complete before the deadline
* models: results/operational/mlp/lstm_custom_loss/d3_1200/<member>
"""

from pipeline.lstm_custom_loss.slots.d3_1200 import adaptive, pretrained_only, rolling_window
from pipeline.lstm_custom_loss.slots.spec import get_slot

SLOT = get_slot("d3_1200")
MEMBERS = (
    ("pretrained_only", pretrained_only),
    ("rolling_window", rolling_window),
    ("adaptive", adaptive),
)
