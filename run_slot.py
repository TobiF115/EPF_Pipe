#!/usr/bin/env python3
"""Custom-loss LSTM forecasts for all submission slots (D-3 12:00 ... D-1 12:00).

Examples::

    python run_slot.py --list
    python run_slot.py --slot d2_1200 --pretrain
    python run_slot.py --slot d1_0700 --no-submit
"""

from pipeline.operational.slot_runner import main


if __name__ == "__main__":
    raise SystemExit(main())
