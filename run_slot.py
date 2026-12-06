#!/usr/bin/env python3
"""Forecasts for all submission slots (D-3 12:00 ... D-1 12:00).

Custom-loss LSTMs in every slot; Chronos-2 alone at D-3/D-2 12:00 and D-1
07:00/09:00, LSTM + Chronos-2 ensemble at D-1 11:00/12:00 (LSTMs as fallback).

Examples::

    python run_slot.py --list
    python run_slot.py --slot d2_1200 --pretrain
    python run_slot.py --slot d1_0700 --no-submit
"""

from pipeline.operational.slot_runner import main


if __name__ == "__main__":
    raise SystemExit(main())
