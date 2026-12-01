"""Custom-loss LSTM ensembles for all Energy Arena submission times.

One sub-package per submission slot (``d3_1200`` ... ``d1_1200``), each with
the three members ``pretrained_only``, ``rolling_window`` and ``adaptive``.
The information set of every slot (price lags, EXAA, load, weather model and
run) is defined in ``spec.py``; the slot-specific feature matrices are built
in ``features.py``. ``d1_1200`` is the existing D-1 12:00 pipeline.

Run with ``python run_slot.py --slot <name> [--pretrain]``.
"""

from __future__ import annotations

from importlib import import_module

from pipeline.lstm_custom_loss.slots.spec import SLOTS, SlotSpec, get_slot


def slot_members(name: str) -> tuple:
    """((member name, module), ...) of one slot."""
    get_slot(name)
    return import_module(f"pipeline.lstm_custom_loss.slots.{name}").MEMBERS


__all__ = ["SLOTS", "SlotSpec", "get_slot", "slot_members"]
