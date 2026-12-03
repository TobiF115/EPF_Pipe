"""Chronos-2 (LoRA fine-tuned) as second ensemble member of the D-1 slots.

The model itself runs in its own Python >= 3.10 environment
(``CHRONOS2_PYTHON``, default ``research/chronos2/.venv``) through
``python -m pipeline.chronos2.infer``; the pipeline environment only starts
that process and combines the result with the LSTM forecast
(``pipeline.chronos2.ensemble``). Research, backtests and fine-tuning:
``research/chronos2/``.
"""
