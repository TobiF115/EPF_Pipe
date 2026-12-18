"""Chronos-2 alone with another inference context, same inputs as backtest.py.

    forecast/Scripts/python.exe research/lstm_d2_d3/chronos_context.py --context 512 \
        --weather icon-eu --data research/lstm_d2_d3/vm_data --first 2026-12-04

Writes out/<mode>/chronos_ctx<N>/<slot>_<target>.csv (2048 = operational cache).
"""
import argparse
import sys
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt  # noqa: E402  (reads --weather/--data itself)

parser = argparse.ArgumentParser()
parser.add_argument("--context", type=int, required=True)
parser.add_argument("--first", type=date.fromisoformat, default=date(2026, 12, 4))
parser.add_argument("--last", type=date.fromisoformat, default=date(2026, 12, 18))
parser.add_argument("--slots", nargs="+", default=list(bt.SLOTS))
args, _ = parser.parse_known_args()
bt.CHRONOS_CONTEXT = args.context
icon_root = bt.MODE_OUT / "icon"
config = replace(bt.load_operational_config(bt.REPO), icon_data_root=icon_root,
                 entsoe_price_cache_dir=bt.DATA / "data" / "market" / "entsoe")
for slot in args.slots:
    for k in range((args.last - args.first).days + 1):
        target = args.first + timedelta(days=k)
        y = bt.chronos_forecast(config, slot, target, icon_root / "c5")
        print(f"ctx {args.context} {slot} {target}: mean {y.mean():.1f}", flush=True)
