"""LoRA fine-tuning of Chronos-2 on DE-LU history before the test period.

    research/chronos2/.venv/Scripts/python.exe research/chronos2/finetune.py --steps 300

Training series: 15-minute price with the compact covariates (load forecast,
total wind power proxy, total radiation; ``--covariates full``: load forecast
plus wind speed and radiation of the five clusters; ``exaa``: full plus the
EXAA price; ``weather_calendar``: wind speed and radiation of the five
clusters plus weekday and holiday dummies, no load, for the slots whose
deadline lies before the load forecast is published; ``full_fcr`` /
``weather_calendar_fcr``: the same plus the German FCR capacity price of the
delivery day, auctioned on D-1 08:00) from 2025-01-02 to
--train-end; the following month is the validation series. Weather before
2026-05-23 is ERA5 (reanalysis), afterwards ICON-D2 forecasts. Nothing after
--train-end + the validation month enters training, so the test period (from
2026-10-01) stays out of sample. ``--horizon-days h`` trains for a forecast of
h delivery days (prices known through D-h: D-2/D-3 slots). The model is
written to <output>/model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forecast import (  # noqa: E402
    COMPACT, DATASET, FULL_FCR, RESULTS, WEATHER, WEATHER_CALENDAR, WEATHER_CALENDAR_FCR, WITH_EXAA, PeakRss,
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from pipeline.chronos2.data import CALENDAR, calendar_covariates  # noqa: E402

COVARIATE_SETS = {
    "compact": COMPACT,
    "full": ("load_fc", *WEATHER),
    "exaa": WITH_EXAA,
    "weather_calendar": WEATHER_CALENDAR,
    "full_fcr": FULL_FCR,
    "weather_calendar_fcr": WEATHER_CALENDAR_FCR,
}
MTUS_PER_DAY = 96


def series(data: pd.DataFrame, first: str, last: str, covariates: tuple[str, ...]) -> dict:
    part = data.loc[first:last]
    if any(c in CALENDAR for c in covariates):
        part = part.join(calendar_covariates(part.index))
    return {
        "target": part["price"].to_numpy(np.float32),
        "past_covariates": {c: part[c].to_numpy(np.float32) for c in covariates},
        "future_covariates": {c: None for c in covariates},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--batch-size", type=int,
                        help="variates per batch (target + covariates; default 2 tasks = 2 x variates)")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--train-end", default="2026-08-31 21:45")   # UTC, end of 31.08. local
    parser.add_argument("--valid-end", default="2026-09-30 21:45")
    parser.add_argument("--output", type=Path, default=RESULTS / "finetuned")
    parser.add_argument("--covariates", choices=sorted(COVARIATE_SETS), default="compact")
    parser.add_argument("--horizon-days", type=int, default=1,
                        help="delivery days forecast at once (prediction length 96 x h)")
    args = parser.parse_args()

    from chronos import Chronos2Pipeline

    torch.set_num_threads(psutil.cpu_count(logical=False) or 1)
    data = pd.read_parquet(DATASET)
    covariates = COVARIATE_SETS[args.covariates]
    if args.batch_size is None:
        args.batch_size = 2 * (1 + len(covariates))
    train = [series(data, "2025-01-01 23:00", args.train_end, covariates)]
    valid = [series(data, "2025-01-01 23:00", args.valid_end, covariates)]
    base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu", dtype=torch.float32)

    with PeakRss() as rss:
        started = time.perf_counter()
        tuned = base.fit(
            train,
            prediction_length=MTUS_PER_DAY * args.horizon_days,
            validation_inputs=valid,
            finetune_mode="lora",
            context_length=args.context,
            learning_rate=args.learning_rate,
            num_steps=args.steps,
            batch_size=args.batch_size,
            output_dir=str(args.output),
            finetuned_ckpt_name="model",
            logging_steps=max(args.steps // 10, 1),
        )
        seconds = time.perf_counter() - started
    model_dir = args.output / "model"
    info = {**vars(args), "output": str(args.output), "seconds": round(seconds, 1),
            "peak_rss_gib": round(rss.peak / 2**30, 2), "covariates": list(covariates),
            "prediction_length": MTUS_PER_DAY * args.horizon_days}
    (args.output / "finetune.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"fine-tuned {args.steps} steps in {seconds / 60:.1f} min, peak {rss.peak / 2**30:.2f} GiB -> {model_dir}")


if __name__ == "__main__":
    main()
