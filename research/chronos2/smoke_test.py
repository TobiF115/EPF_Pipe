"""Load Chronos-2, forecast dummy data once and report runtime and peak RAM.

    research/chronos2/.venv/Scripts/python.exe research/chronos2/smoke_test.py
"""

from __future__ import annotations

import argparse
import threading
import time

import numpy as np
import psutil
import torch
from chronos import Chronos2Pipeline


class PeakRss:
    """Sample the process RSS in a background thread."""

    def __init__(self, interval: float = 0.05) -> None:
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.interval = interval

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self) -> "PeakRss":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="amazon/chronos-2")
    parser.add_argument("--context", type=int, default=8192)
    args = parser.parse_args()

    torch.set_num_threads(psutil.cpu_count(logical=False) or 1)
    with PeakRss() as rss:
        start = time.perf_counter()
        pipeline = Chronos2Pipeline.from_pretrained(args.model, device_map="cpu", torch_dtype=torch.float32)
        load_seconds = time.perf_counter() - start
        config = pipeline.model.chronos_config
        print(f"model {args.model}: max context {config.context_length}, "
              f"output patch {config.output_patch_size}, quantiles {list(config.quantiles)}")

        steps = np.arange(args.context + 96)
        rng = np.random.default_rng(0)
        price = (80 + 30 * np.sin(2 * np.pi * steps / 96) + rng.normal(0, 5, len(steps))).astype(np.float32)
        load = (50_000 + 8_000 * np.sin(2 * np.pi * steps / 96)).astype(np.float32)
        inputs = [{
            "target": price[: args.context],
            "past_covariates": {"load": load[: args.context]},
            "future_covariates": {"load": load[args.context:]},
        }]
        start = time.perf_counter()
        with torch.no_grad():
            quantiles, mean = pipeline.predict_quantiles(
                inputs, prediction_length=96, quantile_levels=[0.1, 0.5, 0.9]
            )
        predict_seconds = time.perf_counter() - start
    print(f"quantile tensor {tuple(quantiles[0].shape)}, mean {tuple(mean[0].shape)}")
    print(f"load {load_seconds:.1f} s, one forecast {predict_seconds:.2f} s, "
          f"peak RSS {rss.peak / 2**30:.2f} GiB, threads {torch.get_num_threads()}")


if __name__ == "__main__":
    main()
