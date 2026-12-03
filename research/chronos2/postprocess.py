"""Post-processing of finished Chronos-2 runs (no new model calls).

    research/chronos2/.venv/Scripts/python.exe research/chronos2/postprocess.py

* ``ensemble_<a>+<b>+...``: quantile averaging (Vincentisation) of several runs
* ``<run>_biascorr``: every quantile of day T shifted by the mean error of the
  previous ``--window`` delivery days (all <= T-1; their prices are known at
  the forecast time 11:30 on T-1, since they were auctioned on T-2)
* ``<run>_widened``: distance of every quantile to the median of day T scaled
  by the factor that minimised the pinball loss over all 21 quantiles on the
  previous ``--widen-window`` delivery days (same information set as above)

Each result is written like a run (``results/chronos2/<name>/forecast.csv``)
so ``evaluate.py --configs <name>`` scores it.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import RESULTS, load_chronos, truth  # noqa: E402


def write(name: str, frame: pd.DataFrame, runtime_from: list[str]) -> None:
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    frame.reset_index().to_csv(out / "forecast.csv", index=False)
    runtimes = [pd.read_csv(RESULTS / r / "runtime.csv") for r in runtime_from]
    combined = runtimes[0].copy()
    combined["seconds"] = sum(r.set_index("delivery_date")["seconds"] for r in runtimes).reindex(combined["delivery_date"]).to_numpy()
    combined["peak_rss_gib"] = np.max([r.set_index("delivery_date")["peak_rss_gib"].reindex(combined["delivery_date"]).to_numpy() for r in runtimes], axis=0)
    combined.to_csv(out / "runtime.csv", index=False)
    print(f"{name}: {frame.index.get_level_values(0).nunique()} days")


def ensemble(names: list[str]) -> pd.DataFrame:
    frames = [load_chronos(n) for n in names]
    common = frames[0].index
    for f in frames[1:]:
        common = common.intersection(f.index)
    columns = [c for c in frames[0].columns if c.startswith("q") or c in ("y_pred", "mean")]
    mean = sum(f.loc[common, columns] for f in frames) / len(frames)
    mean["y_pred"] = mean["q0.500"]
    return mean.sort_index()


def bias_corrected(name: str, window: int, actual: pd.DataFrame) -> pd.DataFrame:
    frame = load_chronos(name)
    error = (actual["y_true"].reindex(frame.index) - frame["y_pred"]).groupby(level=0).mean()
    days = frame.index.get_level_values(0).unique().sort_values()
    shift = {}
    for day in days:
        past = error[(error.index < day) & (error.index >= day - pd.Timedelta(days=window))].dropna()
        shift[day] = float(past.mean()) if len(past) >= window // 2 else 0.0
    offsets = pd.Series(shift).reindex(frame.index.get_level_values(0)).to_numpy()
    out = frame.copy()
    for column in [c for c in out.columns if c.startswith("q") or c in ("y_pred", "mean")]:
        out[column] = out[column].to_numpy() + offsets
    return out


WIDEN_FACTORS = np.round(np.arange(0.8, 2.01, 0.05), 2)


def _pinball(quantiles: np.ndarray, levels: np.ndarray, actual: np.ndarray) -> float:
    diff = actual[:, None] - quantiles
    return float(np.mean(np.maximum(levels * diff, (levels - 1) * diff)))


def widened(name: str, window: int, actual: pd.DataFrame) -> pd.DataFrame:
    frame = load_chronos(name)
    columns = sorted(c for c in frame.columns if c.startswith("q"))
    levels = np.array([float(c[1:]) for c in columns])
    y = actual["y_true"].reindex(frame.index)
    days = frame.index.get_level_values(0)
    unique = days.unique().sort_values()
    median = frame[["q0.500"]].to_numpy()
    spread = frame[columns].to_numpy() - median
    out = frame.copy()
    factors = {}
    for day in unique:
        past = (days < day) & (days >= day - pd.Timedelta(days=window)) & y.notna().to_numpy()
        factor = 1.0
        if days[past].nunique() >= window // 2:
            scores = [_pinball(median[past] + f * spread[past], levels, y.to_numpy()[past]) for f in WIDEN_FACTORS]
            factor = float(WIDEN_FACTORS[int(np.argmin(scores))])
        factors[day] = factor
        rows = days == day
        out.loc[rows, columns] = median[rows] + factor * spread[rows]
    out["y_pred"] = out["q0.500"]
    used = pd.Series(factors)
    print(f"{name}_widened: factor mean {used.mean():.2f}, range {used.min():.2f}..{used.max():.2f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ensemble", nargs="+", action="append", default=None,
                        help="runs to average (repeatable)")
    parser.add_argument("--biascorr", nargs="*", default=["main"])
    parser.add_argument("--window", type=int, default=14)
    parser.add_argument("--widen", nargs="+", default=[])
    parser.add_argument("--widen-window", type=int, default=28)
    args = parser.parse_args()

    actual = truth()
    for names in args.ensemble or [["main", "context_1024h", "context_512h"]]:
        names = [n for n in names if (RESULTS / n / "forecast.csv").exists()]
        if len(names) > 1:
            write("ensemble_" + "+".join(names), ensemble(names), names)
    for name in args.biascorr:
        if (RESULTS / name / "forecast.csv").exists():
            write(f"{name}_biascorr", bias_corrected(name, args.window, actual), [name])
    for name in args.widen:
        if (RESULTS / name / "forecast.csv").exists():
            write(f"{name}_widened", widened(name, args.widen_window, actual), [name])


if __name__ == "__main__":
    main()
