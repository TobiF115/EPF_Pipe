"""Evaluate the Chronos-2 runs (and optional LSTM forecasts) on common days.

    research/chronos2/.venv/Scripts/python.exe research/chronos2/evaluate.py \
        --lstm d1_1100=<dir> --lstm d1_1200=<dir>

Metrics come from ``evaluation/evaluation_core.py`` (MAE, RMSE, bias, pinball,
interval coverage); every model is scored on the same delivery days of each
period. Writes ``results/chronos2/metrics.csv`` / ``metrics.tex`` and two plots.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.evaluation_core import (  # noqa: E402
    QUANTILES as PROJECT_QUANTILES,
    aggregated_pinball_score,
    bias_point,
    empirical_coverage,
    mae_point,
    rmse_point,
)
from pipeline.lear.lear_model import build_daily_mtu_matrix  # noqa: E402

RESULTS = REPO_ROOT / "results" / "chronos2"
TZ = "Europe/Berlin"
CHRONOS_QUANTILES = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                     0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
PERIODS = {
    "Oct-Nov (1.10.-24.11.)": ("2026-10-01", "2026-11-30"),
    "November (1.-24.11.)": ("2026-11-01", "2026-11-30"),
    "LSTM out-of-sample (14.-24.11.)": ("2026-11-14", "2026-11-24"),
}


def truth() -> pd.DataFrame:
    prices = pd.read_csv(REPO_ROOT / "data/market/entsoe/prices_da.csv", index_col=0)
    prices.index = pd.to_datetime(prices.index, utc=True).tz_convert(TZ)
    daily = build_daily_mtu_matrix(prices["price_da"], "price")
    daily.index = pd.DatetimeIndex([d.date() for d in daily.index])
    long = daily.stack().rename("y_true").reset_index()
    long.columns = ["delivery_date", "mtu", "y_true"]
    long["mtu"] = long["mtu"].astype(int) + 1
    return long.set_index(["delivery_date", "mtu"])


def load_chronos(name: str) -> pd.DataFrame:
    frame = pd.read_csv(RESULTS / name / "forecast.csv", parse_dates=["delivery_date"])
    return frame.set_index(["delivery_date", "mtu"])


def load_lstm(directory: Path, slot: str) -> pd.DataFrame:
    points = sorted(directory.glob(f"forecast_*_lstm_custom_loss_{slot}.csv"))
    frames = []
    for path in points:
        point = pd.read_csv(path, parse_dates=["delivery_date"]).set_index(["delivery_date", "mtu"])
        quantile_path = path.with_name(path.stem + "_quantiles.csv")
        if quantile_path.exists():
            quantiles = pd.read_csv(quantile_path, parse_dates=["delivery_date"]).set_index(["delivery_date", "mtu"])
            point = point.join(quantiles[[c for c in quantiles.columns if c.startswith("q")]])
        frames.append(point.drop(columns=["y_true"], errors="ignore"))
    if not frames:
        raise FileNotFoundError(f"No LSTM forecasts for {slot} in {directory}.")
    return pd.concat(frames).sort_index()


def score(frame: pd.DataFrame) -> dict[str, float]:
    row = {
        "days": frame.index.get_level_values(0).nunique(),
        "MAE": mae_point(frame, "y_pred"),
        "RMSE": rmse_point(frame, "y_pred"),
        "Bias": bias_point(frame, "y_pred"),
    }
    if all(f"q{q:.3f}" in frame for q in PROJECT_QUANTILES):
        row["Pinball (5 q)"] = aggregated_pinball_score(frame, PROJECT_QUANTILES)
        row["PICP 80"] = empirical_coverage(frame, 0.1, 0.9)
    if all(f"q{q:.3f}" in frame for q in CHRONOS_QUANTILES):
        row["Pinball (21 q, CRPS approx.)"] = aggregated_pinball_score(frame, CHRONOS_QUANTILES)
        row["PICP 90"] = empirical_coverage(frame, 0.05, 0.95)
    return row


def to_latex(table: pd.DataFrame) -> str:
    columns = list(table.columns)
    lines = [r"\begin{tabular}{ll" + "r" * (len(columns) - 2) + "}", r"\toprule",
             " & ".join(columns) + r" \\", r"\midrule"]
    for _, row in table.iterrows():
        cells = [f"{v:.2f}" if isinstance(v, float) and not np.isnan(v) else ("--" if isinstance(v, float) else str(v))
                 for v in row]
        lines.append(" & ".join(cells).replace("%", r"\%") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def calibration_plot(models: dict[str, pd.DataFrame], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="ideal")
    for name, frame in models.items():
        levels = sorted(q for q in CHRONOS_QUANTILES if q < 0.5 and f"q{q:.3f}" in frame and f"q{1 - q:.3f}" in frame)
        if not levels:
            continue
        nominal = [1 - 2 * q for q in levels]
        empirical = [empirical_coverage(frame, q, round(1 - q, 2)) for q in levels]
        ax.plot(nominal, empirical, marker="o", ms=3, label=name)
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def week_plot(models: dict[str, pd.DataFrame], actual: pd.DataFrame, first: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    days = pd.date_range(first, periods=7, freq="D")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    sel = actual.loc[actual.index.get_level_values(0).isin(days)]
    x = np.arange(len(sel))
    ax.plot(x, sel["y_true"], color="black", lw=1.2, label="EPEX DE-LU")
    for name, frame in models.items():
        f = frame.reindex(sel.index)
        ax.plot(x, f["y_pred"], lw=1, label=f"{name} median")
        if "q0.100" in f and "q0.900" in f:
            ax.fill_between(x, f["q0.100"], f["q0.900"], alpha=0.2, label=f"{name} 80 %")
    ax.set_xticks(np.arange(0, len(sel), 96), [d.strftime("%a %d.%m.") for d in days[: len(sel) // 96]])
    ax.set_ylabel("EUR/MWh")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=None, help="default: every finished run")
    parser.add_argument("--lstm", action="append", default=[], metavar="SLOT=DIR")
    parser.add_argument("--week", default="2026-11-16")
    args = parser.parse_args()

    actual = truth()
    models: dict[str, pd.DataFrame] = {}
    runtime: dict[str, str] = {}
    configs = args.configs or sorted(p.parent.name for p in RESULTS.glob("*/forecast.csv"))
    for name in configs:
        if (RESULTS / name / "forecast.csv").exists():
            models[f"Chronos-2 {name}"] = load_chronos(name)
            rt = pd.read_csv(RESULTS / name / "runtime.csv")
            runtime[f"Chronos-2 {name}"] = f"{rt['seconds'].mean():.1f} s/day, peak {rt['peak_rss_gib'].max():.2f} GiB"
    for item in args.lstm:
        slot, directory = item.split("=", 1)
        models[f"LSTM {slot}"] = load_lstm(Path(directory), slot)

    rows = []
    for period, (first, last) in PERIODS.items():
        # The LSTM reforecasts exist only for their out-of-sample days; they
        # are scored in that period only, so they do not shrink the others.
        if period.startswith("LSTM") and not any(n.startswith("LSTM") for n in models):
            continue
        scored = {name: frame for name, frame in models.items()
                  if not name.startswith("LSTM") or period.startswith("LSTM out-of-sample")}
        in_period = actual.loc[(actual.index.get_level_values(0) >= first) & (actual.index.get_level_values(0) <= last)]
        days = set(in_period.index.get_level_values(0))
        for frame in scored.values():
            days &= set(frame.index.get_level_values(0))
        if not days:
            continue
        for name, frame in scored.items():
            joined = frame.join(actual, how="inner")
            joined = joined.loc[joined.index.get_level_values(0).isin(days)]
            rows.append({"Period": period, "Model": name, **score(joined), "Runtime": runtime.get(name, "")})
    table = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "metrics.csv", index=False)
    (RESULTS / "metrics.tex").write_text(to_latex(table.drop(columns=["Runtime"])), encoding="utf-8")

    month = []
    for name, frame in models.items():
        joined = frame.join(actual, how="inner")
        for key, part in joined.groupby(joined.index.get_level_values(0).to_period("M")):
            month.append({"Model": name, "Month": str(key), **score(part)})
    pd.DataFrame(month).to_csv(RESULTS / "metrics_by_month.csv", index=False)

    calibration_plot({k: v.join(actual, how="inner") for k, v in models.items()}, RESULTS / "calibration.png")
    week_plot({k: v for k, v in models.items() if k in ("Chronos-2 main", "LSTM d1_1100")}, actual, args.week,
              RESULTS / "example_week.png")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
