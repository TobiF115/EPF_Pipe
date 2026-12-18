"""Copy of a data directory with ICON-EU wind scaled to the ICON-D2 level.

    forecast\\Scripts\\python.exe research/lstm_d2_d3/wind_adjust.py \\
        --src research/lstm_d2_d3/vm_data --dst research/lstm_d2_d3/vm_data_windadj

The source is only read. ``--dst`` gets a full copy of ``data/`` in which
``data/icon_eu/lead_d{k}/c5/u10|v10.parquet`` are multiplied by a factor per
store (lead k), cluster and delivery day; radiation and all other files are
copied unchanged. Scaling u and v by the same factor scales the wind speed and
keeps the direction.

Factor of delivery day d in store lead_dk (issued on d-k): ratio of the mean
wind speed of ICON-D2 06Z of D-1 to that of ICON-EU lead k over the delivery
days d' <= d-k (ICON-D2 06Z of d' is issued on d'-1, i.e. known before the
deadline on d-k) -> no information from after the issue time. With fewer than
``--min-days`` such days the factor is 1; it is clipped to [0.8, 1.5].
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CLUSTERS = [f"cluster_{k}" for k in range(5)]


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["delivery_date"] = frame["delivery_date"].astype(str)
    frame["issue_date"] = frame["issue_date"].astype(str)
    frame["run_hour"] = frame["run_hour"].astype(str).str.zfill(2)
    return frame


def daily_speed(u: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    """Mean wind speed per delivery day and cluster (latest run of each day)."""
    key = ["delivery_date", "issue_date", "run_hour", "timestamp"]
    merged = u.merge(v, on=key, suffixes=("_u", "_v"))
    for c in CLUSTERS:
        merged[c] = np.hypot(merged[f"{c}_u"], merged[f"{c}_v"])
    merged = merged.sort_values(["delivery_date", "issue_date", "run_hour"])
    last = merged.groupby("delivery_date")[["issue_date", "run_hour"]].last()
    merged = merged.join(last, on="delivery_date", rsuffix="_last")
    merged = merged[(merged["issue_date"] == merged["issue_date_last"]) & (merged["run_hour"] == merged["run_hour_last"])]
    return merged.groupby("delivery_date")[CLUSTERS].mean()


def factors(eu: pd.DataFrame, d2: pd.DataFrame, lead: int, min_days: int) -> pd.DataFrame:
    rows = {}
    for day in eu.index:
        cutoff = str(date.fromisoformat(day) - timedelta(days=lead))
        past = [d for d in eu.index if d <= cutoff and d in d2.index]
        if len(past) < min_days:
            rows[day] = pd.Series(1.0, index=CLUSTERS)
        else:
            rows[day] = (d2.loc[past].sum() / eu.loc[past].sum()).clip(0.8, 1.5)
        rows[day]["n_days"] = len(past)
    return pd.DataFrame(rows).T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--min-days", type=int, default=3)
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    if dst == src or src in dst.parents:
        raise SystemExit("--dst must lie outside --src")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src / "data", dst / "data")

    d2 = daily_speed(*(_read(src / "data/icon/c5" / f"{f}.parquet").query("run_hour == '06'") for f in ("u10", "v10")))
    report = {}
    for store in sorted((src / "data/icon_eu").glob("lead_d*")):
        lead = int(store.name.removeprefix("lead_d"))
        u, v = (_read(store / "c5" / f"{f}.parquet") for f in ("u10", "v10"))
        table = factors(daily_speed(u, v), d2, lead, args.min_days)
        for name, frame in (("u10", u), ("v10", v)):
            scale = table.loc[frame["delivery_date"], CLUSTERS].to_numpy()
            frame[CLUSTERS] = frame[CLUSTERS].to_numpy() * scale
            frame.to_parquet(dst / "data/icon_eu" / store.name / "c5" / f"{name}.parquet", index=False)
        # the history manifest checks file sizes: update them in the copy
        manifest_path = dst / "data/icon_eu" / store.name / "c5" / "dwd_history.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name in ("u10", "v10"):
            manifest["files"][name]["size"] = (manifest_path.parent / f"{name}.parquet").stat().st_size
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        report[store.name] = table.round(3).to_dict(orient="index")
        print(f"{store.name}: factors per delivery day (mean over clusters)")
        print(table.assign(mean=table[CLUSTERS].mean(axis=1))[["n_days", "mean"]].round(3).to_string())
    (dst / "wind_adjust_factors.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
