"""Submission slots of the custom-loss LSTM ensemble and their information sets.

Each slot is one Energy Arena submission time for delivery day ``D``. What a
slot may use is determined by when each input is published (all times
Europe/Berlin unless marked UTC; observed on opendata.dwd.de, ENTSO-E and in
the pipeline logs, December 2026):

=====================  ===================================================
Input                  Availability
=====================  ===================================================
EPEX DE-LU prices D    after the SDAC auction, ~12:45-13:00 on D-1
                       -> at a 12:00 deadline on D-k the latest known
                       delivery day is D-k (lags D-k, D-k-1, D-7)
EXAA prices D          auction 10:15 on D-1; on ENTSO-E (sequence 2) only
                       around 11:30-11:40 -> usable only at D-1 12:00
ENTSO-E DA load D      legally due by D-1 10:00 (gate closure - 2 h); not
                       published on D-2 -> required from D-1 11:00, used
                       when present and replaced by the D-7 forecast
                       otherwise at D-1 07:00-10:00
ENTSO-E week-ahead     daily min/max of D (A31), released weekly for the
load D                 following week -> used at D-2/D-3; D-7 values when
                       the target week is not released yet
ICON-D2 (2.2 km)       runs every 3 h, +48 h; last regular-grid file
                       ~1 h 21 min after the run (e.g. 03 UTC -> 04:21 UTC)
ICON-EU (6.5 km)       00/06/12/18 UTC to +120 h (hourly to +78 h, then
                       3-hourly); complete ~3 h 25 min after the run
MOSMIX_S / _L          station forecasts (KMZ/XML), +240 h; S hourly at
                       ~+42 min, L at 03/09/15/21 UTC ~+1 h 15 min. Global
                       radiation only (no direct/diffuse split), stations
                       instead of a grid -> not used (would need a new
                       preprocessing and a station-to-cluster mapping)
=====================  ===================================================

ICON-D2 does not reach far enough for D at D-2/D-3 (06 UTC D-2 + 48 h = D
06 UTC), so those slots use ICON-EU, which carries the same four fields
(U_10M, V_10M, ASWDIR_S, ASWDIFD_S) and is aggregated to the same clusters.

The weather run of a slot is chosen at run time: the newest run that covers
the whole delivery day and whose nominal completion plus
``PROCESSING_MARGIN`` lies before the deadline. Because the deadline is a
local time, the chosen run follows daylight-saving time automatically
(e.g. D-1 09:00 = 08 UTC in winter -> ICON-D2 06 UTC, 07 UTC in summer ->
ICON-D2 03 UTC).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone as dt_timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from pipeline.lstm_custom_loss.common import MODEL_ROOT

LOAD_MODES = ("required", "optional", "week_ahead", "none")
WEATHER_MODELS = ("icon-d2", "icon-eu")

# Observed publication delays (time from nominal run start to the last file).
ICON_D2_RUN_HOURS = ("00", "03", "06", "09", "12", "15", "18", "21")
ICON_D2_READY_AFTER = timedelta(hours=1, minutes=25)
ICON_D2_MAX_LEAD_HOURS = 48
ICON_EU_RUN_HOURS = ("00", "06", "12", "18")
ICON_EU_READY_AFTER = timedelta(hours=3, minutes=25)
ICON_EU_MAX_LEAD_HOURS = 120


def processing_margin() -> timedelta:
    """Time reserved for download, aggregation, model updates and submission."""
    return timedelta(minutes=int(os.getenv("LSTM_SLOT_PROCESSING_MARGIN_MINUTES", "30")))


@dataclass(frozen=True)
class SlotSpec:
    """One submission time and the inputs available at it."""

    name: str
    label: str
    horizon_days: int
    deadline: time
    use_exaa: bool
    load_mode: str
    weather_model: str
    fixed_run_hour: Optional[str] = None
    legacy: bool = False

    def __post_init__(self) -> None:
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be at least 1.")
        if self.load_mode not in LOAD_MODES:
            raise ValueError(f"load_mode must be one of {LOAD_MODES}.")
        if self.weather_model not in WEATHER_MODELS:
            raise ValueError(f"weather_model must be one of {WEATHER_MODELS}.")
        if self.use_exaa and self.horizon_days != 1:
            raise ValueError("Target-day EXAA prices exist only on D-1.")

    # ---------------------------------------------------------------- paths
    @property
    def model_root(self) -> Path:
        """Parent of the three member directories (relative to the repo)."""
        return MODEL_ROOT if self.legacy else MODEL_ROOT / self.name

    def model_dir(self, member: str) -> Path:
        return self.model_root / member

    @property
    def submission_stream(self) -> str:
        return "lstm_custom_loss_mean" if self.legacy else f"lstm_custom_loss_{self.name}"

    # ------------------------------------------------------------ challenges
    @property
    def point_challenge_env(self) -> str:
        return f"ENERGY_ARENA_POINT_CHALLENGE_ID_{self.name.upper()}"

    @property
    def quantile_challenge_env(self) -> str:
        return f"ENERGY_ARENA_QUANTILE_CHALLENGE_ID_{self.name.upper()}"

    def challenge_ids(self) -> tuple[Optional[str], Optional[str]]:
        """Configured (point, quantile) challenge IDs of this slot, if any."""
        point = os.getenv(self.point_challenge_env, "").strip() or None
        quantile = os.getenv(self.quantile_challenge_env, "").strip() or None
        return point, quantile

    # --------------------------------------------------------------- timing
    def issue_day(self, target_date: date) -> date:
        """Calendar day of the submission deadline."""
        return target_date - timedelta(days=self.horizon_days)

    def deadline_at(self, target_date: date, tz: str = "Europe/Berlin") -> datetime:
        return datetime.combine(self.issue_day(target_date), self.deadline, ZoneInfo(tz))

    def default_target(self, now: datetime, tz: str = "Europe/Berlin") -> date:
        """Delivery day of the next deadline of this slot after ``now``."""
        local = now.astimezone(ZoneInfo(tz))
        issue = local.date() if local.time() < self.deadline else local.date() + timedelta(days=1)
        return issue + timedelta(days=self.horizon_days)

    def weather_runs(
        self,
        target_date: date,
        *,
        tz: str = "Europe/Berlin",
        now: Optional[datetime] = None,
    ) -> list[tuple[date, str]]:
        """Candidate (issue day UTC, run hour) pairs, newest first.

        A run qualifies if it covers the whole delivery day and its nominal
        completion plus the processing margin lies before the deadline (and,
        with ``now``, it should already be complete).
        """
        if self.fixed_run_hour is not None:
            return [(target_date - timedelta(days=1), self.fixed_run_hour)]
        if self.weather_model == "icon-d2":
            hours, ready, max_lead = ICON_D2_RUN_HOURS, ICON_D2_READY_AFTER, ICON_D2_MAX_LEAD_HOURS
        else:
            hours, ready, max_lead = ICON_EU_RUN_HOURS, ICON_EU_READY_AFTER, ICON_EU_MAX_LEAD_HOURS
        zone = ZoneInfo(tz)
        delivery_start = datetime.combine(target_date, time(0), zone).astimezone(dt_timezone.utc)
        delivery_end = datetime.combine(
            target_date + timedelta(days=1), time(0), zone
        ).astimezone(dt_timezone.utc)
        cutoff = self.deadline_at(target_date, tz).astimezone(dt_timezone.utc) - processing_margin()
        if now is not None:
            cutoff = min(cutoff, now.astimezone(dt_timezone.utc))
        candidates: list[tuple[datetime, date, str]] = []
        for offset in range(0, self.horizon_days + 2):
            issue = self.issue_day(target_date) - timedelta(days=offset)
            for hour in hours:
                start = datetime.combine(issue, time(int(hour)), dt_timezone.utc)
                if start + ready > cutoff:
                    continue
                # Solar needs the hour before the first quarter-hour as well.
                if start > delivery_start - timedelta(hours=1):
                    continue
                if start + timedelta(hours=max_lead) < delivery_end:
                    continue
                candidates.append((start, issue, hour))
        return [(issue, hour) for _, issue, hour in sorted(candidates, reverse=True)]


def _slot(name: str, label: str, horizon: int, hh: int, **kw) -> SlotSpec:
    return SlotSpec(name=name, label=label, horizon_days=horizon, deadline=time(hh), **kw)


SLOTS: dict[str, SlotSpec] = {
    spec.name: spec
    for spec in (
        _slot("d3_1200", "D-3 12:00", 3, 12, use_exaa=False, load_mode="week_ahead", weather_model="icon-eu"),
        _slot("d2_1200", "D-2 12:00", 2, 12, use_exaa=False, load_mode="week_ahead", weather_model="icon-eu"),
        _slot("d1_0700", "D-1 07:00", 1, 7, use_exaa=False, load_mode="optional", weather_model="icon-d2"),
        _slot("d1_0800", "D-1 08:00", 1, 8, use_exaa=False, load_mode="optional", weather_model="icon-d2"),
        _slot("d1_0900", "D-1 09:00", 1, 9, use_exaa=False, load_mode="optional", weather_model="icon-d2"),
        _slot("d1_1000", "D-1 10:00", 1, 10, use_exaa=False, load_mode="optional", weather_model="icon-d2"),
        _slot("d1_1100", "D-1 11:00", 1, 11, use_exaa=False, load_mode="required", weather_model="icon-d2"),
        # The former run_pipeline.py --lstm-cl-daily models: same inputs, model
        # directories and challenge IDs 2/8; now with the newest ICON-D2 run
        # (09 UTC in winter, 06 UTC in summer) instead of a fixed 06 UTC run.
        _slot(
            "d1_1200", "D-1 12:00", 1, 12, use_exaa=True, load_mode="required",
            weather_model="icon-d2", legacy=True,
        ),
    )
}


def get_slot(name: str) -> SlotSpec:
    try:
        return SLOTS[name]
    except KeyError:
        raise ValueError(f"Unknown slot {name!r}; choose from {', '.join(SLOTS)}.") from None


__all__ = [
    "ICON_D2_READY_AFTER",
    "ICON_EU_READY_AFTER",
    "LOAD_MODES",
    "SLOTS",
    "SlotSpec",
    "get_slot",
    "processing_margin",
]
