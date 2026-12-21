# Custom-loss LSTMs for all submission times

Daily schedule (local time, Europe/Berlin):

| Task start | Slots | Deadline | Target |
|---|---|---|---|
| 06:30 | `d1_0700` | 07:00 | tomorrow |
| 07:30 | `d1_0800` | 08:00 | tomorrow |
| 08:30 | `d1_0900` | 09:00 | tomorrow |
| 09:30 | `d1_1000` | 10:00 | tomorrow |
| 10:30 | `d1_1100` | 11:00 | tomorrow |
| 11:15 | `d3_1200`, `d2_1200`, `d1_1200` | 12:00 | in 3, 2 and 1 days |

Every slot has its own folder with the three members of the custom-loss
ensemble, trained and updated separately, and submits the mean of the three
point forecasts for its own target day to the DE-LU challenges 2 (point) and
8 (quantiles); D-1 11:00 and 12:00 blend it with Chronos-2 (see
[below](#lstm--chronos-2-ensemble-d-1-1100-and-1200)), D-3/D-2 12:00 and
D-1 07:00/09:00 submit a fine-tuned Chronos-2 model alone and keep the LSTMs
as fallback (see [Chronos-2 alone](#chronos-2-alone-d-3d-2-1200-d-1-0700-and-0900)).
Energy Arena accepts submissions up to 7 days before a deadline,
scores the latest valid one and separates information-cutoff tracks by
submission time:

```text
pipeline/lstm_custom_loss/slots/
├── spec.py             # information set and weather-run choice of every slot
├── features.py         # slot-specific feature matrices (role-based price lags)
├── d3_1200/ d2_1200/ d1_0700/ … d1_1100/ d1_1200/
│   └── pretrained_only.py, rolling_window.py, adaptive.py
scripts/vm/register_tasks.ps1, run_slot_task.cmd     # Windows Task Scheduler

results/operational/mlp/lstm_custom_loss/<slot>/<member>/   # pretrained.npz + checkpoints
results/operational/mlp/lstm_custom_loss/<slot>/forecast_*  # daily forecasts
data/icon_eu/lead_d{2,3}/c5/                                # ICON-EU histories (D-2/D-3)
```

`d1_1200` keeps the models of the former `run_pipeline.py --lstm-cl-daily`
(`results/operational/mlp/lstm_custom_loss/<member>/`).

The network, loss, ERA5 pretraining and the two update rules are shared
(`../common.py`, `../rolling_window.py`, `../adaptive.py`). Per slot only the
inputs and the horizon `h` (days between the last delivery day with known
prices and the target) change. A state for target `D` covers `D-h`.

## What is available when

Observed on opendata.dwd.de, ENTSO-E and in the pipeline logs (Dec 2026).

| Input | Published | Consequence |
|---|---|---|
| EPEX DE-LU prices of `D` | ~12:45-13:00 on D-1 | at 12:00 on D-k the newest known day is D-k |
| EXAA prices of `D` | auction 10:15 on D-1; ENTSO-E ~11:15 | only D-1 12:00 |
| ENTSO-E day-ahead load of `D` (96 MTUs) | legally by 10:00 on D-1; not on D-2 | only D-1 11:00 and 12:00 (not an input at 07-10 h) |
| ENTSO-E week-ahead load of `D` (daily min/max) | weekly for the following week | not used (target week not always released at D-2/D-3) |
| ICON-D2, 2.2 km, +48 h | every 3 h; complete ~1 h 21 min after the run | D-1 slots; too short for D-2/D-3 |
| ICON-EU, 6.5 km, +120 h | 00/06/12/18 UTC; complete ~3 h 25 min after the run | D-2/D-3 (hourly to +78 h, 3-hourly after) |
| MOSMIX_S / MOSMIX_L | hourly ~+42 min / 4x daily, +240 h | not used: station KMZ/XML, global radiation only |

## Inputs of the three models per slot

All three members of a slot see the same inputs; they differ only in the
daily update (none / last 7 days / validated single day).

| Slot | EPEX lags d1/d2/d7 + 7-day mean | EXAA D | Load | Weather of D (winter / summer) |
|---|---|---|---|---|
| `d3_1200` | D-3, D-4, D-7; mean D-9..D-3 | – | – | ICON-EU 06Z of D-3 |
| `d2_1200` | D-2, D-3, D-7; mean D-8..D-2 | – | – | ICON-EU 06Z of D-2 |
| `d1_0700` | D-1, D-2, D-7; mean D-7..D-1 | – | – | ICON-D2 03Z / 03Z |
| `d1_0800` | D-1, D-2, D-7; mean D-7..D-1 | – | – | ICON-D2 03Z / 03Z |
| `d1_0900` | D-1, D-2, D-7; mean D-7..D-1 | – | – | ICON-D2 06Z / 03Z |
| `d1_1000` | D-1, D-2, D-7; mean D-7..D-1 | – | – | ICON-D2 06Z / 06Z |
| `d1_1100` | D-1, D-2, D-7; mean D-7..D-1 | – | day-ahead | ICON-D2 06Z / 06Z |
| `d1_1200` | D-1, D-2, D-7; mean D-7..D-1 | yes | day-ahead | ICON-D2 09Z / 06Z |

Since 4 December 2026 DWD serves both models only below
`opendata.dwd.de/weather/nwp/v1/m/<model>/p/<PARAM>/r/<run>/s/<step>.grib2`
on the native icosahedral grid (the old `icon-d2/grib` tree with the
regular lat-lon product is switched off). `pipeline/operational/dwd_v1.py`
downloads only the steps of the delivery day and gives every point of the
0.02 deg clustering the value of its nearest grid cell (cell centres from
`CLAT`/`CLON`, cached in `DWD_OPERATIONAL_RAW_ROOT/v1_grids`); the cluster
histories keep their format. On 5 December ICON-EU and ICON-D2 cluster means
agreed with correlations 0.96-0.996. Runs are complete about 1 h 05 min
(ICON-D2) and 3 h 10 min (ICON-EU) after the run start.

Weather features: C=5 clusters, hourly wind speed at 10 m (24 values) and
quarter-hourly direct and diffuse radiation (96 each) per cluster. Calendar:
weekday dummies, holiday, 15-minute-market flag.

The weather run is chosen at run time: the newest run that covers the whole
delivery day, is complete at least `LSTM_SLOT_PROCESSING_MARGIN_MINUTES`
(30) before the deadline and listed on the server; otherwise the next older
run. Training days without the slot's own forecast fall back to other stored
ICON-D2 runs and then to ERA5. Pretraining uses ERA5 for all slots.

The price-lag columns keep their names (`price_d1`, `price_d2`, `price_d7`) as
roles: "newest known day", "the day before", "same weekday a week ago". For
`h = 1` with EXAA and load the matrices are identical to those of the former
D-1 12:00 pipeline.

Quantiles: pooled persistence residuals with lag `h` around the ensemble mean.

ICON-EU wind correction (D-2/D-3 LSTMs only, `LSTM_ICON_EU_WIND_ADJUST`,
default on): ICON-EU at lead 2/3 days forecasts ~8 % / ~15 % less 10 m wind
than ICON-D2 06Z of D-1, which the LSTMs read as expensive hours. Every
ICON-EU day `d` (target and training days) gets its wind speed multiplied per
cluster by sum(ICON-D2) / sum(ICON-EU) of the daily mean wind over the days
`d-h-28 < d' <= d-h` (1 with fewer than 3 such days, clipped to 0.8-1.5).
Backtest with the VM stores (`research/lstm_d2_d3/wind_adjust.py`): RMSE D-2
50.4 -> 39.1 (9.-18.12.2026), D-3 74.2 -> 54.0 (10.-18.12.), bias +36/+58 ->
+22/+33 EUR/MWh. Chronos-2 and LightGBM keep the raw ICON-EU.

D-3/D-2 12:00 submit 0.4 x LightGBM (`pipeline/lightgbm_slots.py`) + 0.3 x
these wind-corrected LSTMs + 0.3 x Chronos-2 (median), quantiles from
persistence residuals around that mean (`ENSEMBLE_WEIGHTS_<SLOT>=0.4,0.3,0.3`).
A model that fails gives its weight to the others in proportion; only all three
failing fails the slot. `LIGHTGBM_D2_D3=false`: Chronos-2 alone as before.

## Noon batch (11:15)

`python run_slot.py --slot d3_1200 d2_1200 d1_1200` runs the slots one after
another, ordered by when their newest inputs are expected: D-3 and D-2 as
soon as ICON-EU 06Z is complete (10:25 CET / 11:25 CEST), D-1 last because it
waits for EXAA (ENTSO-E ~11:15) and, in winter, for ICON-D2 09Z (11:25 CET).
EXAA is polled until 11:45; if it is still missing, the `d1_1100` models
(same inputs without EXAA) are submitted for D-1 12:00. Each slot is
independent: one failure does not stop the others.

## LSTM + Chronos-2 ensemble (D-1 11:00 and 12:00)

These two slots combine their LSTM forecast with a LoRA fine-tuned Chronos-2
model (`pipeline/chronos2/`, models in
`results/operational/chronos2/<slot>/model`): point = (1 - w) x LSTM point +
w x Chronos median, every quantile the same weighted mean of both quantiles at
that level; in the delivery hours 00:00-06:00 (MTUs 1-24), where the LSTMs are
weak, Chronos alone. Since 2026-12-09 w = 0.7 at 11:00 and 1 at 12:00
(Chronos-2 alone, LSTMs only as fallback); 2026-12-07 to 12-09 1 in both
slots, before 0.8 at 11:00 and 0.6 at 12:00. `CHRONOS2_WEIGHT_D1_1100` /
`CHRONOS2_WEIGHT_D1_1200` change the weights. The 0.7 at 11:00 comes with the
median bias correction of the LSTMs (below): on 24 days 14.11.-9.12.2026
without 3.12. RMSE 42.3 against 45.0 for Chronos-2 alone. On 8
November days with stored LSTM forecasts Chronos-2 alone had MAE 19.0 / 16.6
against 41.4 / 26.6 for the LSTMs (11:00 / 12:00); on 5 December 15.5 / 17.1
against 101.5 / 41.0 (without EXAA the LSTMs stayed at the level of the two
preceding expensive days). Chronos-2 uses 512 h of 15-minute context with the load forecast and
the ICON-D2 C5 wind/radiation of the slot's weather run; the 12:00 model also
the EXAA price (fallback without EXAA: the 11:00 model). It runs in its own
Python environment (~15 s per slot including model load); if it fails,
the slot submits the LSTMs alone and logs a warning. Outputs next to the
ensemble: `*_lstm.csv`, `*_lstm_quantiles.csv`, `*_chronos2.csv/.json`; the
slot JSON records the weights under `chronos2_ensemble`. Switches:
`CHRONOS2_ENSEMBLE`, `CHRONOS2_WEIGHT_D1_1100` (0.7, also the 12:00 no-EXAA
fallback), `CHRONOS2_WEIGHT_D1_1200` (1), `CHRONOS2_ONLY_UNTIL_HOUR` (6),
`CHRONOS2_PYTHON` (see `.env.example`).
Backtest and fine-tuning: `research/chronos2/README.md`.

### LSTM bias correction

Every LSTM member shifts its forecast per MTU by the residuals (arcsinh
space) of the last 28 complete days with known prices. Since 2026-12-09 by
their median (`CustomLossLSTMConfig.bias_statistic = "median"`): forecast =
c + s * sinh(yhat + median(r)). Before, the mean of c + s * sinh(yhat + r)
over the residuals: sinh grows exponentially, so one spike day lifted the
forecast of its MTUs for four weeks. Re-forecast of `pretrained_only` in all
eight slots (14.11.-9.12.2026, 21-24 days, without the 3.12. spike): RMSE
-5 to -14 % (e.g. 11:00 60.2 -> 53.6, 12:00 40.9 -> 35.3), bias +14..+23 ->
-5..+13 EUR/MWh; with the 3.12. -1 to -4 %. Shorter windows (7, 14 days) were
worse with either statistic; the old mean correction was worse than no
correction in six of eight slots.

## Chronos-2 alone (D-3/D-2 12:00, D-1 07:00 and 09:00)

These four slots submit a LoRA fine-tuned Chronos-2 model with weight 1 for
the point (median) and every quantile. The slot's three LSTMs still run and
are updated every day; their forecast is only submitted if Chronos-2 fails
(missing environment, input or model), and is stored as `*_lstm*.csv`.
Conversely, if the LSTMs fail (e.g. a missing price day in their seven-day
mean), every Chronos-2 slot (also D-1 11:00/12:00) submits Chronos-2 alone
with its own quantiles; only both failing fails the slot.

| Slot | Model (`results/operational/chronos2/`) | Last known prices | Forecast days | Weather of the forecast days |
|---|---|---|---|---|
| `d3_1200` | `d3_1200` | D-3 | D-2, D-1, D | ICON-D2 of D-2 (stored by the D-1 slots of the same morning), ICON-EU 06Z of D-3 for D-1 and D |
| `d2_1200` | `d2_1200` | D-2 | D-1, D | ICON-D2 of D-1, ICON-EU 06Z of D-2 for D |
| `d1_0700` | `d1_0700_0900` | D-1 | D | ICON-D2 03Z |
| `d1_0900` | `d1_0700_0900` | D-1 | D | ICON-D2 06Z (winter) / 03Z (summer) |

Covariates (past and future): wind speed and radiation of the five ICON
clusters, seven weekday dummies and a German public-holiday dummy of the local
delivery day (as in LEAR). No load forecast: it is not published before
these deadlines. No EXAA. 512 h of 15-minute context. At D-2/D-3 the model
forecasts all days from the last known prices to the target day (192 / 288
steps) and only the target day is submitted. Every weather run must have been
complete at the forecast time; a day without a published ICON-D2 run falls back
to the slot's ICON-EU run (`data/icon_eu/lead_d{k}/c5`, k = days after the
issue day; D-3 stores the D-1 day of the noon batch, which D-2 then reuses).
Fine-tuning exactly as for D-1 11:00 (LoRA, learning rate 1e-4, 200 steps,
512-step windows, training series 2025-01-02 .. 2026-08-31, validation until
2026-09-30) with the prediction length of the slot (96 x h steps); D-1 07:00
and 09:00 have the same training data (they differ only in the ICON-D2 run
used live) and share one model.
`CHRONOS2_WEIGHT_<SLOT>` (default 1) can lower the Chronos-2 weight per
slot; `CHRONOS2_WEIGHT` does not affect these slots.

## Setup on the VM (Windows)

```powershell
# 1. .env: ENERGY_ARENA_POINT_CHALLENGE_ID=2 and ENERGY_ARENA_QUANTILE_CHALLENGE_ID=8 (default)
# 2. pretrain the new slots once (~1 min each; d1_1200 keeps its models)
.\forecast\Scripts\python.exe run_slot.py --slot d3_1200 d2_1200 d1_0700 d1_0800 d1_0900 d1_1000 d1_1100 --pretrain
# 3. check
.\forecast\Scripts\python.exe run_slot.py --list
.\forecast\Scripts\python.exe run_slot.py --slot d3_1200 d2_1200 d1_1200 --dry-run
# 4. register the six daily tasks EPF_LSTM_* (no admin rights; -WhatIf shows the times first).
#    Default: run while the user is logged on (disconnected RDP is fine). To run while
#    logged off, add -LogonType Password (asks once for the Windows password).
powershell -ExecutionPolicy Bypass -File scripts\vm\register_tasks.ps1 -WhatIf
powershell -ExecutionPolicy Bypass -File scripts\vm\register_tasks.ps1
# 5. Chronos-2 environment for D-3/D-2 12:00, D-1 07:00/09:00/11:00/12:00 (Python 3.12, CPU only, ~1.5 GB)
#    PyTorch needs the Microsoft Visual C++ Redistributable (otherwise "WinError 126 ...
#    c10.dll"); the installer asks for admin rights once.
winget install -e --id Microsoft.VCRedist.2015+.x64
py install 3.12                     # only if "py -3.12 --version" finds no 3.12
py -3.12 -m venv research\chronos2\.venv
.\research\chronos2\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\research\chronos2\.venv\Scripts\python.exe -m pip install -r research\chronos2\requirements.txt
#    download the base model once (amazon/chronos-2, pinned revision), then test
.\research\chronos2\.venv\Scripts\python.exe -c "from chronos import Chronos2Pipeline; Chronos2Pipeline.from_pretrained('results/operational/chronos2/d1_1100/model')"
.\forecast\Scripts\python.exe -m unittest tests.test_chronos2_ensemble
```

The base model lands in the Hugging Face cache of the Windows user
(`%USERPROFILE%\.cache\huggingface`), so the tasks must run as that user.
Warnings about `HF_TOKEN` and symlinks are harmless. In the unittest output,
`exaa after forecast time` and `no interpreter` come from tests that provoke
these failures on purpose; the real runs print `Chronos-2 d1_1100 ...`,
`Chronos-2 d1_1200 ...` and, for the Chronos-only slots,
`Chronos-2 d1_0700_0900 ... submitted alone`, `Chronos-2 d2_1200 ...` and
`Chronos-2 d3_1200 ...`. After a daily run,
`Select-String <OPERATIONAL_OUTPUT_ROOT>\logs\lstm_cl_*.log -Pattern Chronos-2`
shows whether Chronos-2 was submitted.

The VM may use any time zone. All times above are Berlin times; the script
converts each to the earliest local equivalent over the year and passes
`--start-at <Berlin time>`, so `run_slot.py` waits for the exact Berlin
start. On a Pacific-time VM the tasks fire at 21:30, 22:30, 23:30 (previous
local day), 00:30, 01:30 and 02:15; in the weeks when only one side has
switched to daylight saving time (mid-March, late October/early November;
8 instead of 9 hours difference) the run waits one hour after the trigger.

Disable the old `run_pipeline.py --lstm-cl-daily` task; the noon task now
submits D-1 12:00 (the script warns if it still exists). Logs: one per slot
in `OPERATIONAL_OUTPUT_ROOT\logs\lstm_cl_<slot>.log`, console output of all
tasks in `output\operational\logs\scheduled_tasks.log`.

Nothing is submitted after the slot's own deadline (e.g. 07:00 for `d1_0700`),
so a delayed run never lands in a later information-cutoff track.

## Updating the VM (git pull)

The VM collects its own ICON weather every day (`data/icon`, `data/icon_eu`),
and these directories are also tracked in git. A plain `git pull` stops when
a commit from another machine changes those files ("Your local changes ...
would be overwritten" or "untracked working tree files would be
overwritten"), and if it goes through it replaces the VM's data with the
other machine's older copy. The following PowerShell block, run in the
repository between two slot runs (not around 06:30, 07:30, 08:30, 09:30,
10:30 or 11:15 Berlin time), pulls the code and keeps the VM's weather data:

```powershell
git fetch
if (git status --porcelain -- data/icon data/icon_eu) {
    # back up the VM's weather data outside the repository
    $bk = Join-Path $env:TEMP "epf_weather_$(Get-Date -Format yyyyMMdd_HHmmss)"
    robocopy data\icon "$bk\icon" /E /NFL /NDL /NJH /NJS | Out-Null
    if (Test-Path data\icon_eu) { robocopy data\icon_eu "$bk\icon_eu" /E /NFL /NDL /NJH /NJS | Out-Null }
    git stash push --include-untracked -m vm-weather -- data/icon data/icon_eu
    git pull
    git stash drop
    # restore the VM's weather data
    robocopy "$bk\icon" data\icon /E /NFL /NDL /NJH /NJS | Out-Null
    if (Test-Path "$bk\icon_eu") { robocopy "$bk\icon_eu" data\icon_eu /E /NFL /NDL /NJH /NJS | Out-Null }
    "Backup: $bk"
} else {
    git pull
}
git log --oneline -1
git status --short            # modified data/icon* files are expected here (VM state)
```

Without local changes to the weather data the block is a plain `git pull`.
Delivery days that only the other machine had are dropped from the restored
files; the VM downloads its runs every day, so its copy is normally the more
complete one. To avoid the problem, commit on other machines with explicit
paths (`git add <paths>`) so that `data/icon*` stays out of the commit.

Afterwards check the slots without submitting:

```powershell
.\forecast\Scripts\python.exe run_slot.py --slot d1_0700 d1_0900 --dry-run
.\forecast\Scripts\python.exe run_slot.py --slot d3_1200 d2_1200 d1_1200 --dry-run
```

Every slot with Chronos-2 should show `chronos2: ...\model [ok]` with its
weight. For a full run of one slot without submission (market data, weather
download, LSTM update, Chronos-2), use
`run_slot.py --slot <slot> --no-submit --no-wait`. A run holds the slot's
lock, and a scheduled task that starts meanwhile stops at once, so finish
such a test before the slot's task starts.
