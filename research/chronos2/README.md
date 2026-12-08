# Chronos-2 for DE-LU day-ahead prices (15 minutes)

Probabilistic forecasts with [Chronos-2](https://github.com/amazon-science/chronos-forecasting):
backtests, ablations and LoRA fine-tuning. The fine-tuned `finetuned_full`
(D-1 11:00) and `finetuned_exaa` (D-1 12:00) models run operationally in a
LSTM/Chronos ensemble slot with Chronos weight 1 (alone; before 2026-12-07 0.8 / 0.6);
`finetuned_cal_h1` (D-1 07:00 and 09:00), `finetuned_cal_h2` (D-2 12:00) and
`finetuned_cal_h3` (D-3 12:00) run alone: `pipeline/chronos2/`, models in
`results/operational/chronos2/`, see `pipeline/lstm_custom_loss/slots/README.md`.
The operational inference (`python -m pipeline.chronos2.infer`) reproduces the
backtest forecasts of these two configs exactly.

## Setup

Chronos-2 needs Python >= 3.10, the pipeline environment (`forecast`) is 3.9,
so this folder has its own environment (Python 3.12, CPU only). PyTorch on
Windows needs the Microsoft Visual C++ Redistributable:

```powershell
winget install -e --id Microsoft.VCRedist.2015+.x64   # once, asks for admin rights
py install 3.12                     # only if "py -3.12 --version" finds no 3.12
py -3.12 -m venv research\chronos2\.venv
.\research\chronos2\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\research\chronos2\.venv\Scripts\python.exe -m pip install -r research\chronos2\requirements.txt
.\research\chronos2\.venv\Scripts\python.exe research\chronos2\smoke_test.py
```

Models (Hugging Face, revision used): `amazon/chronos-2` @ `29ec3766d36d6f73f0696f85560a422f50e8498c`,
`autogluon/chronos-2-small` @ `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`.
Smoke test on the development laptop (i5-1135G7, 4 cores, 8 GB): load 30 s, one
forecast with 8192 steps of context 2.2 s, peak RSS 0.9 GiB.

## Reproduce

```powershell
$py = ".\research\chronos2\.venv\Scripts\python.exe"
& $py research\chronos2\data.py                       # -> data/chronos2/dataset.parquet
& $py research\chronos2\forecast.py --config main context_512h no_covariates `
      --start 2026-10-01 --end 2026-11-24             # resumable, one file per day (all configs below)
& $py research\chronos2\finetune.py --covariates full --learning-rate 1e-4 --steps 200 `
      --context 512 --batch-size 24 --output results\chronos2\finetuned_full   # ~45 min on 4 CPU cores
& $py research\chronos2\forecast.py --config finetuned_full --start 2026-10-01 --end 2026-11-24
# Chronos-only slots: weather + weekday/holiday dummies, no load; h = days from the last known prices
foreach ($h in 1, 2, 3) {
  & $py research\chronos2\finetune.py --covariates weather_calendar --horizon-days $h --learning-rate 1e-4 `
        --steps 200 --context 512 --output results\chronos2\finetuned_cal_h$h   # batch = 2 x 19 variates
}
& $py research\chronos2\forecast.py --config weather_512h weather_cal_512h `
      finetuned_cal_h1 finetuned_cal_h2 finetuned_cal_h3 `
      --start 2026-10-01 --end 2026-11-24
# FCR capacity price (D-1 09:00 / 11:00): fill the cache in the pipeline environment, rebuild the dataset
.\forecast\Scripts\python.exe -m pipeline.fcr --start 2024-12-20 --end 2026-12-09
& $py research\chronos2\data.py
& $py research\chronos2\finetune.py --covariates full_fcr --learning-rate 1e-4 --steps 200 `
      --context 512 --output results\chronos2\finetuned_full_fcr          # batch = 2 x 13 variates
& $py research\chronos2\finetune.py --covariates weather_calendar_fcr --learning-rate 1e-4 --steps 200 `
      --context 512 --output results\chronos2\finetuned_cal_fcr_h1        # batch = 2 x 20 variates
& $py research\chronos2\forecast.py --config finetuned_full_fcr finetuned_cal_fcr_h1 finetuned_full `
      finetuned_cal_h1 --start 2026-10-01 --end 2026-12-05
& $py research\chronos2\postprocess.py --ensemble context_512h finetuned_full --biascorr main `
      --widen finetuned_full                          # ensembles, bias correction, interval recalibration
& $py research\chronos2\evaluate.py                  # every finished run; --lstm SLOT=DIR adds LSTM forecasts
```

Outputs in `results/chronos2/<config>/` (`forecast.csv` in the project schema
`delivery_date, mtu, y_pred, q0.010 ... q0.990`, `runtime.csv`, `config.json`)
and `results/chronos2/metrics.csv|.tex`, `metrics_by_month.csv`,
`calibration.png`, `example_week.png`.

## Data (only the pipeline's existing caches)

| Input | Role | Source in the repository |
|---|---|---|
| DE-LU day-ahead price | target | `data/market/entsoe/prices_da.csv` (ENTSO-E) |
| ENTSO-E day-ahead load forecast | known future covariate | `data/market/entsoe/load_forecast.csv` |
| ICON-D2 10 m wind speed, 5 clusters | known future covariate | `data/icon/c5/u10, v10` (06 UTC run of D-1) |
| ICON-D2 direct + diffuse radiation, 5 clusters | known future covariate | `data/icon/c5/ASWDIR_S, ASWDIFD_S` |
| hour (sin/cos), weekend, holiday | known future covariate | ablation `calendar` only |
| weekday dummies (7), German public holiday | known future covariate | `finetuned_cal_h*` (`pipeline/chronos2/data.py`) |
| EXAA DE day-ahead price | known future covariate | `data/market/exaa/prices_exaa.csv` (`exaa` configs only) |
| German FCR capacity price, 4-hour blocks (EUR/MW / 4 = EUR/MW/h) | known future covariate | `data/market/fcr/fcr_capacity.csv` (regelleistung.net, `pipeline/fcr.py`; `*_fcr` configs only) |
| ERA5 wind/radiation, 5 clusters | past covariate (history only) | `data/era5_icon/c5`, rows without an ICON-D2 run |

Not used: AT price, ENTSO-E wind/solar generation forecasts, TTF gas and EUA
CO2 (not available in the project). Resolution 15 minutes (96 MTUs, like LEAR,
SQRA and the LSTMs), computed in UTC; the forecast for a delivery day has 92,
96 or 100 steps and is mapped to the 96 local-clock MTUs with the project's
`build_daily_mtu_matrix` (repeated autumn hour averaged, missing spring hour
interpolated). Hourly wind is interpolated linearly to 15 minutes within each
run. Gaps of up to one hour would be interpolated and logged
(`data/chronos2/dataset.interpolation.log`; none occurred). Weather is
missing for 2026-06-19, 2026-11-21 and 2026-11-22; those delivery days are not
forecast.

## Rolling forecast without leakage

Delivery day T is forecast on T-1 at 10:15 Europe/Berlin (all inputs of the
configs without EXAA are public by then), the EXAA configs at 11:15 (EXAA
prices are on ENTSO-E by then). Context: the last
`context_steps` quarter-hours before T (prices up to the end of T-1, known
since the auction on T-2). An assert checks for every value fed to the model
that it was published before the forecast time: prices of day X at X-1 12:45,
the load forecast of X at X-1 10:00 (legal deadline; the cache keeps no
publication time), ICON-D2 runs 1 h 25 min after their start, EXAA prices of X at X-1 11:15 (ENTSO-E). ERA5 rows
(only reached by the long hourly context and by fine-tuning) are admitted
only in the context and only if they are at least six days old; they never
cover the delivery day. One model call
per day under `torch.no_grad()`, `torch.set_num_threads(<physical cores>)`,
21 quantiles 0.01 ... 0.99 (the model's native levels). Existing day files are
skipped, so an interrupted run resumes.

## Configurations

| Config | Model | Context | Covariates |
|---|---|---|---|
| `main` | chronos-2 | 8192 steps = 2048 h | load, wind (5), radiation (5) |
| `context_1024h` / `context_512h` / `context_256h` | chronos-2 | 1024 / 512 / 256 h | as `main` |
| `no_covariates` | chronos-2 | 2048 h | none |
| `load_only` | chronos-2 | 2048 h | load |
| `calendar` | chronos-2 | 2048 h | `main` + hour, weekend, holiday |
| `small` | chronos-2-small | 2048 h | as `main` |
| `power_curve`, `power_curve_512h` | chronos-2 | 2048 / 512 h | load, wind power proxy (5), radiation (5) |
| `compact`, `compact_512h` | chronos-2 | 2048 / 512 h | load, mean wind power proxy, mean radiation |
| `hourly_long` / `hourly_2048h` | chronos-2, hourly means | 8192 h (341 d) / 2048 h | as `compact` |
| `finetuned` | LoRA, lr 1e-5 | 512 h | as `compact` |
| `finetuned_full` | LoRA, lr 1e-4 | 512 h | as `main` |
| `exaa_512h` | chronos-2 | 512 h | as `main` + EXAA price |
| `finetuned_exaa` | LoRA like `finetuned_full` | 512 h | as `main` + EXAA price |
| `weather_512h` / `weather_cal_512h` | chronos-2 | 512 h | wind (5), radiation (5) / + weekday (7), holiday; no load |
| `finetuned_cal_h1` | LoRA like `finetuned_full` | 512 h | wind (5), radiation (5), weekday (7), holiday; no load |
| `finetuned_cal_h2` / `_h3` | LoRA like `finetuned_full`, 192 / 288 steps | 512 h | as `finetuned_cal_h1`; made on D-2 / D-3 12:00 |
| `finetuned_full_fcr` | LoRA like `finetuned_full` | 512 h | as `main` + FCR capacity price |
| `finetuned_cal_fcr_h1` | LoRA like `finetuned_cal_h1` | 512 h | as `finetuned_cal_h1` + FCR capacity price |

Wind power proxy: 10 m speed scaled to ~100 m (power law 1/7), cubic between
cut-in 3 m/s and rated 12 m/s. 4096 h (16384 steps) exceeds the model's
maximum context of 8192 steps. Fine-tuning (`finetune.py`): LoRA on one
series 2025-01-02 .. 2026-08-31 (weather before 2026-05-23 from ERA5),
validation until 2026-09-30, 200 steps with 512-step windows, so the test
period stays out of sample. Post-processing (`postprocess.py`, no model
calls): quantile averaging of runs, a 14-day rolling bias correction and a
rolling widening factor of the quantile spread (28 days, minimises the
pinball loss), both using only delivery days before T.

## Evaluation

`evaluate.py` scores every model on the same delivery days per period with the
functions of `evaluation/evaluation_core.py`: MAE, RMSE and bias of the median,
pinball loss over the project's quantiles (0.1/0.25/0.5/0.75/0.9) and over all
21 quantiles (CRPS approximation), and the empirical coverage of the 80 % and
90 % intervals. Test period: October/November 2026, i.e. after the
publication of Chronos-2 (October 2025), so the model cannot have seen it in
pretraining.

## Results (1.10.-24.11.2026, 53 days; November: 22 days)

| Config | MAE | MAE Nov | CRPS approx. | PICP 80 | PICP 90 | s/day |
|---|---|---|---|---|---|---|
| `no_covariates` | 33.29 | 34.57 | 11.81 | 0.71 | 0.83 | 2.5 |
| `load_only` | 32.61 | 31.40 | 11.40 | 0.73 | 0.84 | 3.4 |
| `main` | 22.91 | 26.48 | 8.08 | 0.83 | 0.91 | 17.0 |
| `context_1024h` | 22.24 | 25.43 | 7.83 | 0.83 | 0.90 | 6.6 |
| `context_512h` | 22.06 | 25.33 | 7.82 | 0.82 | 0.90 | 3.6 |
| `context_256h` | 25.73 | 29.34 | 9.05 | 0.81 | 0.90 | 2.5 |
| `calendar` | 23.16 | 26.38 | 8.09 | 0.81 | 0.90 | -- |
| `small` | 24.11 | 27.29 | 8.35 | 0.78 | 0.88 | 5.6 |
| `power_curve` | 23.65 | 29.38 | 8.38 | 0.83 | 0.90 | 20.0 |
| `power_curve_512h` | 23.75 | 27.92 | 8.49 | 0.82 | 0.91 | 5.0 |
| `compact` | 23.19 | 28.59 | 8.13 | 0.77 | 0.88 | 7.2 |
| `compact_512h` | 23.99 | 27.95 | 8.45 | 0.75 | 0.85 | 1.7 |
| `hourly_2048h` | 24.92 | 29.54 | 8.67 | 0.67 | 0.82 | 1.5 |
| `hourly_long` | 24.75 | 29.54 | 8.62 | 0.71 | 0.86 | 6.7 |
| `finetuned` | 23.87 | 27.80 | 8.40 | 0.74 | 0.85 | 2.0 |
| **`finetuned_full`** | **20.86** | **22.67** | **7.36** | 0.73 | 0.84 | 4.9 |
| `finetuned_full_widened` | 20.86 | 22.67 | 7.37 | 0.77 | 0.87 | 4.9 |
| ensemble `context_512h` + `finetuned_full` | 20.93 | 23.60 | 7.40 | 0.79 | 0.89 | 8.5 |
| ensemble `context_512h` + `context_1024h` + `main` | 22.15 | 25.41 | 7.83 | 0.83 | 0.91 | 27.1 |
| `main_biascorr` | 23.39 | 26.90 | 8.21 | 0.82 | 0.90 | 17.0 |
| `finetuned_full_fcr` (+ FCR) | 21.45 | 23.28 | 7.52 | 0.73 | 0.84 | 6.9 |
| *slot D-1 12:00 (with EXAA)* | | | | | | |
| EXAA price as point forecast | 14.47 | 16.39 | -- | -- | -- | -- |
| `exaa_512h` | 14.71 | 16.80 | 5.13 | 0.75 | 0.86 | 3.9 |
| **`finetuned_exaa`** | **14.14** | **16.05** | **4.94** | 0.67 | 0.80 | 6.4 |
| *slots D-1 07:00/09:00 (no load), D-2/D-3 12:00* | | | | | | |
| `weather_512h` | 25.36 | 29.44 | 8.98 | 0.77 | 0.87 | 8.0 |
| `weather_cal_512h` | 24.64 | 28.72 | 8.63 | 0.76 | 0.87 | 9.7 |
| **`finetuned_cal_h1`** (D-1) | **23.56** | **27.00** | **8.27** | 0.75 | 0.86 | 7.5 |
| `finetuned_cal_fcr_h1` (D-1 09:00, + FCR) | 23.57 | 26.58 | 8.22 | 0.77 | 0.87 | 8.2 |
| `finetuned_cal_h2` (D-2 12:00, 52 days) | 29.01 | 34.93 | 10.19 | 0.72 | 0.85 | 10.3 |
| `finetuned_cal_h3` (D-3 12:00, 51 days) | 33.07 | 39.93 | 11.61 | 0.69 | 0.84 | 9.1 |

EUR/MWh; CRPS approx. = mean pinball loss over the 21 quantiles. Runtimes on
the laptop above; `calendar` ran in parallel with other jobs, its runtime is
not comparable. Fine-tuning itself took 26 min (`finetuned`), 45 min
(`finetuned_full`) and 29 min (`finetuned_exaa`) at a peak RSS of 1.7 GiB,
31 / 53 / 49 min for `finetuned_cal_h1` / `_h2` / `_h3` (2.4-2.6 GiB, partly
in parallel with backtests); inference loads the saved model (~30 s) and
needs ~5 s per delivery day. `finetuned_cal_h2` / `_h3` miss the days whose
ICON-D2 proxy run is missing; their weather of the later forecast days is
the ICON-D2 run of the day before (operationally ICON-EU, a little worse),
so their scores are slightly optimistic.

The FCR capacity price (German settlement price of the FCR auction, D-1
08:00, mapped from its six 4-hour blocks to quarter-hours) does not help.
On 1.10.-24.11. `finetuned_full_fcr` is worse than `finetuned_full` (MAE
+0.6, CRPS +0.16) and `finetuned_cal_fcr_h1` ties `finetuned_cal_h1` (MAE
+0.01, CRPS -0.05). Extended to 7.12. (66 days, including the price spike
of 3.12. with a mean of 558 EUR/MWh; ICON-D2 runs of the VM): MAE 25.73 ->
27.07 and CRPS 9.60 -> 9.89 at 11:00 (FCR better on 32 of 66 days, paired
t = +2.3 on the daily MAE), 30.03 -> 29.69 and 10.97 -> 10.82 at 09:00
(31 of 66 days, t = -0.9). So 09:00 and 11:00 keep their models;
`pipeline/chronos2/ensemble.py` can serve an `*_fcr` model with a fallback
without FCR if a later retraining helps. The FCR cache covers 20.12.2024 on;
on 28./29.10.2025 the German price is missing (only the cross-border price of
750-3382 EUR/MW), these days are left out.

Findings:

* Covariates are the strongest lever (MAE -31 %); the load forecast alone
  hardly helps, the ICON-D2 weather carries the information.
* The raw weather per cluster beats every hand-made transformation (power
  curve, cluster means); the model learns the mapping itself.
* More history does not help: 512 h is best at 15 minutes (and 5x faster than
  2048 h), 256 h is too short. Hourly steps reach 341 days of history but lose
  more through the coarser resolution than they gain.
* Calendar covariates, the small model, rolling bias correction and ensembles
  of zero-shot runs bring nothing.
* LoRA fine-tuning helps only with a learning rate high enough to move the
  adapters (1e-4; at 1e-5 the validation loss stayed flat): MAE -5 % overall,
  -10 % in November, CRPS -6 %. Its intervals are too narrow (PICP 80 0.73);
  rolling widening or averaging with the zero-shot run restores coverage
  without improving the pinball loss.
* EXAA is by far the most informative input (MAE -32 % against the same
  model without it), but the EXAA price alone is already almost as good as a
  point forecast (MAE 14.47). Zero-shot Chronos-2 does not beat it (14.71);
  fine-tuned it is 2 % better (14.14) and adds the quantiles. The fine-tuned
  intervals are again too narrow (PICP 80 0.67).
* Without the load forecast (D-1 07:00/09:00) the weather alone gives MAE
  25.36; weekday/holiday dummies help here (-3 %), fine-tuning on top
  another -4 % (23.56, against 20.86 with load at 11:00). Two and three
  days ahead the error grows to 29.0 and 33.1, the D-3 model is biased
  low (-10 EUR/MWh) and its intervals narrow (PICP 80 0.69).
