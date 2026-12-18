# Fast LEAR for the D-1 11:00 slot (prototype)

LEAR point forecast for the `d1_1100` slot (task 10:30, deadline 11:00) as a
cheap ensemble member next to Chronos-2, with C = 1, 5 and 12 ICON-D2
clusters. Research only: nothing here is wired into `run_slot.py`.

## Inputs (information set of `d1_1100`)

| Block | Columns | Source |
|---|---|---|
| EPEX lags D-1, D-2, D-7 | 3 x 96 | `data/market/entsoe/prices_da.csv` |
| ENTSO-E day-ahead load of D | 96 | `data/market/entsoe/load_forecast.csv` |
| ICON-D2 06 UTC of D-1: wind speed 10 m (hourly), direct + diffuse radiation (15 min) | C x (24 + 192) | `data/icon/c{1,5,25}` (+ days only `upstream/main` has, read in memory) |
| weekday, holiday, 15-min-market flag | 9 | calendar |

DWD weather only (no ERA5). Same feature functions as the operational LEAR
(`pipeline/lear/lear_model.py`).

**C = 12** has no DWD history. It is a union of the C = 25 clusters (KMeans(12)
on the 25 centroids, weighted by point count, ordered north to south), so its
history is the point-weighted mean of the C = 25 history and is exact.
Check: C = 25 aggregated to one cluster reproduces the stored C = 1 history
to 1e-6 m/s (wind) and < 0.01 W/m2 (radiation) on every day except the
radiation of 2026-09-15 (a re-processed day in one of the stored histories).
`data.py` writes the point file `out/icon_d2_clustering_c12.parquet`.

## Speed-ups (`lear_fast.py`)

1. **Reused penalty.** 5-fold `LassoLarsCV` per MTU only every 7 days (and on
   14 warm-up days); on the other days `LassoLars(alpha)` with the median CV
   alpha of the last 14 days for that MTU. Same objective, so the alpha is
   reused unchanged.
2. **96 MTUs in parallel** (`joblib`, all cores). The operational
   `rolling_point_forecast` already did this.
3. **Scale X once per day.** `scale_fold_point` rescales the full feature
   matrix for each of the 96 MTUs, although only the target scaling depends on
   the MTU. That cost ~0.9 s per MTU for C = 5, twice a `LassoLarsCV` fit and
   60x a fixed-alpha fit, so without this step (1) gains almost nothing.
   The change is exact: on 2026-10-01 (C = 5) the forecasts and alphas are
   identical to `rolling_point_forecast` (max difference 0.0).

## 100 m wind (`wind100.py`)

ICON-D2 on opendata.dwd.de has no 100 m single-level wind (only `U_10M`,
`V_10M`). `wind100.py` downloads the model-level `U`/`V`
(`p/U/lvt1/150/lv1/<level>`) and the level heights `HHL`, picks per cell the
two levels around 100 m above ground (62/63 mostly; 61/62 or 60/61 over high
terrain, where the terrain-following levels are compressed), interpolates
linearly in ln(z) and takes the cluster means like for `U_10M`.
Output `data/icon_wind100/c{1,5,12}/{u100,v100}.parquet` (gitignored like all of
`data/` except the listed folders).

DWD keeps only the last ~24 h of runs, so the 100 m history starts with the
first run of `wind100.py` and cannot be filled backwards. It must run daily
(after `scripts/prepare_dwd_data.py`, before 10:30). Once there are about
56 + 30 days, `design(c, wind="100m")` swaps u10/v10 for u100/v100 and the
backtest can be repeated. The backtest below therefore uses 10 m wind.

## Run

```powershell
cd research\lear_d1_1100
..\..\forecast\Scripts\python.exe data.py          # C=12 clustering, aggregation check, matrices
..\..\forecast\Scripts\python.exe backtest.py      # ref + fast for C=1,5,12, then evaluation
..\..\forecast\Scripts\python.exe backtest.py --evaluate
..\..\forecast\Scripts\python.exe wind100.py       # daily: 06 UTC run of today -> tomorrow
```

## Results

62 delivery days 2026-10-01 .. 2026-12-03 (without 21./22.11., no ICON-D2
run; C = 1/25 histories end on 3.12.), 10 m wind, D = 56. Chronos-2 =
`results/chronos2/finetuned_full` (the deployed 11:00 model). `ref` = daily
CV (= operational LEAR), `fast` = weekly CV + median alpha of 14 days.
Ensemble = 0.7 x Chronos-2 + 0.3 x LEAR. GW = Giacomini-White, squared loss,
against Chronos-2.

| Model | RMSE | MAE | Bias | RMSE Oct | RMSE Nov-Dec | RMSE w/o 3.12. | GW p (better) |
|---|---|---|---|---|---|---|---|
| ens 70:30 + LEAR C5 fast | **50.91** | 24.73 | -7.16 | 28.08 | 66.30 | 29.87 | 0.43 |
| ens 70:30 + LEAR C12 fast | 51.14 | 25.24 | -7.66 | 29.36 | 66.10 | 30.78 | 0.15 |
| ens 70:30 + LEAR C1 fast | 51.26 | 24.74 | -7.25 | 27.68 | 66.99 | 29.98 | 0.26 |
| Chronos-2 | 51.83 | **24.45** | -5.94 | **26.49** | 68.34 | **29.80** | -- |
| LEAR C5 fast | 54.91 | 31.31 | -10.02 | 41.97 | 65.34 | 39.26 | (worse) |
| LEAR C1 fast | 56.62 | 31.65 | -10.32 | 40.88 | 68.85 | 40.55 | (worse) |
| LEAR C12 fast | 58.01 | 33.30 | -11.66 | 49.72 | 65.25 | 44.64 | (worse) |

* The 70:30 ensemble improves RMSE by 0.5-0.9 (1-2 %), not significant
  (GW p 0.15-0.43). Almost all of it comes from the 3.12. price spike, where
  LEAR is less wrong than Chronos-2; without that day the ensemble is equal
  or slightly worse (29.9-30.8 vs 29.8).
* LEAR alone is clearly worse than Chronos-2 (RMSE +3 to +6, MAE +7 to +9),
  mostly in October (42-50 vs 26.5). More clusters do not help: C = 12 is the
  worst alone, C = 5 the best.
* Ex post weight sweep (`out/weight_sweep.csv`): optimum w_Chronos 0.7-0.8
  for every C, so 0.7 is not tuned to flatter LEAR.

Reused alpha vs daily CV (same days):

| C | features | RMSE ref | RMSE fast | s/day ref | s/day fast (CV day / fixed day) | speed-up |
|---|---|---|---|---|---|---|
| 1 | 609 | 56.78 | 56.62 | 9.0 | 1.8 (8.1 / 0.8) | 4.9x |
| 5 | 1473 | 58.96 | 54.91 | 15.0 | 3.2 (14.2 / 1.5) | 4.7x |
| 12 | 2985 | 59.15 | 58.01 | 30.1 | 6.7 (29.5 / 3.0) | 4.5x |

The reused alpha is not worse, for C = 5 even better (a smoothed penalty
over 14 days is more stable than one 5-fold CV on 56 samples). A fixed-alpha
day is ~10x faster than a CV day; the averages include one CV day per week.
The `ref` timings already include the once-per-day X scaling; the
unmodified `rolling_point_forecast` needed 30.5 s for one C = 5 day where the
`ref` code needed 7.8 s on an idle machine (the backtest timings above ran
with other jobs in parallel). Laptop i5, 8 logical cores.
