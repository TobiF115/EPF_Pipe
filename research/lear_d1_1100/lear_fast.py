"""Fast rolling LEAR: re-used Lasso penalty, weekly cross-validation, parallel MTUs.

Same model as ``pipeline.lear.lear_model.rolling_point_forecast`` (D = 56,
LARS, fold-wise scaling, arcsinh target with empirical bias correction), but
the per-MTU penalty is no longer cross-validated every day:

* CV day (every ``cv_every`` days, plus every day of the warm-up): 5-fold
  ``LassoLarsCV`` per MTU, exactly as operationally; its ``alpha_`` is stored.
* other days: ``LassoLars(alpha)`` with alpha = median of the CV alphas of
  that MTU from the last ``alpha_lookback_days`` days (one fit, no CV path).

``LassoLars`` and ``LassoLarsCV`` minimise the same objective, so a CV alpha
can be reused unchanged. The 96 MTU fits of a day run in parallel
(``joblib``, all cores).

The feature scaling of ``scale_fold_point`` depends only on the training
window, not on the MTU (only the target scaling does), so X is scaled once
per day instead of 96 times. This is exact and, for C = 5, saves ~0.9 s per
MTU, more than a CV fit costs (~0.45 s; a fixed-alpha fit ~0.015 s).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LassoLars, LassoLarsCV

from data import REPO  # noqa: F401  (puts the repository on sys.path)
from pipeline.lear.lear_model import inverse_vst_bias_corrected, robust_params, scale_fold_point

MTUS = 96


@dataclass(frozen=True)
class FastLearConfig:
    train_days: int = 56
    cv_every: int = 7            # 1 = daily CV (operational reference)
    alpha_lookback_days: int = 14
    warmup_cv_days: int = 14     # daily CV before the first fixed-alpha day
    n_jobs: int = -1


def scale_day(X_tr: pd.DataFrame, X_te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Scaled features of one training window (``scale_fold_point`` without the target)."""
    dummy = pd.Series(np.zeros(len(X_tr)), index=X_tr.index)
    X_tr_s, X_te_s, _, _, _ = scale_fold_point(X_tr=X_tr, X_va=X_te, y_tr=dummy, y_va=None, use_vst=True)
    return X_tr_s.to_numpy(dtype=float), X_te_s.to_numpy(dtype=float)


def _fit_mtu(X_tr_s: np.ndarray, X_te_s: np.ndarray, y_tr: np.ndarray, alpha: float | None) -> tuple[float, float, int]:
    center, scale = robust_params(y_tr)  # target scaling exactly as in scale_fold_point
    y_tr_s = np.arcsinh((y_tr - center) / scale)
    if alpha is None:
        model = LassoLarsCV(cv=5, max_iter=1000, n_jobs=1)
    else:
        model = LassoLars(alpha=alpha, max_iter=1000)
    model.fit(X_tr_s, y_tr_s)
    resid = y_tr_s - model.predict(X_tr_s)
    y_hat = inverse_vst_bias_corrected(model.predict(X_te_s), resid, center, scale)
    used = float(model.alpha_) if alpha is None else float(alpha)
    return float(np.ravel(y_hat)[0]), used, int(np.count_nonzero(model.coef_))


def rolling_forecast(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    days: pd.DatetimeIndex,
    cfg: FastLearConfig,
    *,
    alpha_history: pd.DataFrame | None = None,
    label: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Forecast ``days`` one after another; returns forecasts, alpha records, runtimes.

    ``alpha_history`` (columns forecast_day, mtu, alpha, cv) can seed the alpha
    pool, e.g. with the ``coef_records`` of the operational daily-CV LEAR.
    """
    records, alphas, runtimes = [], [], []
    pool = alpha_history.copy() if alpha_history is not None else pd.DataFrame(columns=["forecast_day", "mtu", "alpha", "cv"])
    pool = pool.loc[pool["cv"]] if len(pool) else pool
    last_cv: pd.Timestamp | None = pool["forecast_day"].max() if len(pool) else None
    n_cv_days = pool["forecast_day"].nunique() if len(pool) else 0

    with Parallel(n_jobs=cfg.n_jobs) as parallel:
        for day in days:
            if day not in X.index:
                continue
            t0 = time.perf_counter()
            train = (X.index >= day - pd.DateOffset(days=cfg.train_days)) & (X.index <= day - pd.DateOffset(days=1))
            X_tr, X_te = X.loc[train], X.loc[[day]]

            do_cv = (
                cfg.cv_every <= 1
                or n_cv_days < cfg.warmup_cv_days
                or last_cv is None
                or (day - last_cv).days >= cfg.cv_every
            )
            if do_cv:
                fixed = [None] * MTUS
            else:
                recent = pool.loc[pool["forecast_day"] >= day - pd.DateOffset(days=cfg.alpha_lookback_days)]
                if recent.empty:  # no CV inside the window: use the last CV day
                    recent = pool.loc[pool["forecast_day"] == last_cv]
                med = recent.groupby("mtu")["alpha"].median()
                fixed = [float(med.loc[m]) for m in range(MTUS)]

            Xs_tr, Xs_te = scale_day(X_tr, X_te)
            Y_tr = Y.loc[train].to_numpy(dtype=float)
            out = parallel(delayed(_fit_mtu)(Xs_tr, Xs_te, Y_tr[:, m], fixed[m]) for m in range(MTUS))
            seconds = time.perf_counter() - t0

            d = day.tz_localize(None).normalize()
            new = []
            for m, (y_hat, alpha, nnz) in enumerate(out):
                records.append({"delivery_date": d, "mtu": m + 1, "y_pred": y_hat, "y_true": float(Y.loc[day, m])})
                new.append({"forecast_day": day, "mtu": m, "alpha": alpha, "cv": do_cv, "n_nonzero": nnz})
            alphas.extend(new)
            if do_cv:
                pool = pd.concat([pool, pd.DataFrame(new)], ignore_index=True)
                last_cv, n_cv_days = day, n_cv_days + 1
            runtimes.append({"day": d, "cv": do_cv, "seconds": seconds, "n_train": int(train.sum())})
            print(f"  {label} {d.date()} {'CV   ' if do_cv else 'fixed'} {seconds:6.1f}s", flush=True)

    return (
        pd.DataFrame(records).set_index(["delivery_date", "mtu"]),
        pd.DataFrame(alphas),
        pd.DataFrame(runtimes),
    )
