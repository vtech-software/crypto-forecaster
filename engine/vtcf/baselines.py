"""Baseline models every deep model must beat.

Each model forecasts the target over the next h candles: the log return
(target "return") or the log realized variance (target "volatility").

  naive  return: no change (forecast 0). volatility: stays where it is
         (the realized variance of the last h candles)
  drift  the average target seen in training
  arima  ARMA on single-candle returns, rolled forward h steps (return only)
  har    HAR-RV: volatility from the last candle, day and week (volatility only)
  lgbm   LightGBM gradient-boosted trees on the engineered features

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import dataset


class Naive:
    name = "naive"

    def fit_predict(self, data, train, test, h):
        if data.get("target", "return") == "volatility":
            return dataset.past_log_rv(data["df"], h).to_numpy()[test]
        return np.zeros(test.sum())


class Drift:
    name = "drift"

    def fit_predict(self, data, train, test, h):
        return np.full(test.sum(), np.nanmean(data["y"].to_numpy()[train]))


class Arima:
    """ARMA(p, q) on demeaned single-candle returns.

    Fitted on the most recent `window` training candles; the fitted
    parameters are then run over the test period (no refit inside a fold)
    and the h-step forecasts are summed into an h-candle return."""
    name = "arima"
    targets = ("return",)

    def __init__(self, order=(1, 0, 1), window=5000):
        self.order = order
        self.window = window
        self._cache = {}

    def _fit(self, r_train: np.ndarray):
        from statsmodels.tsa.arima.model import ARIMA
        key = (len(r_train), float(r_train[-1]))
        if key not in self._cache:
            mean = r_train.mean()
            x = r_train[-self.window:] - mean
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ARIMA(x, order=self.order, trend="n").fit()
            self._cache = {key: (mean, res.params, np.asarray(res.arparams), np.asarray(res.maparams))}
        return self._cache[key]

    def fit_predict(self, data, train, test, h):
        from statsmodels.tsa.arima.model import ARIMA
        r = data["ret"].fillna(0.0).to_numpy()
        train_end = np.flatnonzero(train)[-1] + 1
        mean, params, ar, ma = self._fit(r[:train_end])
        test_idx = np.flatnonzero(test)
        last = test_idx[-1] + 1
        x = r[:last] - mean
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resid = ARIMA(x, order=self.order, trend="n").filter(params).resid
        p, q = len(ar), len(ma)
        n = len(test_idx)
        # history windows ending at each test row (most recent first)
        hx = np.zeros((n, max(p, 1)))
        he = np.zeros((n, max(q, 1)))
        for i in range(p):
            hx[:, i] = x[test_idx - i]
        for j in range(q):
            he[:, j] = resid[test_idx - j]
        total = np.zeros(n)
        for _k in range(h):
            f = np.zeros(n)
            if p:
                f += hx[:, :p] @ ar
            if q:
                f += he[:, :q] @ ma
            total += f
            hx = np.column_stack([f, hx[:, :-1]]) if p > 1 else f[:, None]
            he = np.column_stack([np.zeros(n), he[:, :-1]]) if q > 1 else np.zeros((n, 1))
        return total + mean * h


class HAR:
    """HAR-RV (Corsi 2009): the future log variance as a straight-line mix of
    recent variance over three windows - one candle, a day and a week for
    hourly data (one day, a week and a month for daily data)."""
    name = "har"
    targets = ("volatility",)

    def fit_predict(self, data, train, test, h):
        df = data["df"]
        windows = (1, 7, 30) if df.attrs.get("seconds", 3600) >= 86400 else (1, 24, 168)
        r2 = df["ret"].fillna(0.0) ** 2
        Z = np.column_stack([np.ones(len(df))] +
                            [np.log(r2.rolling(w).mean() + dataset.VOL_EPS).to_numpy() for w in windows])
        y = data["y"].to_numpy()
        ok = train & np.isfinite(Z).all(axis=1) & np.isfinite(y)
        beta, *_ = np.linalg.lstsq(Z[ok], y[ok], rcond=None)
        return np.nan_to_num(Z[test], nan=np.nanmean(Z[ok], axis=0)) @ beta


class LightGBM:
    name = "lgbm"

    def __init__(self, **params):
        # LightGBM's own interface: no scikit-learn needed
        self.rounds = params.pop("rounds", 400)
        self.params = dict(objective="regression", learning_rate=0.03, num_leaves=31,
                           bagging_fraction=0.8, bagging_freq=1,
                           feature_fraction=0.8, lambda_l2=1.0, seed=7, verbosity=-1)
        self.params.update(params)

    def fit_predict(self, data, train, test, h):
        import lightgbm as lgb
        X, y = data["X"], data["y"]
        # LightGBM handles missing feature values itself; only skip the warm-up
        # rows (before the longest window is full) and rows with no target
        ok = train & X["ret_sum720"].notna().to_numpy() & y.notna().to_numpy()
        if ok.sum() < 1000:
            raise ValueError(f"Only {ok.sum()} usable training rows for LightGBM; need 1000+")
        yt = y[ok]
        lo, hi = np.nanpercentile(yt.to_numpy(), [1, 99])           # tame fat tails
        params = dict(self.params)
        params.setdefault("min_data_in_leaf", int(min(500, max(20, ok.sum() // 50))))
        booster = lgb.train(params, lgb.Dataset(X[ok], label=yt.clip(lo, hi)),
                            num_boost_round=self.rounds)
        return booster.predict(X[test])


ALL = {"naive": Naive, "drift": Drift, "arima": Arima, "har": HAR, "lgbm": LightGBM}
DEEP = ("lstm", "tcn", "patchtst")
BASELINES = list(ALL)


def deep_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def fits(name: str, target: str) -> bool:
    return target in getattr(ALL.get(name), "targets", dataset.TARGETS)


def make(names: list[str], epochs: int = 15, device: str = "auto", progress=None,
         target: str = "return"):
    if names == ["all"]:
        names = [n for n in BASELINES if fits(n, target)] + (list(DEEP) if deep_available() else [])
    unknown = [n for n in names if n not in ALL and n not in DEEP]
    if unknown:
        raise ValueError(f"Unknown model(s) {', '.join(unknown)}; choose from "
                         f"{', '.join(BASELINES + list(DEEP))}")
    wrong = [n for n in names if n in ALL and not fits(n, target)]
    if wrong:
        raise ValueError(f"{', '.join(wrong)} cannot forecast {target}")
    if "naive" not in names:                       # always needed as the yardstick
        names = ["naive"] + names
    models = []
    for n in names:
        if n in DEEP:
            if not deep_available():
                raise ValueError("PyTorch is not installed; see the README for the install command")
            from . import deep
            models.append(deep.ALL[n](epochs=epochs, device=device, progress=progress))
        else:
            models.append(ALL[n]())
    return models
