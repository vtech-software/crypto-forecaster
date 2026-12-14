"""Volatility forecasting and daily-candle tests, on made-up data.

Run from the engine folder:  python -m unittest -v
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import unittest

try:
    import numpy as np
    from vtcf import backtest, dataset, db, evaluate, metrics
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

H = 3600


def garch_db(n, seconds=H, interval="1h", seed=3):
    """Prices whose volatility clusters (GARCH(1,1)) but whose direction is random."""
    rng = np.random.default_rng(seed)
    w, a, b = 2e-7, 0.10, 0.85
    var = w / (1 - a - b)
    r = np.zeros(n)
    for t in range(1, n):
        var = w + a * r[t - 1] ** 2 + b * var
        r[t] = rng.normal(0, np.sqrt(var))
    close = 30000 * np.exp(np.cumsum(r))
    start = 1_420_070_400  # 2015-01-01
    rows = [(start + i * seconds, c, c * 1.001, c * 0.999, c, 10.0) for i, c in enumerate(close)]
    conn = db.connect(":memory:")
    db.upsert_candles(conn, "BTC-USD", interval, rows)
    return conn


@unittest.skipUnless(HAVE, "Phase 2 packages not installed")
class VolatilityAndDailyTests(unittest.TestCase):
    def conn(self, *a, **kw):
        c = garch_db(*a, **kw)
        self.addCleanup(c.close)
        return c

    def test_volatility_target_is_future_only(self):
        c = self.conn(500)
        df = dataset.load(c, "BTC", "1h", start=None)
        y = dataset.forward_target(df, 4, "volatility")
        r2 = df["ret"].fillna(0) ** 2
        self.assertAlmostEqual(y.iloc[100], np.log(r2.iloc[101:105].sum() + dataset.VOL_EPS))
        self.assertTrue(np.isnan(y.iloc[-1]))

    def test_har_finds_volatility_clustering(self):
        c = self.conn(24 * 30 * 22)
        cfg = backtest.Config(target="volatility", horizons=[1, 24], models=["naive", "drift", "har", "lgbm"],
                              test_days=180, retrain_days=60, train_start="2015-01-01")
        rep = backtest.run(c, "BTC", "1h", cfg)
        ev = evaluate.evaluate_run(c, rep["run_id"])
        self.assertEqual(ev["target"], "volatility")
        self.assertTrue(ev["horizons"][24]["har"]["real_edge"])
        self.assertGreater(ev["horizons"][24]["har"]["r2_vs_naive_pct"], 10)
        self.assertIn("volatility stays where it is", ev["selection"][24]["text"])
        evaluate.save_selection(c, ev)
        n = c.execute("SELECT COUNT(*) FROM selected_models WHERE target='volatility'").fetchone()[0]
        self.assertEqual(n, 2)

    def test_arima_refused_for_volatility(self):
        c = self.conn(24 * 30 * 14)
        cfg = backtest.Config(target="volatility", models=["arima"], test_days=30)
        with self.assertRaises(ValueError):
            backtest.run(c, "BTC", "1h", cfg)

    def test_daily_candles_use_daily_horizons(self):
        c = self.conn(365 * 6, seconds=86400, interval="1d")
        for target in ("return", "volatility"):
            cfg = backtest.Config(target=target, models=["all"] if False else
                                  (["naive", "drift", "arima", "lgbm"] if target == "return"
                                   else ["naive", "drift", "har", "lgbm"]),
                                  test_days=365, retrain_days=90, train_start="2015-01-01")
            rep = backtest.run(c, "BTC", "1d", cfg)
            self.assertEqual(sorted(rep["horizons"]), [1, 3, 7])
            ev = evaluate.evaluate_run(c, rep["run_id"])
            self.assertEqual(set(ev["selection"]), {1, 3, 7})

    def test_vol_targeting_holds_less_in_storms(self):
        pred = np.log(np.array([1e-4, 1e-4, 1e-2, 1e-2]))      # calm, calm, storm, storm (h=1)
        nr = np.array([0.0, 0.0, -0.05, -0.05])
        strat, pos = metrics.vol_target_returns(pred, nr, cost=0.0, h=1, target_vol=0.01)
        self.assertAlmostEqual(pos[0], 1.0)
        self.assertAlmostEqual(pos[2], 0.1)
        self.assertGreater(strat.sum(), nr.sum())


if __name__ == "__main__":
    unittest.main()
