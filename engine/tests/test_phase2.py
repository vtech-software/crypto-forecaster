"""Phase 2 tests - backtest harness and baselines, on made-up data.

Run from the engine folder:  python -m unittest -v
Skipped automatically if the Phase 2 packages are not installed.
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import unittest

try:
    import numpy as np
    import pandas as pd
    from statsmodels.tsa.arima.model import ARIMA
    from vtcf import backtest, baselines, dataset, db, metrics
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

H = 3600


def fake_db(phi=0.3, hours=24 * 30 * 20, seed=7):
    """Hourly BTC-like prices whose returns follow AR(1) - a pattern a model can find."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.005, hours)
    r = np.zeros(hours)
    for t in range(1, hours):
        r[t] = phi * r[t - 1] + e[t]
    close = 30000 * np.exp(np.cumsum(r))
    start = 1_483_228_800  # 2017-01-01
    rows = [(start + i * H, c, c * 1.002, c * 0.998, c, 10.0) for i, c in enumerate(close)]
    conn = db.connect(":memory:")
    db.upsert_candles(conn, "BTC-USD", "1h", rows)
    return conn


@unittest.skipUnless(HAVE, "Phase 2 packages not installed")
class Phase2Tests(unittest.TestCase):
    def db(self, **kw):
        conn = fake_db(**kw)
        self.addCleanup(conn.close)
        return conn

    def test_arima_multi_step_matches_statsmodels(self):
        conn = self.db(hours=3000)
        df = dataset.load(conn, "BTC", "1h", start=None)
        r = df["ret"].fillna(0.0)
        n = len(df)
        train = np.zeros(n, bool)
        train[:2500] = True
        test = np.zeros(n, bool)
        test[2600:2700] = True
        h = 5
        model = baselines.Arima(order=(1, 0, 1), window=2500)
        ours = model.fit_predict({"ret": r}, train, test, h)
        mean, params, _, _ = model._cache[next(iter(model._cache))]
        x = r.to_numpy() - mean
        t = 2699
        ref = ARIMA(x[:t + 1], order=(1, 0, 1), trend="n").filter(params).forecast(h).sum() + mean * h
        self.assertAlmostEqual(ours[-1], ref, places=8)

    def test_harness_finds_a_real_pattern(self):
        conn = self.db()
        cfg = backtest.Config(horizons=[1], models=["naive", "arima", "lgbm"],
                              test_days=60, retrain_days=30, train_start="2017-01-01")
        rep = backtest.run(conn, "BTC", "1h", cfg)
        res = rep["horizons"][1]
        self.assertEqual(res["naive"]["r2_vs_naive_pct"], 0.0)
        self.assertGreater(res["arima"]["r2_vs_naive_pct"], 5)   # AR(1) with phi 0.3 explains ~9%
        self.assertGreater(res["lgbm"]["r2_vs_naive_pct"], 3)
        self.assertGreater(res["arima"]["direction_acc_pct"], 55)

    def test_no_pattern_means_no_edge(self):
        conn = self.db(phi=0.0)
        cfg = backtest.Config(horizons=[1], models=["arima"], test_days=60,
                              retrain_days=30, train_start="2017-01-01")
        res = backtest.run(conn, "BTC", "1h", cfg)["horizons"][1]["arima"]
        self.assertLess(res["r2_vs_naive_pct"], 1)

    def test_results_saved_and_reloadable(self):
        conn = self.db(hours=24 * 30 * 15)
        cfg = backtest.Config(horizons=[1, 4], models=["naive", "drift"], test_days=30,
                              retrain_days=30, train_start="2017-01-01")
        rep = backtest.run(conn, "BTC", "1h", cfg)
        again = backtest.latest(conn, "BTC-USD", "1h")
        self.assertEqual(again["run_id"], rep["run_id"])
        self.assertEqual(set(again["horizons"]), {1, 4})
        n = conn.execute("SELECT COUNT(*) FROM predictions WHERE run_id=?", (rep["run_id"],)).fetchone()[0]
        self.assertEqual(n, 2 * 2 * (30 * 24 + 1))

    def test_fees_are_charged(self):
        nr = np.array([0.01, 0.01, -0.01, 0.01])
        always = metrics.trading_metrics(np.ones(4), nr, 8760, cost=0.0)
        costly = metrics.trading_metrics(np.ones(4), nr, 8760, cost=0.006)
        self.assertEqual(always["trades"], 1)
        self.assertLess(costly["total_return_pct"], always["total_return_pct"])
        self.assertEqual(metrics.trading_metrics(np.full(4, 0.005), nr, 8760, cost=0.006)["trades"], 0)

    def test_features_do_not_look_ahead(self):
        from vtcf import features
        conn = self.db(hours=2000)
        df = dataset.load(conn, "BTC", "1h", start=None)
        full = features.build(df)
        cut = features.build(df.iloc[:1500])
        pd.testing.assert_frame_equal(full.iloc[:1500], cut, check_freq=False)


if __name__ == "__main__":
    unittest.main()
