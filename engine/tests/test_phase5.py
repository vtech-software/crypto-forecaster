"""Phase 5 tests - the live forecast the desktop app shows.

Run from the engine folder:  python -m unittest -v
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import unittest

try:
    from vtcf import backtest, evaluate, forecast
    from tests.test_volatility_daily import garch_db
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "Phase 2 packages not installed")
class Phase5Tests(unittest.TestCase):
    def conn(self, n):
        c = garch_db(n)
        self.addCleanup(c.close)
        return c

    def test_forecast_without_backtest_uses_har_and_no_direction(self):
        c = self.conn(24 * 30 * 14)
        fc = forecast.live(c, "BTC", "1h")
        self.assertEqual([v["horizon"] for v in fc["volatility"]], [1, 4, 24])
        for v in fc["volatility"]:
            self.assertEqual(v["model"], "har")
            self.assertFalse(v["model_proven"])
            self.assertLess(v["low"], fc["last_close"])
            self.assertGreater(v["high"], fc["last_close"])
            self.assertIn(v["gauge"], {"Calm", "Normal", "Turbulent", "Extreme"})
        self.assertTrue(all(d["model"] is None and d["note"] == "No backtest yet" for d in fc["direction"]))
        self.assertGreater(len(fc["history"]), 24 * 29)

    def test_forecast_uses_the_backtests_choice(self):
        c = self.conn(24 * 30 * 22)
        cfg = backtest.Config(target="volatility", horizons=[24], models=["naive", "har"],
                              test_days=180, retrain_days=60, train_start="2015-01-01")
        rep = backtest.run(c, "BTC", "1h", cfg)
        evaluate.save_selection(c, evaluate.evaluate_run(c, rep["run_id"]))
        fc = forecast.live(c, "BTC", "1h", horizons=[24])
        self.assertEqual(fc["volatility"][0]["model"], "har")
        self.assertTrue(fc["volatility"][0]["model_proven"])
        self.assertEqual(fc["volatility"][0]["backtest_run"], rep["run_id"])


if __name__ == "__main__":
    unittest.main()
