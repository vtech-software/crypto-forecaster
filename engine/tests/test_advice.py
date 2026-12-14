"""Suggested next steps.

Run from the engine folder:  python -m unittest -v
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import unittest

try:
    from vtcf import advice, db, forecast, track
    from tests.test_volatility_daily import garch_db
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "Phase 2 packages not installed")
class AdviceTests(unittest.TestCase):
    def setUp(self):
        self.conn = garch_db(24 * 30 * 14)
        self.addCleanup(self.conn.close)
        self.fc = forecast.live(self.conn, "BTC", "1h")

    def actions(self, fc=None, **kw):
        return [s["action"] for s in advice.next_steps(self.conn, "BTC", "1h", fc or self.fc,
                                                       schedule_status={"hourly": None}, limit=10, **kw)]

    def test_old_analysis_suggests_update_first(self):
        acts = self.actions()                  # made-up candles end in 2016, so it is very old
        self.assertEqual(acts[0], "analyze")
        self.assertIn("backtest_vol", acts)    # no backtest has chosen a model yet
        self.assertIn("watch", acts)
        self.assertIn("daily", acts)

    def test_done_steps_disappear(self):
        track.watch(self.conn, "add", "BTC", "1h")
        self.conn.execute("CREATE TABLE IF NOT EXISTS selected_models (symbol TEXT, interval TEXT, target TEXT, "
                          "horizon INTEGER, run_id INTEGER, model TEXT, dm_p REAL, decided_utc TEXT)")
        self.conn.execute("INSERT INTO selected_models VALUES ('BTC-USD','1h','volatility',24,1,'har',0.0,"
                          "strftime('%Y-%m-%dT%H:%M:%SZ','now'))")
        acts = self.actions()
        self.assertNotIn("watch", acts)
        self.assertNotIn("backtest_vol", acts)

    def test_every_step_is_complete(self):
        for s in advice.next_steps(self.conn, "BTC", "1h", self.fc, schedule_status={}, limit=10):
            self.assertTrue(s["title"] and s["why"])
            self.assertIn(s["action"], {"analyze", "backtest_vol", "backtest_dir", "watch", "schedule_on",
                                        "daily", "hourly", "none"})
            if s["action"] != "none":
                self.assertTrue(s["button"])


if __name__ == "__main__":
    unittest.main()
