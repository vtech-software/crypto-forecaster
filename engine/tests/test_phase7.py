"""Phase 7 tests - forecast log, scoring, paper account, watchlist.

Run from the engine folder:  python -m unittest -v
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import unittest

try:
    import numpy as np
    from vtcf import db, forecast, schedule, track
    from tests.test_volatility_daily import garch_db
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

H = 3600


@unittest.skipUnless(HAVE, "Phase 2 packages not installed")
class Phase7Tests(unittest.TestCase):
    horizons = [1, 4]

    def replay(self, steps=40, horizons="class"):
        """Reveal the last `steps` hours one at a time, forecasting after each, like the hourly task."""
        full = garch_db(24 * 30 * 14)
        self.addCleanup(full.close)
        rows = full.execute("SELECT ts, open, high, low, close, volume FROM candles ORDER BY ts").fetchall()
        conn = db.connect(":memory:")
        self.addCleanup(conn.close)
        db.upsert_candles(conn, "BTC-USD", "1h", rows[:-steps])
        for k in range(steps):
            db.upsert_candles(conn, "BTC-USD", "1h", [rows[len(rows) - steps + k]])
            forecast.live(conn, "BTC", "1h", horizons=self.horizons if horizons == "class" else horizons)
        return conn, rows

    def test_forecasts_are_logged_once_per_candle(self):
        conn, _ = self.replay(steps=6)
        forecast.live(conn, "BTC", "1h", horizons=[1, 4])          # same candle again: no new rows
        n = conn.execute("SELECT COUNT(*) FROM live_forecasts").fetchone()[0]
        self.assertEqual(n, 6 * 2)

    def test_scores_match_what_happened(self):
        conn, rows = self.replay(steps=30)
        scored = conn.execute("SELECT horizon, COUNT(*) FROM live_forecasts WHERE actual IS NOT NULL "
                              "GROUP BY horizon ORDER BY horizon").fetchall()
        self.assertEqual(scored, [(1, 29), (4, 26)])               # a forecast is scored once its time is up
        ts, h, close, actual, ret = conn.execute(
            "SELECT candle_ts, horizon, close, actual, ret_actual FROM live_forecasts "
            "WHERE horizon=4 AND actual IS NOT NULL ORDER BY candle_ts LIMIT 1").fetchone()
        closes = {r[0]: r[4] for r in rows}
        self.assertAlmostEqual(ret, np.log(closes[ts + 4 * H] / close))
        r2 = sum(np.log(closes[ts + k * H] / closes[ts + (k - 1) * H]) ** 2 for k in range(1, 5))
        self.assertAlmostEqual(actual, np.log(r2 + 1e-8))

    def test_scorecard_and_paper_account(self):
        conn, rows = self.replay(steps=60)
        sc = track.scorecard(conn, "BTC", "1h")
        vol = {r["horizon"]: r for r in sc["targets"]["volatility"]}
        self.assertEqual(vol[1]["scored"], 59)
        self.assertIn("error_removed_pct", vol[1])
        self.assertIn("p_value", vol[1])
        self.assertTrue(0 <= vol[4]["inside_range_pct"] <= 100)
        pa = sc["paper"]
        self.assertEqual(pa["updates"], 60)
        self.assertTrue(0 <= pa["position_pct"] <= 100)
        # buy and hold just follows the price after its one purchase
        first, last = rows[-60][4], rows[-1][4]
        self.assertAlmostEqual(pa["bh_equity"], 10_000 * (1 - 0.0062) * last / first, places=6)

    def test_saved_analysis_is_reused_until_something_changes(self):
        conn, rows = self.replay(steps=3, horizons=None)
        first = forecast.live(conn, "BTC", "1h")             # same candle: reused, not retrained
        self.assertTrue(first["from_saved"])
        again = forecast.live(conn, "BTC", "1h", fresh=True)
        self.assertFalse(again["from_saved"])
        h = track.history(conn)
        self.assertEqual(len(h["analyses"]), 3)
        old = track.load_analysis(conn, "BTC", "1h", h["analyses"][-1]["candle_ts"])
        self.assertEqual(old["last_candle"], h["analyses"][-1]["last_candle"])
        # a backtest choosing a model makes the saved analysis stale
        conn.execute("CREATE TABLE IF NOT EXISTS selected_models (symbol TEXT, interval TEXT, target TEXT, "
                     "horizon INTEGER, run_id INTEGER, model TEXT, dm_p REAL, decided_utc TEXT)")
        conn.execute("INSERT INTO selected_models VALUES ('BTC-USD', '1h', 'volatility', 1, 9, 'naive', NULL, 'x')")
        self.assertFalse(forecast.live(conn, "BTC", "1h")["from_saved"])

    def test_watchlist(self):
        conn = db.connect(":memory:")
        self.addCleanup(conn.close)
        track.watch(conn, "add", "eth")
        track.watch(conn, "add", "SOL", "1d")
        self.assertEqual([r[:2] for r in track.watch(conn, "list")], [["ETH-USD", "1h"], ["SOL-USD", "1d"]])
        track.watch(conn, "remove", "ETH")
        self.assertEqual(len(track.watch(conn, "list")), 1)

    def test_schedule_status_never_fails(self):
        st = schedule.status()
        self.assertIn("hourly", st)
        self.assertIn("weekly", st)


if __name__ == "__main__":
    unittest.main()
