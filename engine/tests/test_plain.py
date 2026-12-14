"""Plain-English summaries: every case reads sensibly and never says when to buy or sell.

Run from the engine folder:  python -m unittest -v
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import unittest

try:
    from vtcf import backtest, evaluate, forecast, plain
    from tests.test_phase2 import fake_db
    from tests.test_volatility_daily import garch_db
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

BANNED = ("buy now", "sell now", "good time to buy", "good time to sell", "you should buy", "you should sell")


@unittest.skipUnless(HAVE, "Phase 2 packages not installed")
class PlainTests(unittest.TestCase):
    def check(self, paragraphs):
        text = " ".join(paragraphs).lower()
        for b in BANNED:
            self.assertNotIn(b, text)
        self.assertIn("not financial advice", text)
        self.assertNotIn("e+0", text)            # no scientific notation in prices

    def evaluated(self, conn, **cfg):
        self.addCleanup(conn.close)
        rep = backtest.run(conn, "BTC", "1h", backtest.Config(train_start="2015-01-01", **cfg))
        return evaluate.evaluate_run(conn, rep["run_id"])

    def test_direction_no_edge(self):
        ev = self.evaluated(fake_db(phi=0.0), horizons=[1], models=["naive", "drift"], test_days=60,
                            retrain_days=30)
        text = plain.report_summary(ev)
        self.assertIn("coin flip", text[0])
        self.assertIsNotNone(ev["buy_and_hold"])
        self.check(text)

    def test_volatility_edge(self):
        ev = self.evaluated(garch_db(24 * 30 * 22), target="volatility", horizons=[24],
                            models=["naive", "har"], test_days=180, retrain_days=60)
        text = plain.report_summary(ev)
        self.assertIn("not which way", text[0])
        self.check(text)

    def test_now_summary_every_gauge(self):
        conn = garch_db(24 * 30 * 14)
        self.addCleanup(conn.close)
        fc = forecast.live(conn, "BTC", "1h", log=False)
        self.check(fc["plain"]["paragraphs"])
        for g in ("Calm", "Normal", "Turbulent", "Extreme"):
            for v in fc["volatility"]:
                v["gauge"] = g
            s = plain.now_summary(fc)
            self.assertTrue(s["headline"])
            self.check(s["paragraphs"])

    def test_spans(self):
        self.assertEqual(plain.span(1, "1h"), "next hour")
        self.assertEqual(plain.span(24, "1h"), "next day")
        self.assertEqual(plain.span(3, "1d"), "next 3 days")
        self.assertEqual(plain.money(47581.59), "47,582")
        self.assertEqual(plain.money(0.825), "0.8250")


if __name__ == "__main__":
    unittest.main()
