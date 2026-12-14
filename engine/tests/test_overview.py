"""Coin summary for the app's 2x2 grid and Compare chart: trimmed prices and forecast ranges.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import tempfile
import unittest
from pathlib import Path

from vtcf import db, track
from vtcf.cli import coin_overview


class OverviewChartData(unittest.TestCase):
    def test_history_trimmed_and_ranges_sorted(self):
        with tempfile.TemporaryDirectory() as d:
            conn = db.connect(Path(d) / "t.db")
            t0 = 1_765_000_000
            history = [[t0 + i * 3600, 100.0 + i] for i in range(720)]
            fc = {"symbol": "ETH-USD", "interval": "1h", "made_utc": "2026-12-10T05:00:00Z",
                  "last_candle": "2026-12-10T04:00:00Z", "last_close": 819.0, "history": history,
                  "volatility": [
                      {"horizon": 24, "hours": 24.0, "move_pct": 3.0, "low": 795.0, "high": 844.0, "gauge": "Normal"},
                      {"horizon": 1, "hours": 1.0, "move_pct": 0.6, "low": 814.0, "high": 824.0, "gauge": "Calm"},
                  ]}
            track.save_analysis(conn, fc, history[-1][0])
            row = coin_overview(conn, "ETH", "1h")
            a = row["analysis"]
            self.assertEqual(len(a["history"]), 120)
            self.assertEqual(a["history"][0], history[0])
            self.assertEqual(a["history"][-1], history[-1])      # newest price always kept
            self.assertEqual(a["ranges"], [[1.0, 814.0, 824.0], [24.0, 795.0, 844.0]])
            self.assertEqual(a["gauge"], "Normal")                # longest horizon drives the gauge
            conn.close()


if __name__ == "__main__":
    unittest.main()
