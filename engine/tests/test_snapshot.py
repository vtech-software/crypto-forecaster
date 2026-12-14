"""Status snapshot for Jarvis, and runs that never overlap.

Run from the engine folder:  python -m unittest -v tests.test_snapshot
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    from vtcf import db, forecast, schedule, snapshot, track
    from tests.test_volatility_daily import garch_db
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "Phase 2 packages not installed")
class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.dbp = self.tmp / "f.db"

    def fill(self, steps=30):
        full = garch_db(24 * 30 * 14)
        rows = full.execute("SELECT ts, open, high, low, close, volume FROM candles ORDER BY ts").fetchall()
        full.close()
        conn = db.connect(self.dbp)
        db.upsert_candles(conn, "BTC-USD", "1h", rows[:-steps])
        for k in range(steps):
            db.upsert_candles(conn, "BTC-USD", "1h", [rows[len(rows) - steps + k]])
            forecast.live(conn, "BTC", "1h", horizons=[1, 4, 24] if k == steps - 1 else [1, 4])
        return conn, rows

    def test_snapshot_contents(self):
        conn, rows = self.fill()
        now = rows[-1][0] + 3600
        data = snapshot.build(conn, now=now)
        self.assertEqual(data["schema"], 1)
        c = data["coins"][0]
        self.assertEqual(c["symbol"], "BTC-USD")
        self.assertAlmostEqual(c["price"], round(rows[-1][4], 6))
        self.assertAlmostEqual(c["change_24h_pct"], round((rows[-1][4] / rows[-25][4] - 1) * 100, 2))
        self.assertEqual([m["horizon"] for m in c["forecast"]["moves"]], [1, 4, 24])
        self.assertTrue(all(m["low"] < c["price"] < m["high"] for m in c["forecast"]["moves"]))
        tr = {t["horizon"]: t for t in c["track_record"]}
        self.assertEqual(tr[1]["scored_all"], 29)
        self.assertTrue(0 <= tr[1]["inside_range_all_pct"] <= 100)
        self.assertEqual(tr[1]["scored_7d"], 29)       # all within the last week
        self.assertIsNotNone(c["paper_account"])
        json.dumps(data)                                # plain JSON, nothing exotic

    def test_write_is_complete_json_in_both_places(self):
        conn, _ = self.fill(steps=3)
        extra = self.tmp / "shared" / "crypto.json"
        paths = snapshot.write(conn, extra=extra, path=self.tmp / "status" / "c.json")
        for p in paths:
            self.assertEqual(json.loads(p.read_text())["coins"][0]["coin"], "BTC")
        self.assertFalse(any(p.name.endswith(".tmp") for p in self.tmp.rglob("*")))

    def test_runs_never_overlap(self):
        conn, _ = self.fill(steps=3)
        conn.close()
        lock = self.tmp / "auto.lock"
        out = self.tmp / "status.json"
        with mock.patch.object(schedule, "LOCK", lock), mock.patch.object(schedule, "LOG", self.tmp / "auto.log"), \
                mock.patch.object(snapshot, "DEFAULT_PATH", self.tmp / "default.json"), \
                mock.patch.object(schedule, "auto", return_value={"coins": ["BTC-USD"], "errors": []}) as run:
            lock.write_text("123")                      # another run is going and does not finish
            res = schedule.run_locked(db_path=self.dbp, wait_minutes=0.03, out=out)
            self.assertTrue(res["busy"])
            run.assert_not_called()
            self.assertTrue(json.loads(out.read_text())["last_run"]["busy"])

            old = time.time() - 3600                    # a lock left by a crashed run is cleared
            os.utime(lock, (old, old))
            res = schedule.run_locked(db_path=self.dbp, out=out)
            run.assert_called_once()
            self.assertFalse(lock.exists())
            self.assertEqual(json.loads(out.read_text())["last_run"]["updated"], ["BTC-USD"])


if __name__ == "__main__":
    unittest.main()
