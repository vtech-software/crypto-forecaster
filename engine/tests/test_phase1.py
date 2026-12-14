"""Phase 1 tests - run from the engine folder:  python -m unittest -v

Uses a fake Coinbase so no internet is needed.
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import unittest

from vtcf import db, quality
from vtcf.coinbase import MAX_CANDLES, SymbolNotFound, product_id
from vtcf.sync import last_closed_start, sync

H = 3600
NOW = 1_765_000_000 + 1234           # not on an hour boundary on purpose
HIST_START = (NOW // H) * H - 2000 * H  # fake exchange has 2000 hours of history
HOLE = range(HIST_START + 500 * H, HIST_START + 505 * H, H)  # 5 missing hours


class FakeCoinbase:
    def __init__(self, now=NOW):
        self.now = now
        self.requests = 0
        self.max_span_seen = 0

    def product(self, pid):
        if pid != "BTC-USD":
            raise SymbolNotFound(pid)
        return {"id": pid}

    def candles(self, pid, g, start, end):
        self.requests += 1
        n = (end - start) // g + 1
        self.max_span_seen = max(self.max_span_seen, n)
        assert n <= MAX_CANDLES, f"asked for {n} candles in one call"
        out = []
        t = (start // g) * g
        while t <= end:
            # exchange also serves the forming candle; sync must drop it
            if HIST_START <= t <= (self.now // g) * g and t not in HOLE:
                p = 100 + (t - HIST_START) / H
                out.append((t, p, p + 1, p - 1, p + 0.5, 10.0))
            t += g
        return out


class Phase1Tests(unittest.TestCase):
    def setUp(self):
        self.conn = db.connect(":memory:")
        self.addCleanup(self.conn.close)

    def test_product_id(self):
        self.assertEqual(product_id(" btc "), "BTC-USD")
        self.assertEqual(product_id("eth-usdc"), "ETH-USDC")

    def test_first_run_downloads_all_history_without_forming_candle(self):
        fake = FakeCoinbase()
        r = sync(self.conn, fake, "BTC", "1h", now=NOW)
        newest = last_closed_start(NOW, H)
        self.assertEqual(r.first_ts, HIST_START)
        self.assertEqual(r.last_ts, newest)
        expected = (newest - HIST_START) // H + 1 - len(HOLE)
        self.assertEqual(r.count, expected)
        self.assertEqual(r.added, expected)
        self.assertLessEqual(fake.max_span_seen, MAX_CANDLES)

    def test_second_run_only_fetches_new_candles(self):
        sync(self.conn, FakeCoinbase(), "BTC", "1h", now=NOW)
        later = NOW + 5 * H
        fake = FakeCoinbase(now=later)
        r = sync(self.conn, fake, "BTC", "1h", now=later)
        self.assertEqual(r.added, 5)
        self.assertEqual(fake.requests, 1)
        r2 = sync(self.conn, FakeCoinbase(now=later), "BTC", "1h", now=later)
        self.assertEqual(r2.added, 0)

    def test_since_limits_history(self):
        since = HIST_START + 1500 * H
        r = sync(self.conn, FakeCoinbase(), "BTC", "1h", since=since, now=NOW)
        self.assertEqual(r.first_ts, since)

    def test_backfill_extends_history(self):
        since = HIST_START + 1500 * H
        sync(self.conn, FakeCoinbase(), "BTC", "1h", since=since, now=NOW)
        r = sync(self.conn, FakeCoinbase(), "BTC", "1h", backfill=True, now=NOW)
        self.assertEqual(r.first_ts, HIST_START)

    def test_quality_finds_the_hole(self):
        sync(self.conn, FakeCoinbase(), "BTC", "1h", now=NOW)
        rep = quality.check(self.conn, "BTC", "1h", now=NOW)
        self.assertEqual(rep["missing"], 5)
        self.assertEqual(rep["gap_count"], 1)
        self.assertEqual(rep["bad_price_rows"], 0)
        self.assertEqual(rep["candles_behind"], 0)
        self.assertEqual(rep["status"], "ok")

    def test_quality_flags_bad_prices_and_staleness(self):
        db.upsert_candles(self.conn, "BTC-USD", "1h", [(HIST_START, 10, 9, 11, 10, 1)])
        rep = quality.check(self.conn, "BTC", "1h", now=NOW)
        self.assertEqual(rep["bad_price_rows"], 1)
        self.assertEqual(rep["status"], "attention")

    def test_unknown_symbol_stores_nothing(self):
        with self.assertRaises(SymbolNotFound):
            sync(self.conn, FakeCoinbase(), "NOPE", "1h", now=NOW)
        self.assertEqual(db.stored_series(self.conn), [])

    def test_daily_interval_kept_separate(self):
        sync(self.conn, FakeCoinbase(), "BTC", "1h", now=NOW)
        sync(self.conn, FakeCoinbase(), "BTC", "1d", now=NOW)
        series = {(s, i) for s, i, *_ in db.stored_series(self.conn)}
        self.assertEqual(series, {("BTC-USD", "1h"), ("BTC-USD", "1d")})


if __name__ == "__main__":
    unittest.main()
