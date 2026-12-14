"""Phase 4 tests - significance tests, verdict, model selection and report.

Run from the engine folder:  python -m unittest -v
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from vtcf import backtest, evaluate, report
    from tests.test_phase2 import fake_db
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "Phase 2 packages not installed")
class Phase4Tests(unittest.TestCase):
    def run_bt(self, phi):
        conn = fake_db(phi=phi)
        self.addCleanup(conn.close)
        cfg = backtest.Config(horizons=[1, 4], models=["naive", "drift", "arima", "lgbm"],
                              test_days=60, retrain_days=30, train_start="2017-01-01")
        rep = backtest.run(conn, "BTC", "1h", cfg)
        return conn, evaluate.evaluate_run(conn, rep["run_id"])

    def test_dm_test_basics(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0, 1, 5000)
        _, p_same = evaluate.diebold_mariano(a.copy(), a.copy(), 1)
        self.assertEqual(p_same, 0.5)
        _, p_better = evaluate.diebold_mariano(a * 0.9, a, 1)      # 10% smaller errors
        self.assertLess(p_better, 0.001)
        _, p_worse = evaluate.diebold_mariano(a * 1.1, a, 1)
        self.assertGreater(p_worse, 0.99)

    def test_holm_is_stricter_than_raw(self):
        adj = evaluate.holm({"a": 0.01, "b": 0.02, "c": 0.04})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["b"], 0.04)
        self.assertAlmostEqual(adj["c"], 0.04)

    def test_real_edge_is_found_and_selected(self):
        conn, ev = self.run_bt(phi=0.3)
        self.assertTrue(ev["any_edge"])
        self.assertEqual(ev["selection"][1]["model"], "arima")
        self.assertTrue(ev["horizons"][1]["arima"]["real_edge"])
        self.assertFalse(ev["horizons"][1]["drift"]["real_edge"])
        evaluate.save_selection(conn, ev)
        row = conn.execute("SELECT model FROM selected_models WHERE horizon=1 AND target='return'").fetchone()
        self.assertEqual(row[0], "arima")

    def test_no_pattern_selects_naive(self):
        conn, ev = self.run_bt(phi=0.0)
        self.assertFalse(ev["any_edge"])
        self.assertTrue(all(s["model"] == "naive" for s in ev["selection"].values()))
        self.assertIn("No real edge", ev["headline"])

    def test_report_file(self):
        conn, ev = self.run_bt(phi=0.3)
        with tempfile.TemporaryDirectory() as d:
            path = report.write(conn, ev, Path(d))
            text = path.read_text(encoding="utf-8")
        self.assertIn("Real edge found", text)
        self.assertIn("<svg", text)
        self.assertIn("V-tech Software LLC", text)


if __name__ == "__main__":
    unittest.main()
