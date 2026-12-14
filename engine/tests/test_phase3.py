"""Phase 3 tests - deep learning models, on made-up data (CPU is fine).

Run from the engine folder:  python -m unittest -v
Skipped automatically if PyTorch is not installed.
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import unittest

try:
    import numpy as np
    import torch
    from vtcf import backtest, deep
    from tests.test_phase2 import fake_db
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "PyTorch not installed")
class Phase3Tests(unittest.TestCase):
    def db(self, **kw):
        conn = fake_db(**kw)
        self.addCleanup(conn.close)
        return conn

    def test_networks_give_one_output_per_horizon(self):
        x = torch.randn(4, deep.SEQ_LEN, 12)
        for cls in (deep.LSTMNet, deep.TCNNet, deep.PatchTSTNet):
            self.assertEqual(tuple(cls(12, 3)(x).shape), (4, 3), cls.__name__)

    def test_tcn_is_causal(self):
        # changing later candles must not change what earlier positions see
        net = deep.TCNNet(12, 1).eval()
        x = torch.randn(1, deep.SEQ_LEN, 12)
        x2 = x.clone()
        x2[:, 100:] = torch.randn(1, deep.SEQ_LEN - 100, 12)
        with torch.no_grad():
            a = net.blocks(net.inp(x.transpose(1, 2)))
            b = net.blocks(net.inp(x2.transpose(1, 2)))
        self.assertTrue(torch.allclose(a[..., :100], b[..., :100], atol=1e-6))
        self.assertFalse(torch.allclose(a[..., 100:], b[..., 100:]))

    def test_deep_model_finds_a_real_pattern(self):
        conn = self.db(hours=24 * 30 * 13)
        cfg = backtest.Config(horizons=[1, 4], models=["naive", "tcn"], test_days=20,
                              retrain_days=30, train_start="2017-01-01", epochs=4, device="auto")
        rep = backtest.run(conn, "BTC", "1h", cfg)
        self.assertGreater(rep["horizons"][1]["tcn"]["r2_vs_naive_pct"], 3)
        self.assertIsNotNone(rep["device"])

    def test_trained_once_per_fold_for_all_horizons(self):
        conn = self.db(hours=24 * 30 * 14)
        calls = []
        orig = deep.DeepForecaster._train_predict

        def spy(self, df, first_test, test_idx):
            calls.append(first_test)
            return orig(self, df, first_test, test_idx)

        deep.DeepForecaster._train_predict = spy
        try:
            cfg = backtest.Config(horizons=[1, 4, 24], models=["lstm"], test_days=20,
                                  retrain_days=10, train_start="2017-01-01", epochs=1, device="auto")
            rep = backtest.run(conn, "BTC", "1h", cfg)
        finally:
            deep.DeepForecaster._train_predict = orig
        self.assertEqual(len(calls), rep["folds"])

    def test_no_training_target_reaches_the_fold(self):
        conn = self.db(hours=24 * 30 * 9)
        from vtcf import dataset
        df = dataset.load(conn, "BTC", "1h", start=None)
        m = deep.TCN(epochs=1, device="auto")
        m.horizons = [1, 24]
        first_test = len(df) - 300
        seen = {}
        orig = torch.from_numpy

        def spy(a):
            if a.ndim == 1 and a.dtype == np.int64 and "train" not in seen:
                seen["train"] = int(a.max())
            return orig(a)

        torch.from_numpy = spy
        try:
            m._train_predict(df, first_test, np.arange(first_test, len(df)))
        finally:
            torch.from_numpy = orig
        self.assertLessEqual(seen["train"] + 24, first_test - 1)


if __name__ == "__main__":
    unittest.main()
