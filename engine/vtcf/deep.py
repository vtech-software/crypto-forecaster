"""Deep learning forecasters: LSTM, TCN and PatchTST (lite), in PyTorch.

Each model reads the last SEQ_LEN candles (one week of hourly data) and
forecasts the return for every horizon at once, so it is trained once
per walk-forward fold. Training uses the GPU when one is available.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import dataset

SEQ_LEN = 168          # candles each forecast looks back over
WARMUP = 168           # longest rolling window in the sequence features


def pick_device(pref: str = "auto") -> tuple[torch.device, str]:
    if pref == "cpu" or (pref == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu"), "CPU"
    if not torch.cuda.is_available():
        raise ValueError("--device cuda was asked for, but PyTorch sees no CUDA GPU")
    return torch.device("cuda"), torch.cuda.get_device_name(0)


def sequence_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-candle inputs for the sequence models (no look-ahead)."""
    r = df["ret"].fillna(0.0)
    close = df["close"]
    lv = np.log1p(df["volume"])
    hour, dow = df.index.hour, df.index.day_of_week
    f = pd.DataFrame({
        "ret": r,
        "hl_range": np.log(df["high"] / df["low"]),
        "ret_sum24": r.rolling(24).sum(),
        "vol24": r.rolling(24).std(),
        "vol168": r.rolling(168).std(),
        "dist_ema168": np.log(close / close.ewm(span=168, adjust=False).mean()),
        "volume_z": (lv - lv.rolling(168).mean()) / lv.rolling(168).std(),
        "no_trade": df["no_trade"].astype(float),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
    }, index=df.index)
    return f.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- networks

class LSTMNet(nn.Module):
    def __init__(self, d, n_out, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(d, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, n_out))

    def forward(self, x):                       # x: (batch, SEQ_LEN, d)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class _TCNBlock(nn.Module):
    def __init__(self, c, k, dilation, dropout):
        super().__init__()
        self.cut = (k - 1) * dilation
        self.conv1 = nn.Conv1d(c, c, k, dilation=dilation, padding=self.cut)
        self.conv2 = nn.Conv1d(c, c, k, dilation=dilation, padding=self.cut)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):                       # causal: trim the right padding
        y = self.drop(self.act(self.conv1(x)[..., :-self.cut]))
        y = self.drop(self.act(self.conv2(y)[..., :-self.cut]))
        return x + y


class TCNNet(nn.Module):
    def __init__(self, d, n_out, channels=64, k=3, dilations=(1, 2, 4, 8, 16, 32, 64), dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(d, channels, 1)
        self.blocks = nn.Sequential(*[_TCNBlock(channels, k, dl, dropout) for dl in dilations])
        self.head = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, n_out))

    def forward(self, x):
        y = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(y[..., -1])


class PatchTSTNet(nn.Module):
    """Lite PatchTST: the week is cut into overlapping 24-candle patches,
    each patch becomes a token, and a small Transformer reads the tokens."""

    def __init__(self, d, n_out, patch=24, stride=12, dm=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_patches = (SEQ_LEN - patch) // stride + 1
        self.embed = nn.Linear(patch * d, dm)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, dm))
        layer = nn.TransformerEncoderLayer(dm, heads, dm * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dm), nn.Flatten(), nn.Linear(n_patches * dm, n_out))

    def forward(self, x):
        p = x.unfold(1, self.patch, self.stride)            # (b, n_patches, d, patch)
        p = p.reshape(p.shape[0], p.shape[1], -1)
        return self.head(self.encoder(self.embed(p) + self.pos))


# ---------------------------------------------------------------- forecaster

class DeepForecaster:
    net_cls: type = LSTMNet
    name = "deep"

    def __init__(self, epochs=15, device="auto", batch=512, lr=1e-3, patience=3,
                 seed=7, progress=None):
        self.epochs, self.batch, self.lr, self.patience, self.seed = epochs, batch, lr, patience, seed
        self.device, self.device_name = pick_device(device)
        self.horizons: list[int] = [1]
        self.target = "return"
        self.say = progress or (lambda _m: None)
        self._folds: dict[int, np.ndarray] = {}   # trained once per fold, reused for every horizon
        self._feat_cache = None

    def fit_predict(self, data, train, test, h):
        test_idx = np.flatnonzero(test)
        key = int(test_idx[0])
        if key not in self._folds:
            self._folds[key] = self._train_predict(data["df"], key, test_idx)
        return self._folds[key][:, self.horizons.index(h)]

    def _arrays(self, df):
        if self._feat_cache is None or self._feat_cache[0] is not df:
            F = sequence_features(df).to_numpy(np.float32)
            Y = np.column_stack([dataset.forward_target(df, h, self.target).to_numpy()
                                 for h in self.horizons])
            self._feat_cache = (df, F, Y.astype(np.float32))
        return self._feat_cache[1], self._feat_cache[2]

    def _train_predict(self, df, first_test, test_idx):
        t0 = time.time()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        F, Y = self._arrays(df)
        max_h = max(self.horizons)
        start = WARMUP + SEQ_LEN
        end = first_test - max_h                      # no training target reaches the fold
        rows = np.arange(start, end)
        rows = rows[np.isfinite(Y[rows]).all(axis=1)]
        if len(rows) < 1500:
            raise ValueError(f"{self.name}: only {len(rows)} training windows; need 1500+")

        # scale with training statistics only
        mu = np.nanmean(F[WARMUP:end], axis=0)
        sd = np.nanstd(F[WARMUP:end], axis=0)
        sd[sd == 0] = 1.0
        Fs = np.nan_to_num((F - mu) / sd).astype(np.float32)
        ymu = Y[rows].mean(axis=0)
        ysd = Y[rows].std(axis=0)
        ysd[ysd == 0] = 1.0
        Ys = np.clip(np.nan_to_num((Y - ymu) / ysd), -5, 5).astype(np.float32)

        n_val = max(len(rows) // 10, 300)
        tr, va = rows[:-n_val - max_h], rows[-n_val:]

        dev = self.device
        Ft = torch.from_numpy(Fs).to(dev)
        Yt = torch.from_numpy(Ys).to(dev)
        offs = torch.arange(-SEQ_LEN + 1, 1, device=dev)

        def windows(idx):
            return Ft[idx[:, None] + offs]

        net = self.net_cls(F.shape[1], len(self.horizons)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.HuberLoss(delta=1.0)
        tr_t = torch.from_numpy(tr).to(dev)
        va_t = torch.from_numpy(va).to(dev)
        best, best_state, bad, epochs_run = float("inf"), None, 0, 0
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        for _epoch in range(self.epochs):
            epochs_run += 1
            net.train()
            perm = tr_t[torch.randperm(len(tr_t), generator=gen).to(dev)]
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(windows(b)), Yt[b])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            val = self._eval_loss(net, windows, Yt, va_t, loss_fn)
            if val < best - 1e-5:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break

        net.load_state_dict(best_state)
        net.eval()
        out = []
        te = torch.from_numpy(test_idx).to(dev)
        with torch.no_grad():
            for i in range(0, len(te), 4096):
                out.append(net(windows(te[i:i + 4096])).float().cpu().numpy())
        preds = np.concatenate(out) * ysd + ymu
        self.say(f"    {self.name}: {epochs_run} epochs, best validation loss {best:.4f}, "
                 f"{time.time() - t0:.0f} s on {self.device_name}")
        return preds

    @staticmethod
    def _eval_loss(net, windows, Yt, idx, loss_fn):
        net.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(idx), 4096):
                b = idx[i:i + 4096]
                total += loss_fn(net(windows(b)), Yt[b]).item() * len(b)
                n += len(b)
        return total / n


class LSTM(DeepForecaster):
    name, net_cls = "lstm", LSTMNet


class TCN(DeepForecaster):
    name, net_cls = "tcn", TCNNet


class PatchTST(DeepForecaster):
    name, net_cls = "patchtst", PatchTSTNet


ALL = {"lstm": LSTM, "tcn": TCN, "patchtst": PatchTST}
