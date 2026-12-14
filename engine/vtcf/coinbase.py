"""Coinbase public market data (no API key needed).

Uses the Coinbase Exchange public REST API:
  GET /products/{product_id}
  GET /products/{product_id}/candles?granularity=&start=&end=
Each candles call returns at most 300 candles, newest first, as
[time, low, high, open, close, volume].

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from . import config
from .db import Candle

BASE_URL = "https://api.exchange.coinbase.com"
MAX_CANDLES = 300
USER_AGENT = f"VtechCryptoForecaster/{config.VERSION}"


class CoinbaseError(Exception):
    """Network or API problem."""


class SymbolNotFound(CoinbaseError):
    """The exchange has no such trading pair."""


def product_id(symbol: str, quote: str = config.DEFAULT_QUOTE) -> str:
    """'btc' -> 'BTC-USD'; 'ETH-USDC' stays as typed."""
    s = symbol.strip().upper()
    if not s:
        raise ValueError("Symbol is empty")
    return s if "-" in s else f"{s}-{quote.upper()}"


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CoinbaseClient:
    def __init__(self, timeout: float = 20.0, min_gap: float = 0.15,
                 retries: int = 5) -> None:
        self.timeout = timeout
        self.min_gap = min_gap      # seconds between requests (public limit ~10/s)
        self.retries = retries
        self.requests = 0
        self._last = 0.0

    def _get(self, path: str, params: dict | None = None):
        url = BASE_URL + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        delay = 1.0
        for attempt in range(self.retries + 1):
            wait = self.min_gap - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            req = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT, "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise SymbolNotFound(path) from e
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                body = e.read().decode("utf-8", "replace")[:200]
                raise CoinbaseError(f"HTTP {e.code} from Coinbase: {body}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.retries:
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                raise CoinbaseError(f"Could not reach Coinbase: {e}") from e
        raise CoinbaseError("Too many retries")

    def product(self, pid: str) -> dict:
        """Details of a trading pair; raises SymbolNotFound if it doesn't exist."""
        try:
            return self._get(f"/products/{urllib.parse.quote(pid)}")
        except SymbolNotFound:
            raise SymbolNotFound(f"Coinbase has no trading pair {pid}") from None

    def candles(self, pid: str, granularity: int, start: int, end: int) -> list[Candle]:
        """Candles with start <= ts <= end, oldest first."""
        data = self._get(f"/products/{urllib.parse.quote(pid)}/candles", {
            "granularity": granularity, "start": _iso(start), "end": _iso(end)})
        if not isinstance(data, list):
            raise CoinbaseError(f"Unexpected candles response: {str(data)[:200]}")
        out: list[Candle] = []
        for row in data:
            t, low, high, open_, close, vol = row[:6]
            t = int(t)
            if start <= t <= end:
                out.append((t, float(open_), float(high), float(low),
                            float(close), float(vol)))
        out.sort(key=lambda r: r[0])
        return out
