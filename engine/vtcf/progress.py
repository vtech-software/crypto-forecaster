"""Machine-readable progress for the desktop app.

When the app runs the engine it sets VTCF_PROGRESS=1, and long steps print
lines like  "@@PROGRESS 0.4250 Backtesting fold 3 of 9"  to stderr. The app
turns them into its progress bar. On the command line nothing extra prints.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import os
import sys
import time

_on = os.environ.get("VTCF_PROGRESS") == "1"
_last = 0.0


def report(fraction: float, text: str = "", force: bool = False) -> None:
    """fraction 0..1 of the current command. Throttled to ~10 lines a second."""
    global _last
    if not _on:
        return
    now = time.monotonic()
    if not force and now - _last < 0.1:
        return
    _last = now
    f = min(max(float(fraction), 0.0), 1.0)
    print(f"@@PROGRESS {f:.4f} {text}", file=sys.stderr, flush=True)
