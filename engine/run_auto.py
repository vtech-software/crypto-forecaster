"""Started by the Windows scheduled tasks: one automatic run over the watchlist.

    pythonw run_auto.py              forecast every watched coin
    pythonw run_auto.py --retrain    also re-run the volatility backtests first

(c) 2026 V-tech Software LLC. All rights reserved.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vtcf import schedule  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    res = schedule.auto(retrain="--retrain" in args, direction="--direction" in args)
    # skip Python's normal shutdown: PyTorch's CUDA libraries can crash while unloading on Windows
    os._exit(1 if res["errors"] else 0)
