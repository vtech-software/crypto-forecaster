"""Started by the Windows scheduled tasks (and by Jarvis): one automatic run over the watchlist.

    pythonw run_auto.py                   forecast every watched coin, then write the status snapshot
    pythonw run_auto.py --retrain         also re-run the volatility backtests first
    pythonw run_auto.py --out C:\\x.json   also write a copy of the snapshot there

Runs never overlap: if one is already going, this waits for it (up to 10 minutes,
--wait N to change) and writes the snapshot from its results.

Exit codes: 0 ok, 1 a coin failed, 4 another run was still busy.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vtcf import schedule  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="run_auto.py")
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--direction", action="store_true")
    p.add_argument("--out", help="also write the status snapshot to this file")
    p.add_argument("--wait", type=float, default=10, help="minutes to wait for a run already going")
    a = p.parse_args()
    res = schedule.run_locked(retrain=a.retrain, direction=a.direction, out=a.out, wait_minutes=a.wait)
    code = 4 if res.get("busy") else (1 if res["errors"] else 0)
    # skip Python's normal shutdown: PyTorch's CUDA libraries can crash while unloading on Windows
    os._exit(code)
