"""Regenerate every result from cached raw data: features, walk-forward, value backtest.
Run: python scripts/reproduce.py (or detached via scripts/run_job.sh)
"""

from __future__ import annotations

import time

from src import features, train_eval, value

if __name__ == "__main__":
    for name, step in (
        ("features", features.main),
        ("train_eval", train_eval.main),
        ("value", value.main),
    ):
        t0 = time.perf_counter()
        print(f"=== {name}", flush=True)
        rc = step([])
        print(f"=== {name} done in {time.perf_counter() - t0:.0f}s (rc={rc})", flush=True)
        if rc:
            raise SystemExit(rc)
    print("=== REPRODUCE COMPLETE", flush=True)
