"""Run the full backfill and repeat it until no day fails (ingestion is resumable).
Run: python scripts/run_backfill.py [max_rounds]
"""

from __future__ import annotations

import sys
import time

from src.config import CFG
from src.ingest import main

if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for i in range(1, rounds + 1):
        print(f"=== backfill round {i}/{rounds}", flush=True)
        if main(["--start", CFG.data_start, "--end", CFG.data_end]) == 0:
            print("=== BACKFILL COMPLETE: 0 failed", flush=True)
            break
        time.sleep(60)
    else:
        print("=== BACKFILL STOPPED WITH FAILURES", flush=True)
