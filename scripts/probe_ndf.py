"""Probe the NDF dataset live, save a trimmed sample and print the facts in docs/DATA_NOTES.md.
Run: python scripts/probe_ndf.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data.elexon.co.uk/bmrs/api/v1"
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "samples"
S = requests.Session()
S.headers.update({"User-Agent": "gb-imbalance-spike-forecast/0.1"})


def get(path: str, **params: str) -> tuple[int, object]:
    """GET a path with format=json and return (status, body)."""
    r = S.get(f"{BASE}{path}", params={**params, "format": "json"}, timeout=60)
    time.sleep(0.15)
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, r.text[:300]


def day(date: str) -> pd.DataFrame:
    """Fetch one publish day of NDF and save the sample for two dates."""
    code, body = get(
        "/datasets/NDF", publishDateTimeFrom=f"{date}T00:00Z", publishDateTimeTo=f"{date}T23:59Z"
    )
    data = body.get("data", []) if isinstance(body, dict) else []
    print(f"\n### {date}: HTTP {code}, {len(data)} rows")
    if date in ("2025-03-30", "2025-06-15"):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"ndf_{date}.json").write_text(json.dumps({"data": data[:50]}, indent=1))
    return pd.DataFrame(data)


def main() -> None:
    """Probe NDF and print the findings."""
    for d in ("2025-03-30", "2025-06-15", "2026-02-01", "2024-01-01"):
        df = day(d)
        if df.empty:
            continue
        print("columns:", list(df.columns))
        print("dtypes:", {c: type(v).__name__ for c, v in df.iloc[0].items()})
        print("boundary values:", df["boundary"].value_counts().to_dict())
        n = df[df["boundary"] == "N"]
        pt, st = pd.to_datetime(n["publishTime"]), pd.to_datetime(n["startTime"])
        print("vintages/day:", pt.nunique(), "minutes past hour:", sorted(pt.dt.minute.unique()))
        print("startTime minutes:", sorted(st.dt.minute.unique()))
        g = n.assign(pt=pt, st=st).groupby("pt")["st"].agg(["min", "max", "count"])
        print(g.head(3).to_string())
        print(g.tail(2).to_string())
        lead = (g["min"] - g.index.to_series()).dt.total_seconds() / 60
        stats = lead.describe()[["min", "50%", "max"]].to_dict()
        print("first delivery - publishTime (min):", stats)
        late = (pt > st).sum()
        print("rows with publishTime > startTime:", int(late))
        dup = n.duplicated(["publishTime", "startTime"]).sum()
        print("duplicate (publishTime, startTime):", int(dup))
    code, body = get(
        "/datasets/NDF",
        publishDateTimeFrom="2025-06-01T00:00Z",
        publishDateTimeTo="2025-06-30T00:00Z",
    )
    print("\n29-day range:", code, str(body)[:200] if code != 200 else "ok")
    # documented fallbacks, recorded in DATA_NOTES
    for path, params in (
        ("/forecast/demand/day-ahead/history", {"publishTime": "2025-06-15T10:46:00Z"}),
        ("/forecast/demand/day-ahead/evolution", {"startTime": "2025-06-16T12:00:00Z"}),
    ):
        code, body = get(path, **params)
        rows = body.get("data", body) if isinstance(body, dict) else body
        print(path, code, len(rows) if isinstance(rows, list) else str(rows)[:150])


if __name__ == "__main__":
    main()
