"""Probe the Elexon endpoints live, save trimmed samples and print the facts in docs/DATA_NOTES.md.
Run: python scripts/probe_api.py
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data.elexon.co.uk/bmrs/api/v1"
UA = {"User-Agent": "gb-imbalance-spike-forecast/0.1"}
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "samples"
DATES = ["2025-03-30", "2025-06-15"]
S = requests.Session()
S.headers.update(UA)


def get(path: str, **params: str) -> tuple[int, object]:
    """GET a path with format=json and return (status, body)."""
    params = {**params, "format": "json"}
    r = S.get(f"{BASE}{path}", params=params, timeout=60)
    time.sleep(0.15)
    try:
        body = r.json()
    except ValueError:
        body = r.text[:300]
    return r.status_code, body


def rows(body: object) -> list[dict]:
    """Return the records list from a response body."""
    if isinstance(body, dict) and "data" in body:
        return body["data"]
    if isinstance(body, list):
        return body
    return []


def save(name: str, date: str, data: list[dict]) -> None:
    """Save up to 50 records as a test fixture."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_{date}.json").write_text(json.dumps({"data": data[:50]}, indent=1))


def day_window(date: str) -> tuple[str, str]:
    """Return the publish-time window for one UTC day."""
    d0 = pd.Timestamp(date, tz="UTC")
    return d0.strftime("%Y-%m-%dT%H:%MZ"), (d0 + pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%MZ")


def describe(name: str, data: list[dict]) -> pd.DataFrame:
    """Print row count, columns and value types."""
    df = pd.DataFrame(data)
    print(f"  rows={len(df)} cols={list(df.columns)}")
    print(f"  dtypes: {dict(Counter(type(v).__name__ for v in data[0].values())) if data else {}}")
    return df


def main() -> None:
    """Probe every dataset and print the findings."""
    for date in DATES:
        print(f"\n######## {date}")
        code, body = get(f"/balancing/settlement/system-prices/{date}")
        d = rows(body)
        print(f"[prices] HTTP {code}")
        df = describe("prices", d)
        save("prices", date, d)
        if len(df):
            print(f"  periods={df.settlementPeriod.nunique()} max_sp={df.settlementPeriod.max()}")
            print(f"  startTime range {df.startTime.min()} .. {df.startTime.max()}")
            ct = pd.to_datetime(df.createdDateTime)
            st = pd.to_datetime(df.startTime)
            print(f"  createdDateTime - startTime: {(ct - st).describe()[['min', '50%', 'max']]}")
            print(f"  SSP==SBP all: {(df.systemSellPrice == df.systemBuyPrice).all()}")

        f, t = day_window(date)
        code, body = get("/datasets/WINDFOR", publishDateTimeFrom=f, publishDateTimeTo=t)
        d = rows(body)
        print(f"[windfor] HTTP {code}")
        df = describe("windfor", d)
        save("windfor", date, d)
        if len(df):
            pt = pd.to_datetime(df.publishTime)
            print(f"  vintages={sorted(pt.dt.strftime('%H:%M').unique())}")
            print(f"  publishTime range {pt.min()} .. {pt.max()}")
            st = pd.to_datetime(df.startTime)
            print(f"  startTime minutes: {sorted(st.dt.minute.unique())}")
            for p, g in df.groupby("publishTime"):
                gs = pd.to_datetime(g.startTime)
                print(f"   vintage {p}: n={len(g)} {gs.min()} .. {gs.max()}")

        code, body = get("/datasets/FUELHH", settlementDateFrom=date, settlementDateTo=date)
        d = rows(body)
        print(f"[fuelhh] HTTP {code}")
        df = describe("fuelhh", d)
        save("fuelhh", date, d)
        if len(df):
            print(
                f"  periods={df.settlementPeriod.nunique()}",
                f"fuelTypes={sorted(df.fuelType.unique())}",
            )
            dup = df.duplicated(["startTime", "fuelType"]).sum()
            print(f"  duplicate (startTime,fuelType) rows: {dup}")

        code, body = get("/datasets/DATL", publishDateTimeFrom=f, publishDateTimeTo=t)
        d = rows(body)
        print(f"[datl] HTTP {code}")
        df = describe("datl", d)
        save("datl", date, d)
        if len(df):
            pt = pd.to_datetime(df.publishTime)
            print(f"  vintages={sorted(pt.unique())}")
            st = pd.to_datetime(df.startTime)
            print(
                f"  startTime range {st.min()} .. {st.max()}",
                f"minutes={sorted(st.dt.minute.unique())}",
            )
            print(f"  revisions: {sorted(df.documentRevisionNumber.unique())}")

    # FUELHH publish delay over 14 days
    print("\n######## FUELHH publish delay, 2025-06-01..2025-06-14")
    frames = []
    for day in pd.date_range("2025-06-01", "2025-06-14"):
        ds = day.strftime("%Y-%m-%d")
        _, body = get("/datasets/FUELHH", settlementDateFrom=ds, settlementDateTo=ds)
        frames.append(pd.DataFrame(rows(body)))
    fh = pd.concat(frames)
    delay = (
        pd.to_datetime(fh.publishTime) - (pd.to_datetime(fh.startTime) + pd.Timedelta(minutes=30))
    ).dt.total_seconds() / 60
    print(delay.describe(percentiles=[0.5, 0.9, 0.99, 0.995, 0.999]))
    print("value counts (min):", delay.round().value_counts().head(10).to_dict())
    for lag in (90, 120, 150):
        ok = (
            pd.to_datetime(fh.publishTime)
            <= pd.to_datetime(fh.startTime) + pd.Timedelta(minutes=lag - 60)
        ).mean()
        print(f"  L={lag}: share publishTime <= startTime+L-60 = {ok:.5f}")

    print("\n######## range limits")
    for path, params in [
        ("/datasets/FUELHH", dict(settlementDateFrom="2025-06-01", settlementDateTo="2025-06-30")),
        (
            "/datasets/WINDFOR",
            dict(publishDateTimeFrom="2025-06-01T00:00Z", publishDateTimeTo="2025-06-30T00:00Z"),
        ),
        (
            "/datasets/DATL",
            dict(publishDateTimeFrom="2025-06-01T00:00Z", publishDateTimeTo="2025-06-30T00:00Z"),
        ),
    ]:
        code, body = get(path, **params)
        print(
            f"  {path} 29d: HTTP {code} rows={len(rows(body))}",
            str(body)[:200] if code != 200 else "",
        )

    # history depth: is 2024-01-01 available for every dataset?
    print("\n######## history depth (2024-01-01)")
    code, body = get("/balancing/settlement/system-prices/2024-01-01")
    print(f"  prices 2024-01-01 HTTP {code} rows={len(rows(body))}")
    code, body = get(
        "/datasets/WINDFOR",
        publishDateTimeFrom="2023-12-29T00:00Z",
        publishDateTimeTo="2023-12-30T00:00Z",
    )
    print(f"  windfor 2023-12-29 HTTP {code} rows={len(rows(body))}")
    code, body = get(
        "/datasets/DATL",
        publishDateTimeFrom="2023-12-29T00:00Z",
        publishDateTimeTo="2023-12-30T00:00Z",
    )
    print(f"  datl 2023-12-29 HTTP {code} rows={len(rows(body))}")
    code, body = get(
        "/datasets/FUELHH", settlementDateFrom="2024-01-01", settlementDateTo="2024-01-01"
    )
    print(f"  fuelhh 2024-01-01 HTTP {code} rows={len(rows(body))}")


if __name__ == "__main__":
    main()
