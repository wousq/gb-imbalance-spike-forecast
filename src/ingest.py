"""Keyless Elexon Insights client and resumable per-day Parquet cache (SPEC §3).
CLI: ``python -m src.ingest --start YYYY-MM-DD --end YYYY-MM-DD [--datasets ...] [--force]``.
"""

from __future__ import annotations

import argparse
import email.utils
import logging
import os
import random
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from src.config import CFG, Config

log = logging.getLogger(__name__)


class ElexonError(RuntimeError):
    """A request failed permanently (non-retryable 4xx, or retries exhausted)."""


# ---------------------------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------------------------


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header (delta-seconds or HTTP-date) into seconds, or None."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        return None
    return max(0.0, (when - datetime.now(when.tzinfo)).total_seconds())


class ElexonClient:
    """Paced, retrying JSON client for the Elexon Insights API.

    Retries 429, 5xx and connection errors with capped exponential backoff, honouring Retry-After;
    other 4xx responses raise ElexonError at once.
    """

    def __init__(
        self,
        cfg: Config = CFG,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create the client; sleep and clock are injectable for tests."""
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": cfg.user_agent})
        self._sleep = sleep
        self._clock = clock
        self._rng = random.Random(cfg.seed)
        self._last_call: float | None = None
        self.n_requests = 0

    def _backoff(self, attempt: int) -> float:
        """Return the capped exponential backoff with jitter for an attempt (s)."""
        raw = self.cfg.backoff_base_s * self.cfg.backoff_factor ** (attempt - 1)
        return min(self.cfg.backoff_cap_s, raw + self._rng.uniform(0, self.cfg.backoff_jitter_s))

    def _pace(self) -> None:
        """Sleep so consecutive requests are at least request_delay_s apart."""
        if self._last_call is not None:
            wait = self.cfg.request_delay_s - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._clock()

    def get_json(self, path: str, params: dict[str, str] | None = None) -> Any:
        """GET ``api_base + path`` with ``format=json`` and return the decoded body."""
        url = self.cfg.api_base + path
        params = {**(params or {}), "format": "json"}
        last_err = ""
        for attempt in range(1, self.cfg.max_attempts + 1):
            self._pace()
            self.n_requests += 1
            try:
                resp = self.session.get(url, params=params, timeout=self.cfg.http_timeout_s)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                wait = self._backoff(attempt)
            else:
                code = resp.status_code
                if code == 200:
                    return resp.json()
                if code == 429 or code >= 500:
                    last_err = f"HTTP {code}"
                    ra = _retry_after_seconds(resp.headers.get("Retry-After"))
                    wait = ra if ra is not None else self._backoff(attempt)
                else:
                    raise ElexonError(f"HTTP {code} for {url} {params}: {resp.text[:300]}")
            if attempt < self.cfg.max_attempts:
                log.warning(
                    "attempt %d/%d failed (%s); sleeping %.1fs",
                    attempt,
                    self.cfg.max_attempts,
                    last_err,
                    wait,
                )
                self._sleep(wait)
        raise ElexonError(f"gave up after {self.cfg.max_attempts} attempts: {last_err} ({url})")


# ---------------------------------------------------------------------------------------------
# Schemas and normalisation
# ---------------------------------------------------------------------------------------------


def arrow_schema(dataset: str, cfg: Config = CFG) -> pa.Schema:
    """Explicit Arrow schema of a raw partition (so empty days are schema-correct)."""
    fields = []
    for col in cfg.keep_columns[dataset]:
        if col in cfg.time_columns[dataset]:
            typ = pa.timestamp("ns", tz="UTC")
        elif col in cfg.float_columns[dataset]:
            typ = pa.float64()
        elif col in cfg.int_columns:
            typ = pa.int64()
        else:
            typ = pa.string()
        fields.append(pa.field(col, typ))
    fields.append(pa.field("_ingested_at", pa.timestamp("ns", tz="UTC")))
    return pa.schema(fields)


def empty_frame(dataset: str, cfg: Config = CFG) -> pd.DataFrame:
    """Empty DataFrame with the raw schema of ``dataset``."""
    return arrow_schema(dataset, cfg).empty_table().to_pandas()


def normalise(
    dataset: str, records: list[dict], cfg: Config = CFG, ingested_at: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Turn API records into the raw schema: UTC ns datetimes, float64 values, ``_ingested_at``."""
    if not records:
        return empty_frame(dataset, cfg)
    df = pd.DataFrame.from_records(records)
    out = pd.DataFrame(index=df.index)
    for col in cfg.keep_columns[dataset]:
        s = df[col] if col in df else pd.Series([None] * len(df), index=df.index)
        if col in cfg.time_columns[dataset]:
            s = pd.to_datetime(s, utc=True).astype("datetime64[ns, UTC]")
        elif col in cfg.float_columns[dataset]:
            s = pd.to_numeric(s, errors="coerce").astype("float64")
        elif col in cfg.int_columns:
            s = pd.to_numeric(s, errors="raise").astype("int64")
        else:
            s = s.astype("string")
        out[col] = s
    ts = ingested_at if ingested_at is not None else pd.Timestamp.now(tz="UTC")
    out["_ingested_at"] = pd.Series(ts, index=out.index).astype("datetime64[ns, UTC]")
    return out.reset_index(drop=True)


def day_params(dataset: str, day: date, cfg: Config = CFG) -> tuple[str, dict[str, str]]:
    """URL path and query parameters that fetch one partition-day of ``dataset``."""
    ep = cfg.endpoints[dataset]
    ds = day.isoformat()
    path = ep["path"].format(date=ds)
    if ep["mode"] == "settlement":
        return path, {"settlementDateFrom": ds, "settlementDateTo": ds}
    if ep["mode"] == "publish":
        # publishDateTimeTo is inclusive: stop at 23:59 so 00:00Z vintages belong to one day.
        return path, {"publishDateTimeFrom": f"{ds}T00:00Z", "publishDateTimeTo": f"{ds}T23:59Z"}
    return path, {}


def fetch_day(client: ElexonClient, dataset: str, day: date) -> pd.DataFrame:
    """Fetch and normalise one partition-day of ``dataset``."""
    path, params = day_params(dataset, day, client.cfg)
    body = client.get_json(path, params)
    records = body.get("data", []) if isinstance(body, dict) else list(body)
    return normalise(dataset, records, client.cfg)


# ---------------------------------------------------------------------------------------------
# Partition cache
# ---------------------------------------------------------------------------------------------


def partition_path(dataset: str, day: date, cfg: Config = CFG, raw_dir: Path | None = None) -> Path:
    """Path of the partition file for ``dataset`` on ``day``."""
    return (raw_dir or cfg.raw_dir) / dataset / f"date={day.isoformat()}.parquet"


def write_partition(df: pd.DataFrame, path: Path, dataset: str, cfg: Config = CFG) -> None:
    """Write atomically: ``*.tmp`` then ``os.replace``. Empty frames still carry the schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=arrow_schema(dataset, cfg), preserve_index=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


@dataclass
class Summary:
    """Per-dataset counts for the end-of-run summary."""

    fetched: int = 0
    skipped: int = 0
    empty: int = 0
    failed: int = 0
    failed_days: list[str] = field(default_factory=list)


def _days(start: date, end: date) -> list[date]:
    """List every calendar day in [start, end]."""
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def ingest_dataset(
    client: ElexonClient,
    dataset: str,
    start: date,
    end: date,
    force: bool = False,
    raw_dir: Path | None = None,
    today: date | None = None,
) -> Summary:
    """Fetch every partition-day of ``dataset`` in ``[start, end]`` that isn't cached yet.

    Days after ``today`` (UTC) are not requested. Today and yesterday are always re-fetched.
    One failing day is logged and counted; the run continues.
    """
    cfg = client.cfg
    today = today or pd.Timestamp.now(tz="UTC").date()
    stale_from = today - timedelta(days=cfg.stale_days - 1)
    summ = Summary()
    days = [d for d in _days(start, end) if d <= today]
    t0 = time.monotonic()
    for i, day in enumerate(days, 1):
        path = partition_path(dataset, day, cfg, raw_dir)
        if path.exists() and not force and day < stale_from:
            summ.skipped += 1
        else:
            try:
                df = fetch_day(client, dataset, day)
                write_partition(df, path, dataset, cfg)
                summ.fetched += 1
                if df.empty:
                    summ.empty += 1
            except Exception as exc:  # one bad day must not kill a 40-min run
                summ.failed += 1
                summ.failed_days.append(day.isoformat())
                log.error("%s %s failed: %s", dataset, day, exc)
        if i % 50 == 0 or i == len(days):
            log.info(
                "%-8s %4d/%d days  fetched=%d skipped=%d empty=%d failed=%d  (%.0fs)",
                dataset,
                i,
                len(days),
                summ.fetched,
                summ.skipped,
                summ.empty,
                summ.failed,
                time.monotonic() - t0,
            )
    return summ


def ingest_range(
    start: date,
    end: date,
    datasets: Iterable[str] | None = None,
    force: bool = False,
    cfg: Config = CFG,
    client: ElexonClient | None = None,
    raw_dir: Path | None = None,
) -> dict[str, Summary]:
    """Ingest all ``datasets`` for target days ``[start, end]``, plus the history lookback.

    Every dataset is fetched from ``start - forecast_lookback_days`` so the first target day has
    forecast vintages, lagged prices and FUELHH history available (DECISIONS.md).
    """
    client = client or ElexonClient(cfg)
    first = start - timedelta(days=cfg.forecast_lookback_days)
    return {
        ds: ingest_dataset(client, ds, first, end, force=force, raw_dir=raw_dir)
        for ds in (datasets or cfg.datasets)
    }


# ---------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------


def load_raw(
    dataset: str, start: date | str, end: date | str, cfg: Config = CFG, raw_dir: Path | None = None
) -> pd.DataFrame:
    """Read partitions of ``dataset`` whose partition-day is in ``[start, end]`` (inclusive).

    Uses DuckDB ``read_parquet`` over the matching files. Exact duplicate rows (ignoring
    ``_ingested_at``) are dropped. Time columns are returned as ``datetime64[ns, UTC]``.
    """
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    folder = (raw_dir or cfg.raw_dir) / dataset
    files = sorted(
        str(p)
        for p in folder.glob("date=*.parquet")
        if start <= date.fromisoformat(p.stem.removeprefix("date=")) <= end
    )
    if not files:
        return empty_frame(dataset, cfg)
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        df = con.execute("SELECT * FROM read_parquet(?, union_by_name = true)", [files]).df()
    finally:
        con.close()
    for col in cfg.time_columns[dataset] + ("_ingested_at",):
        df[col] = pd.to_datetime(df[col], utc=True).astype("datetime64[ns, UTC]")
    keys = list(cfg.keep_columns[dataset])
    df = df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 when nothing failed, else 1."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", default=CFG.data_start)
    ap.add_argument("--end", default=CFG.data_end)
    ap.add_argument("--datasets", default=",".join(CFG.datasets))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = set(datasets) - set(CFG.datasets)
    if unknown:
        ap.error(f"unknown datasets: {sorted(unknown)}")
    client = ElexonClient(CFG)
    res = ingest_range(
        date.fromisoformat(args.start),
        date.fromisoformat(args.end),
        datasets,
        force=args.force,
        client=client,
    )
    print(f"\nsummary ({client.n_requests} HTTP requests)")
    print(f"{'dataset':<8} {'fetched':>8} {'skipped':>8} {'empty':>6} {'failed':>7}")
    for ds, s in res.items():
        print(f"{ds:<8} {s.fetched:>8} {s.skipped:>8} {s.empty:>6} {s.failed:>7}")
        if s.failed_days:
            print(f"  failed days: {', '.join(s.failed_days[:20])}")
    return 0 if all(s.failed == 0 for s in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
