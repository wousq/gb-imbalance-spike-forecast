"""Ingestion tests with mocked HTTP only (monkeypatch on requests.Session.get)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
import requests

from src.config import CFG
from src.ingest import (
    ElexonClient,
    ElexonError,
    arrow_schema,
    ingest_dataset,
    load_raw,
    normalise,
    partition_path,
)

SAMPLES = Path(__file__).parent / "fixtures" / "samples"
PAST = date(2025, 6, 15)
TODAY = date(2026, 11, 29)


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status: int, body: object = None, headers: dict | None = None) -> None:
        """Store status, body and headers."""
        self.status_code = status
        self._body = body if body is not None else {"data": []}
        self.headers = headers or {}
        self.text = json.dumps(self._body)

    def json(self) -> object:
        """Return the body."""
        return self._body


class Recorder:
    """Replays a scripted list of responses and records every call."""

    def __init__(self, responses: list[FakeResponse | Exception]) -> None:
        """Store the scripted responses."""
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, _session, url, params=None, timeout=None):  # noqa: ANN001
        """Record the call and replay the next response."""
        self.calls.append((url, params))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def sample(name: str) -> dict:
    """Load a captured API sample."""
    return json.loads((SAMPLES / f"{name}_2025-06-15.json").read_text())


@pytest.fixture
def sleeps() -> list[float]:
    """Collect requested sleeps instead of sleeping."""
    return []


@pytest.fixture
def client(sleeps: list[float]) -> ElexonClient:
    """Client whose sleeps are recorded, not performed."""
    return ElexonClient(CFG, sleep=sleeps.append)


def _patch(monkeypatch: pytest.MonkeyPatch, responses: list) -> Recorder:
    """Patch Session.get to replay scripted responses."""
    rec = Recorder(responses)

    def fake_get(self, url, params=None, timeout=None):  # noqa: ANN001
        """Forward Session.get calls to the recorder."""
        return rec(self, url, params=params, timeout=timeout)

    monkeypatch.setattr(requests.Session, "get", fake_get)
    return rec


def test_existing_partition_makes_no_request(monkeypatch, client, tmp_path) -> None:
    """A cached past day makes no HTTP request."""
    rec = _patch(monkeypatch, [])
    path = partition_path("prices", PAST, raw_dir=tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"placeholder")
    s = ingest_dataset(client, "prices", PAST, PAST, raw_dir=tmp_path, today=TODAY)
    assert rec.calls == []
    assert (s.skipped, s.fetched) == (1, 0)


def test_recent_days_are_always_refetched(monkeypatch, client, tmp_path) -> None:
    """Today and yesterday are re-fetched; future days are never requested."""
    rec = _patch(monkeypatch, [FakeResponse(200), FakeResponse(200)])
    for d in (TODAY, date(2026, 11, 28)):
        p = partition_path("prices", d, raw_dir=tmp_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    s = ingest_dataset(
        client, "prices", date(2026, 11, 28), date(2026, 12, 3), raw_dir=tmp_path, today=TODAY
    )
    assert len(rec.calls) == 2  # yesterday + today; future days are never requested
    assert s.fetched == 2


def test_force_refetches(monkeypatch, client, tmp_path) -> None:
    """--force re-downloads a cached day."""
    rec = _patch(monkeypatch, [FakeResponse(200, sample("prices"))])
    p = partition_path("prices", PAST, raw_dir=tmp_path)
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    ingest_dataset(client, "prices", PAST, PAST, force=True, raw_dir=tmp_path, today=TODAY)
    assert len(rec.calls) == 1


def test_429_then_200_retries_and_succeeds(monkeypatch, client, sleeps) -> None:
    """A 429 is retried after a backoff and then succeeds."""
    rec = _patch(monkeypatch, [FakeResponse(429), FakeResponse(200, {"data": [1]})])
    assert client.get_json("/x") == {"data": [1]}
    assert len(rec.calls) == 2
    backoffs = [s for s in sleeps if s >= CFG.backoff_base_s]
    assert len(backoffs) == 1 and backoffs[0] <= CFG.backoff_base_s + CFG.backoff_jitter_s


def test_retry_after_is_honoured(monkeypatch, client, sleeps) -> None:
    """A Retry-After header sets the wait."""
    _patch(monkeypatch, [FakeResponse(503, headers={"Retry-After": "7"}), FakeResponse(200)])
    client.get_json("/x")
    assert 7.0 in sleeps


def test_backoff_doubles_and_gives_up(monkeypatch, client, sleeps) -> None:
    """Backoff doubles with jitter and the client gives up after max attempts."""
    rec = _patch(monkeypatch, [FakeResponse(500)] * CFG.max_attempts)
    with pytest.raises(ElexonError, match="gave up"):
        client.get_json("/x")
    assert len(rec.calls) == CFG.max_attempts
    waits = [s for s in sleeps if s >= CFG.backoff_base_s]
    assert len(waits) == CFG.max_attempts - 1
    for i, w in enumerate(waits):
        lo = min(CFG.backoff_cap_s, CFG.backoff_base_s * CFG.backoff_factor**i)
        assert lo <= w <= min(CFG.backoff_cap_s, lo + CFG.backoff_jitter_s)


def test_connection_error_is_retried(monkeypatch, client) -> None:
    """Connection errors are retried."""
    rec = _patch(monkeypatch, [requests.ConnectionError("boom"), FakeResponse(200)])
    client.get_json("/x")
    assert len(rec.calls) == 2


def test_404_fails_fast(monkeypatch, client) -> None:
    """A 404 raises without retrying."""
    rec = _patch(monkeypatch, [FakeResponse(404), FakeResponse(200)])
    with pytest.raises(ElexonError, match="HTTP 404"):
        client.get_json("/x")
    assert len(rec.calls) == 1


def test_failed_day_is_counted_and_run_continues(monkeypatch, client, tmp_path) -> None:
    """One failing day is counted and the run continues."""
    _patch(monkeypatch, [FakeResponse(400), FakeResponse(200, sample("prices"))])
    s = ingest_dataset(client, "prices", PAST, date(2025, 6, 16), raw_dir=tmp_path, today=TODAY)
    assert (s.failed, s.fetched) == (1, 1)
    assert not partition_path("prices", PAST, raw_dir=tmp_path).exists()


def test_write_is_atomic_and_schema_correct(monkeypatch, client, tmp_path) -> None:
    """Partitions are written atomically with the declared schema."""
    _patch(monkeypatch, [FakeResponse(200, sample("fuelhh"))])
    ingest_dataset(client, "fuelhh", PAST, PAST, raw_dir=tmp_path, today=TODAY)
    assert list(tmp_path.rglob("*.tmp")) == []
    path = partition_path("fuelhh", PAST, raw_dir=tmp_path)
    assert pq.read_schema(path).remove_metadata() == arrow_schema("fuelhh")


def test_empty_day_writes_empty_schema_correct_file(monkeypatch, client, tmp_path) -> None:
    """An empty day writes an empty, schema-correct file."""
    _patch(monkeypatch, [FakeResponse(200, {"data": []})])
    s = ingest_dataset(client, "datl", PAST, PAST, raw_dir=tmp_path, today=TODAY)
    path = partition_path("datl", PAST, raw_dir=tmp_path)
    t = pq.read_table(path)
    assert t.num_rows == 0 and s.empty == 1
    assert t.schema.remove_metadata() == arrow_schema("datl")


def test_publish_window_is_one_day_inclusive(monkeypatch, client, tmp_path) -> None:
    """Publish-time queries cover one day, 00:00Z to 23:59Z."""
    rec = _patch(monkeypatch, [FakeResponse(200, sample("windfor"))])
    ingest_dataset(client, "windfor", PAST, PAST, raw_dir=tmp_path, today=TODAY)
    _, params = rec.calls[0]
    assert params["publishDateTimeFrom"] == "2025-06-15T00:00Z"
    assert params["publishDateTimeTo"] == "2025-06-15T23:59Z"


@pytest.mark.parametrize("dataset", CFG.datasets)
def test_normalise_real_samples(dataset: str) -> None:
    """Real samples normalise to ns UTC times and float64 values."""
    df = normalise(dataset, sample(dataset)["data"])
    assert len(df) > 0
    for col in CFG.time_columns[dataset] + ("_ingested_at",):
        assert str(df[col].dtype) == "datetime64[ns, UTC]"
    for col in CFG.float_columns[dataset]:
        assert df[col].dtype == "float64"


def test_load_raw_roundtrip_and_dedup(monkeypatch, client, tmp_path) -> None:
    """load_raw reads partitions back and drops exact duplicates."""
    body = sample("prices")
    _patch(monkeypatch, [FakeResponse(200, body), FakeResponse(200, body)])
    ingest_dataset(client, "prices", PAST, date(2025, 6, 16), raw_dir=tmp_path, today=TODAY)
    df = load_raw("prices", "2025-06-01", "2025-06-30", raw_dir=tmp_path)
    assert len(df) == len(body["data"])  # identical day twice -> deduplicated
    assert str(df["startTime"].dtype) == "datetime64[ns, UTC]"
    assert df["startTime"].iloc[0] == pd.Timestamp(body["data"][0]["startTime"])
    assert load_raw("prices", "2020-01-01", "2020-01-02", raw_dir=tmp_path).empty
