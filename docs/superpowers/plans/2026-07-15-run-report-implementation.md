# Captioning Run Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Capture per-image timing and server-reported decode rate during a normal captioning run, and emit a timestamped markdown report plus a terminal summary after each `run`/`caption` invocation.

**Architecture:** `vlm_client.request_caption` stops discarding the response body — it times its own HTTP round-trip and extracts token counts + decode tokens/sec into a new `CaptionMetrics`, attached to `CaptionResult` via an optional non-comparing field. `run_caption` collects one `CaptionStat` per image (per-image seconds = the successful attempt only). A new pure `run_report.py` renders the stats to markdown + a terminal summary. `cli._do_caption` times the whole stage, writes the report under `<base_dir>/reports/`, prints the summary, and returns its existing failure count unchanged.

**Tech Stack:** Python 3.11, `requests` (HTTP, mocked in tests), `statistics` (stdlib, median/mean), `datetime` (stdlib, timestamps), `click` (CLI), `pytest` + `unittest.mock`.

## Global Constraints

- Decode rate (`decode_tokens_per_sec`) comes **only** from the llama-server response's `timings.predicted_per_second`. There is **no** wall-clock-derived decode rate — deriving `completion_tokens ÷ seconds` and calling it a decode rate would be confidently wrong for a VLM (image prefill dominates the round trip). When `timings` is absent, decode rate is `None` / "n/a"; an explicitly-labelled *end-to-end throughput* (`completion_tokens ÷ round_trip_seconds`) may be shown separately, never in the decode-rate column.
- Metrics extraction must **never raise** — a missing, partial, or wrong-typed `usage`/`timings` block must not turn a successful caption into a `VLMResponseError`. Every field is read defensively (`.get` + `isinstance`), yielding `None` on anything unexpected.
- `CaptionResult.metrics` is declared `field(default=None, compare=False, repr=False)` — without `compare=False`, adding the field silently breaks `==` comparisons the eval harness and tests rely on. `parse_caption_json` stays metrics-ignorant; metrics are attached in `request_caption` after parsing.
- Per-image `seconds` is the **successful attempt only** (resize + request), excluding earlier failed attempts and their `2**attempt` backoff sleeps. Consequently per-image seconds do not sum to the stage total wall-clock; the report says so.
- No manifest schema change — timing is in-memory, per-invocation only.
- Report file: `<base_dir>/reports/run-report-<YYYYMMDD-HHMMSS>.md` — colon-free (survives exFAT/FAT), in a `reports/` subdir (not dumped beside photos). Written for both `run` and `caption`. **No file is written when zero images were captioned this invocation** (idempotent re-runs must not litter empty reports).
- `_do_caption` keeps returning its `int` failure count (the `run` command sums these for its exit code) — the report is a side effect inside `_do_caption`, not a return-contract change.
- Report-write failure (e.g. unwritable dir) prints a warning to stderr and still prints the terminal summary — it must never fail an otherwise-successful captioning run or change its exit code.
- Per-image table shown in full only when ≤ 50 images were captioned this run; beyond that it is suppressed with a note (aggregates still shown).
- No live `llama-server` in the automated test suite — all HTTP mocked.

---

## File Structure

```
src/image_captioner/
  vlm_client.py    # + CaptionMetrics, + CaptionResult.metrics, capture usage/timings + round-trip time
  run_report.py    # NEW: CaptionStat dataclass + render_run_report / render_terminal_summary (pure)
  caption.py       # run_caption returns list[CaptionStat]; per-image seconds = successful attempt
  config.py        # + reports_dir field (defaulted)
  cli.py           # _do_caption times the stage, writes report, prints summary, empty-run guard
tests/
  test_vlm_client.py   # extend: metrics parsing (timings / usage-only / neither / malformed), equality
  test_run_report.py   # NEW
  test_caption.py       # extend: run_caption returns stats; seconds excludes backoff
  test_cli.py            # extend: report file written after caption/run; none on empty run
```

---

### Task 1: `CaptionMetrics` and response capture in `vlm_client.py`

**Files:**
- Modify: `src/image_captioner/vlm_client.py`
- Test: `tests/test_vlm_client.py`

**Interfaces:**
- Produces: `CaptionMetrics` dataclass (`round_trip_seconds: float`, `completion_tokens: int | None`, `decode_tokens_per_sec: float | None`). `CaptionResult` gains `metrics: CaptionMetrics | None = field(default=None, compare=False, repr=False)`. `request_caption(...)` unchanged signature, now returns a `CaptionResult` with `.metrics` populated.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_vlm_client.py`:

```python
from image_captioner.vlm_client import CaptionMetrics


def _response_with_body(body: dict) -> MagicMock:
    fake = MagicMock()
    fake.raise_for_status.return_value = None
    fake.json.return_value = body
    return fake


def _caption_body(extra: dict) -> dict:
    body = {
        "choices": [{"message": {"content": '{"title": "T", "caption": "C", "tags": ["a"]}'}}]
    }
    body.update(extra)
    return body


def test_request_caption_captures_decode_rate_from_timings(tmp_path) -> None:
    image_path = tmp_path / "photo.jpg"
    image_path.write_bytes(b"fake-jpeg-bytes")
    body = _caption_body(
        {"usage": {"completion_tokens": 120}, "timings": {"predicted_per_second": 42.5}}
    )
    with patch(
        "image_captioner.vlm_client.requests.post", return_value=_response_with_body(body)
    ):
        result = request_caption("http://127.0.0.1:8080", image_path, "describe")

    assert result.metrics is not None
    assert result.metrics.decode_tokens_per_sec == 42.5
    assert result.metrics.completion_tokens == 120
    assert result.metrics.round_trip_seconds >= 0.0


def test_request_caption_no_timings_leaves_decode_rate_none(tmp_path) -> None:
    image_path = tmp_path / "photo.jpg"
    image_path.write_bytes(b"fake-jpeg-bytes")
    body = _caption_body({"usage": {"completion_tokens": 77}})  # no timings block
    with patch(
        "image_captioner.vlm_client.requests.post", return_value=_response_with_body(body)
    ):
        result = request_caption("http://127.0.0.1:8080", image_path, "describe")

    assert result.metrics.decode_tokens_per_sec is None
    assert result.metrics.completion_tokens == 77


def test_request_caption_no_usage_or_timings_leaves_both_none(tmp_path) -> None:
    image_path = tmp_path / "photo.jpg"
    image_path.write_bytes(b"fake-jpeg-bytes")
    body = _caption_body({})  # neither usage nor timings
    with patch(
        "image_captioner.vlm_client.requests.post", return_value=_response_with_body(body)
    ):
        result = request_caption("http://127.0.0.1:8080", image_path, "describe")

    assert result.metrics.completion_tokens is None
    assert result.metrics.decode_tokens_per_sec is None


def test_request_caption_malformed_timings_does_not_raise(tmp_path) -> None:
    image_path = tmp_path / "photo.jpg"
    image_path.write_bytes(b"fake-jpeg-bytes")
    body = _caption_body(
        {"usage": "not-a-dict", "timings": {"predicted_per_second": "fast"}}
    )
    with patch(
        "image_captioner.vlm_client.requests.post", return_value=_response_with_body(body)
    ):
        result = request_caption("http://127.0.0.1:8080", image_path, "describe")

    assert result.title == "T"  # caption still returned
    assert result.metrics.decode_tokens_per_sec is None
    assert result.metrics.completion_tokens is None


def test_caption_result_equality_ignores_metrics() -> None:
    a = CaptionResult(title="T", caption="C", tags=["a"])
    b = CaptionResult(
        title="T",
        caption="C",
        tags=["a"],
        metrics=CaptionMetrics(round_trip_seconds=1.0, completion_tokens=5, decode_tokens_per_sec=9.0),
    )
    assert a == b
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_vlm_client.py -v`
Expected: FAIL — `ImportError: cannot import name 'CaptionMetrics'` (and, once that's added, `AttributeError` on `.metrics`).

- [ ] **Step 3: Edit `src/image_captioner/vlm_client.py`**

Change the imports and the two dataclasses at the top:

```python
"""HTTP client for the local llama-server vision+JSON captioning endpoint."""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests


class VLMResponseError(Exception):
    """Raised when the VLM response can't be parsed into the expected shape."""


@dataclass
class CaptionMetrics:
    round_trip_seconds: float
    completion_tokens: int | None
    decode_tokens_per_sec: float | None


@dataclass
class CaptionResult:
    title: str
    caption: str
    tags: list[str]
    metrics: CaptionMetrics | None = field(default=None, compare=False, repr=False)
```

Add a defensive extractor above `request_caption`:

```python
def _extract_metrics(body: dict, round_trip_seconds: float) -> CaptionMetrics:
    """Pull token counts and decode rate from a llama-server response.

    Never raises: any missing or wrong-typed field yields None for that metric,
    so a successful caption is never turned into a failure by odd response shapes.
    """
    completion_tokens = None
    usage = body.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
        completion_tokens = usage["completion_tokens"]

    decode_tokens_per_sec = None
    timings = body.get("timings")
    if isinstance(timings, dict):
        rate = timings.get("predicted_per_second")
        if isinstance(rate, (int, float)) and not isinstance(rate, bool):
            decode_tokens_per_sec = float(rate)

    return CaptionMetrics(
        round_trip_seconds=round_trip_seconds,
        completion_tokens=completion_tokens,
        decode_tokens_per_sec=decode_tokens_per_sec,
    )
```

Replace the body of `request_caption` (from the `response = requests.post(...)` line onward) so it times the round-trip and attaches metrics:

```python
    start = time.monotonic()
    response = requests.post(
        f"{endpoint.rstrip('/')}/v1/chat/completions", json=payload, timeout=timeout
    )
    round_trip_seconds = time.monotonic() - start
    response.raise_for_status()
    body = response.json()
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise VLMResponseError(f"unexpected response shape: {body}") from exc
    result = parse_caption_json(content)
    result.metrics = _extract_metrics(body, round_trip_seconds)
    return result
```

(Leave `_encode_image`, `parse_caption_json`, and the `payload` construction exactly as they are.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_vlm_client.py -v`
Expected: PASS — all existing tests plus the 5 new ones.

- [ ] **Step 5: Commit**

```bash
git add src/image_captioner/vlm_client.py tests/test_vlm_client.py
git commit -m "feat: capture token counts and decode rate from the VLM response"
```

---

### Task 2: `run_report.py` — `CaptionStat` and rendering

**Files:**
- Create: `src/image_captioner/run_report.py`
- Test: `tests/test_run_report.py`

**Interfaces:**
- Consumes: `CaptionMetrics` from `image_captioner.vlm_client` (Task 1).
- Produces: `CaptionStat` dataclass (`image_name: str`, `status: str`, `seconds: float | None`, `metrics: CaptionMetrics | None`, `error: str | None`). `render_run_report(stats: list[CaptionStat], endpoint: str, timestamp: str, total_seconds: float) -> str`. `render_terminal_summary(stats: list[CaptionStat]) -> str`. Constant `MAX_TABLE_ROWS = 50`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_run_report.py
from image_captioner.run_report import (
    CaptionStat,
    render_run_report,
    render_terminal_summary,
)
from image_captioner.vlm_client import CaptionMetrics


def _done(name: str, seconds: float, decode: float | None, tokens: int | None) -> CaptionStat:
    return CaptionStat(
        image_name=name,
        status="done",
        seconds=seconds,
        metrics=CaptionMetrics(
            round_trip_seconds=seconds,
            completion_tokens=tokens,
            decode_tokens_per_sec=decode,
        ),
        error=None,
    )


def _failed(name: str, error: str) -> CaptionStat:
    return CaptionStat(image_name=name, status="failed", seconds=None, metrics=None, error=error)


def test_render_run_report_summary_and_table() -> None:
    stats = [
        _done("a.jpg", 2.0, 40.0, 100),
        _done("b.jpg", 4.0, 20.0, 200),
    ]
    report = render_run_report(stats, "http://127.0.0.1:8080", "2026-07-15T10:00:00+00:00", 6.5)

    assert "http://127.0.0.1:8080" in report
    assert "Images captioned: 2" in report
    assert "Total captioning wall-clock: 6.5s" in report
    # median seconds = 3.00, mean = 3.00; median decode = 30.0
    assert "median 3.00" in report
    assert "median 30.0" in report
    assert "Slowest: b.jpg" in report
    assert "Fastest: a.jpg" in report
    assert "| a.jpg |" in report
    assert "| b.jpg |" in report


def test_render_run_report_shows_na_and_end_to_end_when_no_timings() -> None:
    stats = [_done("a.jpg", 5.0, None, 250)]  # no decode rate, has tokens
    report = render_run_report(stats, "e", "t", 5.0)

    assert "Decode tokens/sec — n/a" in report
    # end-to-end throughput = 250 / round_trip_seconds(5.0) = 50.0
    assert "50.0" in report
    assert "not a decode rate" in report


def test_render_run_report_suppresses_large_table() -> None:
    stats = [_done(f"img{i}.jpg", 1.0, 10.0, 50) for i in range(51)]
    report = render_run_report(stats, "e", "t", 51.0)

    assert "suppressed" in report
    assert "| img0.jpg |" not in report  # no per-image rows
    assert "Images captioned: 51" in report  # aggregates still present


def test_render_run_report_lists_failures() -> None:
    stats = [_done("ok.jpg", 1.0, 10.0, 50), _failed("bad.jpg", "boom")]
    report = render_run_report(stats, "e", "t", 1.0)

    assert "Failed: 1" in report
    assert "bad.jpg: boom" in report


def test_render_run_report_handles_empty_list() -> None:
    report = render_run_report([], "e", "t", 0.0)
    assert "Images captioned: 0" in report


def test_render_terminal_summary_done_and_failed() -> None:
    stats = [_done("a.jpg", 2.0, 40.0, 100), _failed("b.jpg", "err")]
    summary = render_terminal_summary(stats)
    assert "1 captioned" in summary
    assert "1 failed" in summary
    assert "median 2.0s/img" in summary
    assert "median 40.0 tok/s" in summary
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_run_report.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'image_captioner.run_report'`

- [ ] **Step 3: Write `src/image_captioner/run_report.py`**

```python
"""Render a captioning run's per-image stats into a markdown report + terminal summary."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median

from image_captioner.vlm_client import CaptionMetrics

MAX_TABLE_ROWS = 50


@dataclass
class CaptionStat:
    image_name: str
    status: str  # "done" | "failed"
    seconds: float | None
    metrics: CaptionMetrics | None
    error: str | None


def _done(stats: list[CaptionStat]) -> list[CaptionStat]:
    return [s for s in stats if s.status == "done"]


def _failed(stats: list[CaptionStat]) -> list[CaptionStat]:
    return [s for s in stats if s.status == "failed"]


def _decode_rates(stats: list[CaptionStat]) -> list[float]:
    return [
        s.metrics.decode_tokens_per_sec
        for s in stats
        if s.metrics is not None and s.metrics.decode_tokens_per_sec is not None
    ]


def render_run_report(
    stats: list[CaptionStat], endpoint: str, timestamp: str, total_seconds: float
) -> str:
    done = _done(stats)
    failed = _failed(stats)
    timed = [s for s in done if s.seconds is not None]

    lines = ["# Captioning Run Report", ""]
    lines.append(f"- Timestamp: {timestamp}")
    lines.append(f"- Endpoint: {endpoint}")
    lines.append(f"- Images captioned: {len(done)}")
    lines.append(f"- Failed: {len(failed)}")
    lines.append(f"- Total captioning wall-clock: {total_seconds:.1f}s")
    lines.append("")

    lines.append("## Summary")
    if timed:
        seconds = [s.seconds for s in timed]
        lines.append(f"- Seconds per image — median {median(seconds):.2f}, mean {mean(seconds):.2f}")
        slowest = max(timed, key=lambda s: s.seconds)
        fastest = min(timed, key=lambda s: s.seconds)
        lines.append(f"- Slowest: {slowest.image_name} ({slowest.seconds:.2f}s)")
        lines.append(f"- Fastest: {fastest.image_name} ({fastest.seconds:.2f}s)")
    else:
        lines.append("- No per-image timing recorded.")
    rates = _decode_rates(done)
    if rates:
        lines.append(f"- Decode tokens/sec — median {median(rates):.1f}, mean {mean(rates):.1f}")
    else:
        lines.append("- Decode tokens/sec — n/a (server reported no timings)")
    lines.append("")
    lines.append(
        "_Per-image seconds cover the successful attempt only (excluding retries "
        "and backoff), so they do not sum to the total wall-clock above._"
    )
    lines.append("")

    any_derived = any(
        s.metrics is not None
        and s.metrics.decode_tokens_per_sec is None
        and s.metrics.completion_tokens is not None
        for s in done
    )

    lines.append("## Per-image detail")
    lines.append("")
    if len(done) > MAX_TABLE_ROWS:
        lines.append(
            f"_Per-image table suppressed for a run of {len(done)} images "
            f"(over {MAX_TABLE_ROWS}); see the summary above._"
        )
        lines.append("")
    else:
        lines.append("| Image | Seconds | Decode tok/s | Completion tokens | End-to-end tok/s |")
        lines.append("|---|---|---|---|---|")
        for s in done:
            secs = f"{s.seconds:.2f}" if s.seconds is not None else "n/a"
            decode = "n/a"
            tokens = "n/a"
            e2e = ""
            m = s.metrics
            if m is not None:
                if m.decode_tokens_per_sec is not None:
                    decode = f"{m.decode_tokens_per_sec:.1f}"
                if m.completion_tokens is not None:
                    tokens = str(m.completion_tokens)
                if (
                    m.decode_tokens_per_sec is None
                    and m.completion_tokens is not None
                    and m.round_trip_seconds
                ):
                    e2e = f"{m.completion_tokens / m.round_trip_seconds:.1f}"
            lines.append(f"| {s.image_name} | {secs} | {decode} | {tokens} | {e2e} |")
        lines.append("")
        if any_derived:
            lines.append(
                "_End-to-end tok/s = completion tokens ÷ HTTP round-trip seconds. It "
                "includes image prefill and is **not a decode rate**; shown only where "
                "the server reported no decode timing._"
            )
            lines.append("")

    if failed:
        lines.append("## Failures")
        lines.append("")
        for s in failed:
            lines.append(f"- {s.image_name}: {s.error}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_terminal_summary(stats: list[CaptionStat]) -> str:
    done = _done(stats)
    failed = _failed(stats)
    if not done and not failed:
        return "caption report: nothing captioned this run"
    parts = [f"{len(done)} captioned", f"{len(failed)} failed"]
    seconds = [s.seconds for s in done if s.seconds is not None]
    if seconds:
        parts.append(f"median {median(seconds):.1f}s/img")
    rates = _decode_rates(done)
    if rates:
        parts.append(f"median {median(rates):.1f} tok/s")
    return "caption report: " + ", ".join(parts)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_run_report.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/image_captioner/run_report.py tests/test_run_report.py
git commit -m "feat: add captioning run-report rendering"
```

---

### Task 3: `run_caption` returns `list[CaptionStat]`

**Files:**
- Modify: `src/image_captioner/caption.py`
- Test: `tests/test_caption.py`

**Interfaces:**
- Consumes: `CaptionStat` from `image_captioner.run_report` (Task 2); `CaptionResult`/`request_caption`/`VLMResponseError` from `image_captioner.vlm_client`.
- Produces: `run_caption(config, manifest) -> list[CaptionStat]` — one stat per image processed this invocation; `seconds` is the successful attempt's resize+request time (excludes retries/backoff); failed images get `status="failed"`, `seconds=None`, `metrics=None`, `error=<message>`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_caption.py` (the existing imports already cover `run_caption`, `CaptionResult`, `VLMResponseError`, `Manifest`, `make_solid_image`, `patch`, `Path`, `PipelineConfig`, and the `_config` helper):

```python
from image_captioner.run_report import CaptionStat


def test_run_caption_returns_stat_per_done_image(tmp_path: Path) -> None:
    from image_captioner.vlm_client import CaptionMetrics

    config = _config(tmp_path)
    image_path = tmp_path / "photo.jpg"
    make_solid_image(image_path, (400, 300), (10, 20, 30))

    manifest = Manifest(config.manifest_path)
    try:
        manifest.register(image_path, "hash1")
        manifest.update_stage(str(image_path), "raw", "done")

        fake_result = CaptionResult(
            title="T",
            caption="C",
            tags=["x"],
            metrics=CaptionMetrics(
                round_trip_seconds=1.5, completion_tokens=88, decode_tokens_per_sec=33.0
            ),
        )
        with patch("image_captioner.caption.request_caption", return_value=fake_result):
            stats = run_caption(config, manifest)

        assert isinstance(stats, list)
        assert len(stats) == 1
        stat = stats[0]
        assert isinstance(stat, CaptionStat)
        assert stat.status == "done"
        assert stat.image_name == "photo.jpg"
        assert stat.seconds is not None and stat.seconds >= 0.0
        assert stat.metrics.decode_tokens_per_sec == 33.0
    finally:
        manifest.close()


def test_run_caption_returns_failed_stat(tmp_path: Path) -> None:
    config = _config(tmp_path)  # max_retries=2
    image_path = tmp_path / "photo.jpg"
    make_solid_image(image_path, (400, 300), (10, 20, 30))

    manifest = Manifest(config.manifest_path)
    try:
        manifest.register(image_path, "hash1")
        manifest.update_stage(str(image_path), "raw", "done")

        with patch("image_captioner.caption.time.sleep"), patch(
            "image_captioner.caption.request_caption",
            side_effect=VLMResponseError("permanently broken"),
        ):
            stats = run_caption(config, manifest)

        assert len(stats) == 1
        assert stats[0].status == "failed"
        assert stats[0].seconds is None
        assert stats[0].metrics is None
        assert "permanently broken" in stats[0].error
    finally:
        manifest.close()


def test_run_caption_seconds_excludes_retry_backoff(tmp_path: Path) -> None:
    """A per-image time must reflect only the successful attempt, not backoff sleeps."""
    config = _config(tmp_path)  # max_retries=2
    image_path = tmp_path / "photo.jpg"
    make_solid_image(image_path, (400, 300), (10, 20, 30))

    manifest = Manifest(config.manifest_path)
    try:
        manifest.register(image_path, "hash1")
        manifest.update_stage(str(image_path), "raw", "done")

        fake_result = CaptionResult(title="T", caption="C", tags=[])
        # Attempt 1 fails (consumes one monotonic() call: the start).
        # Attempt 2 succeeds (consumes two: start=200.0, end=200.5 -> 0.5s).
        with patch("image_captioner.caption.time.sleep") as mock_sleep, patch(
            "image_captioner.caption.time.monotonic", side_effect=[100.0, 200.0, 200.5]
        ), patch(
            "image_captioner.caption.request_caption",
            side_effect=[VLMResponseError("transient"), fake_result],
        ):
            stats = run_caption(config, manifest)

        assert len(stats) == 1
        assert stats[0].status == "done"
        assert stats[0].seconds == 0.5  # only the successful attempt; backoff excluded
        mock_sleep.assert_called_once()
    finally:
        manifest.close()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_caption.py -v`
Expected: FAIL — `ImportError: cannot import name 'CaptionStat'` initially, then (once importable) the new tests fail because `run_caption` returns `None`.

- [ ] **Step 3: Rewrite `src/image_captioner/caption.py`**

```python
"""Captioning stage: calls the local VLM for each pending, raw-converted image."""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

import requests

from image_captioner.config import PipelineConfig
from image_captioner.manifest import Manifest
from image_captioner.resize import resize_for_vlm
from image_captioner.run_report import CaptionStat
from image_captioner.vlm_client import VLMResponseError, request_caption

logger = logging.getLogger(__name__)


def run_caption(config: PipelineConfig, manifest: Manifest) -> list[CaptionStat]:
    stats: list[CaptionStat] = []

    for record in manifest.pending("caption") + manifest.failed("caption"):
        if record.raw_status != "done":
            continue  # not yet converted from RAW (or still pending/failed)

        image_path = Path(record.current_path)
        last_error: Exception | None = None
        result = None
        elapsed: float | None = None

        for attempt in range(config.max_retries + 1):
            try:
                start = time.monotonic()
                with tempfile.TemporaryDirectory() as tmp_dir:
                    resized_path = Path(tmp_dir) / "resized.jpg"
                    resize_for_vlm(
                        image_path,
                        resized_path,
                        max_dim=config.resize_max_dim,
                        quality=config.resize_jpeg_quality,
                    )
                    result = request_caption(
                        config.vlm_endpoint, resized_path, config.vlm_prompt
                    )
                elapsed = time.monotonic() - start
                manifest.update_stage(
                    record.original_path,
                    "caption",
                    "done",
                    title=result.title,
                    caption=result.caption,
                    tags=result.tags,
                )
                last_error = None
                break
            except (VLMResponseError, OSError, requests.RequestException) as exc:
                last_error = exc
                logger.warning(
                    "caption attempt %d/%d failed for %s: %s",
                    attempt + 1,
                    config.max_retries + 1,
                    image_path,
                    exc,
                )
                # Apply exponential backoff before retrying, but not after the final attempt.
                if attempt < config.max_retries:
                    time.sleep(2 ** attempt)

        if last_error is not None:
            manifest.update_stage(
                record.original_path, "caption", "failed", error_message=str(last_error)
            )
            stats.append(
                CaptionStat(
                    image_name=image_path.name,
                    status="failed",
                    seconds=None,
                    metrics=None,
                    error=str(last_error),
                )
            )
        else:
            stats.append(
                CaptionStat(
                    image_name=image_path.name,
                    status="done",
                    seconds=elapsed,
                    metrics=result.metrics,
                    error=None,
                )
            )

    return stats
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_caption.py -v`
Expected: PASS — existing tests (which ignore the return value) plus the 3 new ones.

- [ ] **Step 5: Commit**

```bash
git add src/image_captioner/caption.py tests/test_caption.py
git commit -m "feat: run_caption collects per-image timing stats"
```

---

### Task 4: `reports_dir` config + CLI report emission

**Files:**
- Modify: `src/image_captioner/config.py`
- Modify: `src/image_captioner/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `render_run_report`, `render_terminal_summary` from `image_captioner.run_report` (Task 2); `run_caption` returning `list[CaptionStat]` (Task 3).
- Produces: `PipelineConfig.reports_dir: Path` (default `Path("reports")`, set to `base / "reports"` by `from_toml`). `_do_caption` writes `<reports_dir>/run-report-<YYYYMMDD-HHMMSS>.md` and prints the terminal summary when at least one image was captioned; returns the `int` failure count unchanged.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_cli.py`:

```python
def _write_eval_style_pipeline_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(f'base_dir = "{tmp_path}"\n')
    return config_path


def test_run_writes_a_run_report(tmp_path: Path) -> None:
    from image_captioner.vlm_client import CaptionResult, CaptionMetrics
    from tests.helpers import make_solid_image

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    make_solid_image(input_dir / "photo.jpg", (400, 300), (10, 20, 30))
    config_path = _write_eval_style_pipeline_config(tmp_path)

    fake_result = CaptionResult(
        title="Calm Blue Room",
        caption="A calm room.",
        tags=["calm"],
        metrics=CaptionMetrics(
            round_trip_seconds=1.2, completion_tokens=60, decode_tokens_per_sec=25.0
        ),
    )

    runner = CliRunner()
    with patch("image_captioner.caption.request_caption", return_value=fake_result):
        result = runner.invoke(main, ["--config", str(config_path), "run"])
        assert result.exit_code == 0, result.output

    reports = list((tmp_path / "reports").glob("run-report-*.md"))
    assert len(reports) == 1
    body = reports[0].read_text()
    assert "Images captioned: 1" in body
    assert "photo.jpg" in body
    assert "caption report:" in result.output  # terminal summary printed


def test_caption_on_empty_run_writes_no_report(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()  # no images at all
    config_path = _write_eval_style_pipeline_config(tmp_path)

    runner = CliRunner()
    result = runner.invoke(main, ["--config", str(config_path), "caption"])

    assert result.exit_code == 0, result.output
    assert not (tmp_path / "reports").exists() or not list(
        (tmp_path / "reports").glob("run-report-*.md")
    )
    assert "nothing captioned this run" in result.output
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL — no report file is written (report emission not implemented yet).

- [ ] **Step 3: Add `reports_dir` to `src/image_captioner/config.py`**

Add the field to the dataclass (in the defaulted block, after `phash_max_distance`):

```python
    phash_max_distance: int = 5
    reports_dir: Path = Path("reports")
```

And set it in `from_toml` (add this line inside the `cls(...)` call, after the `phash_max_distance=...` line):

```python
            reports_dir=base / data.get("reports_dir", "reports"),
```

- [ ] **Step 4: Edit `src/image_captioner/cli.py`**

Add imports near the top of the file (after the existing `import click` / `from image_captioner.config import PipelineConfig` block):

```python
import time
from datetime import datetime, timezone

from image_captioner.run_report import render_run_report, render_terminal_summary
```

Replace `_do_caption` and add a helper:

```python
def _emit_run_report(config: PipelineConfig, stats, total_seconds: float) -> None:
    if not stats:
        click.echo("caption report: nothing captioned this run")
        return
    now = datetime.now(timezone.utc)
    report_path = config.reports_dir / f"run-report-{now:%Y%m%d-%H%M%S}.md"
    markdown = render_run_report(stats, config.vlm_endpoint, now.isoformat(), total_seconds)
    try:
        config.reports_dir.mkdir(parents=True, exist_ok=True)
        report_path.write_text(markdown)
        click.echo(f"caption report written to {report_path}")
    except OSError as exc:
        click.echo(f"warning: could not write run report: {exc}", err=True)
    click.echo(render_terminal_summary(stats))


def _do_caption(config: PipelineConfig) -> int:
    manifest = Manifest(config.manifest_path)
    try:
        start = time.monotonic()
        stats = run_caption(config, manifest)
        total_seconds = time.monotonic() - start
        _emit_run_report(config, stats, total_seconds)
        return _print_stage_summary(manifest, "caption", "caption")
    finally:
        manifest.close()
```

(Leave `_do_dedup`, `_do_convert_raw`, `_do_publish`, and every command function unchanged — `run` still calls `_do_caption` and sums its `int` return.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS — new report tests plus all existing CLI tests.

- [ ] **Step 6: Run the full suite**

Run: `uv run pytest -v`
Expected: PASS — every test in the repo (the pre-existing live-server integration test remains skipped).

- [ ] **Step 7: Update `pipeline.toml.example`**

Append to `pipeline.toml.example`:

```toml

# Folder where a timestamped markdown run report is written after each
# captioning run (relative to base_dir).
reports_dir = "reports"
```

- [ ] **Step 8: Commit**

```bash
git add src/image_captioner/config.py src/image_captioner/cli.py tests/test_cli.py pipeline.toml.example
git commit -m "feat: write a captioning run report after run/caption"
```

---

## Self-Review Notes

- **Spec coverage:** `CaptionMetrics` + defensive capture + `metrics` field (Task 1); `CaptionStat` + rendering with median/mean, fastest/slowest, failure list, n/a + end-to-end path, >50 suppression, empty-list (Task 2); `run_caption` returning stats with per-image seconds = successful attempt (Task 3); report file location/naming, empty-run guard, `_do_caption` int contract preserved, report-write failure non-fatal (Task 4). All spec sections map to a task.
- **Placeholder scan:** none — every step has runnable code and exact commands.
- **Type consistency:** `CaptionMetrics(round_trip_seconds, completion_tokens, decode_tokens_per_sec)` identical across Tasks 1–4. `CaptionStat(image_name, status, seconds, metrics, error)` defined in Task 2, constructed in Task 3, consumed in Task 4. `render_run_report(stats, endpoint, timestamp, total_seconds)` / `render_terminal_summary(stats)` signatures match between Task 2 (definition), Task 2 tests, and Task 4 (call site). `run_caption -> list[CaptionStat]` consistent between Task 3 and Task 4.
