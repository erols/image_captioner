# Captioning Run Report — Design

**Status:** Approved for planning
**Date:** 2026-07-15

## Context

The core pipeline (`run` / `caption`) currently records **no performance data**. It captions each image and writes the result to the SQLite manifest, but throws away everything else — including the token counts and `timings` (decode tokens/sec) that llama-server already returns in every response (`vlm_client.request_caption` reads only `choices[0].message.content`).

As a result there is no way to answer basic questions after a run: how long did captioning take, how fast is the model decoding, which image was slowest. (The separate evaluation harness under `src/image_captioner/evaluation/` *does* time each image and write its own report, but that only runs during a model-comparison eval with a cloud judge — not during an ordinary captioning run.)

This feature captures per-image timing and decode-rate during a normal captioning run and emits a summary report afterward.

## Architecture

Three modified files plus one new module. **No manifest schema change** — timing is diagnostic data about a single invocation, not pipeline state, so it lives in memory for the run and is never persisted to the manifest.

### Components

- **`vlm_client.py`** — `request_caption` measures its own HTTP round-trip wall-clock and extracts a new `CaptionMetrics` from the response body. `CaptionResult` gains an optional `metrics` field so callers that don't care (the eval harness) are unaffected.
- **`caption.py`** — `run_caption` measures per-image wall-clock and collects one `CaptionStat` per image processed this invocation, returning the list.
- **`run_report.py`** (new, pipeline-side — named to avoid clashing with `evaluation/report.py`) — pure functions turning a `list[CaptionStat]` into a markdown report string and a short terminal-summary string.
- **`cli.py`** — `_do_caption` captures the stats from `run_caption`, writes the report file, and prints the terminal summary — then returns its existing failure count unchanged. Both `run` and `caption` get the report because both already route through `_do_caption`.

### `CaptionMetrics` (in `vlm_client.py`)

Carries only what the report consumes — no hoarding of the whole `timings`/`usage` blobs:

```
@dataclass
class CaptionMetrics:
    round_trip_seconds: float          # wall-clock of the HTTP POST, measured by request_caption
    completion_tokens: int | None      # from response usage.completion_tokens, else None
    decode_tokens_per_sec: float | None  # from response timings.predicted_per_second, else None
```

`decode_tokens_per_sec` is populated **only** from the server-reported `timings.predicted_per_second`. It is `None` whenever the `timings` object is absent, present-but-missing-that-key, or null. There is no derived-from-wall-clock decode rate (see Error handling for why).

### `CaptionResult.metrics` field

`CaptionResult` gains:

```
metrics: CaptionMetrics | None = field(default=None, compare=False, repr=False)
```

`compare=False` is required: without it, adding this field silently breaks `==` comparisons the eval harness and tests rely on (one side would carry metrics, the other not). `parse_caption_json` stays metrics-ignorant — it only ever sees `content`. Metrics are attached in `request_caption` after parsing, from the full response body.

### `CaptionStat` (defined in `run_report.py`, imported by `caption.py`)

The report module owns the report's data shape; `caption.py` imports `CaptionStat` and constructs one per image processed this invocation:

```
@dataclass
class CaptionStat:
    image_name: str
    status: str                    # "done" | "failed"
    seconds: float | None          # successful attempt's resize+request wall-clock; None if failed
    metrics: CaptionMetrics | None # None if failed
    error: str | None              # failure message if status == "failed"
```

**`seconds` is the successful attempt only** — resize + `request_caption` for the attempt that succeeded — and excludes earlier failed attempts and their `2**attempt` backoff sleeps. This keeps one flaky image from reporting seconds of sleeping as "captioning time." (Consequence: per-image seconds do not sum to the report's total wall-clock; the report states this.)

## Report content (captioning only)

Written to `<base_dir>/reports/run-report-<YYYYMMDD-HHMMSS>.md`, plus a short terminal summary. The `reports/` subdir keeps report files out of the user's photo/output folders; the colon-free timestamp survives exFAT/FAT filesystems (plausible for an SD-card-based photo tool).

Report sections:
- **Header:** timestamp, VLM endpoint, count of images captioned this invocation, count failed.
- **Summary:** total captioning wall-clock; **median and mean** seconds/image; median and mean decode tokens/sec (over images that reported one); fastest and slowest image. A note that per-image times exclude retries/backoff and so don't sum to total wall-clock.
- **Per-image table** (filename · seconds · decode tok/s · completion tokens): shown in full when ≤ 50 images were captioned this run; beyond that, the table is omitted and the report notes it was suppressed for size (aggregates + fastest/slowest still tell the story for large runs).
- **Failures:** each failed image and its error message (the information the CLI already prints, now persisted).
- **Throughput note:** if any image reported no `decode_tokens_per_sec` (server sent no `timings`), the report shows those rows' rate as `n/a` and, for those images, an explicitly-labelled *end-to-end throughput* (`completion_tokens ÷ round_trip_seconds`) — clearly distinguished from decode rate, never placed in the decode-rate column.

**Empty-run guard:** if zero images were captioned this invocation (e.g. an idempotent re-run where everything is already `done`), no report file is written and the terminal prints a one-line "nothing captioned this run" — so repeated `run` invocations don't litter empty reports.

## Data flow

```
run_caption(config, manifest)
  → for each pending/failed image: time resize+request, build CaptionStat
  → returns list[CaptionStat]
_do_caption
  → if any stats: render_run_report(stats) → write reports/run-report-<ts>.md + print summary
  → returns failure count (unchanged contract; `run` still sums these for exit code)
```

## Error handling

- **Metrics extraction can never raise.** A missing, partial, or malformed `usage`/`timings` block must not turn a successful caption into a `VLMResponseError`. Extraction is fully defensive: any absent/wrong-typed field yields `None` for that metric.
- **No derived decode rate.** `completion_tokens ÷ round_trip_seconds` is *not* a decode rate for a vision model — the round trip includes image prefill/vision-encoding, which on this hardware often costs more than decode, and varies with image size. Reporting it as "approximate decode tok/s" would produce confidently-wrong numbers. When `timings` is absent, decode rate is `n/a`; an end-to-end throughput figure is offered separately and labelled as such.
- **Failed images** appear only in the failure list with no timing row; they never crash report generation.
- **Report-write failure** (e.g. unwritable `reports/` dir) logs a warning and still prints the terminal summary — a report I/O problem must never fail an otherwise-successful captioning run or change its exit code.

## Testing

- **`vlm_client`:** mocked responses — (a) with a `timings` block → `decode_tokens_per_sec` parsed; (b) with `usage` but no `timings` → rate `None`, `completion_tokens` set; (c) with neither → both `None`; (d) with a malformed/partial `timings` block → no exception, rate `None`, caption still returned. Confirm `CaptionResult` equality is unaffected by the new field.
- **`run_report`:** canned `CaptionStat` lists → assert median/mean math, fastest/slowest selection, failure section, the `n/a` + end-to-end-throughput path, the >50-image table suppression, and the empty-list case.
- **`caption`:** extend existing tests to assert `run_caption` returns one `CaptionStat` per processed image with the right status, and that per-image `seconds` reflects only the successful attempt (a test with one failing-then-succeeding attempt asserts backoff sleep is excluded).
- **`cli`:** assert a `reports/run-report-*.md` is written after `caption` and after `run`; assert no file is written on a zero-caption invocation.
- No live llama-server in the automated suite — all HTTP mocked, matching the existing pipeline's test approach.

## Out of scope

- Timing of the non-captioning stages (dedup, convert-raw, publish) — they are fast I/O; the report is captioning-only.
- Surfacing decode rate in the evaluation harness's report — the shared `CaptionMetrics` makes it possible later, but it is not built here.
- Persisting timing across runs in the manifest, or any cross-run history/aggregation beyond the per-invocation report files that accumulate in `reports/`.
- A GUI — CLI only, per CLAUDE.md.
