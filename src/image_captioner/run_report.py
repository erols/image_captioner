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
