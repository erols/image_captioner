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
