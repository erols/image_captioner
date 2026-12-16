from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from image_captioner.cli import main


def test_cli_help_runs() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Usage" in result.output


def test_dedup_command_errors_cleanly_when_pipeline_config_missing(tmp_path: Path) -> None:
    runner = CliRunner()
    missing_path = tmp_path / "does-not-exist.toml"
    result = runner.invoke(main, ["--config", str(missing_path), "dedup"])

    assert result.exit_code != 0
    assert "config file not found" in result.output


def test_evaluate_does_not_require_pipeline_toml(tmp_path: Path) -> None:
    """`evaluate` must work in a directory with no pipeline.toml at all."""
    eval_config_path = tmp_path / "eval.toml"
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    eval_config_path.write_text(
        f"""
image_dir = "{image_dir}"
judge_model = "anthropic/claude-opus-5.5"
output_report = "{tmp_path / 'eval-report.md'}"
results_path = "{tmp_path / 'eval-results.json'}"

[[candidates]]
name = "cand-a"
model_path = "/models/a.gguf"
"""
    )

    fake_results = {"candidates": ["cand-a"], "images": [], "results": {"cand-a": {}}}

    runner = CliRunner()
    with patch(
        "image_captioner.cli.run_captioning", return_value=fake_results
    ) as mock_run_captioning, patch(
        "image_captioner.cli.run_judging", side_effect=lambda config, results: results
    ):
        result = runner.invoke(main, ["evaluate", "--config", str(eval_config_path)])

    assert result.exit_code == 0, result.output
    mock_run_captioning.assert_called_once()
    assert (tmp_path / "eval-report.md").exists()


def test_evaluate_from_captions_skips_captioning_phase(tmp_path: Path) -> None:
    eval_config_path = tmp_path / "eval.toml"
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    eval_config_path.write_text(
        f"""
image_dir = "{image_dir}"
judge_model = "anthropic/claude-opus-5.5"
output_report = "{tmp_path / 'eval-report.md'}"

[[candidates]]
name = "cand-a"
model_path = "/models/a.gguf"
"""
    )
    captions_path = tmp_path / "existing-results.json"
    captions_path.write_text(
        '{"candidates": ["cand-a"], "images": [], "results": {"cand-a": {}}}'
    )

    runner = CliRunner()
    with patch("image_captioner.cli.run_captioning") as mock_run_captioning, patch(
        "image_captioner.cli.run_judging", side_effect=lambda config, results: results
    ):
        result = runner.invoke(
            main,
            [
                "evaluate",
                "--config",
                str(eval_config_path),
                "--from-captions",
                str(captions_path),
            ],
        )

    assert result.exit_code == 0, result.output
    mock_run_captioning.assert_not_called()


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


def test_run_report_written_as_utf8(tmp_path: Path) -> None:
    """Verify the run report is written as UTF-8 so non-ASCII content doesn't crash."""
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
    # The report contains an em dash (—) in summary lines, encoded as UTF-8: \xe2\x80\x94
    assert b"\xe2\x80\x94" in reports[0].read_bytes()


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
