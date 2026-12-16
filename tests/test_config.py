from pathlib import Path

from image_captioner.config import PipelineConfig


def test_from_toml_uses_defaults_for_optional_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(f'base_dir = "{tmp_path}"\n')

    config = PipelineConfig.from_toml(config_path)

    assert config.input_dir == tmp_path / "input"
    assert config.output_dir == tmp_path / "output"
    assert config.duplicates_dir == tmp_path / "_duplicates"
    assert config.raw_originals_dir == tmp_path / "_raw_originals"
    assert config.manifest_path == tmp_path / "manifest.sqlite3"
    assert config.resize_max_dim == 1568
    assert config.max_retries == 2


def test_from_toml_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        f'base_dir = "{tmp_path}"\n'
        'resize_max_dim = 1024\n'
        'vlm_endpoint = "http://example.local:9000"\n'
    )

    config = PipelineConfig.from_toml(config_path)

    assert config.resize_max_dim == 1024
    assert config.vlm_endpoint == "http://example.local:9000"


def test_from_toml_square_output_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(f'base_dir = "{tmp_path}"\n')

    config = PipelineConfig.from_toml(config_path)

    assert config.square_output is True
    assert config.output_jpeg_quality == 95


def test_from_toml_square_output_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        f'base_dir = "{tmp_path}"\n'
        "square_output = false\n"
        "output_jpeg_quality = 88\n"
    )

    config = PipelineConfig.from_toml(config_path)

    assert config.square_output is False
    assert config.output_jpeg_quality == 88


def test_from_toml_vlm_temperature_default_and_override(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(f'base_dir = "{tmp_path}"\n')
    assert PipelineConfig.from_toml(config_path).vlm_temperature == 1.0

    config_path.write_text(f'base_dir = "{tmp_path}"\nvlm_temperature = 0.4\n')
    assert PipelineConfig.from_toml(config_path).vlm_temperature == 0.4


def test_default_prompt_is_the_balanced_accuracy_plus_atmosphere_prompt() -> None:
    from image_captioner.config import DEFAULT_PROMPT

    # Accuracy rules for concrete facts...
    assert "Be strictly accurate about concrete facts" in DEFAULT_PROMPT
    assert "describe how it looks rather than guessing" in DEFAULT_PROMPT
    # ...and an explicit push for rich, image-matched atmosphere...
    assert "Be bold, rich, and specific about atmosphere" in DEFAULT_PROMPT
    assert "rather than defaulting to melancholy" in DEFAULT_PROMPT
    # ...while keeping the exact JSON contract the parser relies on.
    assert '{"title": "short title", "caption": "long descriptive caption", "tags": ["tag1", "tag2", "tag3"]}' in DEFAULT_PROMPT
