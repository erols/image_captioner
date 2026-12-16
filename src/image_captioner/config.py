"""Pipeline configuration loaded from a TOML file."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PROMPT = (
    'Write a long, evocative, descriptive caption for this image, capturing'
    ' mood and meaning as well as literal content.\n'
    'Do two things well:\n'
    '1. Be strictly accurate about concrete facts: objects, materials, '
    'colours, hardware, and setting. Describe only what you can actually '
    'see. If you are unsure of something (for example a material, or '
    'exactly what an object is), describe how it looks rather than '
    'guessing. Do not invent details such as rust, dust, wear, or weather '
    'that are not clearly present.\n'
    '2. Be bold, rich, and specific about atmosphere: the lighting, the '
    'colour grading, any filter or vignette, the photographic style, and '
    'the emotional tone the image genuinely gives off — whether that is '
    'playful, nostalgic, serene, tense, whimsical, warm, or eerie. Use '
    'vivid, evocative language for the mood, but let it match the image '
    'rather than defaulting to melancholy.\n'
    'Respond ONLY with JSON in this exact shape: {"title": "short title", '
    '"caption": "long descriptive caption", "tags": ["tag1", "tag2", '
    '"tag3"]}'
)

DEFAULT_VLM_TEMPERATURE = 1.0


@dataclass
class PipelineConfig:
    input_dir: Path
    output_dir: Path
    duplicates_dir: Path
    raw_originals_dir: Path
    manifest_path: Path
    vlm_endpoint: str = "http://127.0.0.1:8080"
    vlm_prompt: str = DEFAULT_PROMPT
    vlm_temperature: float = DEFAULT_VLM_TEMPERATURE
    resize_max_dim: int = 1568
    resize_jpeg_quality: int = 92
    max_retries: int = 2
    phash_max_distance: int = 5
    reports_dir: Path = Path("reports")
    square_output: bool = True
    output_jpeg_quality: int = 95

    @classmethod
    def from_toml(cls, path: Path) -> "PipelineConfig":
        with open(path, "rb") as f:
            data = tomllib.load(f)
        base = Path(data["base_dir"]).expanduser()
        return cls(
            input_dir=base / data.get("input_dir", "input"),
            output_dir=base / data.get("output_dir", "output"),
            duplicates_dir=base / data.get("duplicates_dir", "_duplicates"),
            raw_originals_dir=base / data.get("raw_originals_dir", "_raw_originals"),
            manifest_path=base / data.get("manifest_path", "manifest.sqlite3"),
            vlm_endpoint=data.get("vlm_endpoint", "http://127.0.0.1:8080"),
            vlm_prompt=data.get("vlm_prompt", DEFAULT_PROMPT),
            vlm_temperature=float(data.get("vlm_temperature", DEFAULT_VLM_TEMPERATURE)),
            resize_max_dim=data.get("resize_max_dim", 1568),
            resize_jpeg_quality=data.get("resize_jpeg_quality", 92),
            max_retries=data.get("max_retries", 2),
            phash_max_distance=data.get("phash_max_distance", 5),
            reports_dir=base / data.get("reports_dir", "reports"),
            square_output=data.get("square_output", True),
            output_jpeg_quality=data.get("output_jpeg_quality", 95),
        )
