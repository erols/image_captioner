"""HTTP client for the local llama-server vision+JSON captioning endpoint."""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

from image_captioner.config import DEFAULT_VLM_TEMPERATURE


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


def _encode_image(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def parse_caption_json(content: str) -> CaptionResult:
    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise VLMResponseError(f"no JSON object found in content: {content!r}")
    try:
        data = json.loads(content[start : end + 1])
    except json.JSONDecodeError as exc:
        raise VLMResponseError(f"invalid JSON in content: {content!r}") from exc
    for key in ("title", "caption", "tags"):
        if key not in data:
            raise VLMResponseError(f"missing key {key!r} in VLM JSON: {data!r}")
    tags = data["tags"]
    if not isinstance(tags, list):
        raise VLMResponseError(f"'tags' must be a list, got: {tags!r}")
    return CaptionResult(
        title=str(data["title"]), caption=str(data["caption"]), tags=[str(t) for t in tags]
    )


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


def request_caption(
    endpoint: str,
    image_path: Path,
    prompt: str,
    timeout: float = 120.0,
    temperature: float = DEFAULT_VLM_TEMPERATURE,
) -> CaptionResult:
    b64 = _encode_image(image_path)
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ],
        "temperature": temperature,
    }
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
