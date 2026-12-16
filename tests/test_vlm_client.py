from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from image_captioner.vlm_client import (
    CaptionMetrics,
    CaptionResult,
    VLMResponseError,
    parse_caption_json,
    request_caption,
)


def test_parse_caption_json_clean() -> None:
    content = '{"title": "Quiet Dock", "caption": "A quiet dock at dawn.", "tags": ["calm", "water"]}'
    result = parse_caption_json(content)
    assert result == CaptionResult(
        title="Quiet Dock", caption="A quiet dock at dawn.", tags=["calm", "water"]
    )


def test_parse_caption_json_embedded_in_prose() -> None:
    content = (
        "Sure, here's the caption:\n```json\n"
        '{"title": "Quiet Dock", "caption": "A quiet dock.", "tags": ["calm"]}'
        "\n```"
    )
    result = parse_caption_json(content)
    assert result.title == "Quiet Dock"
    assert result.tags == ["calm"]


def test_parse_caption_json_missing_key_raises() -> None:
    with pytest.raises(VLMResponseError):
        parse_caption_json('{"title": "X", "caption": "Y"}')


def test_parse_caption_json_malformed_raises() -> None:
    with pytest.raises(VLMResponseError):
        parse_caption_json("not json at all, no braces")


def test_request_caption_posts_expected_payload_and_parses_response(tmp_path: Path) -> None:
    image_path = tmp_path / "photo.jpg"
    image_path.write_bytes(b"fake-jpeg-bytes")

    fake_response = MagicMock()
    fake_response.raise_for_status.return_value = None
    fake_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '{"title": "T", "caption": "C", "tags": ["a", "b"]}'
                }
            }
        ]
    }

    with patch("image_captioner.vlm_client.requests.post", return_value=fake_response) as post:
        result = request_caption("http://127.0.0.1:8080", image_path, "describe this")

    assert result == CaptionResult(title="T", caption="C", tags=["a", "b"])
    called_url = post.call_args.args[0]
    assert called_url == "http://127.0.0.1:8080/v1/chat/completions"
    payload = post.call_args.kwargs["json"]
    content_parts = payload["messages"][0]["content"]
    assert content_parts[0]["text"] == "describe this"
    assert content_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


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


def _ok_caption_response() -> MagicMock:
    fake = MagicMock()
    fake.raise_for_status.return_value = None
    fake.json.return_value = {
        "choices": [{"message": {"content": '{"title": "T", "caption": "C", "tags": ["a"]}'}}]
    }
    return fake


def test_request_caption_sends_requested_temperature(tmp_path) -> None:
    image_path = tmp_path / "photo.jpg"
    image_path.write_bytes(b"fake-jpeg-bytes")
    with patch(
        "image_captioner.vlm_client.requests.post", return_value=_ok_caption_response()
    ) as post:
        request_caption("http://127.0.0.1:8080", image_path, "describe", temperature=0.3)

    assert post.call_args.kwargs["json"]["temperature"] == 0.3


def test_request_caption_defaults_to_temperature_1(tmp_path) -> None:
    image_path = tmp_path / "photo.jpg"
    image_path.write_bytes(b"fake-jpeg-bytes")
    with patch(
        "image_captioner.vlm_client.requests.post", return_value=_ok_caption_response()
    ) as post:
        request_caption("http://127.0.0.1:8080", image_path, "describe")

    assert post.call_args.kwargs["json"]["temperature"] == 1.0
