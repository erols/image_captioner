from pathlib import Path
from unittest.mock import patch

from PIL import Image

from image_captioner.config import PipelineConfig
from image_captioner.manifest import Manifest
from image_captioner.publish import run_publish
from tests.helpers import make_solid_image


def _publish_config(tmp_path: Path, *, square_output: bool) -> PipelineConfig:
    return PipelineConfig(
        input_dir=tmp_path / "input",
        output_dir=tmp_path / "output",
        duplicates_dir=tmp_path / "_duplicates",
        raw_originals_dir=tmp_path / "_raw_originals",
        manifest_path=tmp_path / "manifest.sqlite3",
        square_output=square_output,
    )


def test_publish_renames_image_and_writes_okf_markdown(tmp_path: Path) -> None:
    image_path = tmp_path / "IMG_0001.jpg"
    make_solid_image(image_path, (400, 300), (10, 20, 30))

    manifest = Manifest(tmp_path / "manifest.sqlite3")
    try:
        manifest.register(image_path, "abcdef123456")
        manifest.update_stage(str(image_path), "raw", "done")
        manifest.update_stage(
            str(image_path),
            "caption",
            "done",
            title="Quiet Harbor",
            caption="A quiet harbor at dusk.",
            tags=["calm", "harbor"],
        )

        config = _publish_config(tmp_path, square_output=False)
        run_publish(config, manifest)

        jpg_files = list(config.output_dir.glob("*.jpg"))
        md_files = list(config.output_dir.glob("*.md"))
        assert len(jpg_files) == 1
        assert len(md_files) == 1
        assert jpg_files[0].stem == md_files[0].stem
        assert jpg_files[0].stem == "quiet-harbor-abcdef"

        content = md_files[0].read_text()
        assert "type: Image Caption" in content
        assert "A quiet harbor at dusk." in content

        record = manifest.get(str(image_path))
        assert record.publish_status == "done"
        assert not image_path.exists()  # moved, not copied
    finally:
        manifest.close()


def test_publish_skips_images_not_yet_captioned(tmp_path: Path) -> None:
    image_path = tmp_path / "IMG_0002.jpg"
    make_solid_image(image_path, (400, 300), (10, 20, 30))

    manifest = Manifest(tmp_path / "manifest.sqlite3")
    try:
        manifest.register(image_path, "abcdef123456")
        manifest.update_stage(str(image_path), "raw", "done")
        # caption_status left at 'pending'

        config = _publish_config(tmp_path, square_output=False)
        run_publish(config, manifest)

        assert list(config.output_dir.glob("*")) == []
        record = manifest.get(str(image_path))
        assert record.publish_status == "pending"
        assert image_path.exists()
    finally:
        manifest.close()


def test_publish_move_failure_marks_failed_but_markdown_written(tmp_path: Path) -> None:
    """Test that if image move fails after markdown write, markdown persists and record is marked failed."""
    image_path = tmp_path / "IMG_0003.jpg"
    make_solid_image(image_path, (400, 300), (10, 20, 30))

    manifest = Manifest(tmp_path / "manifest.sqlite3")
    try:
        manifest.register(image_path, "abcdef123456")
        manifest.update_stage(str(image_path), "raw", "done")
        manifest.update_stage(
            str(image_path),
            "caption",
            "done",
            title="Test Image",
            caption="A test caption.",
            tags=["test"],
        )

        def fake_move_that_fails(src: str, dst: str) -> None:
            raise OSError("Simulated move failure (e.g., permission denied)")

        config = _publish_config(tmp_path, square_output=False)
        with patch("image_captioner.publish.shutil.move", side_effect=fake_move_that_fails):
            run_publish(config, manifest)

        # Source image should still exist (move was attempted but failed)
        assert image_path.exists()

        # Markdown file should exist (it was written before the move was attempted)
        md_files = list(config.output_dir.glob("*.md"))
        assert len(md_files) == 1
        md_content = md_files[0].read_text()
        assert "A test caption." in md_content

        # No image file in output (move failed)
        jpg_files = list(config.output_dir.glob("*.jpg"))
        assert len(jpg_files) == 0

        # Record should be marked failed with error message
        record = manifest.get(str(image_path))
        assert record.publish_status == "failed"
        assert record.error_message
        assert "Simulated move failure" in record.error_message
    finally:
        manifest.close()


def _captioned_manifest(tmp_path: Path, src_path: Path) -> Manifest:
    manifest = Manifest(tmp_path / "manifest.sqlite3")
    manifest.register(src_path, "abcdef123456")
    manifest.update_stage(str(src_path), "raw", "done")
    manifest.update_stage(
        str(src_path),
        "caption",
        "done",
        title="Quiet Harbor",
        caption="A quiet harbor at dusk.",
        tags=["calm", "harbor"],
    )
    return manifest


def test_publish_squares_output_and_forces_jpg(tmp_path: Path) -> None:
    src_path = tmp_path / "IMG_0009.png"  # non-jpg source proves the .jpg forcing
    make_solid_image(src_path, (400, 300), (200, 120, 40))

    config = _publish_config(tmp_path, square_output=True)
    manifest = _captioned_manifest(tmp_path, src_path)
    try:
        run_publish(config, manifest)

        jpg_files = list(config.output_dir.glob("*.jpg"))
        assert len(jpg_files) == 1
        assert jpg_files[0].suffix == ".jpg"
        with Image.open(jpg_files[0]) as out:
            assert out.size == (400, 400)  # padded square, full-res

        md_files = list(config.output_dir.glob("*.md"))
        assert len(md_files) == 1
        assert jpg_files[0].name in md_files[0].read_text()  # OKF links the .jpg

        assert not src_path.exists()  # source consumed
        record = manifest.get(str(src_path))
        assert record.publish_status == "done"
        assert record.current_path == str(jpg_files[0])
    finally:
        manifest.close()


def test_publish_square_failure_marks_failed(tmp_path: Path) -> None:
    src_path = tmp_path / "IMG_0010.jpg"
    src_path.write_bytes(b"this is not a valid image")  # pad_to_square will raise

    config = _publish_config(tmp_path, square_output=True)
    manifest = _captioned_manifest(tmp_path, src_path)
    try:
        run_publish(config, manifest)

        assert list(config.output_dir.glob("*.jpg")) == []  # no image produced
        assert src_path.exists()  # not removed (pad failed before os.remove)
        record = manifest.get(str(src_path))
        assert record.publish_status == "failed"
        assert record.error_message
    finally:
        manifest.close()
