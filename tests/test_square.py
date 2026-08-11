from pathlib import Path

from PIL import Image

from image_captioner.square import pad_to_square
from tests.helpers import make_solid_image


def _close(actual: tuple[int, ...], expected: tuple[int, ...], tol: int = 16) -> bool:
    """JPEG is lossy; compare channels within a tolerance rather than exactly."""
    return all(abs(a - e) <= tol for a, e in zip(actual, expected))


def test_pad_landscape_adds_top_bottom_bars(tmp_path: Path) -> None:
    src = tmp_path / "wide.jpg"
    make_solid_image(src, (200, 100), (200, 120, 40))  # bright, distinct from black
    dest = tmp_path / "out.jpg"

    pad_to_square(src, dest, quality=95)

    with Image.open(dest) as out:
        assert out.size == (200, 200)
        assert out.mode == "RGB"
        px = out.load()
        # image is pasted at y-offset (200-100)//2 = 50, so rows 0..49 and 150..199 are black bars
        assert _close(px[100, 5], (0, 0, 0))     # top bar
        assert _close(px[100, 195], (0, 0, 0))   # bottom bar
        assert _close(px[100, 100], (200, 120, 40))  # original content at center


def test_pad_portrait_adds_left_right_bars(tmp_path: Path) -> None:
    src = tmp_path / "tall.jpg"
    make_solid_image(src, (100, 200), (200, 120, 40))
    dest = tmp_path / "out.jpg"

    pad_to_square(src, dest, quality=95)

    with Image.open(dest) as out:
        assert out.size == (200, 200)
        px = out.load()
        assert _close(px[5, 100], (0, 0, 0))     # left bar
        assert _close(px[195, 100], (0, 0, 0))   # right bar
        assert _close(px[100, 100], (200, 120, 40))


def test_pad_already_square_keeps_size(tmp_path: Path) -> None:
    src = tmp_path / "sq.jpg"
    make_solid_image(src, (150, 150), (200, 120, 40))
    dest = tmp_path / "out.jpg"

    pad_to_square(src, dest, quality=95)

    with Image.open(dest) as out:
        assert out.size == (150, 150)


def test_pad_drops_png_alpha_and_outputs_rgb_square(tmp_path: Path) -> None:
    src = tmp_path / "alpha.png"
    Image.new("RGBA", (100, 60), (200, 0, 0, 0)).save(src)  # transparent red PNG
    dest = tmp_path / "out.jpg"

    pad_to_square(src, dest, quality=95)

    with Image.open(dest) as out:
        assert out.mode == "RGB"
        assert out.size == (100, 100)


def test_pad_honors_exif_orientation_and_preserves_metadata(tmp_path: Path) -> None:
    # Raw pixel data is landscape (200x100), but Orientation=6 means it should
    # display as portrait (100x200) after a 90-degree rotation.
    img = Image.new("RGB", (200, 100), (200, 120, 40))
    exif = img.getexif()
    exif[274] = 6  # Orientation = rotate 90 CW for correct display
    exif[306] = "2021:01:01 12:00:00"  # DateTime
    src = tmp_path / "oriented.jpg"
    img.save(src, exif=exif)
    dest = tmp_path / "out.jpg"

    pad_to_square(src, dest, quality=95)

    with Image.open(dest) as out:
        assert out.size == (200, 200)
        px = out.load()
        # Correctly-oriented image is portrait (100x200), so squaring should
        # add LEFT/RIGHT bars, not top/bottom.
        assert _close(px[5, 100], (0, 0, 0))     # left bar
        assert _close(px[195, 100], (0, 0, 0))   # right bar
        assert _close(px[100, 100], (200, 120, 40))  # original content at center

        out_exif = Image.open(dest).getexif()
        assert out_exif.get(306) == "2021:01:01 12:00:00"
        assert out_exif.get(274) in (None, 1)
