"""Pad images to a square with black letterbox/pillarbox bars for the output bundle."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


def pad_to_square(
    src_path: Path,
    dest_path: Path,
    quality: int = 95,
    background: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Write a square JPEG copy of ``src_path`` to ``dest_path``.

    The image is centered on a ``side x side`` canvas (``side = max(width, height)``)
    filled with ``background`` (black by default): a landscape image gains top/bottom
    bars, a portrait image gains left/right bars. An already-square image keeps its
    dimensions (re-encoded as JPEG). Any alpha channel is dropped via the RGB
    conversion; inputs are photos without transparency.

    The EXIF ``Orientation`` tag is honored before measuring dimensions, so the
    padding axis matches the image's display orientation rather than its raw
    pixel layout. The remaining EXIF (DateTime, GPS, etc.) is carried over to
    the output.
    """
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        exif = img.getexif()
        width, height = img.size
        side = max(width, height)
        canvas = Image.new("RGB", (side, side), background)
        canvas.paste(img, ((side - width) // 2, (side - height) // 2))
        canvas.save(dest_path, format="JPEG", quality=quality, exif=exif)
