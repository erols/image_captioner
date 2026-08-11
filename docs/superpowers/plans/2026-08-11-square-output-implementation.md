# Square Published JPEGs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pad each published library JPEG to a full-resolution square with black bars (letterbox/pillarbox), controlled by a `square_output` config flag defaulting to on.

**Architecture:** A new pure `square.py::pad_to_square` centers an image on a `max(w,h)×max(w,h)` black canvas and saves it as JPEG. `publish.py::run_publish` changes signature from `(output_dir, manifest)` to `(config, manifest)` (matching `run_caption`) and, when `config.square_output` is set, produces a `.jpg` via `pad_to_square` and removes the source instead of `shutil.move`. Two new config fields (`square_output`, `output_jpeg_quality`) drive it. The VLM-input path (`resize_for_vlm`) is untouched.

**Tech Stack:** Python 3.11, Pillow (`PIL.Image`), `click` (CLI), `pytest`, `tomllib`.

## Global Constraints

- Square the **published output** only (publish step), never the VLM-input path (`resize_for_vlm`).
- **Full resolution, pad only** — `side = max(width, height)`; no downscaling.
- **Black bars** — background `(0, 0, 0)`; bar color is not configurable.
- `square_output` config flag, **default `True`**; `output_jpeg_quality` config int, **default `95`** (separate from `resize_jpeg_quality = 92`, which is VLM-input quality).
- With squaring on, output is always re-encoded as **JPEG** with a forced `.jpg` extension (a `.png` source lands as `.jpg`); the source file is consumed via `os.remove` to preserve today's move semantics.
- Squaring failures must mark the record `publish` failed and continue — never abort the run. The catch is `(OSError, Image.DecompressionBombError)` (Pillow's `UnidentifiedImageError` already subclasses `OSError`; `DecompressionBombError` does not).
- No manifest schema change. No live `llama-server` in tests — all image work is offline.
- JPEG is lossy: tests must compare pixels with a tolerance, not exact equality.

---

## File Structure

```
src/image_captioner/
  square.py     # NEW: pad_to_square (pure)
  config.py     # + square_output, + output_jpeg_quality fields
  publish.py    # run_publish(config, manifest); square branch
  cli.py        # _do_publish passes config (not config.output_dir)
tests/
  test_square.py   # NEW
  test_config.py   # extend: new fields default + override
  test_publish.py  # migrate to run_publish(config, ...); + square-path tests
pipeline.toml.example  # document the two new keys
```

---

### Task 1: `square.py` — `pad_to_square`

**Files:**
- Create: `src/image_captioner/square.py`
- Test: `tests/test_square.py`

**Interfaces:**
- Produces: `pad_to_square(src_path: Path, dest_path: Path, quality: int = 95, background: tuple[int, int, int] = (0, 0, 0)) -> None` — writes a square JPEG copy of `src_path` to `dest_path`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_square.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_square.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'image_captioner.square'`.

- [ ] **Step 3: Write `src/image_captioner/square.py`**

```python
"""Pad images to a square with black letterbox/pillarbox bars for the output bundle."""
from __future__ import annotations

from pathlib import Path

from PIL import Image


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
    """
    with Image.open(src_path) as img:
        img = img.convert("RGB")
        width, height = img.size
        side = max(width, height)
        canvas = Image.new("RGB", (side, side), background)
        canvas.paste(img, ((side - width) // 2, (side - height) // 2))
        canvas.save(dest_path, format="JPEG", quality=quality)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_square.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/image_captioner/square.py tests/test_square.py
git commit -m "feat: add pad_to_square for square output images"
```

---

### Task 2: config fields `square_output` and `output_jpeg_quality`

**Files:**
- Modify: `src/image_captioner/config.py`
- Modify: `pipeline.toml.example`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `PipelineConfig.square_output: bool = True`, `PipelineConfig.output_jpeg_quality: int = 95`. `from_toml` reads `square_output` and `output_jpeg_quality` (plain values, not path-resolved).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_config.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL — `AttributeError: 'PipelineConfig' object has no attribute 'square_output'`.

- [ ] **Step 3: Edit `src/image_captioner/config.py`**

Add the two fields after `reports_dir` in the dataclass:

```python
    reports_dir: Path = Path("reports")
    square_output: bool = True
    output_jpeg_quality: int = 95
```

And add these two lines inside the `from_toml` `cls(...)` call, after the `reports_dir=...` line:

```python
            square_output=data.get("square_output", True),
            output_jpeg_quality=data.get("output_jpeg_quality", 95),
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS (existing + 2 new).

- [ ] **Step 5: Update `pipeline.toml.example`**

Append:

```toml

# Pad each published image to a square with black bars (letterbox/pillarbox) at
# full resolution before saving. When false, the original aspect ratio is kept.
square_output = true

# JPEG quality (1-100) for the squared output images (separate from
# resize_jpeg_quality, which is the quality of the copy sent to the VLM).
output_jpeg_quality = 95
```

- [ ] **Step 6: Commit**

```bash
git add src/image_captioner/config.py tests/test_config.py pipeline.toml.example
git commit -m "feat: add square_output and output_jpeg_quality config"
```

---

### Task 3: `run_publish` squaring branch + CLI wiring

**Files:**
- Modify: `src/image_captioner/publish.py`
- Modify: `src/image_captioner/cli.py`
- Test: `tests/test_publish.py`

**Interfaces:**
- Consumes: `pad_to_square` from `image_captioner.square` (Task 1); `PipelineConfig.square_output` / `.output_jpeg_quality` / `.output_dir` (Task 2).
- Produces: `run_publish(config: PipelineConfig, manifest: Manifest) -> None`. When `config.square_output`, writes `<output_dir>/<stem>.jpg` via `pad_to_square`, removes the source, and sets manifest `current_path` to the `.jpg`. When not, unchanged move behavior with the original suffix.

- [ ] **Step 1: Migrate existing tests and write the new failing tests**

In `tests/test_publish.py`, replace the import block and add a config helper. The current file imports and calls `run_publish(output_dir, manifest)` in three tests; all three must now build a `PipelineConfig`. Change the top of the file to:

```python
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
```

Then in the three existing tests, delete each `output_dir = tmp_path / "output"` line and replace each `run_publish(output_dir, manifest)` call with:

```python
        config = _publish_config(tmp_path, square_output=False)
        run_publish(config, manifest)
```

Everywhere those tests reference `output_dir` for globbing (e.g. `output_dir.glob("*.jpg")`), replace `output_dir` with `config.output_dir`. This keeps the three existing tests exercising the non-square (move) path exactly as before.

Then append these new tests for the square path:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_publish.py -v`
Expected: FAIL — the existing tests fail on the new `run_publish(config, ...)` signature until publish is updated; the two new tests fail because squaring is not implemented.

- [ ] **Step 3: Rewrite `src/image_captioner/publish.py`**

```python
"""Publish stage: rename images and write OKF markdown into the flat output bundle."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from PIL import Image

from image_captioner.config import PipelineConfig
from image_captioner.manifest import Manifest
from image_captioner.okf import build_okf_document
from image_captioner.slug import build_filename_stem
from image_captioner.square import pad_to_square


def run_publish(config: PipelineConfig, manifest: Manifest) -> None:
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    for record in manifest.pending("publish") + manifest.failed("publish"):
        if record.caption_status != "done":
            continue  # not yet captioned

        src_path = Path(record.current_path)
        stem = build_filename_stem(record.title or "untitled", record.content_hash)
        if config.square_output:
            image_dest = output_dir / f"{stem}.jpg"
        else:
            image_dest = output_dir / f"{stem}{src_path.suffix.lower()}"
        md_dest = output_dir / f"{stem}.md"

        try:
            doc = build_okf_document(
                title=record.title or "Untitled",
                caption=record.caption or "",
                tags=record.tags,
                image_relative_path=image_dest.name,
            )
            md_dest.write_text(doc, encoding="utf-8")
            if config.square_output:
                pad_to_square(src_path, image_dest, config.output_jpeg_quality)
                os.remove(src_path)
            else:
                shutil.move(str(src_path), image_dest)
        except (OSError, Image.DecompressionBombError) as exc:
            manifest.update_stage(
                record.original_path, "publish", "failed", error_message=str(exc)
            )
            continue

        manifest.update_stage(
            record.original_path, "publish", "done", current_path=str(image_dest)
        )
```

- [ ] **Step 4: Update `src/image_captioner/cli.py`**

In `_do_publish`, change the call from `run_publish(config.output_dir, manifest)` to:

```python
        run_publish(config, manifest)
```

(Leave everything else in `_do_publish` and the rest of `cli.py` unchanged.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_publish.py -v`
Expected: PASS — the three migrated move-path tests plus the two new square-path tests.

- [ ] **Step 6: Run the full suite**

Run: `uv run pytest -q`
Expected: PASS — every test in the repo (the pre-existing live-server integration test remains skipped).

- [ ] **Step 7: Commit**

```bash
git add src/image_captioner/publish.py src/image_captioner/cli.py tests/test_publish.py
git commit -m "feat: square published images when square_output is enabled"
```

---

## Self-Review Notes

- **Spec coverage:** `pad_to_square` pure module (Task 1); `square_output` default True + `output_jpeg_quality` default 95 + toml docs (Task 2); publish signature→config, `.jpg` forcing, `pad_to_square` + `os.remove`, broadened `(OSError, Image.DecompressionBombError)` catch, unchanged move path when off, CLI wiring, migrated + new tests (Task 3). Every spec section maps to a task.
- **Placeholder scan:** none — every step has runnable code and exact commands.
- **Type consistency:** `pad_to_square(src_path, dest_path, quality, background)` identical across Task 1 (def), its tests, and Task 3 (call, passing `config.output_jpeg_quality` as `quality`). `run_publish(config, manifest)` consistent across Task 3 (def), its tests, and the `cli.py` call site. `square_output` / `output_jpeg_quality` names identical across Tasks 2 and 3.
- **JPEG-lossy guard:** all pixel assertions use the `_close(..., tol=16)` helper, never exact equality, so re-encoding does not make tests flaky.
