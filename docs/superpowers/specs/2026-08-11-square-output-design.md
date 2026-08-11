# Square Published JPEGs — Design

**Status:** Approved for planning
**Date:** 2026-08-11

## Context

The publish stage (`publish.py::run_publish`) currently `shutil.move`s each captioned
image — the original file, or the RAW-converted JPEG — into the flat OKF output bundle
untouched, keeping its native aspect ratio and file extension. The VLM-input path
(`resize.py::resize_for_vlm`) writes a *temporary* resized copy that is sent to the model
and then discarded; it never becomes the saved output.

This feature makes the **published library images** square by padding them with black bars
(letterbox for landscape, pillarbox for portrait) at full resolution. The goal is a uniform
image library. The VLM-input path is **not** changed — the model still sees the original
aspect ratio.

## Decisions (locked during brainstorming)

- Square the **published output** JPEG only (publish step), not the VLM input.
- **Full resolution, pad only** — no downscaling. A 4000×3000 photo becomes 4000×4000.
- **Black bars** (`(0, 0, 0)` background); bar color is not configurable.
- Controlled by a config flag **`square_output`, default `True`**; can be turned off per run.
- Squared outputs are always re-encoded as **JPEG** (a `.png` source lands as `.jpg`), because
  padding requires a decode/encode rather than a lossless move. An already-square image is
  re-encoded but visually unchanged.

## Architecture

One new pure module plus changes to `publish.py` and `config.py`.

### `square.py` (new, pure)

Mirrors `resize.py`'s style — no pipeline knowledge, independently testable:

```
pad_to_square(src_path: Path, dest_path: Path, quality: int, background=(0, 0, 0)) -> None
```

- Open `src_path`, convert to `RGB` (drops any alpha channel; inputs are photos without
  transparency, so no compositing is needed).
- `w, h = img.size`; `side = max(w, h)`.
- Create a `side × side` canvas filled with `background`.
- Paste the original centered at `((side - w) // 2, (side - h) // 2)`.
- Save to `dest_path` as JPEG at `quality`.

When `w == h` the result is the same dimensions, re-encoded.

### `publish.py` — `run_publish` gains the squaring branch

**Signature change:** `run_publish(output_dir, manifest)` → `run_publish(config, manifest)`,
matching the established `run_caption(config, manifest)` idiom. It reads `config.output_dir`,
`config.square_output`, and `config.output_jpeg_quality` internally. The `cli.py` call site
(`_do_publish`) is updated to pass `config`.

Per record (unchanged parts: the `caption_status != "done"` skip, stem/slug, the OKF markdown
write, the manifest `failed`/`done` updates):

- **`square_output` is True:**
  - `image_dest = output_dir / f"{stem}.jpg"` — extension forced to `.jpg`.
  - Write the OKF markdown linking `image_dest.name` (the `.jpg` name).
  - `pad_to_square(src_path, image_dest, config.output_jpeg_quality)`.
  - `os.remove(src_path)` — consume the source, preserving today's move semantics.
  - Manifest: `publish` → `done`, `current_path` → `image_dest`.
- **`square_output` is False:**
  - Unchanged: `image_dest = output_dir / f"{stem}{src_path.suffix.lower()}"`, OKF link to it,
    `shutil.move(src_path, image_dest)`.

### `config.py`

Two new defaulted fields on `PipelineConfig`, wired through `from_toml` and documented in
`pipeline.toml.example`:

- `square_output: bool = True` — `from_toml`: `data.get("square_output", True)`.
- `output_jpeg_quality: int = 95` — `from_toml`: `data.get("output_jpeg_quality", 95)`. Kept
  **separate** from `resize_jpeg_quality` (which is VLM-input quality); full-resolution library
  images get a higher default.

## Data flow (per record, `square_output` on)

```
current_path (original or RAW-converted jpg)
  → stem = build_filename_stem(title, content_hash);  image_dest = output_dir/<stem>.jpg
  → write OKF markdown (links <stem>.jpg)
  → pad_to_square(current_path, image_dest, output_jpeg_quality)
  → os.remove(current_path)          # source consumed, same as today's shutil.move
  → manifest: publish done, current_path → image_dest
```

## Error handling

- The pad-and-save runs inside the existing `try/except` in `run_publish` that marks the record
  `failed` and `continue`s — one bad image never aborts the whole run.
- The except clause is broadened from `OSError` to `(OSError, Image.DecompressionBombError)`.
  Pillow's `UnidentifiedImageError` already subclasses `OSError`, and truncated-file decode
  errors raise `OSError`; adding `DecompressionBombError` ensures an oversized image is failed
  cleanly rather than crashing.
- Ordering matches today's: the OKF `.md` is written before the image is produced, so a pad
  failure leaves the `.md` in place and the record marked `failed` — retryable on a re-run,
  exactly as when `shutil.move` fails today.

## Testing

All offline; no live `llama-server`; images synthesized with the existing `make_solid_image`
helper, which already takes a `(width, height)` size and can produce non-square test images.

- **`square.py`:**
  - Landscape (e.g. 200×100) → output 200×200, corner pixels black, center row preserved.
  - Portrait (100×200) → output 200×200, top/bottom bars black.
  - Already square (150×150) → output 150×150.
  - PNG with alpha → alpha dropped, output mode RGB, opens as a valid square JPEG.
- **`publish.py`:**
  - `square_output=True` → output is `<stem>.jpg`, dimensions square, source file removed,
    manifest `current_path` updated, OKF image link ends in `.jpg`.
  - `square_output=False` → existing behavior: original suffix, file moved, source gone.
  - Failure path (unreadable/corrupt source) → record marked `publish` failed, run continues.
- **`config.py`:** `square_output` and `output_jpeg_quality` parsed from TOML; defaults are
  `True` and `95` when the keys are absent.

## Out of scope

- Cropping to square (bars were chosen instead).
- Any downscaling / fixed-size output (full-res pad only).
- Configurable bar color (black only).
- Changing the VLM-input path (`resize_for_vlm`) or the run-report feature.
- A manifest schema change — none is needed.
