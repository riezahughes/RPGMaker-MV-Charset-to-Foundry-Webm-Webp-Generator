#!/usr/bin/env python3
"""
make_animations.py

Takes an RPG Maker MV style tileset PNG, splits it into a 9-column x 6-row
grid of tiles, and groups every 3 consecutive frames (left-to-right, then
top-to-bottom) into an animation. Each animation is exported as:

  1. An animated WebP (200ms per frame, resized to 289x289 using nearest
     neighbour / no interpolation), built directly with Pillow so frame
     disposal is explicit and frames never bleed into each other.
  2. A WebM video (VP9 + alpha) converted from those same frames via ffmpeg.

All output for a given input file is written to:
  <output_root>/<input_basename>/

Usage:
    python3 make_animations.py <input_tileset.png> [output_root]

If output_root is omitted, it defaults to "./output".

Requirements:
    - Python 3 with Pillow installed
    - ffmpeg available on PATH (with libvpx-vp9 support)

Note on WebM alpha verification:
    If you ever inspect a generated .webm with `ffmpeg -i` or `ffprobe` and
    see pix_fmt=yuv420p (no alpha) -- don't panic. ffmpeg's *default* native
    vp9 decoder silently drops the alpha plane when reading the file back,
    even though it was encoded correctly. To verify alpha is really there:

        ffmpeg -c:v libvpx-vp9 -i yourfile.webm -vsync 0 out_%03d.png

    Forcing the libvpx-vp9 decoder (instead of the default native vp9
    decoder) will correctly report yuva420p and produce RGBA PNGs. Browsers
    (Chrome/Firefox) use libvpx internally and play alpha-webm correctly
    out of the box -- this is purely an ffmpeg-CLI decoding quirk.
"""

import sys
import subprocess
from pathlib import Path
from PIL import Image

# ---- Configuration ----
COLS = 9
ROWS = 6
TILE_W = 64
TILE_H = 64
FRAMES_PER_ANIM = 3
FRAME_DURATION_MS = 200
OUTPUT_SIZE = (289, 289)

# Names for each animation group, in the order groups are read from the
# tileset (left-to-right, top-to-bottom, 3 tiles per group). There must be
# exactly one entry per group -- 54 tiles / FRAMES_PER_ANIM = 18 groups.
ANIM_NAMES = [
    "idle1",  # group 01
    "melee1",  # group 02
    "damage1",  # group 03
    "idle2",  # group 04
    "cast1",  # group 05
    "victory1",  # group 06
    "cast2",  # group 07
    "ranged1",  # group 08
    "defeat1",  # group 09
    "battlestance_1",  # group 10
    "cast3",  # group 11
    "defeat2",  # group 12
    "damage2",  # group 13
    "melee2",  # group 14
    "defeat3",  # group 15
    "jump1",  # group 16
    "victory2",  # group 17
    "dead",  # group 18
]


def split_tiles(img: Image.Image):
    """Split the tileset image into a flat list of tile images,
    ordered left-to-right, top-to-bottom."""
    tiles = []
    for row in range(ROWS):
        for col in range(COLS):
            left = col * TILE_W
            top = row * TILE_H
            box = (left, top, left + TILE_W, top + TILE_H)
            tile = img.crop(box)
            tiles.append(tile)
    return tiles


def group_animations(tiles):
    """Group the flat tile list into chunks of FRAMES_PER_ANIM frames each."""
    groups = []
    for i in range(0, len(tiles), FRAMES_PER_ANIM):
        chunk = tiles[i : i + FRAMES_PER_ANIM]
        if len(chunk) == FRAMES_PER_ANIM:
            groups.append(chunk)
        else:
            print(f"  Warning: skipping incomplete group at index {i} ({len(chunk)} frames, expected {FRAMES_PER_ANIM})")
    return groups


def resize_nearest(frame: Image.Image, size):
    """Resize using nearest-neighbour (preserves crisp pixel-art edges)."""
    return frame.resize(size, Image.NEAREST)


def export_frame_pngs(frames, frame_dir: Path):
    """Resize (nearest-neighbour) and save each frame as a numbered PNG.
    Returns the list of resized PIL Images (for the webp step) -- the
    PNGs on disk are used by ffmpeg for the webm step."""
    frame_dir.mkdir(parents=True, exist_ok=True)
    resized_images = []
    for i, frame in enumerate(frames):
        resized = resize_nearest(frame.convert("RGBA"), OUTPUT_SIZE)
        p = frame_dir / f"frame_{i:03d}.png"
        resized.save(p, format="PNG")
        resized_images.append(resized)
    return resized_images


def frames_to_webp(resized_images, out_path: Path):
    """Build an animated WebP directly from resized Image objects using
    Pillow. disposal=2 forces each frame to fully clear to a blank canvas
    before the next frame is drawn -- without this, libwebp's frame-diff
    optimization can leave stale pixels from earlier frames visible under
    transparent areas of later frames (frame "stacking")."""
    first, *rest = resized_images
    first.save(
        out_path,
        format="WEBP",
        save_all=True,
        append_images=rest,
        duration=FRAME_DURATION_MS,
        loop=0,
        lossless=True,
        disposal=2,
        method=6,
    )


def pngs_to_webm(frame_dir: Path, out_path: Path):
    """Build a WebM video (VP9 with alpha) directly from numbered PNG
    frames using ffmpeg. auto-alt-ref 0 is required for libvpx-vp9 to
    correctly encode the alpha track. The encoder genuinely writes a
    correct yuva420p stream here -- see the module docstring if a later
    inspection step makes it look like alpha is missing."""
    fps = 1000.0 / FRAME_DURATION_MS
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%03d.png"),
        "-pix_fmt",
        "yuva420p",
        "-c:v",
        "libvpx-vp9",
        "-auto-alt-ref",
        "0",
        "-crf",
        "15",
        "-b:v",
        "0",
        "-metadata:s:v:0",
        "alpha_mode=1",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed building webm {out_path}:\n{result.stderr}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    input_path = Path(sys.argv[1]).expanduser().resolve()
    if not input_path.is_file():
        print(f"Error: input file not found: {input_path}")
        sys.exit(1)

    output_root = Path(sys.argv[2]).expanduser().resolve() if len(sys.argv) > 2 else Path("./output").resolve()

    basename = input_path.stem  # filename without extension
    out_dir = output_root / basename
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input:  {input_path}")
    print(f"Output: {out_dir}")

    img = Image.open(input_path).convert("RGBA")
    expected_w, expected_h = COLS * TILE_W, ROWS * TILE_H
    if img.size != (expected_w, expected_h):
        print(
            f"  Warning: image size {img.size} does not match expected "
            f"{expected_w}x{expected_h} for a {COLS}x{ROWS} grid of "
            f"{TILE_W}x{TILE_H} tiles. Proceeding anyway."
        )

    tiles = split_tiles(img)
    groups = group_animations(tiles)

    print(f"Found {len(tiles)} tiles -> {len(groups)} animations of {FRAMES_PER_ANIM} frames each.")

    if len(groups) != len(ANIM_NAMES):
        print(
            f"Error: ANIM_NAMES has {len(ANIM_NAMES)} entries but "
            f"{len(groups)} animation groups were found. Update "
            f"ANIM_NAMES so it has exactly one name per group."
        )
        sys.exit(1)

    for idx, (frames, anim_label) in enumerate(zip(groups, ANIM_NAMES), start=1):
        anim_name = f"{basename}_{anim_label}"
        webp_path = out_dir / f"{anim_name}.webp"
        webm_path = out_dir / f"{anim_name}.webm"

        frame_dir = out_dir / f"_tmp_{anim_name}"
        try:
            resized_images = export_frame_pngs(frames, frame_dir)
            frames_to_webp(resized_images, webp_path)
            pngs_to_webm(frame_dir, webm_path)
        finally:
            for p in frame_dir.glob("*.png"):
                p.unlink()
            frame_dir.rmdir()

        print(f"  [{idx:02d}/{len(groups)}] {webp_path.name} -> {webm_path.name}")

    print("Done.")


if __name__ == "__main__":
    main()
