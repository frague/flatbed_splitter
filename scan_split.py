#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import cv2
import numpy as np


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_debug(img, path: Path, name: str):
    out = path / name
    cv2.imwrite(str(out), img)


def split_by_horizontal_separators(
    bgr: np.ndarray,
    out_dir: Path,
    base_name: str,
    min_segment_height: int = 200,
    pad: int = 8,
    debug: bool = False,
):
    """
    Assumptions:
      - A single scan contains a vertical stack of photos.
      - Between photos there are strong horizontal "separation lines" (often dark lines or wide blank gaps).
    Approach:
      1) Convert to grayscale and normalize.
      2) Compute a 1D "row score" signal (edge strength per row).
      3) Find rows likely to be separators using thresholding + grouping.
      4) Turn separators into crop ranges and save crops.
    """

    h, w = bgr.shape[:2]
    dbg_dir = out_dir / "_debug"
    if debug:
        ensure_dir(dbg_dir)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Light denoise; keep edges
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Vertical gradient emphasizes horizontal boundaries
    grad_y = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_y = np.abs(grad_y)

    # Row score: average edge strength per row
    row_score = grad_y.mean(axis=1)

    # Smooth the signal to avoid tiny spikes
    k = max(9, (h // 200) * 2 + 1)  # odd kernel, scales with image height
    row_score_smooth = cv2.GaussianBlur(row_score.reshape(-1, 1), (1, k), 0).ravel()

    # Threshold: pick strong peaks as separators
    # Robust threshold using percentile
    thr = np.percentile(row_score_smooth, 99)
    is_sep = row_score_smooth >= thr

    # Group contiguous rows into separator bands
    sep_bands = [(0, 0)]
    in_band = False
    start = 0
    for y in range(h):
        if is_sep[y] and not in_band:
            in_band = True
            start = y
        elif not is_sep[y] and in_band:
            in_band = False
            end = y - 1
            sep_bands.append((start, end))
    if in_band:
        sep_bands.append((start, h - 1))

    sep_bands.append((h - 1, h - 1))

    # Filter bands: ignore tiny ones
    min_image_size = h // 4
    print(f"Minimum image size: {min_image_size}")
    prev_band = None
    sep_bands_filtered = []
    for (a, b) in sep_bands:
        if not prev_band:
            sep_bands_filtered.append((a, b))
            prev_band = (a, b)
            continue

        if a - prev_band[1] < min_image_size:
            # Too small, merge with previous band
            print(f"Merging small band: {(a, b)} with previous to form {prev_band}")
            sep_bands_filtered[-1] = (prev_band[0], b)
        else:
            sep_bands_filtered.append((a, b))
            prev_band = (a, b)
    sep_bands = sep_bands_filtered
    print(f"Separator bands after filtering: {sep_bands}")

    # Convert bands to separator "centers"
    sep_lines = [int((a + b) / 2) for (a, b) in sep_bands]

    # Always include top and bottom boundaries
    boundaries = [0] + sep_lines + [h - 1]
    boundaries = sorted(set(boundaries))

    # Build segments between boundaries
    segments = []
    prev_band = None
    for (start, end) in sep_bands:
        if prev_band is None:
            prev_band = (start, end)
            continue
        segments.append((prev_band[1] + 1, start - 1))
        prev_band = (start, end)

    # Debug outputs
    if debug:
        # Visualize row score
        # Create a small plot-like image (no matplotlib)
        plot_h = 240
        plot = np.zeros((plot_h, w, 3), dtype=np.uint8)
        s = row_score_smooth.copy()
        s = (s - s.min()) / (s.max() - s.min() + 1e-9)
        for y in range(h):
            x = int(s[y] * (w - 1))
            py = int((y / (h - 1)) * (plot_h - 1))
            cv2.line(plot, (0, py), (x, py), (0, 0, 255) if x > 1000 else (255, 255, 255), 1)

        overlay = bgr.copy()
        # Draw separator bands
        for (a, b) in sep_bands:
            cv2.rectangle(overlay, (0, a), (w - 1, b), (0, 0, 255), 1)
        # Draw crop boxes
        for (top, bot) in segments:
            cv2.rectangle(overlay, (0, top), (w - 1, bot), (0, 255, 0), 3)

        save_debug(gray, dbg_dir, f"{base_name}__01_gray.png")
        save_debug((np.clip(grad_y / (grad_y.max() + 1e-9) * 255, 0, 255)).astype(np.uint8),
                   dbg_dir, f"{base_name}__02_gradY.png")
        save_debug(plot, dbg_dir, f"{base_name}__03_row_score.png")
        save_debug(overlay, dbg_dir, f"{base_name}__04_overlay.png")

    # Save crops
    if not segments or debug:
        return 0

    count = 0
    for idx, (top, bot) in enumerate(segments, start=1):
        crop = bgr[top:bot + 1, 0:w]
        out_path = out_dir / f"{base_name}__part_{idx:02d}.jpg"
        # High quality JPEG
        cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        count += 1

    return count


def main():
    ap = argparse.ArgumentParser(description="Split a scan containing a vertical stack of photos separated by horizontal lines.")
    ap.add_argument("input", help="Path to input image (jpg/png/tif)")
    ap.add_argument("-o", "--out", default="output", help="Output directory")
    ap.add_argument("--min-height", type=int, default=200, help="Minimum height (px) of a photo segment to save")
    ap.add_argument("--pad", type=int, default=8, help="Padding (px) to trim around detected separator lines")
    ap.add_argument("--debug", action="store_true", help="Save debug images to output/_debug")
    args = ap.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    ensure_dir(out_dir)

    img = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {in_path}")

    base_name = in_path.stem

    n = split_by_horizontal_separators(
        img,
        out_dir=out_dir,
        base_name=base_name,
        min_segment_height=args.min_height,
        pad=args.pad,
        debug=args.debug,
    )

    print(f"Saved {n} segment(s) to: {out_dir}")
    if args.debug:
        print(f"Debug images: {out_dir / '_debug'}")


if __name__ == "__main__":
    main()
