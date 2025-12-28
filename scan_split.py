#!/usr/bin/env python3
import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime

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
    pad: int = 0,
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
    min_separator_width = 0.5
    splitter_width = w * min_separator_width

    dbg_dir = out_dir / "_debug"
    if debug:
        ensure_dir(dbg_dir)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Light denoise
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Increase local contrast (CLAHE) then reduce overall brightness slightly
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray_blur)
    brightness_reduce = 30
    gray_adjusted = np.clip(gray_clahe.astype(int) - brightness_reduce, 0, 255).astype(np.uint8)

    # Convert to binary (bright pixels = potential gap pixels).
    # Use a high percentile as threshold so we pick the brightest rows.
    bw_thr = int(np.percentile(gray_adjusted, 95))
    _, bw = cv2.threshold(gray_adjusted, bw_thr, 255, cv2.THRESH_BINARY)

    # For each row count bright (white) pixels
    bright_pixels_per_row = (bw == 255).sum(axis=1).astype(np.float32)
    counts_norm = bright_pixels_per_row / float(w)

    # Group contiguous rows into separator bands
    sep_bands = [(0, 0)]
    in_band = False
    start = 0
    for y in range(h):
        x = int(counts_norm[y] * (w - 1)) > splitter_width
        if x and not in_band:
            in_band = True
            start = y
        elif not x and in_band:
            in_band = False
            end = y - 1
            sep_bands.append((start, end))
    if in_band:
        sep_bands.append((start, h - 1))

    sep_bands.append((h - 1, h - 1))

    # Filter bands: ignore tiny ones
    print(f"Minimum image size: {min_segment_height}")
    prev_band = None
    sep_bands_filtered = []
    for (a, b) in sep_bands:
        if not prev_band:
            sep_bands_filtered.append((a, b))
            prev_band = (a, b)
            continue

        if a - prev_band[1] < min_segment_height:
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
        plot_h = h
        plot = np.zeros((plot_h, w, 3), dtype=np.uint8)
        # s = (s - s.min()) / (s.max() - s.min() + 1e-9)
        for y in range(h):
            # x = int(s[y] * (w - 1))
            py = int((y / (h - 1)) * (plot_h - 1))
            x = int(counts_norm[y] * (w - 1))
            cv2.line(plot, (0, py), (x, py), (0, 0, 255) if x > splitter_width else (255, 255, 255), 1)

        overlay = bgr.copy()
        # Draw separator bands
        for (a, b) in sep_bands:
            cv2.rectangle(overlay, (0, a), (w - 1, b), (0, 0, 255), 1)
        # Draw crop boxes
        for (top, bot) in segments:
            cv2.rectangle(overlay, (0, top), (w - 1, bot), (0, 255, 0), 3)

        save_debug(gray, dbg_dir, f"{base_name}__01_gray.png")
        save_debug(gray_adjusted, dbg_dir, f"{base_name}__01b_gray_adjusted.png")
        save_debug(bw, dbg_dir, f"{base_name}__02_bw.png")
        save_debug(plot, dbg_dir, f"{base_name}__03_row_score.png")
        save_debug(overlay, dbg_dir, f"{base_name}__04_overlay.png")

    # Save crops
    if not segments or debug:
        return 0

    count = 0
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    index = 1
    for idx, (top, bot) in enumerate(segments, start=1):
        crop = bgr[top:bot + 1, 0:w]

        # Find a filename that doesn't exist (timestamp + incremental index)
        out_path = None
        while out_path is None or out_path.exists():
            out_path = out_dir / f"{base_name}_{timestamp}_{index:02d}.jpg"
            index += 1

        # High quality JPEG
        cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        count += 1

    return count


def main():
    # Set up logging
    log_file = "/var/logs/flatbed-splitter.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)

    logger.info(f"Run with params: {' '.join(sys.argv)}")

    ap = argparse.ArgumentParser(description="Split a scan containing a vertical stack of photos separated by horizontal lines.")
    ap.add_argument("input", help="Path to input image (jpg/png/tif)")
    ap.add_argument("-o", "--out", default="output", help="Output directory")
    ap.add_argument("-n", "--name", dest="base_name", default="scan",
                    help="Base name for output files (default: input filename stem)")
    ap.add_argument("--min-height", type=int, default=200, help="Minimum height (px) of a photo segment to save")
    ap.add_argument("--pad", type=int, default=8, help="Padding (px) to trim around detected separator lines")
    ap.add_argument("--debug", action="store_true", help="Save debug images to output/_debug")
    ap.add_argument("--delete-source", action="store_true",
                    help="Delete original input file if at least 2 segments were created")
    args = ap.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    ensure_dir(out_dir)

    # Log parameters
    logger.info("Script started with the following parameters:")
    logger.info(f"  input: {in_path}")
    logger.info(f"  output: {out_dir}")
    logger.info(f"  min-height: {args.min_height}")
    logger.info(f"  pad: {args.pad}")
    logger.info(f"  debug: {args.debug}")
    logger.info(f"  delete-source: {args.delete_source}")
    logger.info(f"All args: {args}")

    img = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {in_path}")

    base_name = args.base_name if getattr(args, 'base_name', None) else in_path.stem

    n = split_by_horizontal_separators(
        img,
        out_dir=out_dir,
        base_name=base_name,
        min_segment_height=args.min_height,
        pad=args.pad,
        debug=args.debug,
    )

    logger.info(f"Saved {n} segment(s) to: {out_dir}")
    if args.debug:
        logger.info(f"Debug images: {out_dir / '_debug'}")

    # Optionally delete the source file if at least 2 segments were created.
    if getattr(args, "delete_source", False):
        try:
            in_path.unlink()
            logger.info(f"Deleted source file: {in_path}")
        except Exception as e:
            logger.error(f"Failed to delete source file {in_path}: {e}")


if __name__ == "__main__":
    main()
