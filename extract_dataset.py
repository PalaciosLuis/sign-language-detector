#!/usr/bin/env python3
"""Extract hand landmarks from an image dataset and save to CSV.

Expected input layout:
    <input-dir>/
        A/  image1.jpg  image2.jpg ...
        B/  ...
        C/  ...

Each subdirectory name becomes the label. Images where no hand is detected
are skipped. Progress is printed per-class.

Usage:
    python extract_dataset.py --input-dir asl_alphabet_train/ --output data/asl_landmarks.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from detector import HandDetector


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HEADER = ["label"] + [f"{c}{i}" for i in range(21) for c in ("x", "y", "z")]


def extract(input_dir: Path, output_path: Path, landmarker_path: str) -> None:
    class_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
    if not class_dirs:
        sys.exit(f"No subdirectories found in '{input_dir}'.")

    detector = HandDetector(landmarker_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not output_path.exists()
    total_saved = 0
    total_skipped = 0

    with output_path.open("a", newline="") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(HEADER)

        for class_dir in class_dirs:
            label = class_dir.name
            images = [p for p in class_dir.iterdir() if p.suffix.lower() in VALID_EXTENSIONS]
            saved = skipped = 0

            for img_path in images:
                frame = cv2.imread(str(img_path))
                if frame is None:
                    skipped += 1
                    continue

                landmarks = detector.detect(frame)
                if landmarks is None:
                    skipped += 1
                    continue

                row = [label] + landmarks.flatten().tolist()
                writer.writerow(row)
                saved += 1

            total_saved += saved
            total_skipped += skipped
            print(f"  {label}: {saved} saved, {skipped} skipped")

    detector.close()
    print(f"\nDone. {total_saved} rows saved to '{output_path}' ({total_skipped} images skipped).")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract ASL hand landmarks from an image dataset to CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", required=True, metavar="PATH",
                        help="Directory with one subdirectory per ASL label")
    parser.add_argument("--output", default="data/asl_landmarks.csv", metavar="PATH",
                        help="Output CSV path")
    parser.add_argument("--landmarker", default="assets/hand_landmarker.task", metavar="PATH",
                        help="Path to hand_landmarker.task model")
    args = parser.parse_args(argv)

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        sys.exit(f"Error: input directory '{input_dir}' does not exist.")

    extract(input_dir, Path(args.output), args.landmarker)


if __name__ == "__main__":
    main()
