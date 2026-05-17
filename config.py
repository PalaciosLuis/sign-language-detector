"""Configuration dataclass and CLI argument parser."""

from __future__ import annotations

import argparse
import dataclasses
from typing import Literal


@dataclasses.dataclass(frozen=True)
class Config:
    mode: Literal["run", "collect", "train"] = "run"
    model_path: str = "assets/model.pkl"
    landmarker_path: str = "assets/hand_landmarker.task"
    camera_index: int = 0
    confidence_threshold: float = 0.6
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    confirm_frames: int = 20


def build_config(argv: list[str] | None = None) -> Config:
    """Parse CLI arguments and return a frozen Config instance."""
    parser = argparse.ArgumentParser(
        description="ASL sign language detector",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["run", "collect", "train"],
        default="run",
        help="Operating mode",
    )
    parser.add_argument(
        "--model-path",
        default="assets/model.pkl",
        help="Path to serialized RandomForest classifier",
    )
    parser.add_argument(
        "--landmarker-path",
        default="assets/hand_landmarker.task",
        help="Path to MediaPipe HandLandmarker .task file",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera device index",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.6,
        help="Minimum RF probability to show a label (0.0–1.0)",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="MediaPipe minimum detection confidence",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        help="MediaPipe minimum tracking confidence",
    )
    parser.add_argument(
        "--confirm-frames",
        type=int,
        default=20,
        help="Frames a sign must be held to be confirmed into text (~0.7s at 30fps)",
    )

    args = parser.parse_args(argv)

    return Config(
        mode=args.mode,
        model_path=args.model_path,
        landmarker_path=args.landmarker_path,
        camera_index=args.camera_index,
        confidence_threshold=args.confidence_threshold,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        confirm_frames=args.confirm_frames,
    )
