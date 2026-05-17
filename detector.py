"""HandLandmarker wrapper using MediaPipe Tasks API."""

# To download the required model file, run:
#   curl -L -o assets/hand_landmarker.task \
#     https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

from __future__ import annotations

import os
import time

import mediapipe as mp
import numpy as np

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class HandDetector:
    """Wraps a MediaPipe HandLandmarker for single-hand detection.

    Args:
        landmarker_path: Path to the ``hand_landmarker.task`` file.
        min_detection_confidence: MediaPipe minimum detection confidence (0–1).
        min_tracking_confidence: MediaPipe minimum tracking confidence (0–1).

    Raises:
        FileNotFoundError: when *landmarker_path* does not exist.
    """

    def __init__(
        self,
        landmarker_path: str,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if not os.path.exists(landmarker_path):
            raise FileNotFoundError(
                f"HandLandmarker model not found: '{landmarker_path}'. "
                "Download it with:\n"
                "  curl -L -o assets/hand_landmarker.task \\\n"
                "    https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=landmarker_path),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self.handedness: str = "Right"
        self._start_ms = int(time.monotonic() * 1000)

    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        """Detect hand landmarks in a single BGR frame.

        Converts the frame from BGR to RGB before passing to MediaPipe.
        Updates ``self.handedness`` with the detected hand side.

        Args:
            frame: BGR image as ``np.ndarray`` (OpenCV convention).

        Returns:
            ``np.ndarray`` of shape ``(21, 3)`` (float32) when a hand is
            detected, or ``None`` when no hand is found.
        """
        rgb_frame = frame[:, :, ::-1].copy()  # BGR → RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.monotonic() * 1000) - self._start_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return None

        # result.hand_landmarks[0] is a list of 21 NormalizedLandmark
        raw_landmarks = result.hand_landmarks[0]
        landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in raw_landmarks],
            dtype=np.float32,
        )  # shape (21, 3)

        # Store handedness for the caller to read
        if result.handedness:
            self.handedness = result.handedness[0][0].category_name  # "Left" or "Right"

        return landmarks

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()
