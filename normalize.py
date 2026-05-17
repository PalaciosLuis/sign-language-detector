"""Pure landmark normalization — position-invariant, scale-invariant, handedness-aware."""

from __future__ import annotations

import numpy as np


def normalize(landmarks: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """Normalize a (21, 3) landmark array into a (63,) float32 feature vector.

    Steps (load-bearing order, per ADR-02):
      1. If handedness is "Left" (case-insensitive): mirror x-coordinates
         so all landmarks live in a canonical right-hand space.
      2. Translate: subtract wrist (landmark 0) so wrist is at origin.
      3. Scale: divide by ‖landmark[9] − landmark[0]‖ (wrist→MCP9 distance).
      4. Flatten to (63,) float32.

    Args:
        landmarks: float32 array of shape (21, 3).
        handedness: "Left" or "Right" (case-insensitive). Defaults to "Right".

    Returns:
        Normalized feature vector of shape (63,), dtype float32.

    Raises:
        ValueError: when wrist and landmark[9] are coincident (scale < 1e-6).
    """
    pts = landmarks.copy().astype(np.float32)

    if handedness.lower() == "left":
        pts[:, 0] = 1.0 - pts[:, 0]

    wrist = pts[0]
    pts = pts - wrist

    scale = np.linalg.norm(pts[9])
    if scale < 1e-6:
        raise ValueError(
            "Degenerate hand: wrist and landmark[9] are coincident (scale < 1e-6). "
            "Cannot normalize."
        )

    pts = pts / scale
    return pts.flatten().astype(np.float32)
