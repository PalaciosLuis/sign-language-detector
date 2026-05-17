"""Overlay renderer — draws prediction label, confirmation progress, and text buffer."""

from __future__ import annotations

import numpy as np

# BGR color constants
_COLOR_CERTAIN = (0, 200, 0)
_COLOR_UNCERTAIN = (0, 200, 200)
_COLOR_PROGRESS = (255, 165, 0)   # orange progress bar
_COLOR_TEXT_BG = (30, 30, 30)     # dark background for text buffer
_FONT = None  # resolved at import time inside draw (cv2 not yet available)
_FONT_SCALE = 1.2
_THICKNESS = 2
_MARGIN = 30


class OverlayRenderer:
    """Renders prediction, confirmation progress, and accumulated text on a frame.

    Never mutates the input array — always works on a copy.
    """

    def draw(
        self,
        frame: np.ndarray,
        label: str,
        confidence: float,
        buffer_text: str = "",
        pending: str | None = None,
        progress: float = 0.0,
    ) -> np.ndarray:
        """Draw all overlays onto a copy of *frame*.

        Args:
            frame: BGR image (OpenCV). Not mutated.
            label: Predicted sign label or ``"uncertain"``.
            confidence: Confidence score in [0, 1].
            buffer_text: Accumulated confirmed text to show at the bottom.
            pending: Label currently being held (for progress bar).
            progress: Confirmation progress in [0, 1].

        Returns:
            New BGR image with overlays applied.
        """
        import cv2

        output = frame.copy()
        h, w = output.shape[:2]

        # Top-left: current prediction
        if label == "uncertain":
            pred_text = f"... ({confidence:.0%})"
            color = _COLOR_UNCERTAIN
        else:
            pred_text = f"{label}  {confidence:.0%}"
            color = _COLOR_CERTAIN

        cv2.putText(
            output, pred_text, (_MARGIN, _MARGIN + 10),
            cv2.FONT_HERSHEY_SIMPLEX, _FONT_SCALE, color, _THICKNESS, cv2.LINE_AA,
        )

        # Progress bar under the prediction (only when holding a non-uncertain sign)
        if pending and pending != "uncertain" and progress > 0:
            bar_x, bar_y = _MARGIN, _MARGIN + 22
            bar_w, bar_h = 160, 8
            cv2.rectangle(output, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                          (80, 80, 80), -1)
            filled = int(bar_w * progress)
            cv2.rectangle(output, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h),
                          _COLOR_PROGRESS, -1)

        # Bottom bar: accumulated text
        bar_height = 44
        cv2.rectangle(output, (0, h - bar_height), (w, h), _COLOR_TEXT_BG, -1)
        display = buffer_text if buffer_text else "Press Enter to speak"
        cv2.putText(
            output, display, (12, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 1, cv2.LINE_AA,
        )

        return output
