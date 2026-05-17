"""Letter confirmation buffer — accumulates confirmed signs into text."""

from __future__ import annotations


class TextBuffer:
    """Accumulates confirmed sign labels into a text string.

    A label is confirmed after being held for *confirm_frames* consecutive
    frames. After confirmation the frame counter resets, so holding the same
    sign does not keep appending.

    Special labels:
      - ``"del"``   → removes the last character
      - ``"space"`` → appends a space
      - anything else → appended as-is
    """

    def __init__(self, confirm_frames: int = 20) -> None:
        self._confirm_frames = confirm_frames
        self._pending: str | None = None
        self._frame_count: int = 0
        self._text: str = ""

    def feed(self, label: str | None) -> bool:
        """Feed one frame's label. Returns True when a letter is confirmed."""
        if not label or label == "uncertain":
            self._pending = None
            self._frame_count = 0
            return False

        if label == self._pending:
            self._frame_count += 1
        else:
            self._pending = label
            self._frame_count = 1

        if self._frame_count >= self._confirm_frames:
            self._commit(label)
            self._frame_count = 0  # reset — require a new hold for next append
            return True

        return False

    def _commit(self, label: str) -> None:
        if label == "del":
            self._text = self._text[:-1]
        elif label == "space":
            self._text += " "
        else:
            self._text += label

    @property
    def text(self) -> str:
        """Accumulated confirmed text."""
        return self._text

    @property
    def pending(self) -> str | None:
        """Label currently being held (not yet confirmed)."""
        return self._pending

    @property
    def progress(self) -> float:
        """Fraction of confirm_frames completed for the pending label (0–1)."""
        if self._pending is None:
            return 0.0
        return min(self._frame_count / self._confirm_frames, 1.0)

    def clear(self) -> None:
        """Clear accumulated text and reset confirmation state."""
        self._text = ""
        self._pending = None
        self._frame_count = 0
