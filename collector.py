"""Data collection module — append-safe CSV writer for labeled landmark samples."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

# CSV header: label + 63 landmark values (x0,y0,z0,...,x20,y20,z20)
_HEADER = ["label"] + [
    f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")
]


class DataCollector:
    """Records labeled landmark samples and writes them to an append-safe CSV.

    Args:
        output_path: Path to the CSV file. The file is created or appended to
            on :meth:`save`. The header row is written only when the file does
            not already exist (append-safe).
    """

    def __init__(self, output_path: str | Path) -> None:
        self._output_path = Path(output_path)
        self._buffer: list[list[float | str]] = []

    @property
    def count(self) -> int:
        """Number of samples recorded in this session (not yet saved)."""
        return len(self._buffer)

    def record(self, landmarks: np.ndarray, label: str) -> None:
        """Buffer one labeled sample.

        Args:
            landmarks: Raw (un-normalized) landmark array of shape ``(21, 3)``.
            label: Uppercase letter label (e.g. ``"A"``).
        """
        flat = landmarks.astype(np.float32).reshape(-1).tolist()
        self._buffer.append([label] + flat)

    def save(self) -> None:
        """Flush the in-memory buffer to disk.

        Appends buffered rows to :attr:`output_path`. The CSV header is written
        only when the target file does not yet exist (append-safe behavior).
        Creates parent directories if they do not exist.
        """
        if not self._buffer:
            return

        self._output_path.parent.mkdir(parents=True, exist_ok=True)

        file_exists = self._output_path.exists() and self._output_path.stat().st_size > 0
        mode = "a" if file_exists else "w"

        with self._output_path.open(mode, newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if not file_exists:
                writer.writerow(_HEADER)
            writer.writerows(self._buffer)

        self._buffer.clear()
