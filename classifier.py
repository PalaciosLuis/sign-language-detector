"""Sign classifier: wraps a joblib-serialized sklearn model with threshold logic."""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np


class SignClassifier:
    """Wraps a trained sklearn estimator and applies a confidence threshold.

    Args:
        model: A fitted sklearn classifier exposing predict_proba().
        threshold: Minimum probability for a definitive prediction. Predictions
            below this value are returned as ("uncertain", p).
    """

    def __init__(self, model: Any, threshold: float = 0.6) -> None:
        self._model = model
        self._threshold = threshold

    @classmethod
    def load(cls, path: str, threshold: float = 0.6) -> "SignClassifier":
        """Load a classifier from a joblib pickle file.

        Args:
            path: Path to the .pkl file produced by trainer.py.
            threshold: Confidence threshold forwarded to the instance.

        Returns:
            A ready SignClassifier instance.

        Raises:
            FileNotFoundError: when the file at *path* does not exist.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model file not found: '{path}'. "
                "Run 'python trainer.py --data data/landmarks.csv --out assets/model.pkl' first."
            )
        model = joblib.load(path)
        return cls(model, threshold)

    def predict(self, landmarks: np.ndarray) -> tuple[str, float]:
        """Classify a normalized landmark feature vector.

        Args:
            landmarks: float32 array of shape (63,) or (1, 63).

        Returns:
            A (label, confidence) tuple. When the top-class probability is below
            the threshold, label is "uncertain" and confidence is the actual
            top probability.
        """
        features = np.asarray(landmarks, dtype=np.float32).reshape(1, -1)
        proba = self._model.predict_proba(features)[0]
        max_idx = int(np.argmax(proba))
        max_prob = float(proba[max_idx])

        if max_prob < self._threshold:
            return ("uncertain", max_prob)

        label = str(self._model.classes_[max_idx])
        return (label, max_prob)
