"""Tests for classifier.py — SC-02 / SC-03."""

import os
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from classifier import SignClassifier


def make_stub_model(classes: list[str], proba: list[float]):
    """Create a stub sklearn estimator with canned predict_proba output."""
    model = MagicMock()
    model.classes_ = np.array(classes)
    model.predict_proba.return_value = np.array([proba], dtype=np.float32)
    return model


def make_features() -> np.ndarray:
    return np.zeros(63, dtype=np.float32)


class TestPredictConfident:
    def test_returns_label_and_probability(self):
        model = make_stub_model(["A", "B", "C"], [0.1, 0.8, 0.1])
        clf = SignClassifier(model, threshold=0.6)
        label, confidence = clf.predict(make_features())
        assert label == "B"
        assert confidence == pytest.approx(0.8)

    def test_returns_correct_top_class(self):
        model = make_stub_model(["A", "B", "C"], [0.75, 0.15, 0.10])
        clf = SignClassifier(model, threshold=0.6)
        label, confidence = clf.predict(make_features())
        assert label == "A"
        assert confidence == pytest.approx(0.75)

    def test_label_is_str(self):
        model = make_stub_model(["A", "B"], [0.3, 0.7])
        clf = SignClassifier(model, threshold=0.6)
        label, _ = clf.predict(make_features())
        assert isinstance(label, str)

    def test_confidence_is_float(self):
        model = make_stub_model(["A", "B"], [0.3, 0.7])
        clf = SignClassifier(model, threshold=0.6)
        _, confidence = clf.predict(make_features())
        assert isinstance(confidence, float)


class TestPredictUncertain:
    def test_below_threshold_returns_uncertain(self):
        model = make_stub_model(["A", "B", "C"], [0.4, 0.35, 0.25])
        clf = SignClassifier(model, threshold=0.6)
        label, confidence = clf.predict(make_features())
        assert label == "uncertain"
        assert confidence == pytest.approx(0.4)

    def test_exactly_at_threshold_is_confident(self):
        model = make_stub_model(["A", "B"], [0.6, 0.4])
        clf = SignClassifier(model, threshold=0.6)
        label, confidence = clf.predict(make_features())
        # 0.6 >= 0.6 → not uncertain
        assert label != "uncertain"
        assert confidence == pytest.approx(0.6)

    def test_uncertain_confidence_reflects_actual_prob(self):
        proba = [0.55, 0.30, 0.15]
        model = make_stub_model(["A", "B", "C"], proba)
        clf = SignClassifier(model, threshold=0.6)
        label, confidence = clf.predict(make_features())
        assert label == "uncertain"
        assert confidence == pytest.approx(0.55)


class TestLoad:
    def test_load_raises_filenotfounderror_when_missing(self, tmp_path):
        missing_path = str(tmp_path / "nonexistent_model.pkl")
        with pytest.raises(FileNotFoundError, match=missing_path):
            SignClassifier.load(missing_path)

    def test_load_error_message_contains_hint(self, tmp_path):
        missing_path = str(tmp_path / "model.pkl")
        with pytest.raises(FileNotFoundError, match="trainer.py"):
            SignClassifier.load(missing_path)

    def test_load_from_file(self, tmp_path):
        import joblib
        from sklearn.ensemble import RandomForestClassifier

        # Train a tiny real model to write a valid pickle
        rng = np.random.default_rng(0)
        X = rng.random((20, 63)).astype(np.float32)
        y = ["A"] * 10 + ["B"] * 10

        rf = RandomForestClassifier(n_estimators=3, random_state=42)
        rf.fit(X, y)

        model_path = str(tmp_path / "model.pkl")
        joblib.dump(rf, model_path)

        clf = SignClassifier.load(model_path, threshold=0.0)
        assert isinstance(clf, SignClassifier)

    def test_load_predict_roundtrip(self, tmp_path):
        import joblib
        from sklearn.ensemble import RandomForestClassifier

        rng = np.random.default_rng(1)
        X = rng.random((20, 63)).astype(np.float32)
        y = ["A"] * 10 + ["B"] * 10

        rf = RandomForestClassifier(n_estimators=3, random_state=42)
        rf.fit(X, y)

        model_path = str(tmp_path / "model.pkl")
        joblib.dump(rf, model_path)

        clf = SignClassifier.load(model_path, threshold=0.0)
        label, confidence = clf.predict(rng.random(63).astype(np.float32))
        assert label in ("A", "B")
        assert 0.0 <= confidence <= 1.0


class TestInputShapes:
    def test_accepts_1d_input(self):
        model = make_stub_model(["A", "B"], [0.3, 0.7])
        clf = SignClassifier(model, threshold=0.6)
        # (63,) input
        clf.predict(np.zeros(63, dtype=np.float32))
        model.predict_proba.assert_called_once()

    def test_accepts_2d_input(self):
        model = make_stub_model(["A", "B"], [0.3, 0.7])
        clf = SignClassifier(model, threshold=0.6)
        # (1, 63) input
        clf.predict(np.zeros((1, 63), dtype=np.float32))
        model.predict_proba.assert_called_once()
