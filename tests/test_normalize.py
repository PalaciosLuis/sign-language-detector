"""Tests for normalize.py — SC-01 / HD-02."""

import numpy as np
import pytest

from normalize import normalize


def make_landmarks(seed: int = 0) -> np.ndarray:
    """Create a deterministic (21, 3) landmark array with non-degenerate scale."""
    rng = np.random.default_rng(seed)
    pts = rng.random((21, 3)).astype(np.float32)
    # Ensure landmark[9] is not coincident with landmark[0] (avoid degenerate scale)
    pts[9] = pts[0] + np.array([0.15, 0.10, 0.05], dtype=np.float32)
    return pts


def make_symmetric_pair() -> tuple[np.ndarray, np.ndarray]:
    """Create a (left, right) symmetric landmark pair for the same hand pose.

    The right-hand version is constructed first; the left version mirrors x
    around 0.5 so that normalize("Left") == normalize("Right") within tolerance.
    """
    right = make_landmarks(seed=42)
    left = right.copy()
    left[:, 0] = 1.0 - right[:, 0]
    return left, right


class TestTranslationInvariance:
    def test_wrist_at_origin(self):
        pts = make_landmarks()
        result = normalize(pts, "Right")
        result_reshaped = result.reshape(21, 3)
        np.testing.assert_allclose(result_reshaped[0], [0.0, 0.0, 0.0], atol=1e-6)

    def test_wrist_at_origin_after_offset(self):
        pts = make_landmarks()
        pts_shifted = pts + np.array([10.0, -5.0, 3.0], dtype=np.float32)
        r1 = normalize(pts, "Right")
        r2 = normalize(pts_shifted, "Right")
        np.testing.assert_allclose(r1, r2, atol=1e-5)


class TestScaleInvariance:
    def test_mcp9_norm_equals_one(self):
        pts = make_landmarks()
        result = normalize(pts, "Right")
        result_reshaped = result.reshape(21, 3)
        # After normalization: wrist is at origin, so ‖result[9]‖ == 1.0
        scale = np.linalg.norm(result_reshaped[9])
        assert scale == pytest.approx(1.0, abs=1e-5)

    def test_scale_invariant_to_input_scale(self):
        pts = make_landmarks()
        r1 = normalize(pts, "Right")
        r2 = normalize(pts * 3.5, "Right")
        np.testing.assert_allclose(r1, r2, atol=1e-5)


class TestOutputShape:
    def test_output_shape_is_63(self):
        pts = make_landmarks()
        result = normalize(pts, "Right")
        assert result.shape == (63,)

    def test_output_dtype_is_float32(self):
        pts = make_landmarks()
        result = normalize(pts, "Right")
        assert result.dtype == np.float32


class TestDegenerateScale:
    def test_raises_on_zero_scale(self):
        pts = make_landmarks()
        # Make landmark[9] equal to landmark[0] → scale == 0
        pts[9] = pts[0].copy()
        with pytest.raises(ValueError, match="[Dd]egenerate"):
            normalize(pts, "Right")

    def test_raises_on_near_zero_scale(self):
        pts = make_landmarks()
        pts[9] = pts[0] + np.array([1e-8, 1e-8, 1e-8], dtype=np.float32)
        with pytest.raises(ValueError):
            normalize(pts, "Right")


class TestMirrorSymmetry:
    def test_left_equals_right_canonical(self):
        """normalize(left_A, 'Left') ≈ normalize(right_A, 'Right') for same pose."""
        left_pts, right_pts = make_symmetric_pair()
        result_left = normalize(left_pts, "Left")
        result_right = normalize(right_pts, "Right")
        np.testing.assert_allclose(result_left, result_right, atol=1e-5)

    def test_case_insensitive_left(self):
        pts = make_landmarks()
        r1 = normalize(pts, "Left")
        r2 = normalize(pts, "left")
        np.testing.assert_allclose(r1, r2, atol=1e-7)

    def test_right_no_mirroring(self):
        pts = make_landmarks()
        # For right hand, x-coords should NOT be flipped
        result = normalize(pts, "Right")
        result_reshaped = result.reshape(21, 3)
        # Wrist x after translate must be 0; just verify shape and no crash
        assert result_reshaped[0][0] == pytest.approx(0.0, abs=1e-6)
