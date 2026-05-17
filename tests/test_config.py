"""Tests for config.py — CF-01 / SC-03."""

import pytest

from config import Config, build_config


class TestConfigDefaults:
    def test_defaults_are_populated(self):
        cfg = build_config([])
        assert cfg.mode == "run"
        assert cfg.model_path == "assets/model.pkl"
        assert cfg.landmarker_path == "assets/hand_landmarker.task"
        assert cfg.camera_index == 0
        assert cfg.confidence_threshold == 0.6
        assert cfg.min_detection_confidence == 0.5
        assert cfg.min_tracking_confidence == 0.5

    def test_config_is_frozen(self):
        cfg = build_config([])
        with pytest.raises((TypeError, AttributeError)):
            cfg.camera_index = 99  # type: ignore[misc]


class TestConfigOverrides:
    def test_confidence_threshold_override(self):
        cfg = build_config(["--confidence-threshold", "0.8"])
        assert cfg.confidence_threshold == pytest.approx(0.8)

    def test_camera_index_override(self):
        cfg = build_config(["--camera-index", "2"])
        assert cfg.camera_index == 2

    def test_mode_collect(self):
        cfg = build_config(["--mode", "collect"])
        assert cfg.mode == "collect"

    def test_mode_train(self):
        cfg = build_config(["--mode", "train"])
        assert cfg.mode == "train"

    def test_model_path_override(self):
        cfg = build_config(["--model-path", "custom/my_model.pkl"])
        assert cfg.model_path == "custom/my_model.pkl"

    def test_landmarker_path_override(self):
        cfg = build_config(["--landmarker-path", "custom/landmarker.task"])
        assert cfg.landmarker_path == "custom/landmarker.task"

    def test_min_detection_confidence_override(self):
        cfg = build_config(["--min-detection-confidence", "0.7"])
        assert cfg.min_detection_confidence == pytest.approx(0.7)

    def test_min_tracking_confidence_override(self):
        cfg = build_config(["--min-tracking-confidence", "0.4"])
        assert cfg.min_tracking_confidence == pytest.approx(0.4)


class TestConfigTypes:
    def test_camera_index_is_int(self):
        cfg = build_config([])
        assert isinstance(cfg.camera_index, int)

    def test_confidence_threshold_is_float(self):
        cfg = build_config([])
        assert isinstance(cfg.confidence_threshold, float)

    def test_mode_is_str(self):
        cfg = build_config([])
        assert isinstance(cfg.mode, str)


class TestConfigValidation:
    def test_invalid_mode_raises(self):
        with pytest.raises(SystemExit):
            build_config(["--mode", "invalid"])
