#!/usr/bin/env python3
"""ASL sign language detector — entry point.

Modes:
  run      Real-time webcam classification loop (default).
  collect  Keypress-driven data collection loop.
"""

from __future__ import annotations

import sys

from config import Config, build_config


def _run_mode(config: Config) -> None:
    """Real-time classification loop."""
    import cv2

    from buffer import TextBuffer
    from classifier import SignClassifier
    from detector import HandDetector
    from normalize import normalize
    from overlay import OverlayRenderer
    from tts import TTSEngine

    detector = HandDetector(
        config.landmarker_path,
        min_detection_confidence=config.min_detection_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )
    classifier = SignClassifier.load(config.model_path, config.confidence_threshold)
    overlay = OverlayRenderer()
    text_buffer = TextBuffer(confirm_frames=config.confirm_frames)
    tts = TTSEngine()

    cap = cv2.VideoCapture(config.camera_index)
    if not cap.isOpened():
        detector.close()
        sys.exit(
            f"Error: could not open camera index {config.camera_index}. "
            "Try --camera-index with a different value."
        )

    label, confidence = "uncertain", 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            landmarks_raw = detector.detect(frame)

            if landmarks_raw is not None:
                handedness = detector.handedness
                try:
                    landmarks_norm = normalize(landmarks_raw, handedness)
                    label, confidence = classifier.predict(landmarks_norm)
                except ValueError:
                    label, confidence = "uncertain", 0.0
            else:
                label, confidence = "uncertain", 0.0

            text_buffer.feed(label if label != "uncertain" else None)

            frame = overlay.draw(
                frame, label, confidence,
                buffer_text=text_buffer.text,
                pending=text_buffer.pending,
                progress=text_buffer.progress,
            )

            cv2.imshow("ASL Detector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == 13:  # Enter — speak and clear
                tts.speak(text_buffer.text)
                text_buffer.clear()
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


def _collect_mode(config: Config) -> None:
    """Keypress-driven data collection loop."""
    import cv2

    from collector import DataCollector
    from detector import HandDetector

    # Letters J and Z are excluded (require motion)
    _EXCLUDED = frozenset({"j", "z"})
    _VALID_KEYS = frozenset(chr(k) for k in range(ord("a"), ord("z") + 1)) - _EXCLUDED

    detector = HandDetector(
        config.landmarker_path,
        min_detection_confidence=config.min_detection_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )
    collector = DataCollector("data/landmarks.csv")

    cap = cv2.VideoCapture(config.camera_index)
    if not cap.isOpened():
        detector.close()
        sys.exit(
            f"Error: could not open camera index {config.camera_index}. "
            "Try --camera-index with a different value."
        )

    print("Press a-z (except j/z) to capture. Press q to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            landmarks_raw = detector.detect(frame)
            display_frame = frame.copy()

            # Show live sample count in the frame
            cv2.putText(
                display_frame,
                f"Samples: {collector.count}",
                (10, display_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("ASL Collector", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == 0xFF:
                continue

            ch = chr(key).lower()

            if ch in _EXCLUDED:
                print("Warning: J and Z are motion signs — skipped.")
                continue

            if ch not in _VALID_KEYS:
                continue

            if landmarks_raw is None:
                print("Warning: no hand detected — sample not recorded.")
                continue

            collector.record(landmarks_raw, ch.upper())
            collector.save()
            print(f"  Recorded '{ch.upper()}' (session total: {collector.count})")

    finally:
        if collector.count > 0:
            collector.save()
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

    print("Collection done. Data saved to data/landmarks.csv")


def main() -> None:
    config = build_config()

    if config.mode == "run":
        _run_mode(config)
    elif config.mode == "collect":
        _collect_mode(config)
    elif config.mode == "train":
        print(
            "Train mode: run 'python trainer.py --data data/ --output assets/model.pkl' instead."
        )
        sys.exit(0)
    else:
        sys.exit(f"Unknown mode: {config.mode!r}")


if __name__ == "__main__":
    main()
