"""Text-to-speech engine wrapper (pyttsx3, offline)."""

from __future__ import annotations

import threading


class TTSEngine:
    """Thin wrapper around pyttsx3 that speaks in a background thread.

    Runs speech in a daemon thread so the webcam loop is never blocked.
    Concurrent speak() calls are serialized via a lock — the second call
    waits until the first finishes.

    Requires espeak-ng on Linux:
        sudo apt install espeak-ng
    """

    def __init__(self) -> None:
        import pyttsx3
        self._engine = pyttsx3.init()
        self._lock = threading.Lock()

    def speak(self, text: str) -> None:
        """Speak *text* asynchronously. No-op for blank input."""
        if not text.strip():
            return

        def _run() -> None:
            with self._lock:
                self._engine.say(text)
                self._engine.runAndWait()

        threading.Thread(target=_run, daemon=True).start()
