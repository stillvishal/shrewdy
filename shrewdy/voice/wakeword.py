"""openWakeWord wake-word detector wrapper (16 kHz mono int16 PCM)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .errors import VoiceError

DEFAULT_WAKE_PHRASE = "hey_shrewdy"
SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80 ms at 16 kHz (openWakeWord's preferred frame size)


def _is_onnx_model_path(value: str) -> bool:
    return value.lower().endswith(".onnx")


class WakeWordDetector:
    """Detect a configured wake phrase in 16 kHz mono int16 PCM chunks."""

    def __init__(
        self,
        wake_phrase: str = DEFAULT_WAKE_PHRASE,
        *,
        threshold: float = 0.5,
        model: Any = None,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not wake_phrase:
            raise ValueError("wake_phrase must not be empty")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.wake_phrase = wake_phrase
        self.threshold = float(threshold)
        self._model = model
        self._model_factory = model_factory
        self._lock = threading.Lock()

    @classmethod
    def from_settings(
        cls,
        settings_store: Any,
        *,
        model: Any = None,
        model_factory: Callable[[str], Any] | None = None,
    ) -> "WakeWordDetector":
        """Build a detector using ``wake_word_model`` and threshold settings."""
        model_getter = getattr(settings_store, "wake_word_model", None)
        threshold_getter = getattr(settings_store, "wake_word_threshold", None)
        if callable(model_getter):
            wake_phrase = model_getter()
        else:
            wake_phrase = settings_store.get_setting(
                "wake_word_model", DEFAULT_WAKE_PHRASE
            )
        if callable(threshold_getter):
            threshold = threshold_getter()
        else:
            raw_threshold = settings_store.get_setting("wake_word_threshold", "0.5")
            try:
                threshold = float(raw_threshold)
            except (TypeError, ValueError):
                threshold = 0.5
        if not isinstance(wake_phrase, str) or not wake_phrase.strip():
            wake_phrase = DEFAULT_WAKE_PHRASE
        return cls(
            wake_phrase.strip(),
            threshold=float(threshold),
            model=model,
            model_factory=model_factory,
        )

    def reload(
        self,
        wake_phrase: str | None = None,
        *,
        threshold: float | None = None,
        model: Any = None,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        """Swap the configured model/threshold and drop any loaded model.

        The next ``score``/``is_wake`` call lazily loads the new model; failures
        surface as ``VoiceError`` from that call instead of corrupting state.
        """
        new_phrase = self.wake_phrase if wake_phrase is None else wake_phrase
        new_threshold = self.threshold if threshold is None else float(threshold)
        if not new_phrase:
            raise ValueError("wake_phrase must not be empty")
        if not 0.0 < new_threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        with self._lock:
            self.wake_phrase = new_phrase
            self.threshold = new_threshold
            if model_factory is not None:
                self._model_factory = model_factory
            self._model = model

    def _ensure_model(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model
            if self._model_factory is not None:
                try:
                    self._model = self._model_factory(self.wake_phrase)
                except VoiceError:
                    raise
                except Exception as exc:  # pragma: no cover - defensive
                    raise VoiceError(
                        f"Could not load wake-word model '{self.wake_phrase}': {exc}"
                    ) from exc
                return self._model

            custom_model_path: Path | None = None
            if _is_onnx_model_path(self.wake_phrase):
                custom_model_path = Path(self.wake_phrase).expanduser()
                if not custom_model_path.is_file():
                    raise VoiceError(
                        f"Wake-word model file not found: {self.wake_phrase}"
                    )

            try:
                import openwakeword
                from openwakeword.model import Model
            except Exception as exc:
                raise VoiceError(
                    "Wake-word detection requires the optional 'openwakeword' package. "
                    "Install it with: python -m pip install openwakeword"
                ) from exc

            model_spec = (
                str(custom_model_path)
                if custom_model_path is not None
                else self.wake_phrase
            )
            try:
                self._model = Model(
                    wakeword_models=[model_spec],
                    inference_framework="onnx",
                )
            except Exception as first_exc:
                if custom_model_path is not None:
                    raise VoiceError(
                        f"Could not load wake-word model '{self.wake_phrase}': "
                        f"{first_exc}"
                    ) from first_exc
                # Pre-trained models may need a one-time download; try that before failing.
                try:
                    download = getattr(
                        getattr(openwakeword, "utils", None),
                        "download_models",
                        None,
                    )
                    if callable(download):
                        download()
                    self._model = Model(
                        wakeword_models=[model_spec],
                        inference_framework="onnx",
                    )
                except Exception as exc:
                    raise VoiceError(
                        f"Could not load wake-word model '{self.wake_phrase}' "
                        f"(hint: call openwakeword.utils.download_models()): "
                        f"{exc or first_exc}"
                    ) from exc
            return self._model

    def score(self, pcm_chunk: Any) -> float:
        """Return the wake-word confidence score for one PCM chunk."""
        model = self._ensure_model()
        chunk = np.asarray(pcm_chunk, dtype=np.int16).reshape(-1)
        if chunk.size == 0:
            return 0.0
        try:
            predictions = model.predict(chunk)
        except Exception as exc:
            raise VoiceError(f"Wake-word prediction failed: {exc}") from exc
        if not isinstance(predictions, dict) or not predictions:
            return 0.0
        raw = predictions.get(self.wake_phrase)
        if raw is None and _is_onnx_model_path(self.wake_phrase):
            model_path = Path(self.wake_phrase)
            raw = predictions.get(model_path.stem)
            if raw is None:
                raw = predictions.get(model_path.name)
        if raw is None:
            raw = max(predictions.values())
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0

    def is_wake(self, pcm_chunk: Any) -> bool:
        """Return True when the wake-word score meets or exceeds the threshold."""
        return self.score(pcm_chunk) >= self.threshold

    def reset(self) -> None:
        """Reset internal model buffers between utterances if supported."""
        model = self._model
        reset = getattr(model, "reset", None) if model is not None else None
        if callable(reset):
            reset()
