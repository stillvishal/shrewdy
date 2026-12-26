"""openWakeWord wake-word detector wrapper (16 kHz mono int16 PCM)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .errors import VoiceError

DEFAULT_WAKE_PHRASE = "hey_jarvis"
SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80 ms at 16 kHz (openWakeWord's preferred frame size)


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
        self.threshold = threshold
        self._model = model
        self._model_factory = model_factory

    def _ensure_model(self) -> Any:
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

        try:
            import openwakeword
            from openwakeword.model import Model
        except Exception as exc:
            raise VoiceError(
                "Wake-word detection requires the optional 'openwakeword' package. "
                "Install it with: python -m pip install openwakeword"
            ) from exc

        try:
            self._model = Model(
                wakeword_models=[self.wake_phrase],
                inference_framework="onnx",
            )
        except Exception as first_exc:
            # Pre-trained models may need a one-time download; try that before failing.
            try:
                download = getattr(
                    getattr(openwakeword, "utils", None), "download_models", None
                )
                if callable(download):
                    download()
                self._model = Model(
                    wakeword_models=[self.wake_phrase],
                    inference_framework="onnx",
                )
            except Exception as exc:
                raise VoiceError(
                    f"Could not load wake-word model '{self.wake_phrase}' "
                    f"(hint: call openwakeword.utils.download_models()): {exc or first_exc}"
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
