"""faster-whisper speech-to-text wrapper (strictly CPU, int8)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .errors import VoiceError

DEFAULT_STT_MODEL = "base.en"
SAMPLE_RATE = 16000


class WhisperTranscriber:
    """Transcribe 16 kHz mono int16 PCM with faster-whisper on the CPU."""

    def __init__(
        self,
        model_size: str = DEFAULT_STT_MODEL,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "en",
        model: Any = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model = model
        self._model_factory = model_factory

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_factory is not None:
            try:
                self._model = self._model_factory(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except VoiceError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                raise VoiceError(
                    f"Could not load faster-whisper model '{self.model_size}': {exc}"
                ) from exc
            return self._model

        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise VoiceError(
                "Speech-to-text requires the optional 'faster-whisper' package. "
                "Install it with: python -m pip install faster-whisper"
            ) from exc
        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception as exc:
            raise VoiceError(
                f"Could not load faster-whisper model '{self.model_size}': {exc}"
            ) from exc
        return self._model

    def transcribe(self, pcm: Any, *, sample_rate: int = SAMPLE_RATE) -> str:
        """Return recognized text for int16 PCM audio (empty string if silent)."""
        audio = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if audio.size == 0:
            return ""
        audio_f32 = audio.astype(np.float32) / 32768.0
        if sample_rate != SAMPLE_RATE and sample_rate > 0:
            duration = audio.size / float(sample_rate)
            target_len = max(1, int(round(duration * SAMPLE_RATE)))
            source_positions = np.linspace(0.0, audio.size - 1.0, num=audio.size)
            target_positions = np.linspace(0.0, audio.size - 1.0, num=target_len)
            audio_f32 = np.interp(target_positions, source_positions, audio_f32).astype(
                np.float32
            )
        model = self._ensure_model()
        try:
            segments, _info = model.transcribe(
                audio_f32,
                language=self.language,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            parts: list[str] = []
            for segment in segments:
                text = getattr(segment, "text", segment)
                text = str(text).strip()
                if text:
                    parts.append(text)
        except Exception as exc:
            raise VoiceError(f"Speech-to-text failed: {exc}") from exc
        return " ".join(parts).strip()
