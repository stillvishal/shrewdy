"""piper-tts text-to-speech wrapper streaming raw PCM to sounddevice."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..cli import strip_markdown
from ..config import get_piper_voice_path
from .errors import VoiceError

DEFAULT_VOICE_NAME = "en_US-lessac-medium"
DEFAULT_SAMPLE_RATE = 22050


def _load_piper_voice_class() -> Any:
    try:
        from piper import PiperVoice  # type: ignore
        return PiperVoice
    except Exception:
        pass
    try:
        from piper_tts import PiperVoice  # type: ignore
        return PiperVoice
    except Exception as exc:
        raise VoiceError(
            "Text-to-speech requires the optional 'piper-tts' package. "
            "Install it with: python -m pip install piper-tts"
        ) from exc


class PiperSpeaker:
    """Synthesize plain-text replies with Piper and play them on CPU."""

    def __init__(
        self,
        voice_path: str | Path | None = None,
        *,
        voice: Any = None,
        voice_factory: Callable[[Path], Any] | None = None,
        output_stream_factory: Callable[..., Any] | None = None,
        sounddevice_module: Any = None,
        sample_rate: int | None = None,
    ) -> None:
        self.voice_path = (
            Path(voice_path).expanduser()
            if voice_path is not None
            else get_piper_voice_path()
        )
        self._voice = voice
        self._voice_factory = voice_factory
        self._output_stream_factory = output_stream_factory
        self._sd = sounddevice_module
        self._sample_rate = sample_rate

    @property
    def voice_config_path(self) -> Path:
        return Path(str(self.voice_path) + ".json")

    def _ensure_voice(self) -> Any:
        if self._voice is None:
            if not self.voice_path.exists():
                raise VoiceError(
                    f"Piper voice model not found at {self.voice_path}. Download one "
                    f"with: python -m piper_tts.download_voices {DEFAULT_VOICE_NAME} "
                    "--data-dir voices (or set SHREWDY_PIPER_VOICE)."
                )
            if self._voice_factory is not None:
                try:
                    self._voice = self._voice_factory(self.voice_path)
                except VoiceError:
                    raise
                except Exception as exc:
                    raise VoiceError(
                        f"Could not load Piper voice '{self.voice_path}': {exc}"
                    ) from exc
            else:
                voice_cls = _load_piper_voice_class()
                try:
                    self._voice = voice_cls.load(str(self.voice_path))
                except Exception as exc:
                    raise VoiceError(
                        f"Could not load Piper voice '{self.voice_path}': {exc}"
                    ) from exc
        if self._sample_rate is None:
            self._sample_rate = self._read_sample_rate()
        return self._voice

    def _read_sample_rate(self) -> int:
        config_path = self.voice_config_path
        if not config_path.exists():
            raise VoiceError(
                f"Piper voice config not found at {config_path}; expected a .json "
                "file next to the .onnx model."
            )
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            rate = int(data["audio"]["sample_rate"])
        except Exception as exc:
            raise VoiceError(
                f"Could not read sample rate from Piper voice config {config_path}: {exc}"
            ) from exc
        if rate <= 0:
            raise VoiceError(f"Invalid sample rate {rate} in {config_path}")
        return rate

    def prepare_text(self, text: str) -> str:
        """Strip Markdown markers so Piper never speaks asterisks."""
        if not isinstance(text, str):
            return ""
        return strip_markdown(text).strip()

    @staticmethod
    def _chunk_to_pcm16(chunk: Any) -> np.ndarray:
        if isinstance(chunk, (bytes, bytearray, memoryview)):
            return np.frombuffer(bytes(chunk), dtype=np.int16)
        data = getattr(chunk, "audio_int16_bytes", None)
        if data is not None:
            return np.frombuffer(bytes(data), dtype=np.int16)
        array = getattr(chunk, "audio_int16_array", None)
        if array is not None:
            return np.asarray(array, dtype=np.int16).reshape(-1)
        if hasattr(chunk, "__array__"):
            return np.asarray(chunk, dtype=np.int16).reshape(-1)
        raise VoiceError("Unsupported Piper audio chunk type.")

    def _open_output_stream(self, sample_rate: int) -> Any:
        if self._output_stream_factory is not None:
            try:
                return self._output_stream_factory(
                    samplerate=sample_rate,
                    channels=1,
                    dtype="int16",
                )
            except Exception as exc:
                raise VoiceError(f"Could not open audio output: {exc}") from exc
        sd = self._sd
        if sd is None:
            try:
                import sounddevice as sd  # type: ignore
            except Exception as exc:
                raise VoiceError(
                    "Audio playback requires the optional 'sounddevice' package and "
                    f"working audio hardware: {exc}"
                ) from exc
        try:
            return sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
            )
        except Exception as exc:
            raise VoiceError(f"Could not open audio output: {exc}") from exc

    @staticmethod
    def _close_output_stream(stream: Any) -> None:
        for method_name in ("stop", "close"):
            method = getattr(stream, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass

    def speak(self, text: str) -> str:
        """Speak text (Markdown stripped) and return the cleaned spoken text."""
        cleaned = self.prepare_text(text)
        if not cleaned:
            return ""
        voice = self._ensure_voice()
        sample_rate = self._sample_rate or self._read_sample_rate()
        stream = self._open_output_stream(sample_rate)
        try:
            try:
                stream.start()
            except Exception as exc:
                raise VoiceError(f"Could not start audio output: {exc}") from exc
            try:
                chunks = voice.synthesize(cleaned)
            except Exception as exc:
                raise VoiceError(f"Piper synthesis failed: {exc}") from exc
            try:
                for chunk in chunks:
                    pcm = self._chunk_to_pcm16(chunk)
                    if pcm.size:
                        stream.write(pcm)
            except VoiceError:
                raise
            except Exception as exc:
                raise VoiceError(f"Audio playback failed: {exc}") from exc
        finally:
            self._close_output_stream(stream)
        return cleaned
