"""Microphone capture with RMS/silence-based end-of-utterance detection."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .errors import VoiceError

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 1280  # 80 ms at 16 kHz


def _load_sounddevice() -> Any:
    try:
        import sounddevice
    except Exception as exc:
        raise VoiceError(
            "Microphone capture requires the optional 'sounddevice' package and "
            f"working audio hardware: {exc}"
        ) from exc
    return sounddevice


def pcm_rms(pcm: Any) -> float:
    """Normalize the RMS level of int16 PCM to the range 0..1."""
    samples = np.asarray(pcm, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))) / 32768.0)


class AudioCapture:
    """16 kHz mono int16 microphone capture using sounddevice.InputStream."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        block_samples: int = BLOCK_SAMPLES,
        silence_threshold: float = 0.01,
        silence_seconds: float = 0.8,
        max_seconds: float = 15.0,
        start_timeout_seconds: float = 10.0,
        sounddevice_module: Any = None,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        if sample_rate <= 0 or block_samples <= 0:
            raise ValueError("sample_rate and block_samples must be positive")
        if silence_threshold <= 0:
            raise ValueError("silence_threshold must be positive")
        self.sample_rate = sample_rate
        self.block_samples = block_samples
        self.silence_threshold = silence_threshold
        self.silence_seconds = silence_seconds
        self.max_seconds = max_seconds
        self.start_timeout_seconds = start_timeout_seconds
        self._sd = sounddevice_module
        self._stream_factory = stream_factory
        self._stream: Any = None

        block_seconds = block_samples / sample_rate
        self._silence_chunks = max(1, int(round(silence_seconds / block_seconds)))
        self._max_chunks = max(1, int(round(max_seconds / block_seconds)))
        self._start_timeout_chunks = max(
            1, int(round(start_timeout_seconds / block_seconds))
        )

    def _sounddevice(self) -> Any:
        if self._sd is None:
            self._sd = _load_sounddevice()
        return self._sd

    def _create_stream(self) -> Any:
        if self._stream_factory is not None:
            try:
                return self._stream_factory(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="int16",
                    blocksize=self.block_samples,
                )
            except Exception as exc:
                raise VoiceError(f"Could not open microphone input: {exc}") from exc
        sd = self._sounddevice()
        try:
            return sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.block_samples,
            )
        except Exception as exc:
            raise VoiceError(f"Could not open microphone input: {exc}") from exc

    def open(self) -> "AudioCapture":
        if self._stream is not None:
            return self
        stream = self._create_stream()
        try:
            start = getattr(stream, "start", None)
            if callable(start):
                start()
        except Exception as exc:
            self._close_stream(stream)
            raise VoiceError(f"Could not start microphone input: {exc}") from exc
        self._stream = stream
        return self

    def close(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            self._close_stream(stream)

    @staticmethod
    def _close_stream(stream: Any) -> None:
        for method_name in ("stop", "close"):
            method = getattr(stream, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass

    def __enter__(self) -> "AudioCapture":
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def read_chunk(self) -> np.ndarray:
        """Read one mono int16 PCM block from the microphone."""
        if self._stream is None:
            self.open()
        try:
            result = self._stream.read(self.block_samples)
        except Exception as exc:
            raise VoiceError(f"Microphone read failed: {exc}") from exc
        data = result[0] if isinstance(result, tuple) else result
        pcm = np.asarray(data, dtype=np.int16).reshape(-1)
        return pcm

    def record_utterance(self, *, initial_chunk: Any = None) -> np.ndarray:
        """Wait for speech, then record until trailing silence (or max length)."""
        first = initial_chunk
        waited = 0
        chunks: list[np.ndarray] = []

        while True:
            if first is not None:
                chunk = np.asarray(first, dtype=np.int16).reshape(-1)
                first = None
            else:
                chunk = self.read_chunk()
            if pcm_rms(chunk) >= self.silence_threshold:
                chunks.append(chunk)
                break
            waited += 1
            if waited >= self._start_timeout_chunks:
                return np.zeros(0, dtype=np.int16)

        silence_run = 0
        while len(chunks) < self._max_chunks:
            chunk = self.read_chunk()
            chunks.append(chunk)
            if pcm_rms(chunk) < self.silence_threshold:
                silence_run += 1
                if silence_run >= self._silence_chunks:
                    break
            else:
                silence_run = 0

        while len(chunks) > 1 and pcm_rms(chunks[-1]) < self.silence_threshold:
            chunks.pop()
        return np.concatenate(chunks).astype(np.int16, copy=False)
