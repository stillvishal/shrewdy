"""Hands-free voice loop: wake word -> record -> transcribe -> reply -> speak."""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable
from typing import Any

from ..cli import CLEAR_COMMANDS, EXIT_COMMANDS, run_turn, strip_markdown
from ..client import ShrewdyError
from ..config import (
    get_wake_sound_path,
    get_wake_threshold,
    get_wake_word,
    get_piper_voice_path,
    get_stt_model,
)
from ..prompt import Message
from ..thinking import should_enable_thinking
from .audio import SAMPLE_RATE, AudioCapture
from .errors import VoiceError
from .stt import WhisperTranscriber
from .tts import PiperSpeaker
from .wakeword import WakeWordDetector


def _default_error(message: str) -> None:
    print(message, file=sys.stderr)


def _is_windows() -> bool:
    return os.name == "nt"


CHIME_FREQUENCY_HZ = 880.0
CHIME_DURATION_SECONDS = 0.25
CHIME_VOLUME = 0.5
CHIME_SAMPLE_RATE = 48000


def _find_realtek_output_device(sd: Any) -> int | None:
    """Return the first Realtek output device index, preferring speakers."""
    try:
        devices = sd.query_devices()
    except Exception:
        return None
    if isinstance(devices, dict):
        devices = [devices]
    try:
        entries = list(enumerate(devices))
    except TypeError:
        return None

    realtek_matches: list[tuple[int, str]] = []
    for index, device in entries:
        try:
            name = device["name"]
            channels = device["max_output_channels"]
        except (KeyError, TypeError, IndexError):
            name = getattr(device, "name", "")
            channels = getattr(device, "max_output_channels", 0)
        if not isinstance(name, str):
            continue
        try:
            has_output = int(channels) > 0
        except (TypeError, ValueError):
            continue
        if not has_output:
            continue
        lowered = name.lower()
        if "realtek" in lowered:
            realtek_matches.append((index, lowered))

    if not realtek_matches:
        return None
    for index, lowered in realtek_matches:
        if "speaker" in lowered:
            return index
    return realtek_matches[0][0]


def _load_wav_audio(path: Any) -> tuple[Any, int]:
    """Decode a PCM WAV file to float32 samples using wave + numpy."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        raw_frames = wav_file.readframes(wav_file.getnframes())

    if sample_width == 1:
        samples = (
            np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0
        ) / 128.0
    elif sample_width == 2:
        samples = (
            np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
        )
    elif sample_width == 3:
        bytes_view = np.frombuffer(raw_frames, dtype=np.uint8)
        if bytes_view.size % 3:
            raise ValueError("Invalid 24-bit WAV data.")
        triplets = bytes_view.reshape(-1, 3).astype(np.int32)
        values = (
            triplets[:, 0]
            | (triplets[:, 1] << 8)
            | (triplets[:, 2] << 16)
        )
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        samples = (
            np.frombuffer(raw_frames, dtype="<i4").astype(np.float32)
            / 2147483648.0
        )
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples.astype(np.float32), int(sample_rate)


def _load_wake_sound(path: Any) -> tuple[Any, int]:
    """Load a custom wake sound; WAV is built-in, other formats use soundfile."""
    from pathlib import Path

    file_path = Path(path)
    if file_path.suffix.lower() == ".wav":
        data, sample_rate = _load_wav_audio(file_path)
    else:
        import numpy as np
        import soundfile as sf

        data, sample_rate = sf.read(str(file_path), dtype="float32")
        data = np.asarray(data, dtype=np.float32)
    if getattr(data, "size", 0) == 0:
        raise ValueError("Wake sound file is empty.")
    if int(sample_rate) <= 0:
        raise ValueError("Wake sound file has an invalid sample rate.")
    return data, int(sample_rate)


def _play_wake_sound_file(path: Any) -> bool:
    """Play a decoded custom wake sound through sounddevice."""
    try:
        import sounddevice as sd

        data, sample_rate = _load_wake_sound(path)
        device_index = _find_realtek_output_device(sd)
        sd.play(data, samplerate=sample_rate, device=device_index)
        sd.wait()
        return True
    except Exception:
        return False


def _play_sounddevice_chime() -> bool:
    """Play a short, soft, faded sine tone; return True on success."""
    try:
        import numpy as np
        import sounddevice as sd

        sample_count = int(CHIME_SAMPLE_RATE * CHIME_DURATION_SECONDS)
        times = np.linspace(
            0.0, CHIME_DURATION_SECONDS, sample_count, endpoint=False
        )
        envelope = np.sin(np.linspace(0.0, np.pi, sample_count)) ** 2
        tone = (
            CHIME_VOLUME
            * envelope
            * np.sin(2.0 * np.pi * CHIME_FREQUENCY_HZ * times)
        ).astype(np.float32)
        device_index = _find_realtek_output_device(sd)
        sd.play(tone, samplerate=CHIME_SAMPLE_RATE, device=device_index)
        sd.wait()
        return True
    except Exception:
        return False


def _play_winsound_fallback() -> None:
    try:
        import winsound

        flags = getattr(winsound, "SND_ALIAS", 0x00010000) | getattr(
            winsound, "SND_ASYNC", 0x00000001
        )
        winsound.PlaySound("SystemAsterisk", flags)
    except Exception:
        return


def play_chime() -> None:
    """Play a subtle Windows chime when the wake word triggers; safe no-op elsewhere."""
    if not _is_windows():
        return
    try:
        wake_sound_path = get_wake_sound_path()
    except Exception:
        wake_sound_path = None
    if wake_sound_path is not None:
        from pathlib import Path

        try:
            path = Path(wake_sound_path)
            exists = path.is_file()
        except Exception:
            exists = False
        if exists and _play_wake_sound_file(path):
            return
    if _play_sounddevice_chime():
        return
    _play_winsound_fallback()


def _default_thread_factory(*, target: Callable[[], None], daemon: bool = True) -> Any:
    return threading.Thread(target=target, daemon=daemon, name="shrewdy-wakeword")


def _print_stream_chunk(chunk: str) -> None:
    print(chunk, end="", flush=True)


SENTENCE_BOUNDARIES = ".!?\n"


def _extract_sentences(text: str) -> tuple[list[str], str]:
    """Split text into completed sentences and return the trailing buffer."""
    sentences: list[str] = []
    start = 0
    for index, character in enumerate(text):
        if character in SENTENCE_BOUNDARIES:
            sentences.append(text[start : index + 1])
            start = index + 1
    return sentences, text[start:]


class VoiceLoop:
    """Coordinate wake-word detection, mic capture, STT, turn handler, and TTS."""

    def __init__(
        self,
        client: Any,
        *,
        detector: Any,
        capture: Any,
        transcriber: Any,
        speaker: Any,
        services: Any = None,
        output_fn: Callable[[str], None] | None = None,
        error_fn: Callable[[str], None] | None = None,
        history: list[Message] | None = None,
    ) -> None:
        self.client = client
        self.detector = detector
        self.capture = capture
        self.transcriber = transcriber
        self.speaker = speaker
        self.services = services
        self.output_fn = print if output_fn is None else output_fn
        self.error_fn = _default_error if error_fn is None else error_fn
        self.history: list[Message] = [] if history is None else history

    def wait_for_wake_word(self) -> None:
        while True:
            chunk = self.capture.read_chunk()
            if self.detector.is_wake(chunk):
                reset = getattr(self.detector, "reset", None)
                if callable(reset):
                    reset()
                return

    def reload_wake_word(
        self,
        wake_phrase: str | None = None,
        *,
        threshold: float | None = None,
    ) -> None:
        """Swap the detector model/threshold without replacing the loop."""
        reload_fn = getattr(self.detector, "reload", None)
        if callable(reload_fn):
            try:
                reload_fn(wake_phrase, threshold=threshold)
                return
            except TypeError:
                reload_fn()
                return
        if wake_phrase is not None:
            self.detector.wake_phrase = wake_phrase
        if threshold is not None:
            self.detector.threshold = float(threshold)

    def _handle_transcript(self, text: str) -> bool:
        """Run one voice turn. Return False when the loop should exit."""
        command = text.lower()
        if command in EXIT_COMMANDS:
            self.output_fn("Voice loop stopped.")
            return False
        self.output_fn(f"You (voice): {text}")
        enable_thinking = should_enable_thinking(text)
        if enable_thinking:
            self.output_fn("[auto-think]")
        try:
            result = run_turn(
                self.client,
                self.history,
                text,
                services=self.services,
                enable_thinking=enable_thinking,
                on_tool=self.output_fn,
            )
        except ShrewdyError as exc:
            self.error_fn(f"Error: {exc}")
            return True
        self.output_fn(f"Shrewdy: {result.reply}")
        self.speaker.speak(result.reply)
        self.history.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": result.reply},
            ]
        )
        return not result.offline

    def run(self) -> int:
        wake_phrase = getattr(self.detector, "wake_phrase", "wake word")
        self.output_fn(
            f"Voice ready. Say '{wake_phrase}' to wake Shrewdy and 'exit' to quit."
        )
        try:
            while True:
                try:
                    self.wait_for_wake_word()
                except (EOFError, KeyboardInterrupt):
                    return 0
                self.output_fn("[listening...]")
                try:
                    pcm = self.capture.record_utterance()
                except (EOFError, KeyboardInterrupt):
                    return 0
                if pcm is None or len(pcm) == 0:
                    self.output_fn("[voice] No speech detected.")
                    continue
                transcript = self.transcriber.transcribe(pcm, sample_rate=SAMPLE_RATE)
                text = (transcript or "").strip()
                if not text:
                    self.output_fn("[voice] I didn't catch that.")
                    continue
                if not self._handle_transcript(text):
                    return 0
        except VoiceError as exc:
            self.error_fn(f"Error: {exc}")
            return 1
        finally:
            self._close_capture()

    def _close_capture(self) -> None:
        close = getattr(self.capture, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


class UnifiedVoiceLoop(VoiceLoop):
    """Single-window text + hands-free voice loop sharing one conversation.

    The wake-word listener runs in a background daemon thread while the main
    thread owns the standard ``You:`` stdin prompt. A lock serializes turns and
    terminal output so text and voice input never interleave or race on history.
    Replies are spoken via TTS only when the turn originated from voice.
    """

    def __init__(
        self,
        client: Any,
        *,
        detector: Any,
        capture: Any,
        transcriber: Any,
        speaker: Any,
        services: Any = None,
        output_fn: Callable[[str], None] | None = None,
        error_fn: Callable[[str], None] | None = None,
        history: list[Message] | None = None,
        input_fn: Callable[[str], str] | None = None,
        thread_factory: Callable[..., Any] | None = None,
        stop_event: Any = None,
        lock: Any = None,
        chime_fn: Callable[[], None] | None = None,
        stream_fn: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(
            client,
            detector=detector,
            capture=capture,
            transcriber=transcriber,
            speaker=speaker,
            services=services,
            output_fn=output_fn,
            error_fn=error_fn,
            history=history,
        )
        self.input_fn = input if input_fn is None else input_fn
        self.thread_factory = (
            _default_thread_factory if thread_factory is None else thread_factory
        )
        self.stop_event = threading.Event() if stop_event is None else stop_event
        self.lock = threading.Lock() if lock is None else lock
        self.chime_fn = play_chime if chime_fn is None else chime_fn
        self.stream_fn = (
            _print_stream_chunk if stream_fn is None else stream_fn
        )
        self.thinking_mode = False
        self._listener_thread: Any = None

    def start_listener(self) -> None:
        """Open the microphone and start only the background wake-word listener."""
        clear = getattr(self.stop_event, "clear", None)
        if callable(clear):
            clear()
        try:
            open_fn = getattr(self.capture, "open", None)
            if callable(open_fn):
                open_fn()
        except VoiceError:
            self._close_capture()
            raise
        except Exception as exc:
            self._close_capture()
            raise VoiceError(f"Could not start voice listener: {exc}") from exc
        try:
            thread = self.thread_factory(target=self._wake_loop, daemon=True)
            thread.start()
        except VoiceError:
            self._close_capture()
            raise
        except Exception as exc:
            self._close_capture()
            raise VoiceError(f"Could not start voice listener: {exc}") from exc
        self._listener_thread = thread

    def stop_listener(self, *, timeout: float = 1.0) -> None:
        """Stop the background wake-word listener and release the microphone."""
        self.stop_event.set()
        self._close_capture()
        thread = self._listener_thread
        self._listener_thread = None
        if thread is None or thread is threading.current_thread():
            return
        join = getattr(thread, "join", None)
        if callable(join):
            try:
                join(timeout=timeout)
            except (RuntimeError, TypeError):
                pass

    def _execute_turn_locked(
        self,
        text: str,
        *,
        enable_thinking: bool,
        speak_sentences: bool = False,
    ) -> Any:
        """Run one turn while the caller holds ``self.lock``."""
        printed_prefix = False
        streamed_any = False
        sentence_buffer = ""
        speech_error: VoiceError | None = None

        def speak_sentence(sentence: str) -> None:
            nonlocal speech_error
            if not speak_sentences or speech_error is not None:
                return
            cleaned_sentence = strip_markdown(sentence).strip()
            if not cleaned_sentence:
                return
            try:
                self.speaker.speak(cleaned_sentence)
            except VoiceError as exc:
                speech_error = exc

        def on_token(chunk: str) -> None:
            nonlocal printed_prefix, streamed_any, sentence_buffer
            if not isinstance(chunk, str):
                return
            streamed_any = True
            cleaned = strip_markdown(chunk)
            if cleaned:
                if not printed_prefix:
                    self.stream_fn("Shrewdy: ")
                    printed_prefix = True
                self.stream_fn(cleaned)
            if speak_sentences:
                sentence_buffer += chunk
                sentences, sentence_buffer = _extract_sentences(sentence_buffer)
                for sentence in sentences:
                    speak_sentence(sentence)

        try:
            result = run_turn(
                self.client,
                self.history,
                text,
                services=self.services,
                enable_thinking=enable_thinking,
                on_token=on_token,
                on_tool=self.output_fn,
            )
        except ShrewdyError as exc:
            if printed_prefix:
                self.stream_fn("\n")
            self.error_fn(f"Error: {exc}")
            return None

        if speak_sentences:
            if streamed_any:
                if sentence_buffer:
                    speak_sentence(sentence_buffer)
                    sentence_buffer = ""
            else:
                speak_sentence(result.reply)
        reply = strip_markdown(result.reply)
        if printed_prefix:
            self.stream_fn("\n")
        else:
            self.output_fn(f"Shrewdy: {reply}")
        self.history.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": reply},
            ]
        )
        if speech_error is not None:
            raise speech_error
        return result

    def _handle_voice_transcript(self, text: str) -> bool:
        """Handle a transcript from the wake-word thread; speak only voice replies."""
        command = text.lower()
        if command in EXIT_COMMANDS:
            with self.lock:
                self.output_fn("Voice loop stopped.")
            self.stop_event.set()
            return False
        with self.lock:
            self.output_fn(f"You (voice): {text}")
            enable_thinking = self.thinking_mode
            if not enable_thinking:
                enable_thinking = should_enable_thinking(text)
                if enable_thinking:
                    self.output_fn("[auto-think]")
            try:
                result = self._execute_turn_locked(
                    text,
                    enable_thinking=enable_thinking,
                    speak_sentences=True,
                )
            except VoiceError as exc:
                self.error_fn(f"Error: {exc}")
                return False
        if result is None:
            return True
        if result.offline:
            self.stop_event.set()
            return False
        return True

    def _wake_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.wait_for_wake_word()
            except (EOFError, KeyboardInterrupt):
                return
            except VoiceError as exc:
                if not self.stop_event.is_set():
                    with self.lock:
                        self.error_fn(f"Error: {exc}")
                return
            if self.stop_event.is_set():
                return
            self.chime_fn()
            with self.lock:
                self.output_fn("[listening...]")
            try:
                pcm = self.capture.record_utterance()
            except (EOFError, KeyboardInterrupt):
                return
            except VoiceError as exc:
                if not self.stop_event.is_set():
                    with self.lock:
                        self.error_fn(f"Error: {exc}")
                return
            if self.stop_event.is_set():
                return
            if pcm is None or len(pcm) == 0:
                with self.lock:
                    self.output_fn("[voice] No speech detected.")
                continue
            try:
                transcript = self.transcriber.transcribe(pcm, sample_rate=SAMPLE_RATE)
            except VoiceError as exc:
                if not self.stop_event.is_set():
                    with self.lock:
                        self.error_fn(f"Error: {exc}")
                return
            text = (transcript or "").strip()
            if not text:
                with self.lock:
                    self.output_fn("[voice] I didn't catch that.")
                continue
            if not self._handle_voice_transcript(text):
                return

    def _prepare_text_turn(self, text: str) -> tuple[str, bool] | None:
        """Apply /clear and /think handling for a typed turn (caller holds lock)."""
        command = text.lower()
        if command in CLEAR_COMMANDS:
            self.history.clear()
            self.output_fn("Conversation cleared.")
            return None
        if command == "/think":
            self.thinking_mode = not self.thinking_mode
            self.output_fn(f"Thinking mode: {'ON' if self.thinking_mode else 'OFF'}")
            return None
        enable_thinking = self.thinking_mode
        auto_thinking = False
        user_message = text
        if (
            command.startswith("/think")
            and len(text) > len("/think")
            and text[len("/think")].isspace()
        ):
            user_message = text[len("/think") :].strip()
            enable_thinking = True
        elif not self.thinking_mode:
            enable_thinking = should_enable_thinking(user_message)
            auto_thinking = enable_thinking
        if auto_thinking:
            self.output_fn("[auto-think]")
        return user_message, enable_thinking

    def _text_loop(self) -> int:
        while not self.stop_event.is_set():
            try:
                raw = self.input_fn("You: ")
            except (EOFError, KeyboardInterrupt):
                with self.lock:
                    self.output_fn("")
                return 0
            if self.stop_event.is_set():
                return 0
            text = raw.strip() if isinstance(raw, str) else ""
            if not text:
                continue
            command = text.lower()
            if command in EXIT_COMMANDS:
                return 0
            with self.lock:
                prepared = self._prepare_text_turn(text)
                if prepared is None:
                    continue
                user_message, enable_thinking = prepared
                result = self._execute_turn_locked(
                    user_message, enable_thinking=enable_thinking
                )
            if result is not None and result.offline:
                return 0
        return 0

    def run(self) -> int:
        wake_phrase = getattr(self.detector, "wake_phrase", "wake word")
        with self.lock:
            self.output_fn(
                f"Voice ready. Type a message or say '{wake_phrase}' to talk; "
                "type 'exit' to quit, '/clear' to reset the conversation, "
                "'/think' to toggle thinking mode."
            )
        try:
            self.start_listener()
        except VoiceError as exc:
            with self.lock:
                self.error_fn(f"Error: {exc}")
            self._close_capture()
            return 1
        try:
            return self._text_loop()
        except VoiceError as exc:
            with self.lock:
                self.error_fn(f"Error: {exc}")
            return 1
        finally:
            self.stop_listener()


def create_voice_loop(
    client: Any,
    *,
    services: Any = None,
    settings: Any = None,
    wake_word: str | None = None,
    wake_threshold: float | None = None,
    stt_model: str | None = None,
    piper_voice_path: str | None = None,
    history: list[Message] | None = None,
    output_fn: Callable[[str], None] | None = None,
    error_fn: Callable[[str], None] | None = None,
    input_fn: Callable[[str], str] | None = None,
    thread_factory: Callable[..., Any] | None = None,
    stop_event: Any = None,
    lock: Any = None,
    chime_fn: Callable[[], None] | None = None,
    stream_fn: Callable[[str], None] | None = None,
) -> UnifiedVoiceLoop:
    settings_store = settings
    if settings_store is None:
        settings_store = getattr(services, "settings", None)
    if wake_word is None:
        model_getter = getattr(settings_store, "wake_word_model", None)
        if settings_store is not None and callable(model_getter):
            wake_word = model_getter()
        elif settings_store is not None and hasattr(settings_store, "get_setting"):
            wake_word = settings_store.get_setting("wake_word_model", get_wake_word())
        else:
            wake_word = get_wake_word()
    if wake_threshold is None:
        threshold_getter = getattr(settings_store, "wake_word_threshold", None)
        if settings_store is not None and callable(threshold_getter):
            wake_threshold = threshold_getter()
        elif settings_store is not None and hasattr(settings_store, "get_setting"):
            raw = settings_store.get_setting(
                "wake_word_threshold", str(get_wake_threshold())
            )
            try:
                wake_threshold = float(raw)
            except (TypeError, ValueError):
                wake_threshold = get_wake_threshold()
        else:
            wake_threshold = get_wake_threshold()
    detector = WakeWordDetector(
        wake_word or get_wake_word(),
        threshold=wake_threshold,
    )
    capture = AudioCapture()
    transcriber = WhisperTranscriber(stt_model or get_stt_model())
    speaker = PiperSpeaker(piper_voice_path or get_piper_voice_path())
    return UnifiedVoiceLoop(
        client,
        detector=detector,
        capture=capture,
        transcriber=transcriber,
        speaker=speaker,
        services=services,
        history=history,
        output_fn=output_fn,
        error_fn=error_fn,
        input_fn=input_fn,
        thread_factory=thread_factory,
        stop_event=stop_event,
        lock=lock,
        chime_fn=chime_fn,
        stream_fn=stream_fn,
    )


def run_voice_cli(
    client: Any,
    *,
    services: Any = None,
    settings: Any = None,
    wake_word: str | None = None,
    wake_threshold: float | None = None,
    stt_model: str | None = None,
    piper_voice_path: str | None = None,
    history: list[Message] | None = None,
    output_fn: Callable[[str], None] | None = None,
    error_fn: Callable[[str], None] | None = None,
    input_fn: Callable[[str], str] | None = None,
    thread_factory: Callable[..., Any] | None = None,
    stop_event: Any = None,
    lock: Any = None,
    chime_fn: Callable[[], None] | None = None,
    stream_fn: Callable[[str], None] | None = None,
) -> int:
    """Default entry point used by `python -m shrewdy --voice`."""
    try:
        loop = create_voice_loop(
            client,
            services=services,
            settings=settings,
            wake_word=wake_word,
            wake_threshold=wake_threshold,
            stt_model=stt_model,
            piper_voice_path=piper_voice_path,
            history=history,
            output_fn=output_fn,
            error_fn=error_fn,
            input_fn=input_fn,
            thread_factory=thread_factory,
            stop_event=stop_event,
            lock=lock,
            chime_fn=chime_fn,
            stream_fn=stream_fn,
        )
        return loop.run()
    except VoiceError as exc:
        error = _default_error if error_fn is None else error_fn
        error(f"Error: {exc}")
        return 1
