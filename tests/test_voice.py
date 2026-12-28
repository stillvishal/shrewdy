import copy
import json
import sys

import numpy as np
import pytest

import shrewdy.cli as cli
from shrewdy.client import ShrewdyError
from shrewdy.tools.registry import ToolOutcome
from shrewdy.voice import VoiceError
from shrewdy.voice import audio as voice_audio
from shrewdy.voice import loop as voice_loop
from shrewdy.voice.audio import AudioCapture, pcm_rms
from shrewdy.voice.loop import UnifiedVoiceLoop, VoiceLoop, play_chime, run_voice_cli
from shrewdy.voice.stt import WhisperTranscriber
from shrewdy.voice.tts import PiperSpeaker
from shrewdy.voice.wakeword import WakeWordDetector


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def complete(self, messages, *, tools=None, temperature=0.7, enable_thinking=False):
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": tools,
                "temperature": temperature,
                "enable_thinking": enable_thinking,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def assistant(content):
    return {"role": "assistant", "content": content}


def tool_call(name, arguments, call_id="call_1"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


# --- wake word -------------------------------------------------------------


class FakeWakeModel:
    def __init__(self, predictions):
        self.predictions = list(predictions)
        self.chunks = []
        self.reset_calls = 0

    def predict(self, chunk):
        self.chunks.append(chunk)
        prediction = self.predictions.pop(0)
        if isinstance(prediction, Exception):
            raise prediction
        return prediction

    def reset(self):
        self.reset_calls += 1


def test_wakeword_detects_above_threshold_and_scores_below():
    model = FakeWakeModel(
        [
            {"hey_shrewdy": 0.2},
            {"hey_shrewdy": 0.2},
            {"hey_shrewdy": 0.9},
            {"other_model": 0.1, "hey_shrewdy": 0.55},
        ]
    )
    detector = WakeWordDetector("hey_shrewdy", threshold=0.5, model=model)
    chunk = np.zeros(1280, dtype=np.int16)

    assert detector.score(chunk) == pytest.approx(0.2)
    assert detector.is_wake(chunk) is False
    assert detector.is_wake(chunk) is True
    assert detector.is_wake(chunk) is True
    assert len(model.chunks) == 4
    assert model.chunks[0].dtype == np.int16
    assert model.chunks[0].shape == (1280,)

    detector.reset()
    assert model.reset_calls == 1


def test_wakeword_model_factory_receives_configured_phrase():
    received = []
    model = FakeWakeModel([{"hey_shrewdy": 0.8}])

    def factory(phrase):
        received.append(phrase)
        return model

    detector = WakeWordDetector("hey_shrewdy", model_factory=factory)
    assert detector.is_wake(np.zeros(80, dtype=np.int16)) is True
    assert received == ["hey_shrewdy"]


def test_wakeword_missing_dependency_fails_gracefully(monkeypatch):
    monkeypatch.setitem(sys.modules, "openwakeword", None)
    monkeypatch.setitem(sys.modules, "openwakeword.model", None)
    detector = WakeWordDetector("hey_shrewdy")

    with pytest.raises(VoiceError, match="openwakeword"):
        detector.is_wake(np.zeros(1280, dtype=np.int16))


def test_wakeword_prediction_errors_become_voice_error():
    model = FakeWakeModel([RuntimeError("bad frame")])
    detector = WakeWordDetector("hey_shrewdy", model=model)

    with pytest.raises(VoiceError, match="Wake-word prediction failed"):
        detector.score(np.zeros(1280, dtype=np.int16))


def test_wakeword_validates_threshold():
    with pytest.raises(ValueError):
        WakeWordDetector("hey_shrewdy", threshold=0)


# --- audio capture ---------------------------------------------------------


class FakeInputStream:
    def __init__(self, blocks, *, fail_on_start=False):
        self.blocks = list(blocks)
        self.fail_on_start = fail_on_start
        self.started = False
        self.stopped = False
        self.closed = False
        self.kwargs = None

    def start(self):
        if self.fail_on_start:
            raise RuntimeError("no audio device")
        self.started = True

    def read(self, frames):
        if self.blocks:
            block = self.blocks.pop(0)
        else:
            block = np.zeros(frames, dtype=np.int16)
        return (np.asarray(block, dtype=np.int16).reshape(-1, 1), False)

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def test_audio_capture_records_until_silence_and_trims():
    speech_a = np.full(160, 1000, dtype=np.int16)
    speech_b = np.full(160, 1500, dtype=np.int16)
    silence = np.zeros(160, dtype=np.int16)
    stream = FakeInputStream([silence, speech_a, speech_b, silence, silence, silence])
    capture = AudioCapture(
        sample_rate=16000,
        block_samples=160,
        silence_threshold=0.01,
        silence_seconds=0.03,
        stream_factory=lambda **kwargs: stream,
    )

    pcm = capture.record_utterance()

    assert stream.started is True
    assert pcm.dtype == np.int16
    assert pcm.tolist() == speech_a.tolist() + speech_b.tolist()
    capture.close()
    assert stream.stopped is True
    assert stream.closed is True


def test_audio_capture_returns_empty_when_no_speech_starts():
    stream = FakeInputStream([np.zeros(160, dtype=np.int16) for _ in range(4)])
    capture = AudioCapture(
        sample_rate=16000,
        block_samples=160,
        start_timeout_seconds=0.03,
        stream_factory=lambda **kwargs: stream,
    )

    pcm = capture.record_utterance()

    assert pcm.size == 0


def test_audio_capture_missing_sounddevice_fails_gracefully(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    capture = AudioCapture()

    with pytest.raises(VoiceError, match="sounddevice|audio"):
        capture.read_chunk()


def test_audio_capture_hardware_open_error_wrapped():
    stream = FakeInputStream([], fail_on_start=True)
    capture = AudioCapture(stream_factory=lambda **kwargs: stream)

    with pytest.raises(VoiceError, match="Could not start microphone"):
        capture.open()


def test_pcm_rms_normalizes_int16_scale():
    assert pcm_rms(np.zeros(10, dtype=np.int16)) == 0.0
    assert pcm_rms(np.full(10, 32767, dtype=np.int16)) == pytest.approx(1.0, rel=1e-3)


# --- speech to text --------------------------------------------------------


class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeWhisperModel:
    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return (iter([FakeSegment(text) for text in self.segments]), object())


def test_whisper_transcriber_uses_cpu_int8_and_vad():
    factory_calls = []
    model = FakeWhisperModel([" Hello there. ", " ", "How are you?"])

    def factory(model_size, **kwargs):
        factory_calls.append((model_size, kwargs))
        return model

    transcriber = WhisperTranscriber("small.en", model_factory=factory)
    pcm = (np.ones(1600, dtype=np.int16) * 16384).astype(np.int16)
    text = transcriber.transcribe(pcm)

    assert factory_calls == [
        ("small.en", {"device": "cpu", "compute_type": "int8"})
    ]
    assert text == "Hello there. How are you?"
    audio_arg, kwargs = model.calls[0]
    assert audio_arg.dtype == np.float32
    assert audio_arg.max() == pytest.approx(0.5, abs=1e-4)
    assert kwargs["vad_filter"] is True
    assert kwargs["language"] == "en"


def test_whisper_transcriber_empty_audio_skips_model():
    model = FakeWhisperModel(["should not run"])
    transcriber = WhisperTranscriber(model=model)

    assert transcriber.transcribe(np.zeros(0, dtype=np.int16)) == ""
    assert model.calls == []


def test_whisper_transcriber_missing_dependency_fails_gracefully(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    transcriber = WhisperTranscriber()

    with pytest.raises(VoiceError, match="faster-whisper"):
        transcriber.transcribe(np.ones(160, dtype=np.int16))


# --- text to speech --------------------------------------------------------


class FakePiperChunk:
    def __init__(self, samples):
        self.audio_int16_bytes = np.asarray(samples, dtype=np.int16).tobytes()


class FakePiperVoice:
    def __init__(self, chunks):
        self.chunks = chunks
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        return iter(self.chunks)


class FakeOutputStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.writes = []
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self):
        self.started = True

    def write(self, pcm):
        self.writes.append(np.asarray(pcm).copy())

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def make_voice_files(tmp_path, sample_rate=22050):
    onnx = tmp_path / "en_US-test-medium.onnx"
    onnx.write_bytes(b"fake")
    (tmp_path / "en_US-test-medium.onnx.json").write_text(
        json.dumps({"audio": {"sample_rate": sample_rate}}), encoding="utf-8"
    )
    return onnx


def test_piper_speaker_strips_markdown_before_synthesis_and_streams_pcm(tmp_path):
    voice_path = make_voice_files(tmp_path, sample_rate=22050)
    voice = FakePiperVoice(
        [
            FakePiperChunk([1, 2, 3]),
            np.asarray([4, 5], dtype=np.int16).tobytes(),
        ]
    )
    output = FakeOutputStream()

    def stream_factory(**kwargs):
        output.kwargs = kwargs
        return output

    speaker = PiperSpeaker(
        voice_path,
        voice_factory=lambda path: voice,
        output_stream_factory=stream_factory,
    )

    spoken = speaker.speak("**Hello** *sir*, ready.")

    assert spoken == "Hello sir, ready."
    assert voice.texts == ["Hello sir, ready."]
    assert "*" not in voice.texts[0]
    assert output.kwargs == {"samplerate": 22050, "channels": 1, "dtype": "int16"}
    assert output.started is True
    assert output.stopped is True
    assert output.closed is True
    written = np.concatenate(output.writes)
    assert written.dtype == np.int16
    assert written.tolist() == [1, 2, 3, 4, 5]


def test_piper_speaker_empty_text_does_not_synthesize(tmp_path):
    voice_path = make_voice_files(tmp_path)
    voice = FakePiperVoice([FakePiperChunk([1])])
    speaker = PiperSpeaker(
        voice_path,
        voice_factory=lambda path: voice,
        output_stream_factory=lambda **kwargs: FakeOutputStream(**kwargs),
    )

    assert speaker.speak("   ") == ""
    assert voice.texts == []


def test_piper_speaker_missing_voice_model_fails_with_hint(tmp_path):
    speaker = PiperSpeaker(tmp_path / "missing.onnx")

    with pytest.raises(VoiceError, match="download_voices"):
        speaker.speak("hello")


def test_piper_speaker_missing_voice_config_fails_gracefully(tmp_path):
    onnx = tmp_path / "voice.onnx"
    onnx.write_bytes(b"fake")
    voice = FakePiperVoice([FakePiperChunk([1])])
    speaker = PiperSpeaker(
        onnx,
        voice_factory=lambda path: voice,
        output_stream_factory=lambda **kwargs: FakeOutputStream(**kwargs),
    )

    with pytest.raises(VoiceError, match="config not found"):
        speaker.speak("hello")


def test_piper_speaker_missing_audio_output_fails_gracefully(tmp_path, monkeypatch):
    voice_path = make_voice_files(tmp_path)
    voice = FakePiperVoice([FakePiperChunk([1])])
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    speaker = PiperSpeaker(voice_path, voice_factory=lambda path: voice)

    with pytest.raises(VoiceError, match="sounddevice|audio"):
        speaker.speak("hello")


def test_piper_speaker_wraps_audio_output_open_error(tmp_path):
    voice_path = make_voice_files(tmp_path)
    voice = FakePiperVoice([FakePiperChunk([1])])

    def broken_stream(**kwargs):
        raise RuntimeError("no speakers")

    speaker = PiperSpeaker(
        voice_path,
        voice_factory=lambda path: voice,
        output_stream_factory=broken_stream,
    )

    with pytest.raises(VoiceError, match="Could not open audio output"):
        speaker.speak("hello")


# --- voice loop ------------------------------------------------------------


class ScriptedDetector:
    wake_phrase = "hey_shrewdy"

    def __init__(self, wakes):
        self.wakes = list(wakes)
        self.resets = 0

    def is_wake(self, chunk):
        return self.wakes.pop(0)

    def reset(self):
        self.resets += 1


class ScriptedCapture:
    def __init__(self, chunks, utterances):
        self.chunks = list(chunks)
        self.utterances = list(utterances)
        self.opened = False
        self.closed = False

    def open(self):
        self.opened = True

    def read_chunk(self):
        if not self.chunks:
            raise EOFError
        return self.chunks.pop(0)

    def record_utterance(self):
        if not self.utterances:
            raise EOFError
        item = self.utterances.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed = True


class FakeStopEvent:
    def __init__(self):
        self._set = False

    def is_set(self):
        return self._set

    def set(self):
        self._set = True


class TrackingLock:
    def __init__(self):
        self.depth = 0

    def __enter__(self):
        self.depth += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.depth -= 1


class InlineDaemonThread:
    """Test double that runs the wake-word target inline on start()."""

    def __init__(self, target, daemon):
        self.target = target
        self.daemon = daemon
        self.started = False

    def start(self):
        self.started = True
        self.target()


class StreamingFakeClient(FakeClient):
    def __init__(self, outcomes, token_chunks=None):
        super().__init__(outcomes)
        self.token_chunks = (
            None
            if token_chunks is None
            else [list(chunks) for chunks in token_chunks]
        )

    def stream_complete(
        self,
        messages,
        *,
        tools=None,
        temperature=0.7,
        enable_thinking=False,
        on_token=None,
    ):
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": tools,
                "temperature": temperature,
                "enable_thinking": enable_thinking,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if self.token_chunks is not None:
            chunks = self.token_chunks.pop(0)
        else:
            content = outcome.get("content")
            chunks = []
            if isinstance(content, str) and content:
                chunks = [
                    (" " if index else "") + word
                    for index, word in enumerate(content.split(" "))
                ]
        if on_token is not None:
            for chunk in chunks:
                on_token(chunk)
        return outcome


class LockAwareClient(FakeClient):
    def __init__(self, outcomes, lock):
        super().__init__(outcomes)
        self.lock = lock
        self.depths = []

    def complete(self, messages, *, tools=None, temperature=0.7, enable_thinking=False):
        self.depths.append(self.lock.depth)
        return super().complete(
            messages,
            tools=tools,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )


class ScriptedTranscriber:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = []

    def transcribe(self, pcm, *, sample_rate=16000):
        self.calls.append((pcm, sample_rate))
        return self.texts.pop(0)


class ScriptedSpeaker:
    def __init__(self):
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)
        return text


def silence_chunk():
    return np.zeros(1280, dtype=np.int16)


def speech_chunk():
    return np.full(1280, 1000, dtype=np.int16)


def test_voice_loop_wake_record_tool_reply_speak_and_exit(monkeypatch):
    executed = []

    def fake_execute(name, arguments):
        executed.append((name, arguments))
        return ToolOutcome(content='{"status": "opened"}', ok=True)

    monkeypatch.setattr(cli, "execute_tool", fake_execute)
    client = FakeClient(
        [
            tool_call("open_folder", {"folder": "downloads"}),
            assistant("**Opened** downloads, sir."),
        ]
    )
    capture = ScriptedCapture(
        [silence_chunk(), speech_chunk(), speech_chunk()],
        [speech_chunk(), speech_chunk()],
    )
    detector = ScriptedDetector([False, True, True])
    transcriber = ScriptedTranscriber(["open downloads please", "exit"])
    speaker = ScriptedSpeaker()
    outputs = []
    errors = []

    loop = VoiceLoop(
        client,
        detector=detector,
        capture=capture,
        transcriber=transcriber,
        speaker=speaker,
        output_fn=outputs.append,
        error_fn=errors.append,
    )
    code = loop.run()

    assert code == 0
    assert errors == []
    assert detector.resets == 2
    assert capture.closed is True
    assert [call[1] for call in transcriber.calls] == [16000, 16000]
    assert executed == [("open_folder", json.dumps({"folder": "downloads"}))]
    assert "[listening...]" in outputs
    assert "[tool: open_folder]" in outputs
    assert "You (voice): open downloads please" in outputs
    assert "Shrewdy: Opened downloads, sir." in outputs
    assert outputs[-1] == "Voice loop stopped."
    assert speaker.spoken == ["Opened downloads, sir."]
    # History stored for follow-up voice turns.
    assert [m["role"] for m in loop.history] == ["user", "assistant"]


def test_voice_loop_handles_empty_transcript_and_no_speech():
    capture = ScriptedCapture(
        [speech_chunk(), speech_chunk()],
        [np.zeros(0, dtype=np.int16), speech_chunk()],
    )
    detector = ScriptedDetector([True, True])
    transcriber = ScriptedTranscriber(["   "])
    speaker = ScriptedSpeaker()
    outputs = []
    errors = []

    loop = VoiceLoop(
        FakeClient([]),
        detector=detector,
        capture=capture,
        transcriber=transcriber,
        speaker=speaker,
        output_fn=outputs.append,
        error_fn=errors.append,
    )
    # Pending chunks exhaust to EOFError after handling the empty transcript.
    assert loop.run() == 0
    assert errors == []
    assert "[voice] No speech detected." in outputs
    assert "[voice] I didn't catch that." in outputs
    assert speaker.spoken == []


def test_voice_loop_reports_model_error_and_continues():
    class FailingThenFakeClient(FakeClient):
        pass

    capture = ScriptedCapture(
        [speech_chunk(), speech_chunk()],
        [speech_chunk(), speech_chunk()],
    )
    detector = ScriptedDetector([True, True])
    transcriber = ScriptedTranscriber(["hello shrewdy", "exit"])
    speaker = ScriptedSpeaker()
    outputs = []
    errors = []
    client = FailingThenFakeClient([ShrewdyError("server down")])

    loop = VoiceLoop(
        client,
        detector=detector,
        capture=capture,
        transcriber=transcriber,
        speaker=speaker,
        output_fn=outputs.append,
        error_fn=errors.append,
    )

    assert loop.run() == 0
    assert errors == ["Error: server down"]
    assert speaker.spoken == []


def test_voice_loop_missing_audio_hardware_fails_gracefully():
    class BrokenCapture:
        def __init__(self):
            self.closed = False

        def read_chunk(self):
            raise VoiceError("Microphone capture requires sounddevice")

        def close(self):
            self.closed = True

    capture = BrokenCapture()
    outputs = []
    errors = []
    loop = VoiceLoop(
        FakeClient([]),
        detector=ScriptedDetector([]),
        capture=capture,
        transcriber=ScriptedTranscriber([]),
        speaker=ScriptedSpeaker(),
        output_fn=outputs.append,
        error_fn=errors.append,
    )

    code = loop.run()

    assert code == 1
    assert errors == ["Error: Microphone capture requires sounddevice"]
    assert capture.closed is True


def test_run_voice_cli_missing_audio_dependency_fails_gracefully(monkeypatch):
    def missing_sounddevice():
        raise VoiceError("Microphone capture requires the optional 'sounddevice' package")

    monkeypatch.setattr(voice_audio, "_load_sounddevice", missing_sounddevice)
    outputs = []
    errors = []

    code = run_voice_cli(
        FakeClient([]),
        output_fn=outputs.append,
        error_fn=errors.append,
    )

    assert code == 1
    assert len(errors) == 1
    assert "sounddevice" in errors[0]
    assert "Voice ready." in outputs[0]


# --- unified text + voice mode ---------------------------------------------


def test_unified_loop_shares_history_speaks_only_voice_and_chimes_before_listening():
    lock = TrackingLock()
    outputs = []
    events = []

    def output_fn(message):
        outputs.append(message)
        events.append(("out", message, lock.depth))

    def chime_fn():
        events.append(("chime", lock.depth))

    client = LockAwareClient(
        [assistant("**It is blue**."), assistant("You asked about blue.")],
        lock,
    )
    capture = ScriptedCapture([speech_chunk()], [speech_chunk()])
    detector = ScriptedDetector([True])
    transcriber = ScriptedTranscriber(["what color is my favorite"])
    speaker = ScriptedSpeaker()
    outputs_errors = []
    inputs = iter(["what did I ask?", "exit"])
    prompts = []

    def input_fn(prompt):
        prompts.append(prompt)
        return next(inputs)

    threads = []

    def thread_factory(*, target, daemon=True):
        thread = InlineDaemonThread(target, daemon)
        threads.append(thread)
        return thread

    loop = UnifiedVoiceLoop(
        client,
        detector=detector,
        capture=capture,
        transcriber=transcriber,
        speaker=speaker,
        output_fn=output_fn,
        error_fn=outputs_errors.append,
        input_fn=input_fn,
        thread_factory=thread_factory,
        stop_event=FakeStopEvent(),
        lock=lock,
        chime_fn=chime_fn,
    )
    code = loop.run()

    assert code == 0
    assert outputs_errors == []
    assert len(threads) == 1
    assert threads[0].daemon is True
    assert threads[0].started is True
    assert capture.opened is True
    assert capture.closed is True
    assert prompts == ["You: ", "You: "]

    # Voice turn reply is spoken; typed turn reply is text-only.
    assert speaker.spoken == ["It is blue."]
    assert "You (voice): what color is my favorite" in outputs
    assert "Shrewdy: It is blue." in outputs
    assert "Shrewdy: You asked about blue." in outputs

    # Typed turn sees the voice turn in shared history.
    second_messages = client.calls[1]["messages"]
    assert [message["role"] for message in second_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert second_messages[1]["content"] == "what color is my favorite"
    assert second_messages[2]["content"] == "It is blue."
    assert second_messages[3]["content"] == "what did I ask?"

    # Chime happens immediately before [listening...].
    assert events[0][0] == "out"
    assert "Voice ready." in events[0][1]
    chime_index = next(i for i, event in enumerate(events) if event[0] == "chime")
    listening_index = next(
        i
        for i, event in enumerate(events)
        if event[0] == "out" and event[1] == "[listening...]"
    )
    assert chime_index + 1 == listening_index

    # Model calls and every stdout print happen while holding the shared lock.
    assert client.depths and all(depth == 1 for depth in client.depths)
    assert all(
        event[2] == 1 for event in events if event[0] == "out"
    )


def test_unified_typed_turn_logs_tools_and_auto_thinks_without_speaking(monkeypatch):
    executed = []

    def fake_execute(name, arguments):
        executed.append((name, arguments))
        return ToolOutcome(content='{"status": "opened"}', ok=True)

    monkeypatch.setattr(cli, "execute_tool", fake_execute)
    client = FakeClient(
        [
            tool_call("open_folder", {"folder": "downloads"}),
            assistant("Downloads is open, sir."),
        ]
    )
    capture = ScriptedCapture([], [])
    speaker = ScriptedSpeaker()
    outputs = []
    inputs = iter(["please explain why this is broken", "exit"])
    loop = UnifiedVoiceLoop(
        client,
        detector=ScriptedDetector([]),
        capture=capture,
        transcriber=ScriptedTranscriber([]),
        speaker=speaker,
        output_fn=outputs.append,
        error_fn=lambda _msg: None,
        input_fn=lambda _prompt: next(inputs),
        thread_factory=lambda *, target, daemon=True: InlineDaemonThread(target, daemon),
        stop_event=FakeStopEvent(),
        lock=TrackingLock(),
        chime_fn=lambda: None,
    )

    code = loop.run()

    assert code == 0
    assert executed == [("open_folder", json.dumps({"folder": "downloads"}))]
    assert "[tool: open_folder]" in outputs
    assert "[auto-think]" in outputs
    assert client.calls[0]["enable_thinking"] is True
    assert "Shrewdy: Downloads is open, sir." in outputs
    assert speaker.spoken == []


def test_unified_typed_clear_and_think_commands_toggle_shared_state():
    client = FakeClient(
        [assistant("First reply."), assistant("Second reply.")]
    )
    outputs = []
    inputs = iter(
        ["first question", "/clear", "/think", "second question", "/think", "exit"]
    )
    loop = UnifiedVoiceLoop(
        client,
        detector=ScriptedDetector([]),
        capture=ScriptedCapture([], []),
        transcriber=ScriptedTranscriber([]),
        speaker=ScriptedSpeaker(),
        output_fn=outputs.append,
        error_fn=lambda _msg: None,
        input_fn=lambda _prompt: next(inputs),
        thread_factory=lambda *, target, daemon=True: InlineDaemonThread(target, daemon),
        stop_event=FakeStopEvent(),
        lock=TrackingLock(),
        chime_fn=lambda: None,
    )

    assert loop.run() == 0
    assert "Conversation cleared." in outputs
    assert "Thinking mode: ON" in outputs
    assert "Thinking mode: OFF" in outputs
    second_messages = client.calls[1]["messages"]
    assert [message["role"] for message in second_messages] == ["system", "user"]
    assert second_messages[1]["content"] == "second question"
    assert client.calls[1]["enable_thinking"] is True


def test_unified_execute_turn_locked_streams_tokens_for_text_and_voice_turns():
    streamed = []
    outputs = []
    speaker = ScriptedSpeaker()
    client = StreamingFakeClient(
        [
            assistant("**Hello** there."),
            assistant("**Spoken** reply."),
        ]
    )
    loop = UnifiedVoiceLoop(
        client,
        detector=ScriptedDetector([]),
        capture=ScriptedCapture([], []),
        transcriber=ScriptedTranscriber([]),
        speaker=speaker,
        output_fn=outputs.append,
        error_fn=lambda _msg: None,
        input_fn=lambda _prompt: "exit",
        thread_factory=lambda *, target, daemon=True: InlineDaemonThread(target, daemon),
        stop_event=FakeStopEvent(),
        lock=TrackingLock(),
        chime_fn=lambda: None,
        stream_fn=streamed.append,
    )

    with loop.lock:
        loop._execute_turn_locked("hi", enable_thinking=False)
        voice_start = len(streamed)
        loop._execute_turn_locked(
            "say something", enable_thinking=False, speak_sentences=True
        )

    assert streamed[:voice_start] == ["Shrewdy: ", "Hello", " there.", "\n"]
    assert streamed[voice_start:] == ["Shrewdy: ", "Spoken", " reply.", "\n"]
    # Streamed turns are not followed by a duplicate full "Shrewdy: ..." block.
    assert outputs == []
    assert [message["content"] for message in loop.history] == [
        "hi",
        "Hello there.",
        "say something",
        "Spoken reply.",
    ]
    assert speaker.spoken == ["Spoken reply."]


def test_unified_voice_turn_speaks_sentences_as_tokens_arrive_and_flushes_tail():
    lock = TrackingLock()
    events = []
    outputs = []
    speaker = ScriptedSpeaker()
    original_speak = speaker.speak

    def record_speak(text):
        events.append(("speak", text, lock.depth))
        return original_speak(text)

    speaker.speak = record_speak

    def stream_fn(chunk):
        events.append(("stream", chunk, lock.depth))

    tokens = [
        "**First**",
        " sentence.",
        " Second",
        " one!",
        " tail",
        " end",
    ]
    client = StreamingFakeClient(
        [assistant("**First** sentence. Second one! tail end")],
        token_chunks=[tokens],
    )
    loop = UnifiedVoiceLoop(
        client,
        detector=ScriptedDetector([]),
        capture=ScriptedCapture([], []),
        transcriber=ScriptedTranscriber([]),
        speaker=speaker,
        output_fn=outputs.append,
        error_fn=lambda _msg: None,
        input_fn=lambda _prompt: "exit",
        thread_factory=lambda *, target, daemon=True: InlineDaemonThread(target, daemon),
        stop_event=FakeStopEvent(),
        lock=lock,
        chime_fn=lambda: None,
        stream_fn=stream_fn,
    )

    assert loop._handle_voice_transcript("talk to me") is True

    assert speaker.spoken == ["First sentence.", "Second one!", "tail end"]
    assert [event[1] for event in events if event[0] == "stream"] == [
        "Shrewdy: ",
        "First",
        " sentence.",
        " Second",
        " one!",
        " tail",
        " end",
        "\n",
    ]
    first_speak_index = next(
        index
        for index, event in enumerate(events)
        if event[0] == "speak" and event[1] == "First sentence."
    )
    second_token_index = next(
        index
        for index, event in enumerate(events)
        if event[0] == "stream" and event[1] == " Second"
    )
    assert first_speak_index < second_token_index
    last_speak_index = next(
        index
        for index, event in enumerate(events)
        if event[0] == "speak" and event[1] == "tail end"
    )
    newline_index = next(
        index
        for index, event in enumerate(events)
        if event[0] == "stream" and event[1] == "\n"
    )
    assert last_speak_index < newline_index
    # Streaming tokens and per-sentence speech all happen while holding the lock.
    assert all(event[2] == 1 for event in events)
    assert "You (voice): talk to me" in outputs
    assert "Shrewdy: **First** sentence. Second one! tail end" not in outputs
    assert loop.history[-1]["content"] == "First sentence. Second one! tail end"


def test_unified_typed_streaming_turn_never_speaks():
    streamed = []
    outputs = []
    speaker = ScriptedSpeaker()
    client = StreamingFakeClient([assistant("Hello there. General Kenobi!")])
    inputs = iter(["hi", "exit"])
    loop = UnifiedVoiceLoop(
        client,
        detector=ScriptedDetector([]),
        capture=ScriptedCapture([], []),
        transcriber=ScriptedTranscriber([]),
        speaker=speaker,
        output_fn=outputs.append,
        error_fn=lambda _msg: None,
        input_fn=lambda _prompt: next(inputs),
        thread_factory=lambda *, target, daemon=True: InlineDaemonThread(target, daemon),
        stop_event=FakeStopEvent(),
        lock=TrackingLock(),
        chime_fn=lambda: None,
        stream_fn=streamed.append,
    )

    assert loop._text_loop() == 0
    assert streamed == [
        "Shrewdy: ",
        "Hello",
        " there.",
        " General",
        " Kenobi!",
        "\n",
    ]
    assert speaker.spoken == []
    assert "Shrewdy: Hello there. General Kenobi!" not in outputs


def test_play_chime_uses_soft_sounddevice_tone_on_windows(monkeypatch):
    played = []
    waits = []
    fallback_calls = []

    class FakeSounddevice:
        @staticmethod
        def query_devices():
            return [
                {"name": "AB13X USB Audio", "max_output_channels": 2},
                {
                    "name": "Microphone (Realtek(R) Audio)",
                    "max_output_channels": 0,
                },
            ]

        @staticmethod
        def play(samples, *, samplerate, device=None):
            played.append((samples, samplerate, device))

        @staticmethod
        def wait():
            waits.append(True)

    class FakeWinsound:
        SND_ALIAS = 0x00010000
        SND_ASYNC = 0x00000001

        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: None)
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)

    play_chime()

    assert fallback_calls == []
    assert len(played) == 1
    samples, samplerate, device = played[0]
    assert samplerate == 48000
    assert device is None
    assert len(samples) == int(48000 * 0.25)
    assert samples.dtype == np.float32
    assert float(np.max(np.abs(samples))) <= 0.5 + 1e-6
    assert float(np.max(np.abs(samples))) > 0.4
    # Fade-in/fade-out envelope means the first and last samples are near zero.
    assert abs(float(samples[0])) < 1e-6
    assert abs(float(samples[-1])) < 1e-3
    assert waits == [True]


def test_play_chime_prefers_realtek_speaker_output_device(monkeypatch):
    played = []
    fallback_calls = []

    class FakeSounddevice:
        @staticmethod
        def query_devices():
            return [
                {"name": "AB13X USB Audio", "max_output_channels": 2},
                {"name": "Microphone (Realtek(R) Audio)", "max_output_channels": 0},
                {"name": "Headphones (Realtek(R) Audio)", "max_output_channels": 2},
                {"name": "speaker (realtek(r) audio)", "max_output_channels": 2},
            ]

        @staticmethod
        def play(samples, *, samplerate, device=None):
            played.append((samplerate, device))

        @staticmethod
        def wait():
            return None

    class FakeWinsound:
        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: None)
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)

    play_chime()

    assert fallback_calls == []
    assert played == [(48000, 3)]


def test_play_chime_uses_first_realtek_output_when_no_speaker_named(monkeypatch):
    played = []

    class FakeSounddevice:
        @staticmethod
        def query_devices():
            return [
                {"name": "USB Audio", "max_output_channels": 2},
                {"name": "Headphones (Realtek(R) Audio)", "max_output_channels": 2},
                {"name": "Line Out (Realtek(R) Audio)", "max_output_channels": 2},
            ]

        @staticmethod
        def play(samples, *, samplerate, device=None):
            played.append(device)

        @staticmethod
        def wait():
            return None

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: None)
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", object())

    play_chime()

    assert played == [1]


def test_play_chime_falls_back_to_winsound_play_sound_when_sounddevice_fails(
    monkeypatch,
):
    fallback_calls = []

    class BrokenSounddevice:
        @staticmethod
        def query_devices():
            return []

        @staticmethod
        def play(samples, *, samplerate, device=None):
            raise RuntimeError("no output device")

        @staticmethod
        def wait():
            raise AssertionError("wait should not run after play fails")

    class FakeWinsound:
        SND_ALIAS = 0x00010000
        SND_ASYNC = 0x00000001

        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: None)
    monkeypatch.setitem(sys.modules, "sounddevice", BrokenSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)

    play_chime()

    assert fallback_calls == [("SystemAsterisk", 0x00010001)]


def test_play_chime_falls_back_when_sounddevice_missing_or_wait_fails(monkeypatch):
    fallback_calls = []

    class FakeWinsound:
        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: None)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)

    monkeypatch.setitem(sys.modules, "sounddevice", None)
    play_chime()

    class FailingWaitSounddevice:
        @staticmethod
        def query_devices():
            return []

        @staticmethod
        def play(samples, *, samplerate, device=None):
            return None

        @staticmethod
        def wait():
            raise OSError("device disconnected")

    monkeypatch.setitem(sys.modules, "sounddevice", FailingWaitSounddevice)
    play_chime()

    assert fallback_calls == [
        ("SystemAsterisk", 0x00010001),
        ("SystemAsterisk", 0x00010001),
    ]


def test_play_chime_is_noop_on_non_windows(monkeypatch):
    sounddevice_calls = []
    fallback_calls = []

    class FakeSounddevice:
        @staticmethod
        def query_devices():
            return [{"name": "Speaker (Realtek(R) Audio)", "max_output_channels": 2}]

        @staticmethod
        def play(samples, *, samplerate, device=None):
            sounddevice_calls.append((samples, samplerate, device))

        @staticmethod
        def wait():
            sounddevice_calls.append("wait")

    class FakeWinsound:
        SND_ALIAS = 0x00010000
        SND_ASYNC = 0x00000001

        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setitem(sys.modules, "sounddevice", FakeSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)
    monkeypatch.setattr(voice_loop, "_is_windows", lambda: False)

    play_chime()

    assert sounddevice_calls == []
    assert fallback_calls == []


def test_play_chime_swallows_all_audio_errors(monkeypatch):
    class BrokenSounddevice:
        @staticmethod
        def query_devices():
            return []

        @staticmethod
        def play(samples, *, samplerate, device=None):
            raise RuntimeError("no output device")

        @staticmethod
        def wait():
            raise RuntimeError("no output device")

    class BrokenWinsound:
        SND_ALIAS = 0x00010000
        SND_ASYNC = 0x00000001

        @staticmethod
        def PlaySound(sound, flags):
            raise RuntimeError("no system sound")

    monkeypatch.setitem(sys.modules, "sounddevice", BrokenSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", BrokenWinsound)
    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: None)

    play_chime()  # must not raise


def test_play_chime_custom_wav_uses_wave_loader_and_realtek_device(
    monkeypatch, tmp_path
):
    wake_file = tmp_path / "wake.wav"
    wake_file.write_bytes(b"RIFF-fake-wav")
    custom_samples = np.array([0.1, 0.2, -0.1], dtype=np.float32)
    loaded_paths = []
    played = []
    waits = []
    fallback_calls = []

    def fake_load_wav(path):
        loaded_paths.append(path)
        return custom_samples, 44100

    class FakeSounddevice:
        @staticmethod
        def query_devices():
            return [
                {"name": "AB13X USB Audio", "max_output_channels": 2},
                {"name": "Speaker (Realtek(R) Audio)", "max_output_channels": 2},
            ]

        @staticmethod
        def play(samples, *, samplerate, device=None):
            played.append((samples, samplerate, device))

        @staticmethod
        def wait():
            waits.append(True)

    class FakeWinsound:
        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: wake_file)
    monkeypatch.setattr(voice_loop, "_load_wav_audio", fake_load_wav)
    monkeypatch.setattr(
        voice_loop,
        "_play_sounddevice_chime",
        lambda: (_ for _ in ()).throw(AssertionError("sine chime should not play")),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)

    play_chime()

    assert loaded_paths == [wake_file]
    assert len(played) == 1
    samples, samplerate, device = played[0]
    np.testing.assert_array_equal(samples, custom_samples)
    assert samplerate == 44100
    assert device == 1
    assert waits == [True]
    assert fallback_calls == []


def test_play_chime_custom_mp3_uses_soundfile_and_realtek_device(
    monkeypatch, tmp_path
):
    wake_file = tmp_path / "wake.mp3"
    wake_file.write_bytes(b"ID3-fake-mp3")
    mp3_samples = np.array([0.05, -0.05, 0.1], dtype=np.float32)
    read_calls = []
    played = []
    fallback_calls = []

    class FakeSoundfile:
        @staticmethod
        def read(path, *, dtype):
            read_calls.append((path, dtype))
            return mp3_samples, 22050

    class FakeSounddevice:
        @staticmethod
        def query_devices():
            return [
                {"name": "AB13X USB Audio", "max_output_channels": 2},
                {"name": "Line In (Realtek(R) Audio)", "max_output_channels": 0},
                {"name": "Speakers (Realtek(R) Audio)", "max_output_channels": 2},
            ]

        @staticmethod
        def play(samples, *, samplerate, device=None):
            played.append((samples, samplerate, device))

        @staticmethod
        def wait():
            return None

    class FakeWinsound:
        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: wake_file)
    monkeypatch.setitem(sys.modules, "soundfile", FakeSoundfile)
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)

    play_chime()

    assert read_calls == [(str(wake_file), "float32")]
    assert len(played) == 1
    samples, samplerate, device = played[0]
    np.testing.assert_array_equal(samples, mp3_samples)
    assert samplerate == 22050
    assert device == 2
    assert fallback_calls == []


def test_play_chime_missing_custom_file_falls_back_to_sine_chime(
    monkeypatch, tmp_path
):
    missing = tmp_path / "missing.wav"
    load_calls = []
    played = []
    fallback_calls = []

    class FakeSounddevice:
        @staticmethod
        def query_devices():
            return []

        @staticmethod
        def play(samples, *, samplerate, device=None):
            played.append((samples, samplerate, device))

        @staticmethod
        def wait():
            return None

    class FakeWinsound:
        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: missing)
    monkeypatch.setattr(
        voice_loop, "_load_wake_sound", lambda path: load_calls.append(path)
    )
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)

    play_chime()

    assert load_calls == []
    assert len(played) == 1
    samples, samplerate, device = played[0]
    assert samplerate == 48000
    assert len(samples) == int(48000 * 0.25)
    assert device is None
    assert fallback_calls == []


def test_play_chime_decode_failure_falls_back_to_sine_chime(
    monkeypatch, tmp_path
):
    wake_file = tmp_path / "broken.wav"
    wake_file.write_bytes(b"not-a-valid-wav")
    played = []
    fallback_calls = []

    def broken_load(path):
        raise ValueError("invalid wav")

    class FakeSounddevice:
        @staticmethod
        def query_devices():
            return []

        @staticmethod
        def play(samples, *, samplerate, device=None):
            played.append((samples, samplerate, device))

        @staticmethod
        def wait():
            return None

    class FakeWinsound:
        @staticmethod
        def PlaySound(sound, flags):
            fallback_calls.append((sound, flags))

    monkeypatch.setattr(voice_loop, "_is_windows", lambda: True)
    monkeypatch.setattr(voice_loop, "get_wake_sound_path", lambda: wake_file)
    monkeypatch.setattr(voice_loop, "_load_wake_sound", broken_load)
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSounddevice)
    monkeypatch.setitem(sys.modules, "winsound", FakeWinsound)

    play_chime()

    assert len(played) == 1
    samples, samplerate, _device = played[0]
    assert samplerate == 48000
    assert len(samples) == int(48000 * 0.25)
    assert fallback_calls == []


def test_load_wav_audio_decodes_pcm16_with_wave_and_numpy(tmp_path):
    import wave

    path = tmp_path / "tone.wav"
    pcm = np.array([[0, 32767], [-32768, 16384]], dtype="<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(pcm.tobytes())

    samples, sample_rate = voice_loop._load_wav_audio(path)

    assert sample_rate == 22050
    assert samples.dtype == np.float32
    assert samples.shape == (2, 2)
    np.testing.assert_allclose(
        samples,
        np.array([[0.0, 32767 / 32768], [-1.0, 0.5]], dtype=np.float32),
        atol=1e-4,
    )


# --- CLI integration -------------------------------------------------------


def test_parse_args_voice_flags_and_env_defaults(monkeypatch):
    monkeypatch.setenv("SHREWDY_WAKE_WORD", "hey_shrewdy")
    monkeypatch.setenv("SHREWDY_WAKE_THRESHOLD", "0.7")
    monkeypatch.setenv("SHREWDY_STT_MODEL", "small.en")
    monkeypatch.setenv("SHREWDY_PIPER_VOICE", "/tmp/voice.onnx")

    args = cli.parse_args(["--voice"])

    assert args.voice is True
    assert args.wake_word == "hey_shrewdy"
    assert args.wake_threshold == 0.7
    assert args.stt_model == "small.en"
    assert args.piper_voice == "/tmp/voice.onnx"


def test_parse_args_voice_defaults_off():
    args = cli.parse_args([])

    assert args.voice is False
    assert args.wake_word == "hey_shrewdy"
    assert args.wake_threshold == 0.5
    assert args.stt_model == "base.en"


def test_main_voice_flag_delegates_to_voice_loop(monkeypatch, tmp_path):
    db_path = tmp_path / "shrewdy.db"
    monkeypatch.setenv("SHREWDY_DB_PATH", str(db_path))
    calls = []

    def fake_run_voice_cli(client, *, services=None, **kwargs):
        calls.append({"client": client, "services": services, "kwargs": kwargs})
        return 0

    import shrewdy.voice.loop as voice_loop

    monkeypatch.setattr(voice_loop, "run_voice_cli", fake_run_voice_cli)

    assert (
        cli.main(
            [
                "--voice",
                "--model",
                "test-model",
                "--wake-word",
                "hey_shrewdy",
                "--wake-threshold",
                "0.6",
                "--stt-model",
                "small.en",
                "--piper-voice",
                str(tmp_path / "voice.onnx"),
            ]
        )
        == 0
    )
    assert len(calls) == 1
    assert calls[0]["services"] is not None
    assert calls[0]["kwargs"] == {
        "wake_word": "hey_shrewdy",
        "wake_threshold": 0.6,
        "stt_model": "small.en",
        "piper_voice_path": str(tmp_path / "voice.onnx"),
    }
    assert db_path.exists()
