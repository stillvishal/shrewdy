"""Opt-in, CPU-only hands-free voice loop for Shrewdy (Phase 5).

All heavy audio dependencies (openwakeword, faster-whisper, piper-tts,
sounddevice) are imported lazily inside the submodules so the text CLI and
the test suite work without audio hardware or voice packages installed.
"""

from .errors import VoiceError

__all__ = ["VoiceError"]
