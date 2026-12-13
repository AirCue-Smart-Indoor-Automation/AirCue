"""Offline speech engines for the device. No network is used by either adapter.

VoskSTT   - speech to text with a downloaded Vosk model (English and Hindi models exist).
PiperTTS  - text to speech with a downloaded Piper voice model.

Both import their engine lazily so the rest of the assistant works without them installed.
They need model files placed on the device; neither has been run against real models yet.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from aircue.assistant.persona import Persona


class VoskSTT:
    """Transcribes 16-bit mono PCM audio. Pass the Vosk model directory for the language you use."""

    def __init__(self, model_dir: str | Path, sample_rate: int = 16000) -> None:
        self.model_dir = str(model_dir)
        self.sample_rate = sample_rate
        self._model = None

    def transcribe(self, audio: bytes) -> str:
        from vosk import KaldiRecognizer, Model  # type: ignore[import-not-found]

        if self._model is None:
            self._model = Model(self.model_dir)
        rec = KaldiRecognizer(self._model, self.sample_rate)
        rec.AcceptWaveform(audio)
        return str(json.loads(rec.FinalResult()).get("text", ""))


class PiperTTS:
    """Synthesises WAV bytes with the Piper command-line tool. Voice per language comes from `models`."""

    def __init__(self, models: dict[str, str | Path], binary: str = "piper") -> None:
        self.models = {k: str(v) for k, v in models.items()}
        self.binary = binary

    def synthesize(self, text: str, persona: Persona, lang: str) -> bytes:
        model = self.models.get(lang) or next(iter(self.models.values()), None)
        if model is None:
            raise ValueError("no Piper voice model configured")
        length_scale = 1.0 / persona.speaking_rate  # Piper: larger length_scale = slower speech
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "reply.wav"
            subprocess.run(
                [self.binary, "--model", model, "--length_scale", f"{length_scale:.2f}", "--output_file", str(out)],
                input=text.encode("utf-8"),
                check=True,
                capture_output=True,
                timeout=30,
            )
            return out.read_bytes()
