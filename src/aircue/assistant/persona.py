"""Configurable voice persona. Edited from the AirCue app and stored as JSON."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

LANGUAGES = ("auto", "en", "hi")
TONES = ("calm", "friendly", "formal")


@dataclass
class Persona:
    name: str = "AirCue"
    wake_words: list[str] = field(
        default_factory=lambda: ["hey aircue", "ok aircue", "aircue", "एयरक्यू", "अरे एयरक्यू"]
    )
    require_wake_word: bool = True
    language: str = "auto"  # auto = reply in the language the user spoke
    tone: str = "calm"
    voice_id: str = "default"
    speaking_rate: float = 1.0

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("persona name must not be empty")
        if self.language not in LANGUAGES:
            raise ValueError(f"language must be one of {LANGUAGES}")
        if self.tone not in TONES:
            raise ValueError(f"tone must be one of {TONES}")
        if not 0.5 <= self.speaking_rate <= 1.5:
            raise ValueError("speaking_rate must be between 0.5 and 1.5")
        if not self.wake_words or any(not w.strip() for w in self.wake_words):
            raise ValueError("wake_words must be a non-empty list of non-blank phrases")


def persona_from_dict(data: dict[str, Any]) -> Persona:
    allowed = {f.name for f in fields(Persona)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown persona fields {sorted(unknown)}")
    merged = {**asdict(Persona()), **data}
    merged["wake_words"] = [str(w).strip() for w in merged["wake_words"]]
    persona = Persona(**merged)
    persona.validate()
    return persona


def load_persona(path: str | Path) -> Persona:
    p = Path(path)
    if not p.exists():
        return Persona()
    return persona_from_dict(json.loads(p.read_text(encoding="utf-8")))


def save_persona(persona: Persona, path: str | Path) -> None:
    persona.validate()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(persona), indent=2, ensure_ascii=False), encoding="utf-8")
