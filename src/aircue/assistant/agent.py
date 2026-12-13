"""Voice agent: wake word -> transcript -> parse -> safety guard -> radio -> spoken reply.

Runs fully offline. An optional `fallback` callable (for example a local LLM) may propose an
intent for text the rule parser does not understand; its proposal still goes through the guard.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from aircue.assistant.comfort import parse_goal
from aircue.assistant.devices import KIND_PROFILES, DeviceRegistry, DeviceSpec, KindProfile, load_registry
from aircue.assistant.intents import ParsedIntent, normalize, parse_intent
from aircue.assistant.persona import Persona, load_persona
from aircue.assistant.radio import RadioCommand, RadioTransport, build_transport
from aircue.assistant.safety import SafetyContext, evaluate
from aircue.config import load_yaml

PERSONA_PATH = "configs/assistant_persona.json"
AUDIT_PATH = "results/assistant_audit.jsonl"

ACTIONS = ("on", "off", "open", "close", "set")


class SpeechToText(Protocol):
    def transcribe(self, audio: bytes) -> str: ...


class TextToSpeech(Protocol):
    def synthesize(self, text: str, persona: Persona, lang: str) -> bytes: ...


class TextSTT:
    """Treats the audio bytes as UTF-8 text. For typed input, tests and demos."""

    def transcribe(self, audio: bytes) -> str:
        return audio.decode("utf-8")


class NullTTS:
    def synthesize(self, text: str, persona: Persona, lang: str) -> bytes:
        return b""


@dataclass(frozen=True)
class AgentReply:
    status: str  # done | confirm | blocked | clarify | status | unknown | cancelled | wake | nothing | ignored | error
    text: str
    device_id: str | None = None
    action: str | None = None
    value: int | None = None
    frame: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "text": self.text,
            "device_id": self.device_id,
            "action": self.action,
            "value": self.value,
            "frame": self.frame,
            "reason": self.reason,
        }


@dataclass
class _Pending:
    device_id: str
    action: str
    value: int | None
    source: str
    raw: str


FallbackFn = Callable[[str], dict[str, Any] | None]

_STATE = {
    "en": {"on": "turned on", "off": "turned off", "open": "opened", "close": "closed"},
    "hi": {"on": "चालू कर दिया", "off": "बंद कर दिया", "open": "खोल दिया", "close": "बंद कर दिया"},
}
_VERB = {
    "en": {"on": "turn on", "off": "turn off", "open": "open", "close": "close"},
    "hi": {"on": "चालू करूँ", "off": "बंद करूँ", "open": "खोलूँ", "close": "बंद करूँ"},
}
_BLOCK = {
    "en": {
        "unsupported": "The {name} cannot do that.",
        "missing_value": "What value should I set the {name} to?",
        "out_of_range": "I can set the {name} only between {lo} and {hi}.",
        "voice_blocked": "A fire sprinkler cannot be operated by voice. Please use the AirCue app.",
        "outdoor_air_poor": "Outdoor air is poor right now, so I am keeping the window closed.",
    },
    "hi": {
        "unsupported": "{name} यह काम नहीं कर सकता।",
        "missing_value": "{name} को किस स्तर पर सेट करूँ?",
        "out_of_range": "{name} को सिर्फ़ {lo} से {hi} के बीच सेट कर सकता हूँ।",
        "voice_blocked": "फायर स्प्रिंकलर आवाज़ से नहीं चलाया जा सकता। कृपया AirCue ऐप इस्तेमाल करें।",
        "outdoor_air_poor": "बाहर की हवा अभी खराब है, इसलिए खिड़की बंद रखी जाएगी।",
    },
}
_MSG = {
    "en": {
        "nothing": "There is nothing to confirm.",
        "cancelled": "Okay, cancelled.",
        "unknown": "Sorry, I did not understand. Try: 'turn on the fan', 'close the window', or 'set AC to 24'.",
        "wake": "Yes, I am listening.",
        "which_device": "Which device should I control? I can control: {kinds}.",
        "which_one": "Which {name} do you mean? Options: {ids}.",
        "not_configured": "There is no {name} configured in this classroom.",
        "what_action": "What should I do with the {label}?",
        "radio_error": "I could not reach the radio. Please check the transmitter.",
        "status_none": "No devices are configured.",
    },
    "hi": {
        "nothing": "पुष्टि के लिए कुछ बाकी नहीं है।",
        "cancelled": "ठीक है, रद्द कर दिया।",
        "unknown": "माफ़ कीजिए, समझ नहीं आया। ऐसे कहें: 'पंखा चालू करो', 'खिड़की बंद करो', या 'एसी 24 डिग्री पर करो'।",
        "wake": "जी, बोलिए।",
        "which_device": "कौन सा उपकरण? मैं ये नियंत्रित कर सकता हूँ: {kinds}।",
        "which_one": "कौन सा {name}? विकल्प: {ids}।",
        "not_configured": "इस कक्षा में {name} कॉन्फ़िगर नहीं है।",
        "what_action": "{label} के साथ क्या करूँ?",
        "radio_error": "रेडियो तक संदेश नहीं पहुँचा। कृपया ट्रांसमीटर जाँचें।",
        "status_none": "कोई उपकरण कॉन्फ़िगर नहीं है।",
    },
}


def _value_phrase(profile: KindProfile, value: int | None, lang: str) -> str:
    if value is None:
        return ""
    unit = profile.unit
    if unit == "%":
        return f"{value}%"
    if unit == "°C":
        return f"{value} °C" if lang == "en" else f"{value} डिग्री"
    if unit == "speed":
        return f"speed {value}" if lang == "en" else f"स्पीड {value}"
    return str(value)


class VoiceAgent:
    def __init__(
        self,
        registry: DeviceRegistry,
        transport: RadioTransport,
        persona: Persona | None = None,
        audit_path: str | Path | None = None,
        fallback: FallbackFn | None = None,
    ) -> None:
        self.registry = registry
        self.transport = transport
        self.persona = persona or Persona()
        self.audit_path = Path(audit_path) if audit_path else None
        self.fallback = fallback
        self._outdoor_aqi_level = 0
        self._heat_level = 0
        self._pending: _Pending | None = None
        self.comfort: Any = None  # ComfortController, attached by build_agent when a sensor store exists

    # ---- context from the AirCue pipeline -------------------------------------------------
    def update_outdoor(self, aqi_level: int, heat_level: int = 0) -> None:
        self._outdoor_aqi_level = int(aqi_level)
        self._heat_level = int(heat_level)

    @property
    def outdoor(self) -> dict[str, int]:
        return {"aqi_level": self._outdoor_aqi_level, "heat_level": self._heat_level}

    # ---- entry points ---------------------------------------------------------------------
    def listen(
        self, audio: bytes, stt: SpeechToText, tts: TextToSpeech | None = None
    ) -> tuple[AgentReply, bytes]:
        """Audio in, (reply, spoken audio out). Replies only after the wake word."""
        body = self._strip_wake(stt.transcribe(audio))
        if body is None:
            return AgentReply("ignored", ""), b""
        if not body.strip():
            lang = self._lang("en")
            reply = AgentReply("wake", _MSG[lang]["wake"])
        else:
            reply = self.handle_text(body, source="voice")
        lang = self._lang("hi" if _is_devanagari(reply.text) else "en")
        speech = tts.synthesize(reply.text, self.persona, lang) if (tts and reply.text) else b""
        return reply, speech

    def handle_text(self, text: str, source: str = "voice") -> AgentReply:
        intent = parse_intent(text)
        if intent.kind == "unknown" and self.comfort is not None:
            goal = parse_goal(text)
            if goal is not None:
                self._pending = None
                return self._comfort(goal, self._lang(intent.language))
        if intent.kind == "unknown" and self.fallback is not None:
            intent = self._from_proposal(self.fallback(text), intent)
        lang = self._lang(intent.language)

        if intent.kind == "cancel":
            if self._pending is None:
                return AgentReply("nothing", _MSG[lang]["nothing"])
            self._pending = None
            return AgentReply("cancelled", _MSG[lang]["cancelled"])

        if intent.kind == "confirm":
            if self._pending is None:
                return AgentReply("nothing", _MSG[lang]["nothing"])
            pending, self._pending = self._pending, None
            spec = self.registry.get(pending.device_id)
            assert spec is not None
            return self._execute(spec, pending.action, pending.value, pending.source, True, pending.raw, lang)

        self._pending = None  # a new request replaces any open confirmation
        if intent.kind == "status":
            return self._status(lang)
        if intent.kind == "unknown":
            self._audit(source, text, None, None, None, "unknown")
            return AgentReply("unknown", _MSG[lang]["unknown"])
        return self._device_command(intent, source, text, lang)

    # ---- internals ------------------------------------------------------------------------
    def _lang(self, detected: str) -> str:
        return detected if self.persona.language == "auto" else self.persona.language

    def _from_proposal(self, proposal: dict[str, Any] | None, original: ParsedIntent) -> ParsedIntent:
        """Accept a fallback proposal only if it is structurally valid; the guard still decides."""
        if not proposal:
            return original
        kind, action, value = proposal.get("device_kind"), proposal.get("action"), proposal.get("value")
        if kind not in KIND_PROFILES or action not in ACTIONS:
            return original
        if value is not None and not isinstance(value, int):
            return original
        return ParsedIntent("device_command", kind, action, value, original.language, original.raw)

    def _strip_wake(self, transcript: str) -> str | None:
        if not self.persona.require_wake_word:
            return transcript
        norm = normalize(transcript)
        for wake in sorted(self.persona.wake_words, key=len, reverse=True):
            w = normalize(wake)
            if norm.startswith(w):
                rest = norm[len(w):]
                if rest == "" or rest[0] in " ,.:!-":
                    return rest.strip(" ,.:!-")
        return None

    def run_action(self, device_id: str, action: str, value: int | None = None, source: str = "app") -> AgentReply:
        """Run one action through the safety guard (used by the comfort controller and the app)."""
        spec = self.registry.get(device_id)
        if spec is None:
            return AgentReply("error", f"Unknown device {device_id}.", reason="unknown_device")
        reply = self._execute(spec, action, value, source, False, f"[{source}] {action}", self._lang("en"))
        if reply.status == "confirm" and source == "auto":
            self._pending = None  # automatic actions never leave a "yes" armed
        return reply

    def _comfort(self, goal: str, lang: str) -> AgentReply:
        if goal == "stop":
            self.comfort.clear()
            return AgentReply("comfort", "Okay, back to manual control." if lang == "en" else "ठीक है, अब मैनुअल कंट्रोल।")
        g = self.comfort.set_goal(goal)
        plan, replies = self.comfort.tick()
        head = f"Making the room {g.label}." if lang == "en" else f"कमरा {g.label_hi} बना रहा हूँ।"
        parts = [r.text for r in replies if r.status == "done"] + (plan.notes if plan else [])
        return AgentReply("comfort", " ".join([head, *parts]), reason=goal)

    def _device_command(self, intent: ParsedIntent, source: str, raw: str, lang: str) -> AgentReply:
        if intent.device_kind is None:
            kinds = ", ".join(sorted({d.label(lang) for d in self.registry.all()}))
            return AgentReply("clarify", _MSG[lang]["which_device"].format(kinds=kinds))
        profile = KIND_PROFILES[intent.device_kind]
        candidates = self.registry.by_kind(intent.device_kind)
        name = profile.name_hi if lang == "hi" else profile.name
        if not candidates:
            return AgentReply("clarify", _MSG[lang]["not_configured"].format(name=name))
        if len(candidates) > 1:
            ids = ", ".join(d.device_id for d in candidates)
            return AgentReply("clarify", _MSG[lang]["which_one"].format(name=name, ids=ids))
        spec = candidates[0]
        if intent.action is None:
            return AgentReply("clarify", _MSG[lang]["what_action"].format(label=spec.label(lang)))
        return self._execute(spec, intent.action, intent.value, source, False, raw, lang)

    def _execute(
        self, spec: DeviceSpec, action: str, value: int | None, source: str, confirmed: bool, raw: str, lang: str
    ) -> AgentReply:
        ctx = SafetyContext(self._outdoor_aqi_level, self._heat_level, source, confirmed)
        decision = evaluate(spec, action, value, ctx)
        label = spec.label(lang)

        if not decision.allowed:
            lo, hi = spec.profile.value_range or (0, 0)
            text = _BLOCK[lang][decision.reason].format(name=label, lo=lo, hi=hi)
            self._audit(source, raw, spec.device_id, action, value, "blocked", decision.reason)
            return AgentReply("blocked", text, spec.device_id, action, value, reason=decision.reason)

        if decision.needs_confirmation:
            self._pending = _Pending(spec.device_id, action, value, source, raw)
            self._audit(source, raw, spec.device_id, action, value, "confirm")
            return AgentReply("confirm", self._confirm_text(spec, action, value, lang), spec.device_id, action, value)

        try:
            frame = self.transport.send(RadioCommand(spec.device_id, spec.radio_code, action, value))
        except Exception as exc:  # transmitter unplugged, serial error, ...
            self._audit(source, raw, spec.device_id, action, value, "error", str(exc))
            return AgentReply("error", _MSG[lang]["radio_error"], spec.device_id, action, value, reason="radio")
        self.registry.apply(spec.device_id, action, value)
        self._audit(source, raw, spec.device_id, action, value, "done", frame=frame)
        return AgentReply("done", self._done_text(spec, action, value, lang), spec.device_id, action, value, frame)

    def _done_text(self, spec: DeviceSpec, action: str, value: int | None, lang: str) -> str:
        label = spec.label(lang)
        if action == "set":
            vp = _value_phrase(spec.profile, value, lang)
            state = f"set to {vp}" if lang == "en" else f"{vp} पर सेट कर दिया"
        else:
            state = _STATE[lang][action]
        return f"Done. {label} {state}." if lang == "en" else f"{label} {state}।"

    def _confirm_text(self, spec: DeviceSpec, action: str, value: int | None, lang: str) -> str:
        label = spec.label(lang)
        if action == "set":
            vp = _value_phrase(spec.profile, value, lang)
            verb = f"set to {vp}" if lang == "en" else f"{vp} पर सेट करूँ"
        else:
            verb = _VERB[lang][action]
        if lang == "en":
            return f"Should I {verb} the {label}? Say yes or no."
        return f"क्या मैं {label} {verb}? हाँ या नहीं कहें।"

    def _status(self, lang: str) -> AgentReply:
        specs = self.registry.all()
        if not specs:
            return AgentReply("status", _MSG[lang]["status_none"])
        on, off, opened, closed, lvl, none = (
            ("on", "off", "open", "closed", "level", "no command yet")
            if lang == "en"
            else ("चालू", "बंद", "खुला", "बंद", "स्तर", "अभी कोई आदेश नहीं")
        )
        parts = []
        for spec in specs:
            st = self.registry.state[spec.device_id]
            bits = []
            if st.power in {"on", "off"}:
                bits.append(on if st.power == "on" else off)
            if st.position:
                bits.append(opened if st.position == "open" else closed)
            if st.level is not None:
                bits.append(f"{lvl} {st.level}")
            parts.append(f"{spec.label(lang)}: {', '.join(bits) if bits else none}")
        return AgentReply("status", ". ".join(parts) + ".")

    def _audit(
        self,
        source: str,
        raw: str,
        device_id: str | None,
        action: str | None,
        value: int | None,
        status: str,
        reason: str = "",
        frame: str | None = None,
    ) -> None:
        if self.audit_path is None:
            return
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "source": source,
            "raw": raw,
            "device_id": device_id,
            "action": action,
            "value": value,
            "status": status,
            "reason": reason,
            "frame": frame,
            "outdoor_aqi_level": self._outdoor_aqi_level,
        }
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _is_devanagari(text: str) -> bool:
    return any("ऀ" <= ch <= "ॿ" for ch in text)


def build_agent(
    config_path: str | Path = "configs/assistant.yaml",
    persona_path: str | Path = PERSONA_PATH,
    audit_path: str | Path | None = AUDIT_PATH,
    transport: RadioTransport | None = None,
    fallback: FallbackFn | None = None,
    sensors_db: str | Path | None = None,
) -> VoiceAgent:
    from aircue.assistant.comfort import ComfortController
    from aircue.assistant.sensors import DEFAULT_DB, SensorStore

    data = load_yaml(config_path)
    registry = load_registry(data.get("devices", []))
    radio = transport or build_transport(data.get("radio", {}))
    agent = VoiceAgent(registry, radio, load_persona(persona_path), audit_path, fallback)
    db = sensors_db or data.get("sensors", {}).get("db", DEFAULT_DB)
    agent.comfort = ComfortController(agent, SensorStore(db))
    return agent
