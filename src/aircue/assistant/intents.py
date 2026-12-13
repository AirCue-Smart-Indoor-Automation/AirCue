"""Rule-based command parser for English and Hindi (Devanagari or romanised).

The parser only proposes an intent. The agent resolves the device and the safety guard decides.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DEVICE_WORDS: dict[str, tuple[str, ...]] = {
    "ac": ("ac", "a/c", "air conditioner", "air conditioning", "एसी", "एयर कंडीशनर", "एयरकंडीशनर"),
    "curtain": ("curtain", "curtains", "blind", "blinds", "parda", "pardey", "परदा", "पर्दा", "परदे", "पर्दे"),
    "window": ("window", "windows", "khidki", "khidkiyan", "खिड़की", "खिड़कियां", "खिड़कियाँ", "खिड़कियों"),
    "fan": ("fan", "fans", "pankha", "pankhe", "पंखा", "पंखे"),
    "purifier": ("purifier", "air purifier", "प्यूरीफायर", "प्यूरिफायर"),
    "freshener": ("freshener", "air freshener", "room freshener", "फ्रेशनर", "रूम फ्रेशनर"),
    "sprinkler": ("sprinkler", "sprinklers", "स्प्रिंकलर"),
    "light": ("light", "lights", "lamp", "batti", "बत्ती", "बत्तियां", "लाइट", "लाइटें", "रोशनी"),
}

CLOSE_WORDS = (
    "close", "shut", "band karo", "band kar do", "band kar", "band karen", "band kijiye",
    "bandh karo", "bandh kar do", "shut karo", "बंद करो", "बंद कर दो", "बंद करें", "बंद कीजिए", "बंद कर",
)
OPEN_WORDS = ("open", "kholo", "khol do", "kholen", "khol dijiye", "kholiye", "खोलो", "खोल दो", "खोलें", "खोल दीजिए", "खोल")
OFF_WORDS = ("off", "stop", "band", "bandh", "बंद")
ON_WORDS = ("on", "start", "chalu", "chalu karo", "chalu kar do", "shuru", "shuru karo", "चालू", "चालू करो", "चालू कर दो", "शुरू", "शुरू करो")
STATUS_WORDS = ("status", "state", "kya haal", "kya hal", "kaisa hai", "kaisi hai", "क्या हाल", "स्थिति", "हालत")
YES_WORDS = ("yes", "yeah", "haan", "han", "ha", "ji", "confirm", "theek hai", "हाँ", "हां", "हा", "जी", "ठीक है")
NO_WORDS = ("no", "nope", "nahi", "nahin", "cancel", "mat", "नहीं", "ना", "रहने दो", "मत")
HINDI_MARKERS = (
    "karo", "kar do", "kholo", "khol", "chalu", "khidki", "pankha", "batti", "parda", "kya",
    "hai", "kijiye", "dijiye", "kholen", "bandh", "karen", "haan", "nahi", "ji",
)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[ऀ-ॿ]+")


@dataclass(frozen=True)
class ParsedIntent:
    kind: str  # device_command | status | confirm | cancel | unknown
    device_kind: str | None = None
    action: str | None = None
    value: int | None = None
    language: str = "en"
    raw: str = ""


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_DEVANAGARI_DIGITS).lower()).strip()


def contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word match for ASCII phrases (so 'ac' will not match 'back'); substring for Devanagari."""
    p = phrase.lower()
    if p.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", text) is not None
    return p in text


def _has_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(contains_phrase(text, p) for p in phrases)


def _match_device(text: str) -> str | None:
    for kind, words in DEVICE_WORDS.items():
        if _has_any(text, words):
            return kind
    return None


def _detect_action(text: str) -> str | None:
    if _has_any(text, CLOSE_WORDS):
        return "close"
    if _has_any(text, OPEN_WORDS):
        return "open"
    if _has_any(text, OFF_WORDS):
        return "off"
    if _has_any(text, ON_WORDS):
        return "on"
    return None


def _extract_number(text: str) -> int | None:
    m = _NUMBER_RE.search(text)
    return int(float(m.group())) if m else None


def _detect_language(raw: str, norm: str) -> str:
    if any("ऀ" <= ch <= "ॿ" for ch in raw) or _has_any(norm, HINDI_MARKERS):
        return "hi"
    return "en"


def parse_intent(text: str) -> ParsedIntent:
    norm = normalize(text)
    lang = _detect_language(text, norm)
    device = _match_device(norm)

    if _has_any(norm, STATUS_WORDS):
        return ParsedIntent("status", device, language=lang, raw=text)

    action = _detect_action(norm)
    value = _extract_number(norm)
    tokens = _TOKEN_RE.findall(norm)

    if device is None and action is None and value is None:
        if len(tokens) <= 3 and _has_any(norm, YES_WORDS):
            return ParsedIntent("confirm", language=lang, raw=text)
        if len(tokens) <= 3 and _has_any(norm, NO_WORDS):
            return ParsedIntent("cancel", language=lang, raw=text)
        return ParsedIntent("unknown", language=lang, raw=text)

    if action is None and value is not None:
        action = "set"

    # Map generic words onto what the appliance actually does.
    if device in {"curtain", "window"}:
        if action == "on":
            action = "open"
        elif action == "off":
            action = "close"
    else:
        if action == "open":
            action = "on"
        elif action == "close":
            action = "off"

    return ParsedIntent("device_command", device, action, value, lang, text)
