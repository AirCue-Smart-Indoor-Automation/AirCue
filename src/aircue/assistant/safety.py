"""Deterministic safety guard. Every command passes here, including LLM-proposed ones."""
from __future__ import annotations

from dataclasses import dataclass

from aircue.assistant.devices import DeviceSpec

# CPCB category "Poor" starts at AQI 201, which is level 2 in AirCue's scale.
POOR_AIR_LEVEL = 2


@dataclass(frozen=True)
class SafetyContext:
    outdoor_aqi_level: int = 0
    heat_level: int = 0
    source: str = "voice"  # "voice" or "app"
    confirmed: bool = False


@dataclass(frozen=True)
class Decision:
    allowed: bool
    needs_confirmation: bool = False
    reason: str = ""
    value: int | None = None


def evaluate(spec: DeviceSpec, action: str, value: int | None, ctx: SafetyContext) -> Decision:
    profile = spec.profile
    if action not in profile.actions:
        return Decision(False, reason="unsupported")

    if action == "set":
        if value is None:
            return Decision(False, reason="missing_value")
        if profile.value_range is None:
            return Decision(False, reason="unsupported")
        lo, hi = profile.value_range
        if not lo <= value <= hi:
            return Decision(False, reason="out_of_range", value=value)

    if not profile.voice_allowed and ctx.source == "voice":
        return Decision(False, reason="voice_blocked")

    # Bringing in outdoor air while it is poor works against the whole purpose of the system.
    if spec.kind == "window" and action == "open" and ctx.outdoor_aqi_level >= POOR_AIR_LEVEL:
        return Decision(False, reason="outdoor_air_poor")

    if action in profile.confirm_actions and not ctx.confirmed:
        return Decision(True, needs_confirmation=True, reason="confirm", value=value)

    return Decision(True, value=value)
