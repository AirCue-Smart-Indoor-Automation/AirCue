"""Classroom appliance registry: device kinds, per-device specs and open-loop state."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class KindProfile:
    """What a kind of appliance supports and how risky each action is."""

    kind: str
    name: str
    name_hi: str
    actions: frozenset[str]
    value_range: tuple[int, int] | None = None
    unit: str = ""
    confirm_actions: frozenset[str] = frozenset()
    voice_allowed: bool = True


KIND_PROFILES: dict[str, KindProfile] = {
    p.kind: p
    for p in [
        KindProfile("ac", "AC", "एसी", frozenset({"on", "off", "set"}), (16, 30), "°C"),
        KindProfile("curtain", "Curtain", "परदा", frozenset({"open", "close", "set"}), (0, 100), "%"),
        KindProfile(
            "window",
            "Window",
            "खिड़की",
            frozenset({"open", "close"}),
            confirm_actions=frozenset({"open"}),
        ),
        KindProfile("fan", "Fan", "पंखा", frozenset({"on", "off", "set"}), (1, 5), "speed"),
        KindProfile("purifier", "Air purifier", "एयर प्यूरीफायर", frozenset({"on", "off", "set"}), (1, 3), "speed"),
        KindProfile(
            "freshener",
            "Room freshener",
            "रूम फ्रेशनर",
            frozenset({"on"}),
            confirm_actions=frozenset({"on"}),
        ),
        KindProfile(
            "sprinkler",
            "Fire sprinkler",
            "फायर स्प्रिंकलर",
            frozenset({"on", "off"}),
            confirm_actions=frozenset({"on", "off"}),
            voice_allowed=False,
        ),
        KindProfile("light", "Light", "लाइट", frozenset({"on", "off", "set"}), (0, 100), "%"),
    ]
}


@dataclass(frozen=True)
class DeviceSpec:
    """One physical appliance, reachable through one radio code."""

    device_id: str
    kind: str
    room: str
    radio_code: str

    def __post_init__(self) -> None:
        if self.kind not in KIND_PROFILES:
            raise ValueError(f"unknown device kind {self.kind!r} for {self.device_id!r}")
        if not self.radio_code:
            raise ValueError(f"device {self.device_id!r} has no radio_code")

    @property
    def profile(self) -> KindProfile:
        return KIND_PROFILES[self.kind]

    def label(self, lang: str) -> str:
        return self.profile.name_hi if lang == "hi" else self.profile.name


@dataclass
class DeviceState:
    """Last commanded state. Radio is one-way, so this is what we sent, not confirmed by the device."""

    device_id: str
    power: str = "unknown"
    position: str | None = None
    level: int | None = None
    updated_at: str | None = None


class DeviceRegistry:
    def __init__(self, devices: list[DeviceSpec]) -> None:
        self._devices: dict[str, DeviceSpec] = {}
        codes: set[str] = set()
        for dev in devices:
            if dev.device_id in self._devices:
                raise ValueError(f"duplicate device_id {dev.device_id!r}")
            if dev.radio_code in codes:
                raise ValueError(f"duplicate radio_code {dev.radio_code!r}")
            codes.add(dev.radio_code)
            self._devices[dev.device_id] = dev
        self.state: dict[str, DeviceState] = {d: DeviceState(device_id=d) for d in self._devices}

    def all(self) -> list[DeviceSpec]:
        return list(self._devices.values())

    def get(self, device_id: str) -> DeviceSpec | None:
        return self._devices.get(device_id)

    def by_kind(self, kind: str) -> list[DeviceSpec]:
        return [d for d in self._devices.values() if d.kind == kind]

    def apply(self, device_id: str, action: str, value: int | None = None) -> DeviceState:
        spec = self._devices[device_id]
        st = self.state[device_id]
        if action == "on":
            st.power = "on"
        elif action == "off":
            st.power = "off"
        elif action == "open":
            st.position = "open"
        elif action == "close":
            st.position = "closed"
        elif action == "set" and value is not None:
            st.level = value
            if spec.kind == "curtain":
                st.position = "closed" if value == 0 else "open"
            elif spec.kind in {"ac", "fan", "purifier", "light"}:
                st.power = "on" if value > 0 else "off"
        st.updated_at = datetime.now(UTC).isoformat()
        return st

    def snapshot(self) -> list[dict[str, Any]]:
        out = []
        for dev in self._devices.values():
            st = self.state[dev.device_id]
            out.append(
                {
                    "device_id": dev.device_id,
                    "kind": dev.kind,
                    "room": dev.room,
                    "radio_code": dev.radio_code,
                    "power": st.power,
                    "position": st.position,
                    "level": st.level,
                    "updated_at": st.updated_at,
                }
            )
        return out


_DEVICE_FIELDS = {"device_id", "kind", "room", "radio_code"}


def load_registry(items: list[dict[str, Any]]) -> DeviceRegistry:
    """Build a registry from the `devices:` list in configs/assistant.yaml."""
    specs = []
    for item in items:
        unknown = set(item) - _DEVICE_FIELDS
        if unknown:
            raise ValueError(f"unknown device fields {sorted(unknown)} in {item.get('device_id')!r}")
        specs.append(DeviceSpec(**item))
    return DeviceRegistry(specs)
