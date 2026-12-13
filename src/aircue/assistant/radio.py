"""Radio transports that carry device commands to the classroom appliances.

Production path: the Raspberry Pi writes a text frame to a UART bridge (for example an ESP32) which
keys a 433 MHz transmitter. Development path: SimulatedRadio records frames without any hardware.
The frame layout is configuration, because the real protocol depends on the transmitter hardware.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

DEFAULT_ACTION_CODES: dict[str, str] = {"on": "1", "off": "0", "open": "O", "close": "C", "set": "S"}
DEFAULT_FRAME = "{code}{action}{value:03d}\n"


@dataclass(frozen=True)
class RadioCommand:
    device_id: str
    radio_code: str
    action: str
    value: int | None = None


def render_frame(
    cmd: RadioCommand,
    template: str = DEFAULT_FRAME,
    action_codes: dict[str, str] | None = None,
) -> str:
    codes = action_codes or DEFAULT_ACTION_CODES
    if cmd.action not in codes:
        raise ValueError(f"no radio action code for {cmd.action!r}")
    return template.format(code=cmd.radio_code, action=codes[cmd.action], value=int(cmd.value or 0))


class RadioTransport(ABC):
    @abstractmethod
    def send(self, cmd: RadioCommand) -> str:
        """Send one command and return the exact frame that was written."""


class SimulatedRadio(RadioTransport):
    """Keeps frames in memory. Used for development, tests and the demo."""

    def __init__(self, template: str = DEFAULT_FRAME, action_codes: dict[str, str] | None = None) -> None:
        self.template = template
        self.action_codes = action_codes
        self.frames: list[str] = []

    def send(self, cmd: RadioCommand) -> str:
        frame = render_frame(cmd, self.template, self.action_codes)
        self.frames.append(frame)
        return frame


class SerialRadio(RadioTransport):
    """Writes frames to a serial UART bridge. pyserial is imported only when this is used."""

    def __init__(
        self,
        port: str,
        baud: int = 9600,
        template: str = DEFAULT_FRAME,
        action_codes: dict[str, str] | None = None,
        writer: Callable[[bytes], None] | None = None,
    ) -> None:
        self.port = port
        self.baud = baud
        self.template = template
        self.action_codes = action_codes
        self._writer = writer
        self._serial: Any = None

    def _write(self, data: bytes) -> None:
        if self._writer is not None:
            self._writer(data)
            return
        if self._serial is None:
            import serial  # pyserial

            self._serial = serial.Serial(self.port, self.baud, timeout=1)
        self._serial.write(data)

    def send(self, cmd: RadioCommand) -> str:
        frame = render_frame(cmd, self.template, self.action_codes)
        self._write(frame.encode("ascii"))
        return frame


def build_transport(settings: dict[str, Any]) -> RadioTransport:
    """Create the transport named in the `radio:` section of configs/assistant.yaml."""
    template = settings.get("frame", DEFAULT_FRAME)
    codes = {**DEFAULT_ACTION_CODES, **settings.get("action_codes", {})}
    kind = settings.get("transport", "simulated")
    if kind == "simulated":
        return SimulatedRadio(template, codes)
    if kind == "serial":
        if "port" not in settings:
            raise ValueError("radio.transport=serial needs radio.port")
        return SerialRadio(settings["port"], int(settings.get("baud", 9600)), template, codes)
    raise ValueError(f"unknown radio transport {kind!r}")
