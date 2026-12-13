"""Bluetooth Low Energy link between the phone app and the device.

The device is a GATT peripheral with one service and two characteristics:
  RX  (phone -> device)  write without response   carries request chunks
  TX  (device -> phone)  notify                   carries reply chunks

Messages are UTF-8 JSON, split into chunks that fit the negotiated ATT MTU. Each chunk starts with a
2-byte big-endian header: bit 15 = last chunk, bits 0-14 = chunk index. The phone app must use the
same framing; see docs/ASSISTANT.md. Pairing and encryption are done by the Bluetooth stack
(LE Secure Connections); the PIN in `auth` is an extra application-level check.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from aircue.assistant.service import AssistantService

SERVICE_UUID = "6e0a1c00-5a1e-4c0d-9b7e-a17c0e000001"
RX_CHAR_UUID = "6e0a1c01-5a1e-4c0d-9b7e-a17c0e000001"
TX_CHAR_UUID = "6e0a1c02-5a1e-4c0d-9b7e-a17c0e000001"

HEADER_BYTES = 2
ATT_OVERHEAD = 3
LAST_FLAG = 0x8000
MAX_MESSAGE_BYTES = 64 * 1024
MIN_MTU = 23  # BLE default; the app should request more (up to 247-512) after connecting


class ProtocolError(ValueError):
    pass


def chunk_message(data: bytes, mtu: int = MIN_MTU) -> list[bytes]:
    size = mtu - ATT_OVERHEAD - HEADER_BYTES
    if size < 1:
        raise ValueError("mtu too small")
    if len(data) > MAX_MESSAGE_BYTES:
        raise ProtocolError("message too large")
    pieces = [data[i : i + size] for i in range(0, len(data), size)] or [b""]
    out = []
    for index, piece in enumerate(pieces):
        header = index | (LAST_FLAG if index == len(pieces) - 1 else 0)
        out.append(header.to_bytes(HEADER_BYTES, "big") + piece)
    return out


class Reassembler:
    def __init__(self) -> None:
        self._parts: list[bytes] = []
        self._size = 0

    def reset(self) -> None:
        self._parts, self._size = [], 0

    def feed(self, chunk: bytes) -> bytes | None:
        """Add one chunk. Returns the full message when the last chunk arrives, otherwise None."""
        if len(chunk) < HEADER_BYTES:
            self.reset()
            raise ProtocolError("chunk too short")
        header = int.from_bytes(chunk[:HEADER_BYTES], "big")
        index, last = header & ~LAST_FLAG & 0xFFFF, bool(header & LAST_FLAG)
        if index != len(self._parts):
            self.reset()
            raise ProtocolError("chunk out of order")
        payload = chunk[HEADER_BYTES:]
        self._size += len(payload)
        if self._size > MAX_MESSAGE_BYTES:
            self.reset()
            raise ProtocolError("message too large")
        self._parts.append(payload)
        if not last:
            return None
        message = b"".join(self._parts)
        self.reset()
        return message


class BleSession:
    """One connected phone. Feed it written chunks; it calls `notify` with reply chunks."""

    def __init__(self, service: AssistantService, notify: Callable[[bytes], None], mtu: int = MIN_MTU) -> None:
        self.service = service
        self.notify = notify
        self.mtu = mtu
        self.state = service.new_session()
        self._reassembler = Reassembler()

    def on_write(self, chunk: bytes) -> None:
        try:
            message = self._reassembler.feed(chunk)
        except ProtocolError as exc:
            self._send({"id": None, "ok": False, "error": f"protocol:{exc}"})
            return
        if message is None:
            return
        try:
            request = json.loads(message.decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("request must be an object")
        except (UnicodeDecodeError, ValueError) as exc:
            self._send({"id": None, "ok": False, "error": f"invalid_json:{exc}"})
            return
        self._send(self.service.handle(request, self.state))

    def push_event(self, event: dict[str, Any]) -> None:
        """Unsolicited message to the phone, for example a device state change."""
        self._send({"event": event})

    def _send(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        for chunk in chunk_message(data, self.mtu):
            self.notify(chunk)
