"""Always-on loop: read ESP32 sensor lines, record them, and keep the active comfort goal applied."""
from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime

from aircue.assistant.agent import VoiceAgent
from aircue.assistant.sensors import Reading, SensorError, parse_line


class Runtime:
    def __init__(self, agent: VoiceAgent, tick_seconds: float = 60.0, prune_every: int = 3600) -> None:
        if agent.comfort is None:
            raise ValueError("agent has no comfort controller / sensor store")
        self.agent = agent
        self.store = agent.comfort.store
        self.tick_seconds = tick_seconds
        self.prune_every = prune_every
        self.bad_lines = 0
        self._last_tick = float("-inf")
        self._since_prune = 0

    def on_line(self, line: str, now: datetime | None = None) -> Reading | None:
        """Record one ESP32 line. Bad lines are counted and skipped; they must never stop the loop."""
        line = line.strip()
        if not line:
            return None
        try:
            reading = parse_line(line, now)
        except SensorError:
            self.bad_lines += 1
            return None
        self.store.record(reading)
        self._since_prune += 1
        if self._since_prune >= self.prune_every:
            self.store.prune()
            self._since_prune = 0
        return reading

    def maybe_tick(self, now_monotonic: float | None = None) -> bool:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        if now - self._last_tick < self.tick_seconds:
            return False
        self._last_tick = now
        self.agent.comfort.tick(now)
        return True


def run_serial(port: str, baud: int, runtime: Runtime, should_stop: Callable[[], bool] = lambda: False) -> None:
    """Blocking loop reading lines from the ESP32 over UART. pyserial is imported lazily.
    Not yet run against a real ESP32."""
    import serial  # pyserial

    with serial.Serial(port, baud, timeout=2) as ser:
        while not should_stop():
            raw = ser.readline()
            if raw:
                runtime.on_line(raw.decode("utf-8", errors="replace"))
            runtime.maybe_tick()
