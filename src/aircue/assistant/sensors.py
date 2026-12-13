"""Indoor sensor history (DHT11 temperature/humidity, MQ135 gas) stored in local SQLite.

The ESP32 reads the sensors and sends one JSON line per sample, for example
`{"t": 27.1, "h": 55, "gas": 812}` (gas = raw 12-bit ADC value). Everything stays on the device.

Caveats that matter for the numbers:
- DHT11 is coarse: temperature +/-2 C (whole degrees), humidity +/-5 %RH. Trends are more reliable than single values.
- MQ135 is a relative sensor. It needs a warm-up of minutes to hours and is not calibrated to ppm here.
  We therefore work with `gas` relative to this room's own baseline, not absolute concentrations.
"""
from __future__ import annotations

import json
import sqlite3
import statistics
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

DEFAULT_DB = "results/sensors.db"
TEMP_RANGE = (-10.0, 60.0)  # DHT11 spec is 0-50 C; wider here only to reject obvious garbage
HUM_RANGE = (0.0, 100.0)
GAS_RANGE = (0, 4095)  # ESP32 12-bit ADC


class SensorError(ValueError):
    pass


@dataclass(frozen=True)
class Reading:
    ts: datetime
    temp_c: float | None
    humidity: float | None
    gas_raw: int | None


def parse_line(line: str, now: datetime | None = None) -> Reading:
    """Parse one ESP32 line. Missing or failed sensor fields become None; garbage raises SensorError."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise SensorError(f"not json: {exc}") from exc
    if not isinstance(data, dict):
        raise SensorError("line must be a JSON object")

    def num(key: str, lo: float, hi: float) -> float | None:
        v = data.get(key)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int | float) or v != v:
            raise SensorError(f"{key} is not a number")
        if not lo <= v <= hi:
            return None  # sensor glitch (DHT11 timeouts often read 0/255); drop, do not store
        return float(v)

    t, h, g = num("t", *TEMP_RANGE), num("h", *HUM_RANGE), num("gas", *GAS_RANGE)
    if t is None and h is None and g is None:
        raise SensorError("no valid sensor values in line")
    return Reading(now or datetime.now(UTC), t, h, None if g is None else int(g))


class SensorStore:
    def __init__(self, path: str | Path = DEFAULT_DB, retention_days: int = 90) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.retention = timedelta(days=retention_days)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS readings (ts TEXT PRIMARY KEY, temp_c REAL, humidity REAL, gas_raw INTEGER)"
        )
        self._db.commit()

    def record(self, reading: Reading) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO readings VALUES (?, ?, ?, ?)",
            (reading.ts.astimezone(UTC).isoformat(), reading.temp_c, reading.humidity, reading.gas_raw),
        )
        self._db.commit()

    def prune(self, now: datetime | None = None) -> int:
        cutoff = ((now or datetime.now(UTC)) - self.retention).isoformat()
        n = self._db.execute("DELETE FROM readings WHERE ts < ?", (cutoff,)).rowcount
        self._db.commit()
        return n

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM readings").fetchone()[0])

    def _rows(self, since: datetime, until: datetime | None = None) -> list[tuple[datetime, float | None, float | None, int | None]]:
        q, args = "SELECT ts, temp_c, humidity, gas_raw FROM readings WHERE ts >= ?", [since.astimezone(UTC).isoformat()]
        if until is not None:
            q += " AND ts <= ?"
            args.append(until.astimezone(UTC).isoformat())
        rows = self._db.execute(q + " ORDER BY ts", args).fetchall()
        return [(datetime.fromisoformat(r[0]), r[1], r[2], r[3]) for r in rows]

    def latest(self) -> Reading | None:
        r = self._db.execute("SELECT ts, temp_c, humidity, gas_raw FROM readings ORDER BY ts DESC LIMIT 1").fetchone()
        return None if r is None else Reading(datetime.fromisoformat(r[0]), r[1], r[2], r[3])

    def series(self, metric: str, hours: float, now: datetime | None = None) -> list[tuple[datetime, float]]:
        idx = {"temp_c": 1, "humidity": 2, "gas_raw": 3}[metric]
        now = now or datetime.now(UTC)
        return [(r[0], float(r[idx])) for r in self._rows(now - timedelta(hours=hours), now) if r[idx] is not None]

    def stats(self, metric: str, hours: float, now: datetime | None = None) -> dict[str, float] | None:
        vals = [v for _, v in self.series(metric, hours, now)]
        if not vals:
            return None
        return {
            "n": len(vals),
            "mean": statistics.fmean(vals),
            "min": min(vals),
            "max": max(vals),
            "p10": _percentile(vals, 10),
            "p90": _percentile(vals, 90),
        }

    def trend_per_hour(self, metric: str, hours: float = 1.0, now: datetime | None = None) -> float | None:
        """Least-squares slope in units/hour over the window, or None with fewer than 5 points
        or a span under a quarter of the window (too little data to call a trend)."""
        pts = self.series(metric, hours, now)
        if len(pts) < 5:
            return None
        t0 = pts[0][0]
        xs = [(t - t0).total_seconds() / 3600 for t, _ in pts]
        if xs[-1] < hours / 4:
            return None
        ys = [v for _, v in pts]
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        den = sum((x - mx) ** 2 for x in xs)
        return None if den == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den

    def baseline_gas(self, days: float = 7, now: datetime | None = None) -> float | None:
        """This room's usual MQ135 level: the 20th percentile over the window (clean-air side),
        so occupied, stuffy periods do not become the 'normal'. Needs at least 50 samples."""
        vals = [v for _, v in self.series("gas_raw", days * 24, now)]
        return _percentile(vals, 20) if len(vals) >= 50 else None

    def summary(self, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        last = self.latest()
        base = self.baseline_gas(now=now)
        gas_index = None
        if last and last.gas_raw is not None and base:
            gas_index = round(last.gas_raw / base, 2)
        return {
            "latest": None
            if last is None
            else {"ts": last.ts.isoformat(), "temp_c": last.temp_c, "humidity": last.humidity, "gas_raw": last.gas_raw},
            "stale_seconds": None if last is None else int((now - last.ts).total_seconds()),
            "temp_trend_per_hour": _round(self.trend_per_hour("temp_c", 1.0, now)),
            "gas_trend_per_hour": _round(self.trend_per_hour("gas_raw", 1.0, now)),
            "stats_24h": {m: self.stats(m, 24, now) for m in ("temp_c", "humidity", "gas_raw")},
            "gas_baseline": base,
            "gas_index": gas_index,  # 1.0 = this room's clean-air baseline; higher = staler
            "samples": self.count(),
        }


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 2)


def _percentile(vals: list[float] | list[int], pct: float) -> float:
    s = sorted(vals)
    k = (len(s) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))
