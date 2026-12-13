"""Comfort goals ("make it pleasant", "warm", "cool", "fresh air") planned from live sensor data.

The planner is deterministic: it looks at the latest DHT11/MQ135 readings and the devices that exist,
and proposes actions. The controller runs those actions through the agent's safety guard, so the same
rules apply (sprinkler never touched, window opening needs a person, outdoor air respected).
An LLM can help understand an unusual request, but only by choosing one of the goals below.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from aircue.assistant.intents import contains_phrase, normalize
from aircue.assistant.sensors import SensorStore

if TYPE_CHECKING:
    from aircue.assistant.agent import AgentReply, VoiceAgent

STALE_SECONDS = 600  # do not act on sensor data older than 10 minutes
MIN_SECONDS_BETWEEN_CHANGES = 300  # per device, so the system does not flap


@dataclass(frozen=True)
class Goal:
    name: str
    label: str
    label_hi: str
    temp_range: tuple[float, float] | None
    gas_limit: float  # act when gas_index reaches this (1.0 = this room's clean-air baseline)


GOALS: dict[str, Goal] = {
    g.name: g
    for g in [
        Goal("pleasant", "pleasant", "सुहावना", (24.0, 26.0), 1.3),
        Goal("warm", "warm", "गरम", (27.0, 29.0), 1.3),
        Goal("cool", "cool", "ठंडा", (22.0, 24.0), 1.3),
        Goal("fresh", "fresh", "ताज़ा", None, 1.15),
    ]
}

_GOAL_WORDS: dict[str, tuple[str, ...]] = {
    "pleasant": ("pleasant", "comfortable", "comfy", "cozy", "सुहावना", "आरामदायक", "आरामदायक बनाओ", "mausam accha", "aaramdayak"),
    "warm": ("warm", "warmer", "heated", "heat up", "गरम", "गर्म", "garam"),
    "cool": ("cool", "cooler", "chilled", "ठंडा", "ठण्डा", "thanda", "thandi"),
    "fresh": ("fresh", "fresher", "stuffy", "stale air", "clean air", "ताज़ा", "ताजा", "ताज़ी हवा", "ताजी हवा", "tazi hawa", "taza"),
}
_STOP_WORDS = ("manual mode", "stop auto", "cancel comfort", "stop comfort", "मैनुअल", "ऑटो बंद", "auto band")


def parse_goal(text: str) -> str | None:
    """Return a goal name, 'stop', or None. Only called when the text is not a plain device command."""
    norm = normalize(text)
    if any(contains_phrase(norm, w) for w in _STOP_WORDS):
        return "stop"
    for name, words in _GOAL_WORDS.items():
        if any(contains_phrase(norm, w) for w in words):
            return name
    return None


@dataclass
class PlannedAction:
    device_id: str
    action: str
    value: int | None
    why: str


@dataclass
class Plan:
    goal: str
    actions: list[PlannedAction] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # things it could not or would not do


def _first(registry: Any, kind: str) -> Any | None:
    devices = registry.by_kind(kind)
    return devices[0] if devices else None


def plan_comfort(goal: Goal, summary: dict[str, Any], registry: Any, outdoor_aqi_level: int) -> Plan:
    plan = Plan(goal.name)
    latest = summary.get("latest")
    stale = summary.get("stale_seconds")
    if latest is None:
        plan.notes.append("No sensor readings yet.")
        return plan
    if stale is not None and stale > STALE_SECONDS:
        plan.notes.append(f"Sensor data is {stale // 60} minutes old, so I am not changing anything.")
        return plan

    ac, fan, curtain = _first(registry, "ac"), _first(registry, "fan"), _first(registry, "curtain")
    window, purifier = _first(registry, "window"), _first(registry, "purifier")
    temp = latest.get("temp_c")
    trend = summary.get("temp_trend_per_hour")

    if goal.temp_range and temp is None:
        plan.notes.append("No valid temperature reading.")
    elif goal.temp_range:
        lo, hi = goal.temp_range
        mid = round((lo + hi) / 2)
        if temp > hi:
            if ac:
                plan.actions.append(PlannedAction(ac.device_id, "set", int(mid), f"{temp:.0f} C is above {hi:.0f} C"))
            if fan:
                plan.actions.append(PlannedAction(fan.device_id, "set", 3, "circulate air"))
            if curtain and temp > hi + 1:
                plan.actions.append(PlannedAction(curtain.device_id, "close", None, "reduce sun heat"))
            if window and ac:
                plan.actions.append(PlannedAction(window.device_id, "close", None, "keep cool air in"))
            if not ac and not fan:
                plan.notes.append("It is warmer than the target but there is no AC or fan to use.")
        elif temp < lo:
            if ac:
                plan.actions.append(PlannedAction(ac.device_id, "off", None, f"{temp:.0f} C is below {lo:.0f} C"))
            if fan:
                plan.actions.append(PlannedAction(fan.device_id, "off", None, "stop cooling the room"))
            if curtain:
                plan.actions.append(PlannedAction(curtain.device_id, "open", None, "let sunlight in"))
            if window:
                plan.actions.append(PlannedAction(window.device_id, "close", None, "keep heat in"))
            plan.notes.append("I have no heater, so I can only stop cooling and use sunlight; it may stay below target.")
        elif trend is not None and abs(trend) > 1.5:
            plan.notes.append(f"Temperature is in range but changing by {trend:+.1f} C/hour; watching it.")
        else:
            plan.notes.append(f"Temperature {temp:.0f} C is already within {lo:.0f}-{hi:.0f} C.")

    index = summary.get("gas_index")
    if index is None:
        if goal.name == "fresh":
            plan.notes.append("The air sensor has no baseline yet (it needs about 50 samples).")
    elif index >= goal.gas_limit:
        if purifier:
            plan.actions.append(PlannedAction(purifier.device_id, "set", 2, f"air is {index:.1f}x staler than usual"))
        if fan and not any(a.device_id == fan.device_id for a in plan.actions):
            plan.actions.append(PlannedAction(fan.device_id, "set", 2, "move air"))
        if window:
            if outdoor_aqi_level >= 2:
                plan.notes.append("Outdoor air is poor, so I am not bringing it in through the window.")
            elif index >= goal.gas_limit + 0.3:
                plan.notes.append("Air is very stale: opening a window would help. Opening windows needs a person to confirm.")
        if not purifier and not window and not fan:
            plan.notes.append("Air is stale but there is no purifier, fan or window to use.")
    return plan


class ComfortController:
    """Holds the active goal and applies plans periodically. Call `tick()` every minute or so."""

    def __init__(self, agent: VoiceAgent, store: SensorStore) -> None:
        self.agent = agent
        self.store = store
        self.goal: Goal | None = None
        self._last_change: dict[str, float] = {}

    def set_goal(self, name: str) -> Goal:
        self.goal = GOALS[name]
        self._last_change.clear()
        return self.goal

    def clear(self) -> None:
        self.goal = None

    def tick(self, now_monotonic: float | None = None) -> tuple[Plan | None, list[AgentReply]]:
        if self.goal is None:
            return None, []
        now = time.monotonic() if now_monotonic is None else now_monotonic
        plan = plan_comfort(self.goal, self.store.summary(), self.agent.registry, self.agent.outdoor["aqi_level"])
        replies: list[AgentReply] = []
        for act in plan.actions:
            if self._already_in_state(act):
                continue
            last = self._last_change.get(act.device_id)
            if last is not None and now - last < MIN_SECONDS_BETWEEN_CHANGES:
                continue
            reply = self.agent.run_action(act.device_id, act.action, act.value, source="auto")
            replies.append(reply)
            if reply.status == "done":
                self._last_change[act.device_id] = now
            elif reply.status == "confirm":
                plan.notes.append(f"{act.device_id}: {act.action} needs a person to confirm.")
            elif reply.status == "blocked":
                plan.notes.append(f"{act.device_id}: {act.action} was blocked ({reply.reason}).")
        return plan, replies

    def _already_in_state(self, act: PlannedAction) -> bool:
        st = self.agent.registry.state[act.device_id]
        if act.action in {"on", "off"}:
            return st.power == act.action
        if act.action == "set":
            return st.level == act.value
        if act.action == "open":
            return st.position == "open"
        if act.action == "close":
            return st.position == "closed"
        return False
