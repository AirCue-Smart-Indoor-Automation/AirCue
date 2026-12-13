from datetime import UTC, datetime, timedelta

import pytest

from aircue.assistant.agent import VoiceAgent
from aircue.assistant.comfort import GOALS, MIN_SECONDS_BETWEEN_CHANGES, ComfortController, parse_goal, plan_comfort
from aircue.assistant.devices import load_registry
from aircue.assistant.persona import Persona
from aircue.assistant.radio import SimulatedRadio
from aircue.assistant.runtime import Runtime
from aircue.assistant.sensors import Reading, SensorError, SensorStore, parse_line
from aircue.assistant.service import AssistantService

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
DEVICES = [
    {"device_id": "ac_1", "kind": "ac", "room": "R", "radio_code": "A01"},
    {"device_id": "fan_1", "kind": "fan", "room": "R", "radio_code": "F01"},
    {"device_id": "curtain_1", "kind": "curtain", "room": "R", "radio_code": "K01"},
    {"device_id": "window_1", "kind": "window", "room": "R", "radio_code": "W01"},
    {"device_id": "purifier_1", "kind": "purifier", "room": "R", "radio_code": "P01"},
    {"device_id": "sprinkler_1", "kind": "sprinkler", "room": "R", "radio_code": "S01"},
]


def fill(store, temps, gas=600, minutes=5, end=NOW):
    n = len(temps)
    for i, t in enumerate(temps):
        g = gas[i] if isinstance(gas, list) else gas
        store.record(Reading(end - timedelta(minutes=minutes * (n - 1 - i)), t, 50.0, g))


@pytest.fixture
def rig(tmp_path):
    agent = VoiceAgent(load_registry(DEVICES), SimulatedRadio(), Persona(), tmp_path / "audit.jsonl")
    store = SensorStore(":memory:")
    agent.comfort = ComfortController(agent, store)
    return agent, store


def summary_at(store, now=NOW):
    return store.summary(now)


# ---- parsing ESP32 lines ------------------------------------------------------------------
def test_parse_line_ok_and_partial():
    r = parse_line('{"t": 27.1, "h": 55, "gas": 812}', NOW)
    assert (r.temp_c, r.humidity, r.gas_raw) == (27.1, 55.0, 812)
    r = parse_line('{"t": 27, "gas": 5000}', NOW)  # gas out of ADC range -> dropped, rest kept
    assert r.gas_raw is None and r.temp_c == 27.0


@pytest.mark.parametrize("line", ["garbage", "[1,2]", "{}", '{"t": "hot"}', '{"t": true}', '{"t": 999, "h": -5}'])
def test_parse_line_rejects_garbage(line):
    with pytest.raises(SensorError):
        parse_line(line, NOW)


# ---- store, stats, trend, baseline --------------------------------------------------------
def test_store_stats_and_latest():
    s = SensorStore(":memory:")
    fill(s, [24, 25, 26, 27, 28])
    st = s.stats("temp_c", 1, NOW)
    assert st["n"] == 5 and st["min"] == 24 and st["max"] == 28 and st["mean"] == 26
    assert s.latest().temp_c == 28


def test_trend_rising_and_needs_enough_data():
    s = SensorStore(":memory:")
    fill(s, [24, 24.5, 25, 25.5, 26, 26.5, 27, 27.5, 28, 28.5, 29, 29.5])  # +0.5 per 5 min = +6 C/h
    assert s.trend_per_hour("temp_c", 1.0, NOW) == pytest.approx(6.0, abs=0.01)
    s2 = SensorStore(":memory:")
    fill(s2, [24, 25, 26])
    assert s2.trend_per_hour("temp_c", 1.0, NOW) is None


def test_baseline_ignores_stuffy_peaks_and_needs_samples():
    s = SensorStore(":memory:")
    fill(s, [25] * 40, gas=600)
    assert s.baseline_gas(now=NOW) is None  # fewer than 50 samples
    fill(s, [25] * 100, gas=[600] * 70 + [1200] * 30, end=NOW - timedelta(hours=10))
    assert s.baseline_gas(now=NOW) == pytest.approx(600, abs=1)


def test_prune_and_retention():
    s = SensorStore(":memory:", retention_days=1)
    s.record(Reading(NOW - timedelta(days=3), 25, 50, 600))
    s.record(Reading(NOW, 25, 50, 600))
    assert s.prune(NOW) == 1 and s.count() == 1


# ---- goal parsing -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,goal",
    [
        ("make the room pleasant", "pleasant"),
        ("I want a heated room", "warm"),
        ("make it cooler please", "cool"),
        ("the air feels stuffy", "fresh"),
        ("कमरा सुहावना करो", "pleasant"),
        ("कमरा गरम करो", "warm"),
        ("thanda kar do", "cool"),
        ("go back to manual mode", "stop"),
        ("what time is it", None),
    ],
)
def test_parse_goal(text, goal):
    assert parse_goal(text) == goal


# ---- planner ------------------------------------------------------------------------------
def test_hot_room_pleasant_goal_uses_ac_fan_curtain(rig):
    agent, store = rig
    fill(store, [31] * 3)
    plan = plan_comfort(GOALS["pleasant"], summary_at(store), agent.registry, 0)
    acts = {(a.device_id, a.action, a.value) for a in plan.actions}
    assert ("ac_1", "set", 25) in acts and ("fan_1", "set", 3) in acts
    assert ("curtain_1", "close", None) in acts and ("window_1", "close", None) in acts
    assert not any(a.device_id == "sprinkler_1" for a in plan.actions)


def test_cold_room_warm_goal_stops_cooling_and_admits_no_heater(rig):
    agent, store = rig
    fill(store, [20] * 3)
    plan = plan_comfort(GOALS["warm"], summary_at(store), agent.registry, 0)
    assert ("ac_1", "off") in {(a.device_id, a.action) for a in plan.actions}
    assert any("no heater" in n for n in plan.notes)


def test_in_range_does_nothing(rig):
    agent, store = rig
    fill(store, [25] * 3)
    plan = plan_comfort(GOALS["pleasant"], summary_at(store), agent.registry, 0)
    assert plan.actions == [] and any("already within" in n for n in plan.notes)


def test_stale_or_missing_data_changes_nothing(rig):
    agent, store = rig
    assert plan_comfort(GOALS["cool"], summary_at(store), agent.registry, 0).actions == []
    fill(store, [35] * 3, end=NOW - timedelta(hours=2))
    plan = plan_comfort(GOALS["cool"], summary_at(store), agent.registry, 0)
    assert plan.actions == [] and any("old" in n for n in plan.notes)


def test_stale_air_runs_purifier_never_opens_window_in_bad_outdoor_air(rig):
    agent, store = rig
    fill(store, [25] * 120, gas=[600] * 100 + [1100] * 20)
    plan = plan_comfort(GOALS["fresh"], summary_at(store), agent.registry, outdoor_aqi_level=3)
    assert ("purifier_1", "set", 2) in {(a.device_id, a.action, a.value) for a in plan.actions}
    assert not any(a.action == "open" for a in plan.actions)
    assert any("Outdoor air is poor" in n for n in plan.notes)


# ---- controller and agent -----------------------------------------------------------------
def test_controller_applies_through_guard_and_is_idempotent(rig):
    agent, store = rig
    fill(store, [31] * 3, end=datetime.now(UTC))
    ctl = agent.comfort
    ctl.set_goal("pleasant")
    _, first = ctl.tick(1000.0)
    assert {r.device_id for r in first if r.status == "done"} >= {"ac_1", "fan_1"}
    frames = len(agent.transport.frames)
    _, again = ctl.tick(1000.0 + MIN_SECONDS_BETWEEN_CHANGES + 1)
    assert again == [] and len(agent.transport.frames) == frames  # already in state, nothing re-sent


def test_controller_rate_limits_changes(rig):
    agent, store = rig
    fill(store, [31] * 3, end=datetime.now(UTC))
    ctl = agent.comfort
    ctl.set_goal("cool")
    ctl.tick(0.0)
    agent.registry.state["ac_1"].level = None  # pretend the state drifted
    _, soon = ctl.tick(60.0)
    assert not any(r.device_id == "ac_1" for r in soon)


def test_auto_never_leaves_confirmation_armed_or_acts_on_confirm_actions(rig):
    agent, _ = rig
    r = agent.run_action("window_1", "open", source="auto")
    assert r.status == "confirm"
    assert agent.handle_text("yes", source="voice").status == "nothing"
    assert agent.transport.frames == []


def test_text_goal_via_agent_and_stop(rig):
    agent, store = rig
    fill(store, [31] * 3, end=datetime.now(UTC))
    r = agent.handle_text("make the room pleasant")
    assert r.status == "comfort" and "AC" in r.text and agent.comfort.goal.name == "pleasant"
    assert agent.handle_text("manual mode").status == "comfort" and agent.comfort.goal is None


def test_plain_device_commands_still_win_over_goals(rig):
    agent, _ = rig
    assert agent.handle_text("turn on the fan").status == "done"


def test_goal_without_sensor_store_is_just_unknown(tmp_path):
    agent = VoiceAgent(load_registry(DEVICES), SimulatedRadio())
    assert agent.handle_text("make the room pleasant").status == "unknown"


# ---- runtime and service ------------------------------------------------------------------
def test_runtime_records_good_lines_and_survives_bad_ones(rig):
    agent, store = rig
    rt = Runtime(agent, tick_seconds=60)
    rt.on_line('{"t": 28, "h": 50, "gas": 700}', NOW)
    rt.on_line("noise", NOW)
    rt.on_line("", NOW)
    assert store.count() == 1 and rt.bad_lines == 1
    assert rt.maybe_tick(0.0) is True and rt.maybe_tick(30.0) is False and rt.maybe_tick(61.0) is True


def test_service_ops_sensors_history_comfort(rig, tmp_path):
    agent, store = rig
    fill(store, [31] * 3, end=datetime.now(UTC))
    svc = AssistantService(agent, tmp_path / "p.json")
    sess = svc.new_session()
    r = svc.handle({"id": 1, "op": "set_comfort", "args": {"goal": "cool"}}, sess)
    assert r["ok"] and r["data"]["status"] == "comfort"
    s = svc.handle({"id": 2, "op": "sensors"}, sess)["data"]
    assert s["comfort_goal"] == "cool" and s["latest"]["temp_c"] == 31
    h = svc.handle({"id": 3, "op": "history", "args": {"metric": "temp_c", "hours": 2}}, sess)["data"]
    assert len(h["points"]) == 3
    assert not svc.handle({"id": 4, "op": "history", "args": {"metric": "bogus"}}, sess)["ok"]
    assert not svc.handle({"id": 5, "op": "set_comfort", "args": {"goal": "tropical"}}, sess)["ok"]
    assert svc.handle({"id": 6, "op": "set_comfort", "args": {"goal": "off"}}, sess)["ok"]
    assert agent.comfort.goal is None


@pytest.mark.parametrize("line", ['{"t":27,"h":55,"gas":812}', '{"t":27,"h":55}', '{"gas":812}', '{"t":27}'])
def test_firmware_output_formats_parse(line):
    assert parse_line(line, NOW) is not None
