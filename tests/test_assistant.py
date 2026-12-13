import json

import pytest

from aircue.assistant.agent import NullTTS, TextSTT, VoiceAgent
from aircue.assistant.ble import MIN_MTU, BleSession, ProtocolError, Reassembler, chunk_message
from aircue.assistant.devices import DeviceRegistry, DeviceSpec, load_registry
from aircue.assistant.intents import parse_intent
from aircue.assistant.persona import Persona, load_persona, persona_from_dict, save_persona
from aircue.assistant.radio import RadioCommand, SerialRadio, SimulatedRadio, build_transport, render_frame
from aircue.assistant.safety import SafetyContext, evaluate
from aircue.assistant.service import AssistantService

DEVICES = [
    {"device_id": "ac_1", "kind": "ac", "room": "R1", "radio_code": "A01"},
    {"device_id": "fan_1", "kind": "fan", "room": "R1", "radio_code": "F01"},
    {"device_id": "curtain_1", "kind": "curtain", "room": "R1", "radio_code": "K01"},
    {"device_id": "window_1", "kind": "window", "room": "R1", "radio_code": "W01"},
    {"device_id": "freshener_1", "kind": "freshener", "room": "R1", "radio_code": "R01"},
    {"device_id": "sprinkler_1", "kind": "sprinkler", "room": "R1", "radio_code": "S01"},
    {"device_id": "light_1", "kind": "light", "room": "R1", "radio_code": "L01"},
]


@pytest.fixture
def agent(tmp_path):
    radio = SimulatedRadio()
    return VoiceAgent(load_registry(DEVICES), radio, Persona(language="auto"), tmp_path / "audit.jsonl")


def say(agent, text):
    return agent.handle_text(text, source="voice")


# ---- parser -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,kind,action,value",
    [
        ("turn on the fan", "fan", "on", None),
        ("switch off the light", "light", "off", None),
        ("set AC to 24", "ac", "set", 24),
        ("close the window", "window", "close", None),
        ("open the curtains", "curtain", "open", None),
        ("पंखा चालू करो", "fan", "on", None),
        ("खिड़की बंद करो", "window", "close", None),
        ("एसी २४ डिग्री पर करो", "ac", "set", 24),
        ("pankha chalu karo", "fan", "on", None),
        ("light band karo", "light", "off", None),
    ],
)
def test_parse_commands(text, kind, action, value):
    intent = parse_intent(text)
    assert (intent.kind, intent.device_kind, intent.action, intent.value) == ("device_command", kind, action, value)


def test_ac_word_does_not_match_inside_other_words():
    assert parse_intent("go back to the lab").device_kind is None


def test_parse_confirm_cancel_unknown():
    assert parse_intent("yes").kind == "confirm"
    assert parse_intent("हाँ").kind == "confirm"
    assert parse_intent("no").kind == "cancel"
    assert parse_intent("what is the capital of france").kind == "unknown"


# ---- safety guard -------------------------------------------------------------------------
def _spec(kind):
    return DeviceSpec(f"{kind}_1", kind, "R1", "X01")


def test_sprinkler_blocked_by_voice_allowed_with_confirmation_from_app():
    sp = _spec("sprinkler")
    assert evaluate(sp, "on", None, SafetyContext(source="voice")).reason == "voice_blocked"
    assert evaluate(sp, "on", None, SafetyContext(source="app")).needs_confirmation
    assert evaluate(sp, "on", None, SafetyContext(source="app", confirmed=True)).allowed


def test_window_open_blocked_when_outdoor_air_poor():
    w = _spec("window")
    assert evaluate(w, "open", None, SafetyContext(outdoor_aqi_level=2)).reason == "outdoor_air_poor"
    assert evaluate(w, "close", None, SafetyContext(outdoor_aqi_level=5)).allowed
    assert evaluate(w, "open", None, SafetyContext(outdoor_aqi_level=1)).needs_confirmation


def test_ac_range_and_missing_value():
    ac = _spec("ac")
    assert evaluate(ac, "set", 15, SafetyContext()).reason == "out_of_range"
    assert evaluate(ac, "set", 31, SafetyContext()).reason == "out_of_range"
    assert evaluate(ac, "set", None, SafetyContext()).reason == "missing_value"
    assert evaluate(ac, "set", 24, SafetyContext()).allowed
    assert evaluate(ac, "open", None, SafetyContext()).reason == "unsupported"


# ---- agent --------------------------------------------------------------------------------
def test_simple_command_sends_radio_frame_and_updates_state(agent):
    r = say(agent, "turn on the fan")
    assert r.status == "done" and r.device_id == "fan_1"
    assert agent.transport.frames == ["F011000\n"]
    assert agent.registry.state["fan_1"].power == "on"


def test_hindi_command_gets_hindi_reply(agent):
    r = say(agent, "पंखा चालू करो")
    assert r.status == "done" and "पंखा" in r.text


def test_set_ac_value_in_frame(agent):
    r = say(agent, "set AC to 24")
    assert r.status == "done" and r.frame == "A01S024\n"


def test_out_of_range_not_sent(agent):
    r = say(agent, "set AC to 10")
    assert r.status == "blocked" and agent.transport.frames == []


def test_sprinkler_by_voice_never_sent(agent):
    r = say(agent, "turn on the sprinkler")
    assert r.status == "blocked" and r.reason == "voice_blocked"
    assert agent.transport.frames == []
    assert say(agent, "yes").status == "nothing"  # no pending confirmation was created


def test_sprinkler_from_app_needs_confirmation_then_sends(agent):
    r = agent.handle_text("turn on the sprinkler", source="app")
    assert r.status == "confirm" and agent.transport.frames == []
    assert agent.handle_text("yes", source="app").status == "done"
    assert agent.transport.frames == ["S011000\n"]


def test_freshener_confirmation_yes_and_no(agent):
    assert say(agent, "turn on the freshener").status == "confirm"
    assert say(agent, "no").status == "cancelled"
    assert agent.transport.frames == []
    say(agent, "turn on the freshener")
    assert say(agent, "yes").status == "done"
    assert len(agent.transport.frames) == 1


def test_new_request_discards_pending_confirmation(agent):
    say(agent, "turn on the freshener")
    say(agent, "turn on the fan")
    assert say(agent, "yes").status == "nothing"
    assert len(agent.transport.frames) == 1  # only the fan


def test_window_open_blocked_in_bad_air_even_if_confirmed(agent):
    agent.update_outdoor(3)
    r = say(agent, "open the window")
    assert r.status == "blocked" and r.reason == "outdoor_air_poor"
    assert agent.transport.frames == []


def test_ambiguous_device_asks_which(tmp_path):
    reg = load_registry(
        [
            {"device_id": "fan_1", "kind": "fan", "room": "R1", "radio_code": "F01"},
            {"device_id": "fan_2", "kind": "fan", "room": "R1", "radio_code": "F02"},
        ]
    )
    agent = VoiceAgent(reg, SimulatedRadio())
    r = say(agent, "turn on the fan")
    assert r.status == "clarify" and "fan_1" in r.text and agent.transport.frames == []


def test_unconfigured_device_and_unknown(agent):
    agent.registry = load_registry([DEVICES[1]])
    assert say(agent, "turn on the light").status == "clarify"
    assert say(agent, "tell me a joke").status == "unknown"


def test_status_reply(agent):
    say(agent, "turn on the fan")
    r = say(agent, "status")
    assert r.status == "status" and "Fan: on" in r.text


def test_radio_failure_reported_and_state_unchanged(tmp_path):
    class Broken(SimulatedRadio):
        def send(self, cmd):
            raise OSError("no transmitter")

    agent = VoiceAgent(load_registry(DEVICES), Broken())
    r = say(agent, "turn on the fan")
    assert r.status == "error" and agent.registry.state["fan_1"].power == "unknown"


def test_audit_log_written(agent):
    say(agent, "turn on the fan")
    say(agent, "turn on the sprinkler")
    rows = [json.loads(line) for line in agent.audit_path.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["done", "blocked"]
    assert rows[0]["frame"] == "F011000\n"


# ---- wake word and fallback ---------------------------------------------------------------
def test_wake_word_required(agent):
    stt = TextSTT()
    assert agent.listen(b"turn on the fan", stt)[0].status == "ignored"
    assert agent.transport.frames == []
    reply, _ = agent.listen(b"Hey AirCue, turn on the fan", stt, NullTTS())
    assert reply.status == "done"
    assert agent.listen(b"hey aircue", stt)[0].status == "wake"
    assert agent.listen(b"aircuefoo turn on the fan", stt)[0].status == "ignored"


def test_fallback_proposal_goes_through_guard(tmp_path):
    def llm(text):
        return {"device_kind": "sprinkler", "action": "on", "value": None}

    agent = VoiceAgent(load_registry(DEVICES), SimulatedRadio(), fallback=llm)
    r = agent.handle_text("please do the thing", source="voice")
    assert r.status == "blocked" and agent.transport.frames == []


def test_fallback_invalid_proposals_ignored(agent):
    for bad in [{"device_kind": "toaster", "action": "on"}, {"device_kind": "fan", "action": "explode"}, None]:
        agent.fallback = lambda _t, b=bad: b
        assert say(agent, "please do the thing").status == "unknown"
    assert agent.transport.frames == []


# ---- devices, radio, persona ----------------------------------------------------------------
def test_registry_rejects_duplicates_and_bad_kind():
    with pytest.raises(ValueError):
        DeviceRegistry([DeviceSpec("a", "fan", "R", "X"), DeviceSpec("a", "fan", "R", "Y")])
    with pytest.raises(ValueError):
        DeviceRegistry([DeviceSpec("a", "fan", "R", "X"), DeviceSpec("b", "fan", "R", "X")])
    with pytest.raises(ValueError):
        DeviceSpec("a", "toaster", "R", "X")
    with pytest.raises(ValueError):
        load_registry([{"device_id": "a", "kind": "fan", "room": "R", "radio_code": "X", "bogus": 1}])


def test_radio_frames_and_transports():
    cmd = RadioCommand("fan_1", "F01", "set", 3)
    assert render_frame(cmd) == "F01S003\n"
    with pytest.raises(ValueError):
        render_frame(RadioCommand("x", "X", "dance"))
    written = []
    assert SerialRadio("COM1", writer=written.append).send(cmd) == "F01S003\n"
    assert written == [b"F01S003\n"]
    assert isinstance(build_transport({}), SimulatedRadio)
    with pytest.raises(ValueError):
        build_transport({"transport": "serial"})
    with pytest.raises(ValueError):
        build_transport({"transport": "carrier-pigeon"})


def test_persona_roundtrip_and_validation(tmp_path):
    path = tmp_path / "p.json"
    assert load_persona(path) == Persona()  # missing file -> defaults
    p = persona_from_dict({"name": "Meera", "language": "hi", "wake_words": ["हे मीरा"], "speaking_rate": 0.9})
    save_persona(p, path)
    assert load_persona(path) == p
    for bad in [{"name": " "}, {"language": "fr"}, {"tone": "angry"}, {"speaking_rate": 3}, {"wake_words": []}, {"x": 1}]:
        with pytest.raises(ValueError):
            persona_from_dict(bad)


def test_fixed_language_overrides_detection(tmp_path):
    agent = VoiceAgent(load_registry(DEVICES), SimulatedRadio(), Persona(language="hi"))
    assert "पंखा" in say(agent, "turn on the fan").text


# ---- BLE framing and protocol -------------------------------------------------------------
@pytest.mark.parametrize("mtu", [MIN_MTU, 64, 185])
@pytest.mark.parametrize("size", [0, 1, 17, 500, 5000])
def test_chunk_roundtrip(mtu, size):
    data = bytes(range(256)) * (size // 256 + 1)
    data = data[:size]
    chunks = chunk_message(data, mtu)
    assert all(len(c) <= mtu - 3 for c in chunks)
    r, out = Reassembler(), None
    for c in chunks:
        out = r.feed(c)
    assert out == data


def test_reassembler_rejects_bad_order_and_recovers():
    r = Reassembler()
    chunks = chunk_message(b"x" * 100, MIN_MTU)
    with pytest.raises(ProtocolError):
        r.feed(chunks[1])
    assert [r.feed(c) for c in chunks][-1] == b"x" * 100
    with pytest.raises(ProtocolError):
        r.feed(b"\x00")


def _ble(tmp_path, pin=None):
    agent = VoiceAgent(load_registry(DEVICES), SimulatedRadio(), Persona(), tmp_path / "a.jsonl")
    service = AssistantService(agent, tmp_path / "persona.json", (lambda p: p == pin) if pin else None)
    sent: list[bytes] = []
    return agent, BleSession(service, sent.append, 64), sent


def call(session, sent, request):
    sent.clear()
    for c in chunk_message(json.dumps(request, ensure_ascii=False).encode("utf-8"), 64):
        session.on_write(c)
    r, out = Reassembler(), None
    for c in sent:
        out = r.feed(c)
    return json.loads(out)


def test_ble_command_flow_and_app_sprinkler_confirmation(tmp_path):
    agent, session, sent = _ble(tmp_path)
    reply = call(session, sent, {"id": 1, "op": "command", "args": {"text": "पंखा चालू करो"}})
    assert reply["ok"] and reply["id"] == 1 and reply["data"]["status"] == "done"
    assert call(session, sent, {"id": 2, "op": "command", "args": {"text": "turn on the sprinkler"}})["data"]["status"] == "confirm"
    assert call(session, sent, {"id": 3, "op": "command", "args": {"text": "yes"}})["data"]["status"] == "done"
    status = call(session, sent, {"id": 4, "op": "status"})["data"]
    assert {d["device_id"]: d["power"] for d in status["devices"]}["sprinkler_1"] == "on"


def test_ble_persona_update_persists_and_bad_input_rejected(tmp_path):
    agent, session, sent = _ble(tmp_path)
    ok = call(session, sent, {"id": 1, "op": "set_persona", "args": {"persona": {"name": "Meera", "language": "hi"}}})
    assert ok["ok"] and agent.persona.name == "Meera"
    assert load_persona(tmp_path / "persona.json").name == "Meera"
    bad = call(session, sent, {"id": 2, "op": "set_persona", "args": {"persona": {"language": "fr"}}})
    assert not bad["ok"] and agent.persona.language == "hi"


def test_ble_pin_gate(tmp_path):
    agent, session, sent = _ble(tmp_path, pin="4321")
    assert call(session, sent, {"id": 1, "op": "hello"})["data"]["auth_required"] is True
    assert call(session, sent, {"id": 2, "op": "command", "args": {"text": "turn on the fan"}})["error"] == "auth_required"
    assert not call(session, sent, {"id": 3, "op": "auth", "args": {"pin": "0000"}})["ok"]
    assert call(session, sent, {"id": 4, "op": "auth", "args": {"pin": "4321"}})["ok"]
    assert call(session, sent, {"id": 5, "op": "command", "args": {"text": "turn on the fan"}})["ok"]


def test_ble_malformed_requests(tmp_path):
    agent, session, sent = _ble(tmp_path)
    assert call(session, sent, {"id": 1, "op": "nope"})["error"].startswith("unknown_op")
    assert call(session, sent, {"id": 2, "op": "command", "args": {}})["error"] == "missing:text"
    sent.clear()
    for c in chunk_message(b"not json", 64):
        session.on_write(c)
    r, out = Reassembler(), None
    for c in sent:
        out = r.feed(c)
    assert json.loads(out)["error"].startswith("invalid_json")


def test_ble_audit_and_outdoor_context(tmp_path):
    agent, session, sent = _ble(tmp_path)
    call(session, sent, {"id": 1, "op": "set_outdoor", "args": {"aqi_level": 3}})
    r = call(session, sent, {"id": 2, "op": "command", "args": {"text": "open the window"}})
    assert r["data"]["reason"] == "outdoor_air_poor"
    entries = call(session, sent, {"id": 3, "op": "audit", "args": {"limit": 5}})["data"]["entries"]
    assert entries[-1]["status"] == "blocked"
