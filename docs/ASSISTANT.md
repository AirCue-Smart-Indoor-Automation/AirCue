# AirCue Assistant (offline, device + phone app)

The assistant runs **on the device**. It needs only power: no internet, no cloud. A phone app
connects to it over Bluetooth Low Energy (BLE) to configure the voice and control appliances.

```
 Phone app  <--BLE GATT-->  Device (Raspberry Pi class)  --UART-->  433 MHz TX  --radio-->  AC, fan, curtain,
 (Google-Home style)         |- AssistantService (JSON ops)                                  window, freshener,
                             |- VoiceAgent: wake word -> STT -> parser -> SafetyGuard        sprinkler, lights
                             |- Offline STT (Vosk) / TTS (Piper)
                             '- AirCue trigger core (AQI, heat) feeds outdoor context
```

## What is implemented and tested (`src/aircue/assistant/`)

| Module | Role | Status |
|---|---|---|
| `devices.py` | Device kinds, per-kind actions and ranges, last-commanded state | tested |
| `safety.py` | Deterministic guard; every command passes through it | tested |
| `intents.py` | Offline English / Hindi / Hinglish command parser | tested |
| `agent.py` | Wake word, confirmations, bilingual replies, audit log, optional LLM fallback | tested |
| `persona.py` | Configurable voice persona (name, wake words, language, tone, voice, rate) | tested |
| `radio.py` | Simulated and serial radio transports with a configurable frame | tested (simulated; serial via injected writer) |
| `service.py` | Request/response protocol shared by all client links, optional PIN | tested |
| `ble.py` | GATT UUIDs, chunk framing, per-phone session | tested |
| `ble_server.py` | BlueZ GATT peripheral using `bless` | **not run on hardware** |
| `speech.py` | `VoskSTT`, `PiperTTS` adapters (offline) | **not run with real models** |

Try it: `aircue assistant say "hey aircue turn on the fan"`, `aircue assistant devices`.

## Sensors, history and comfort goals

**Hardware**: ESP32 + DHT11 (temperature, humidity) + MQ135 (gas). The ESP32 sends one JSON line per
sample over UART, e.g. `{"t": 27.1, "h": 55, "gas": 812}` (`gas` = raw 12-bit ADC). The ESP32 firmware is
**not written yet**; `parse_line` in `sensors.py` defines the format it must produce.

**Database** (`sensors.py`, SQLite at `results/sensors.db`, 90-day retention): every valid sample is stored.
Glitch values (DHT11 timeouts, ADC out of range) are dropped, never stored. From the history it computes
24 h stats, a temperature/gas trend per hour (least squares, needs >= 5 points), and this room's own
**gas baseline** (20th percentile over 7 days, needs >= 50 samples). `gas_index` = current / baseline,
so 1.0 is "this room at its cleanest".

**Comfort goals** (`comfort.py`): "make the room pleasant / warm / cool / fresh" by voice, by typing in the
app, or with the goal chips on the app's Home screen. `aircue assistant say "make the room pleasant"`.
A deterministic planner compares the latest readings with the goal's target range (pleasant 24-26 C,
warm 27-29 C, cool 22-24 C, fresh = air only) and proposes actions: AC setpoint, fan speed, curtains,
closing windows, purifier. A controller re-applies the goal every minute (`Runtime`), skips devices already
in the right state, and waits 5 minutes between changes per device so it does not flap.

Limits you should know:
- **No heater is modelled.** For "warm" it stops cooling, closes windows and opens curtains for sunlight,
  and says so if the room stays below target. A heat-capable AC or heater needs a new action in the radio frame.
- It will not act on sensor data older than 10 minutes, or without any readings.
- Automatic actions use the same safety guard. Anything needing confirmation (opening a window) is reported
  as a suggestion and never executed automatically; sprinklers and freshener are never part of a plan.
- DHT11 is coarse (+/-2 C, +/-5 %RH) and the MQ135 is uncalibrated and needs a long warm-up. The air index is
  relative to the room, not ppm, and is unreliable in the first day.
- The LLM is not needed for any of this. An optional fallback can only choose one of the four goals.
- `aircue assistant sim-sensors` generates synthetic history for demos; real thresholds should be tuned
  on data from your classroom.

Run it on the device: `aircue assistant serve-ble --sensor-port /dev/ttyUSB1` records sensors, applies the
active goal and serves the phone app. (Serial/BLE paths not yet run on hardware.)

## Safety rules (enforced in code, not by the model)

- Fire sprinkler: **cannot be triggered by voice**. From the app it needs an explicit confirmation.
- Opening a window is refused while outdoor AQI level >= 2, and otherwise needs confirmation.
- Room freshener needs confirmation. AC 16-30 °C, fan 1-5, other ranges per kind.
- Any new request cancels a pending confirmation. "Yes" with nothing pending does nothing.
- If the optional LLM fallback proposes an action, it goes through the same guard; unknown devices
  or actions are discarded.
- Every command (done, blocked, confirm, error) is appended to `results/assistant_audit.jsonl`.
- Radio is one-way, so state shown is **what was last commanded**, not confirmed by the appliance.

## Phone <-> device protocol (v1)

Service `6e0a1c00-5a1e-4c0d-9b7e-a17c0e000001`; RX (write) `...01`, TX (notify) `...02` (see `ble.py`).
Messages are JSON, split into chunks with a 2-byte header (bit 15 = last chunk, bits 0-14 = index).
Request `{"id":7,"op":"command","args":{"text":"turn on the fan"}}`, reply
`{"id":7,"ok":true,"data":{...}}` or `{"id":7,"ok":false,"error":"..."}`.

Ops: `hello`, `auth`, `status`, `command`, `get_persona`, `set_persona`, `set_outdoor`, `audit`,
`sensors`, `history` (metric temp_c|humidity|gas_raw, hours), `set_comfort` (pleasant|warm|cool|fresh|off).
`hello` and `auth` work before login; everything else needs `auth` when a PIN is configured.

Security note: BLE pairing/encryption must be enabled in the Bluetooth stack (LE Secure Connections).
The PIN here is an extra application check. `ble_server.py` does not yet enforce pairing; verify this
on hardware before deployment.

## The phone app (not built yet)

A Google-Home-style app is a separate project. Proposed screens: device discovery and pairing,
room dashboard (tiles per appliance, outdoor AQI), voice persona editor (name, wake word, language,
tone, voice, speed, test phrase), appliance setup (add device, radio code), activity log, safety
settings. It talks only the protocol above.

## Open decisions (these block hardware work)

1. **Compute board**: Raspberry Pi 4/5 (recommended for Vosk + Piper) vs a smaller MCU (cannot run Hindi STT).
2. **Radio protocol**: 433 MHz OOK, Zigbee, or IR for the AC? The frame template and `radio_code`s in
   `configs/assistant.yaml` are placeholders. Receivers must be chosen first.
3. **Microphone / speaker**: USB mic array and amp; wake word currently comes from the transcript,
   so a dedicated wake-word engine (openWakeWord / Porcupine) is advisable for low power and false triggers.
4. **App platform**: Flutter or React Native (both have BLE libraries) vs native.
5. **Voice quality**: Piper has English and Hindi voices; custom or cloned voices need extra work and
   consent handling (the existing `aircue voice` consent flow could be reused).
6. **Sprinkler**: legal and fire-code review before wiring any sprinkler control. The software only
   permits app-confirmed commands; a real fire system should never depend on this path.
