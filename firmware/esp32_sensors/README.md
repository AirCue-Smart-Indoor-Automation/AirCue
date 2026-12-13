# ESP32 sensor node (DHT11 + MQ135)

**Status: written, not compiled, not flashed.** Verify on hardware before relying on it.

Prints a JSON line every 5 s, for example `{"t":27,"h":55,"gas":812}`:

- `t` °C and `h` %RH from the DHT11 (whole numbers, accuracy about ±2 °C / ±5 %RH).
- `gas` raw 12-bit ADC value of the MQ135 (0-4095), averaged over 16 reads. Omitted for the first
  2 minutes after power-up. The MQ135 really needs much longer to stabilise; the device's air index
  is relative to the room's own baseline, so give it a day before trusting it.
- A field is omitted when its sensor fails; if every sensor fails nothing is printed.

## Wiring

| Part | ESP32 |
|---|---|
| DHT11 data | GPIO4 (3.3 V power, pull-up on data if the module has none) |
| MQ135 AO | GPIO34 **through a voltage divider** (MQ135 runs on 5 V; AO can exceed the ESP32's 3.3 V limit) |
| MQ135 VCC | 5 V (VIN) |
| GND | common ground |

## Build and flash

```
pip install platformio
cd firmware/esp32_sensors
pio run -t upload
pio device monitor      # should show one JSON line every 5 seconds
```

Then connect the ESP32's USB (or UART) to the main board and run
`aircue assistant serve-ble --sensor-port /dev/ttyUSB1`.
