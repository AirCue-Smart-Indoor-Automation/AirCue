// AirCue ESP32 sensor node: DHT11 (temperature, humidity) + MQ135 (gas).
// Prints one JSON line per sample on the serial port, read by aircue.assistant.sensors.parse_line:
//   {"t":27,"h":55,"gas":812}
// A field is left out when its sensor failed, so the device never stores a fake value.
//
// NOT yet compiled or run on hardware. Check pins and the MQ135 voltage divider before powering up.

#include <Arduino.h>
#include <DHT.h>

// ---- wiring (change here if your board differs) -------------------------------------------
static const uint8_t DHT_PIN = 4;      // DHT11 data (3.3 V supply, 10k pull-up to 3.3 V if bare sensor)
static const uint8_t MQ135_PIN = 34;   // MQ135 AO via a voltage divider; GPIO34 is ADC1, input only
// MQ135 is powered from 5 V and its AO can reach ~5 V. The ESP32 ADC tolerates 3.3 V at most, so use a
// divider (e.g. 10k from AO to the pin, 20k from the pin to GND gives x0.67) or you can damage the chip.

static const uint32_t SAMPLE_MS = 5000;        // DHT11 must not be read faster than once per second
static const uint32_t MQ135_WARMUP_MS = 120000; // gas is not reported for the first 2 minutes
static const uint8_t ADC_AVG = 16;              // average several ADC reads to reduce noise

DHT dht(DHT_PIN, DHT11);
static uint32_t lastSample = 0;

static int readGasRaw() {
  uint32_t sum = 0;
  for (uint8_t i = 0; i < ADC_AVG; i++) {
    sum += analogRead(MQ135_PIN);  // 0..4095 (12 bit)
    delay(2);
  }
  return (int)(sum / ADC_AVG);
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(MQ135_PIN, ADC_11db);  // full 0..~3.1 V range
  dht.begin();
  lastSample = millis() - SAMPLE_MS;  // first sample right away
}

void loop() {
  const uint32_t now = millis();
  if (now - lastSample < SAMPLE_MS) {
    delay(20);
    return;
  }
  lastSample = now;

  const float t = dht.readTemperature();  // NaN on failure
  const float h = dht.readHumidity();
  const bool tOk = !isnan(t), hOk = !isnan(h);
  const bool gasOk = now >= MQ135_WARMUP_MS;

  char buf[80];
  size_t n = 0;
  n += snprintf(buf + n, sizeof(buf) - n, "{");
  bool first = true;
  if (tOk) { n += snprintf(buf + n, sizeof(buf) - n, "%s\"t\":%.0f", first ? "" : ",", t); first = false; }
  if (hOk) { n += snprintf(buf + n, sizeof(buf) - n, "%s\"h\":%.0f", first ? "" : ",", h); first = false; }
  if (gasOk) { n += snprintf(buf + n, sizeof(buf) - n, "%s\"gas\":%d", first ? "" : ",", readGasRaw()); first = false; }
  snprintf(buf + n, sizeof(buf) - n, "}");

  if (!first) Serial.println(buf);  // nothing valid -> stay silent; the Pi treats old data as stale
}
