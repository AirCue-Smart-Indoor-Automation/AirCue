# AirCue app (Flutter)

Phone app for the AirCue classroom assistant. It connects to the device over Bluetooth LE and needs
no internet. Protocol: see `../docs/ASSISTANT.md` and `lib/protocol.dart`.

**Status: source only. Not built, not run on a phone, not tested against a device.** Flutter was not
installed where this was written. `test/protocol_test.dart` mirrors the tested Python framing.

## First-time setup

```
cd app
flutter create . --platforms=android,ios   # generates android/ and ios/ (keeps lib/ and test/)
flutter pub get
flutter test
flutter run
```

Add Bluetooth permissions after `flutter create`:

- Android `android/app/src/main/AndroidManifest.xml`: `BLUETOOTH_SCAN`, `BLUETOOTH_CONNECT`
  (`minSdkVersion 21`; `flutter_blue_plus` documents the exact entries).
- iOS `ios/Runner/Info.plist`: `NSBluetoothAlwaysUsageDescription`.

## Screens

Pair (scan + optional PIN), Home (outdoor air level, one tile per appliance with on/off,
confirmation dialogs for risky actions), Voice (name, wake words, language, tone, speed, save to
device, try a command), Activity (audit log from the device).

## Not done yet

Add/edit appliances and radio codes from the app (currently `configs/assistant.yaml` on the device),
live audio streaming from the phone, notifications, an app icon and a tested layout on real phones.
