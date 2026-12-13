import 'dart:convert';

import 'package:aircue_app/models.dart';
import 'package:aircue_app/protocol.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  for (final mtu in [minMtu, 64, 185]) {
    for (final size in [0, 1, 17, 500, 5000]) {
      test('chunk roundtrip mtu=$mtu size=$size', () {
        final data = List<int>.generate(size, (i) => i % 256);
        final chunks = chunkMessage(data, mtu);
        expect(chunks.every((c) => c.length <= mtu - attOverhead), isTrue);
        final r = Reassembler();
        List<int>? out;
        for (final c in chunks) {
          out = r.feed(c);
        }
        expect(out, data);
      });
    }
  }

  test('out of order chunk rejected, reassembler recovers', () {
    final r = Reassembler();
    final chunks = chunkMessage(List.filled(100, 120), minMtu);
    expect(() => r.feed(chunks[1]), throwsA(isA<ProtocolError>()));
    List<int>? out;
    for (final c in chunks) {
      out = r.feed(c);
    }
    expect(out!.length, 100);
    expect(() => r.feed([0]), throwsA(isA<ProtocolError>()));
  });

  test('header matches the Python side: single chunk is 0x8000', () {
    final c = chunkMessage([65], 64).single;
    expect(c.sublist(0, 2), [0x80, 0x00]);
    expect(c[2], 65);
  });

  test('request encodes id, op and utf-8 args', () {
    final j = jsonDecode(utf8.decode(encodeRequest(3, 'command', {'text': 'पंखा चालू करो'}))) as Map;
    expect(j['id'], 3);
    expect(j['args']['text'], 'पंखा चालू करो');
  });

  test('persona json roundtrip', () {
    final j = {
      'name': 'AirCue', 'wake_words': ['hey aircue'], 'require_wake_word': true,
      'language': 'auto', 'tone': 'calm', 'voice_id': 'default', 'speaking_rate': 1.0,
    };
    expect(Persona.fromJson(j).toJson(), j);
  });
}
