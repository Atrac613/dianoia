// The C SHA-256 against package:crypto and published digests.
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:crypto/crypto.dart' as crypto;
import 'package:dianoia/src/native.dart';
import 'package:dianoia/src/sha256.dart';
import 'package:test/test.dart';

String _hash(Sha256Backend backend, Iterable<List<int>> pieces) {
  final hasher = Sha256Hasher(backend: backend);
  pieces.forEach(hasher.add);
  return hasher.close();
}

void main() {
  final rng = math.Random(5);
  final data = Uint8List.fromList([
    for (var i = 0; i < 200000; i++) rng.nextInt(256),
  ]);

  test('C is used exactly where the kernels are', () {
    expect(
      Sha256Backend.best,
      NativeKernels.isAvailable ? Sha256Backend.native : Sha256Backend.dart,
    );
  });

  for (final backend in Sha256Backend.values) {
    group(
      backend.name,
      () {
        test('gives the digests of FIPS 180-2', () {
          for (final (text, digest) in [
            (
              '',
              'e3b0c44298fc1c149afbf4c8996fb924'
                  '27ae41e4649b934ca495991b7852b855',
            ),
            (
              'abc',
              'ba7816bf8f01cfea414140de5dae2223'
                  'b00361a396177a9cb410ff61f20015ad',
            ),
            (
              'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq',
              '248d6a61d20638b8e5c026930c3e6039'
                  'a33ce45964ff2167f6ecedd419db06c1',
            ),
            (
              'a' * 1000000,
              'cdc76e5c9914fb9281a1c7e284d73e67'
                  'f1809a48a497200e046d39ccc7112cd0',
            ),
          ]) {
            expect(_hash(backend, [ascii.encode(text)]), digest);
          }
        });

        test('agrees with package:crypto at every length to three blocks', () {
          for (var n = 0; n <= 192; n++) {
            final bytes = Uint8List.sublistView(data, 1, 1 + n);
            expect(
              _hash(backend, [bytes]),
              crypto.sha256.convert(bytes).toString(),
              reason: '$n bytes',
            );
          }
        });

        test('does not depend on how the bytes are cut', () {
          final whole = crypto.sha256.convert(data).toString();
          for (final longest in [1, 7, 63, 64, 65, 130, 5000]) {
            final pieces = <List<int>>[];
            for (var at = 0; at < data.length;) {
              final end = math.min(data.length, at + rng.nextInt(longest + 1));
              // Lists that are not Uint8List are allowed too.
              pieces.add(
                pieces.length.isEven
                    ? Uint8List.sublistView(data, at, end)
                    : data.sublist(at, end).toList(),
              );
              at = end;
            }
            expect(
              _hash(backend, pieces),
              whole,
              reason: 'up to $longest bytes',
            );
          }
        });

        test('reads files, and stops when told to', () async {
          final dir = Directory.systemTemp.createTempSync('sha256');
          addTearDown(() => dir.deleteSync(recursive: true));
          for (final bytes in [
            Uint8List(0),
            data,
            Uint8List(3 << 20)..setAll(12345, data),
          ]) {
            final file = File('${dir.path}/data')..writeAsBytesSync(bytes);
            var checks = 0;
            expect(
              await sha256OfFile(file, check: () => checks++, backend: backend),
              crypto.sha256.convert(bytes).toString(),
            );
            expect(checks, greaterThanOrEqualTo((bytes.length >> 20) + 1));
          }
          var checks = 0;
          await expectLater(
            sha256OfFile(
              File('${dir.path}/data'),
              check: () => ++checks == 2 ? throw const _Stopped() : null,
              backend: backend,
            ),
            throwsA(isA<_Stopped>()),
          );
          expect(checks, 2);
        });
      },
      skip: backend != Sha256Backend.dart && !NativeKernels.isAvailable
          ? 'no native kernels here'
          : false,
    );
  }
}

final class _Stopped implements Exception {
  const _Stopped();
}
