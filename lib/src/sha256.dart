/// SHA-256 of files of gigabytes, computed in C (src/c/lab_sha256.c) where the
/// package has native kernels and by package:crypto elsewhere.
///
/// An installed model is checked in full before it is loaded. In Dart that ran
/// at 143 MB/s on an M2 Max, 10 s for LFM3-Omni Q4.
@DefaultAsset('package:dianoia/kernels')
library;

import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:crypto/crypto.dart' as crypto;

import 'native.dart';

@Native<Void Function(Pointer<Uint32>, Pointer<Uint8>, Int64, Int64)>(
  symbol: 'lab_sha256',
  isLeaf: true,
)
external void _sha256(
  Pointer<Uint32> state,
  Pointer<Uint8> data,
  int blocks,
  int portable,
);

/// How a [Sha256Hasher] computes; every one gives the same digest.
enum Sha256Backend {
  /// C, with the CPU's SHA-256 instructions if it has them.
  native,

  /// C without those instructions.
  portable,

  /// package:crypto.
  dart;

  static final Sha256Backend best = _hasNative ? native : dart;

  // A library opened from a path may predate the function.
  static bool get _hasNative {
    if (!NativeKernels.isAvailable) return false;
    try {
      _sha256(Uint32List(8).address, Uint8List(1).address, 0, 0);
      return true;
    } on ArgumentError {
      return false;
    }
  }
}

/// Bytes in, in pieces of any size, and their SHA-256 out.
final class Sha256Hasher {
  Sha256Hasher({Sha256Backend? backend})
    : _backend = backend ?? Sha256Backend.best {
    if (_backend == Sha256Backend.dart) {
      _dart = crypto.sha256.startChunkedConversion(_digest);
    }
  }

  static const _block = 64;

  final Sha256Backend _backend;
  final _digest = _DigestSink();
  late final ByteConversionSink _dart;

  final _state = Uint32List.fromList(const [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, //
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  // The start of a block whose end has not arrived.
  final _held = Uint8List(_block);
  int _heldBytes = 0;
  int _length = 0;

  void add(List<int> data) {
    if (_backend == Sha256Backend.dart) return _dart.add(data);
    final bytes = data is Uint8List ? data : Uint8List.fromList(data);
    _length += bytes.length;
    var at = 0;
    if (_heldBytes > 0) {
      at = _block - _heldBytes;
      if (at > bytes.length) at = bytes.length;
      _held.setRange(_heldBytes, _heldBytes + at, bytes);
      _heldBytes += at;
      if (_heldBytes < _block) return;
      _compress(_held);
      _heldBytes = 0;
    }
    final whole = (bytes.length - at) ~/ _block * _block;
    if (whole > 0) {
      _compress(Uint8List.sublistView(bytes, at, at + whole));
      at += whole;
    }
    _heldBytes = bytes.length - at;
    _held.setRange(0, _heldBytes, bytes, at);
  }

  /// The digest in lowercase hex. Nothing can be added after it.
  String close() {
    if (_backend == Sha256Backend.dart) {
      _dart.close();
      return _digest.value.toString();
    }
    final bits = _length * 8;
    // A one bit, zeros, and the length in the last eight bytes of a block.
    final padding = Uint8List((_heldBytes < 56 ? 64 : 128) - _heldBytes);
    padding[0] = 0x80;
    ByteData.sublistView(padding).setUint64(padding.length - 8, bits);
    add(padding);
    return [
      for (final word in _state) word.toRadixString(16).padLeft(8, '0'),
    ].join();
  }

  void _compress(Uint8List blocks) => _sha256(
    _state.address,
    blocks.address,
    blocks.length ~/ _block,
    _backend == Sha256Backend.portable ? 1 : 0,
  );
}

final class _DigestSink implements Sink<crypto.Digest> {
  late crypto.Digest value;

  @override
  void add(crypto.Digest data) => value = data;

  @override
  void close() {}
}

/// The SHA-256 of [file] in lowercase hex. [check] is called before each
/// megabyte and may throw to stop.
Future<String> sha256OfFile(
  File file, {
  void Function()? check,
  Sha256Backend? backend,
}) async {
  final hasher = Sha256Hasher(backend: backend);
  final input = await file.open();
  try {
    final buffer = Uint8List(1 << 20);
    while (true) {
      check?.call();
      final read = await input.readInto(buffer);
      if (read == 0) return hasher.close();
      hasher.add(Uint8List.sublistView(buffer, 0, read));
    }
  } finally {
    await input.close();
  }
}

/// Verifies every `(relativePath, expectedSha256)` entry under [directory].
///
/// The largest file is hashed on the caller isolate so [check] runs before
/// each megabyte; remaining files are hashed in parallel on a worker isolate.
/// Waits for the worker isolate to close its files even on failure or
/// cancellation. Throws [FormatException] prefixed with [errorPrefix] when any
/// digest differs.
Future<void> verifySha256Files(
  String directory,
  Map<String, String> expected,
  String errorPrefix, {
  void Function()? check,
}) async {
  check?.call();
  if (expected.isEmpty) return;
  late String primary;
  var maxBytes = -1;
  for (final name in expected.keys) {
    final size = File('$directory/$name').lengthSync();
    if (size > maxBytes) {
      maxBytes = size;
      primary = name;
    }
  }
  final rest = <String, String>{
    for (final e in expected.entries)
      if (e.key != primary) e.key: e.value,
  };
  Object? workerError;
  StackTrace? workerStack;
  final worker = rest.isEmpty
      ? Future<void>.value()
      : Isolate.run(
          () => _verifySequential(directory, rest, errorPrefix),
        ).then<void>(
          (_) {},
          onError: (Object error, StackTrace stack) {
            workerError = error;
            workerStack = stack;
          },
        );
  try {
    final hash = await sha256OfFile(File('$directory/$primary'), check: check);
    if (hash != expected[primary]) {
      throw FormatException('$errorPrefix: $primary');
    }
  } finally {
    await worker;
  }
  if (workerError != null) {
    Error.throwWithStackTrace(workerError!, workerStack!);
  }
  check?.call();
}

Future<void> _verifySequential(
  String directory,
  Map<String, String> expected,
  String errorPrefix,
) async {
  for (final e in expected.entries) {
    final hash = await sha256OfFile(File('$directory/${e.key}'));
    if (hash != e.value) {
      throw FormatException('$errorPrefix: ${e.key}');
    }
  }
}
