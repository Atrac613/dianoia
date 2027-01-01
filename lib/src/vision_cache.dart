/// Optional, disposable Q8 matrices for a verified VL bundle. The layout is
/// derived from the model, never from offsets supplied by the cache file.
library;

import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'native.dart';
import 'sha256.dart';

/// Byte offsets of one quantized matrix inside a mapped [VisionCache] file.
typedef VisionCacheEntry = ({
  String format,
  int rows,
  int cols,
  int qsOffset,
  int scalesOffset,
});

/// A verified [VisionCache] file mapping and its 64-byte aligned tensor layout.
final class VisionCacheMapping {
  VisionCacheMapping(this.file, this.entries);

  final MappedFile file;
  final Map<String, VisionCacheEntry> entries;
}

final class VisionCache {
  VisionCache(String directory, String weightsHash, String configHash)
    : path = File('$directory/vision-q8.cache').absolute.path,
      _key = 'vision-q8-v2:$weightsHash:$configHash';

  final String path;
  final String _key;

  static final _zeros = Uint8List(64);
  static int _align64(int offset) => (offset + 63) & ~63;

  // Matrix order, names, shapes and 64-byte aligned payloads (so GPU backends
  // can wrap the file directly) are part of the digest. Each matrix stores
  // int8 values then one float32 scale per block of 32. The final 64 bytes
  // hold the hex digest, including the verified source identity.
  Sha256Hasher _hasher() => Sha256Hasher()..add(utf8.encode(_key));

  VisionCacheMapping? read(
    Map<String, List<int>> shapes,
    Map<String, NativeMatrix> matrices,
  ) {
    if (shapes.isEmpty ||
        FileSystemEntity.typeSync(path, followLinks: false) !=
            FileSystemEntityType.file) {
      return null;
    }
    final file = MappedFile.open(path);
    if (file == null) return null;
    var valid = false;
    try {
      final hash = _hasher();
      final entries = <String, VisionCacheEntry>{};
      var offset = 0;
      for (final entry in shapes.entries) {
        final rows = entry.value[0], cols = entry.value[1];
        final count = rows * cols;
        final scaleBytes = count ~/ 8;
        final qsOffset = _align64(offset);
        final scalesOffset = _align64(qsOffset + count);
        final end = scalesOffset + scaleBytes;
        final span = end - offset;
        if (end > file.length - 64 || span > MappedFile.maxView) {
          return null;
        }
        hash.add(utf8.encode('${entry.key}:$rows:$cols:'));
        hash.add(file.bytes(offset, span));
        matrices[entry.key] = NativeQ8Matrix.fromPointers(
          rows,
          cols,
          (file.address + qsOffset).cast<Int8>(),
          (file.address + scalesOffset).cast<Float>(),
        );
        entries[entry.key] = (
          format: 'q8',
          rows: rows,
          cols: cols,
          qsOffset: qsOffset,
          scalesOffset: scalesOffset,
        );
        offset = end;
      }
      if (file.length != offset + 64 ||
          String.fromCharCodes(file.bytes(offset, 64)) != hash.close()) {
        return null;
      }
      valid = true;
      return VisionCacheMapping(file, Map.unmodifiable(entries));
    } finally {
      if (!valid) {
        matrices.clear();
        file.release();
      }
    }
  }

  /// Publish only complete files. Each writer gets a separate staging
  /// directory on the same volume, even with concurrent model instances.
  void write(Map<String, NativeMatrix> matrices) {
    if (matrices.isEmpty) return;
    try {
      final type = FileSystemEntity.typeSync(path, followLinks: false);
      if (type != FileSystemEntityType.notFound &&
          type != FileSystemEntityType.file) {
        return;
      }
      final staging = File(path).parent.createTempSync('.vision-q8-');
      try {
        final temp = File('${staging.path}/weights');
        final out = temp.openSync(mode: FileMode.write);
        try {
          final hash = _hasher();
          var offset = 0;
          void pad64() {
            final pad = _align64(offset) - offset;
            if (pad == 0) return;
            final slice = Uint8List.sublistView(_zeros, 0, pad);
            hash.add(slice);
            out.writeFromSync(slice);
            offset += pad;
          }

          for (final entry in matrices.entries) {
            final m = entry.value;
            hash.add(utf8.encode('${entry.key}:${m.rows}:${m.cols}:'));
            for (final bytes in [m.qsBytes, m.scaleBytes]) {
              pad64();
              hash.add(bytes);
              out.writeFromSync(bytes);
              offset += bytes.length;
            }
          }
          out.writeStringSync(hash.close());
        } finally {
          out.closeSync();
        }
        temp.renameSync(path);
      } finally {
        staging.deleteSync(recursive: true);
      }
    } on FileSystemException {
      // A read-only bundle or full disk must still support image chat.
    }
  }
}
