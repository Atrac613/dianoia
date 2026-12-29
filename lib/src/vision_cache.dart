/// Optional, disposable Q8 matrices for a verified VL bundle. The layout is
/// derived from the model, never from offsets supplied by the cache file.
library;

import 'dart:convert';
import 'dart:ffi';
import 'dart:io';

import 'native.dart';
import 'sha256.dart';

final class VisionCache {
  VisionCache(String directory, String weightsHash, String configHash)
    : path = File('$directory/vision-q8.cache').absolute.path,
      _key = 'vision-q8-v1:$weightsHash:$configHash';

  final String path;
  final String _key;

  // Matrix order, names and shapes are part of the digest. Each matrix
  // stores int8 values then one float32 scale per block of 32. The final
  // 64 bytes hold the hex digest, including the verified source identity.
  Sha256Hasher _hasher() => Sha256Hasher()..add(utf8.encode(_key));

  MappedFile? read(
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
      var offset = 0;
      for (final entry in shapes.entries) {
        final rows = entry.value[0], cols = entry.value[1];
        final count = rows * cols;
        final bytes = count + count ~/ 8;
        if (bytes > file.length - 64 - offset || bytes > MappedFile.maxView) {
          return null;
        }
        hash.add(utf8.encode('${entry.key}:$rows:$cols:'));
        hash.add(file.bytes(offset, bytes));
        matrices[entry.key] = NativeQ8Matrix.fromPointers(
          rows,
          cols,
          (file.address + offset).cast<Int8>(),
          (file.address + offset + count).cast<Float>(),
        );
        offset += bytes;
      }
      if (file.length != offset + 64 ||
          String.fromCharCodes(file.bytes(offset, 64)) != hash.close()) {
        return null;
      }
      valid = true;
      return file;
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
          for (final entry in matrices.entries) {
            final m = entry.value;
            hash.add(utf8.encode('${entry.key}:${m.rows}:${m.cols}:'));
            for (final bytes in [m.qsBytes, m.scaleBytes]) {
              hash.add(bytes);
              out.writeFromSync(bytes);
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
