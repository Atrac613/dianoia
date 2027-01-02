/// Reading llama.cpp's GGUF files, and importing LFM3, Qwen3 and Llama
/// GGUFs into this engine's bundle layout.
///
/// GGUF: magic `GGUF`, version, tensor and metadata counts, metadata as
/// typed key-value pairs, tensor infos (name, dims with the fastest first,
/// type, offset), then tensor data from the next multiple of
/// `general.alignment` (32 by default). Supported tensor types: F32, F16,
/// BF16, Q4_0, Q8_0, Q4_K, Q5_K and Q6_K.
library;

import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'config.dart';
import 'hf_import.dart';
import 'native.dart';
import 'q8_cache.dart';
import 'quant.dart';
import 'safetensors.dart';
import 'text_bundle.dart';

enum GgufType {
  f32(0, 1, 4),
  f16(1, 1, 2),
  bf16(30, 1, 2),
  q4_0(2, 32, 18),
  q8_0(8, 32, 34),
  q4K(12, 256, 144),
  q5K(13, 256, 176),
  q6K(14, 256, 210);

  const GgufType(this.id, this.blockValues, this.blockBytes);

  final int id;
  final int blockValues;
  final int blockBytes;
}

final class GgufTensor {
  GgufTensor(this.name, this.dims, this.type, this.offset);

  final String name;

  /// Fastest-varying first: a [rows, cols] matrix is `[cols, rows]`.
  final List<int> dims;
  final GgufType type;

  /// Absolute offset of the data in the file.
  final int offset;

  int get values => dims.fold(1, (a, b) => a * b);
  int get bytes => values ~/ type.blockValues * type.blockBytes;
}

final class GgufFile {
  GgufFile._(this._file, this.metadata, this.tensors, this._unsupportedTypes);

  /// Maps and parses [path]. Needs the native kernels (for the mapping).
  factory GgufFile.open(String path) {
    final file =
        MappedFile.open(path) ??
        (throw FileSystemException('cannot map', path));
    try {
      // Only the header is parsed here, so view no more of the file than
      // one view may hold (MappedFile.maxView): Qwen3-1.7B's GGUF is 1.8 GB.
      final data = ByteData.sublistView(
        file.bytes(0, math.min(file.length, MappedFile.maxView)),
      );
      var at = 0;
      // Each reader returns the value at the cursor and moves past it.
      T read<T>(int size, T Function(int offset) get) {
        if (size < 0 || at + size > data.lengthInBytes) {
          throw const FormatException('truncated GGUF metadata');
        }
        at += size;
        return get(at - size);
      }

      int u32() => read(4, (o) => data.getUint32(o, Endian.little));
      int u64() => read(8, (o) => data.getUint64(o, Endian.little));
      String str() {
        final n = u64();
        if (n > file.length - at) {
          throw const FormatException('truncated GGUF string');
        }
        at += n;
        return utf8.decode(file.bytes(at - n, n), allowMalformed: true);
      }

      if (utf8.decode(file.bytes(0, 4)) != 'GGUF') {
        throw FormatException('$path is not GGUF');
      }
      at = 4;
      final version = u32();
      if (version < 2) throw FormatException('GGUF version $version');
      final tensorCount = u64();
      final kvCount = u64();

      // Scalars as their values; arrays are skipped and kept as their length.
      Object? value(int type) {
        switch (type) {
          case 0 || 1 || 7:
            return read(1, data.getUint8);
          case 2 || 3:
            return read(2, (o) => data.getUint16(o, Endian.little));
          case 4:
            return u32();
          case 5:
            return read(4, (o) => data.getInt32(o, Endian.little));
          case 6:
            return read(4, (o) => data.getFloat32(o, Endian.little));
          case 8:
            return str();
          case 9:
            final elementType = u32();
            final n = u64();
            for (var i = 0; i < n; i++) {
              value(elementType);
            }
            return n;
          case 10:
            return u64();
          case 11:
            return read(8, (o) => data.getInt64(o, Endian.little));
          case 12:
            return read(8, (o) => data.getFloat64(o, Endian.little));
        }
        throw FormatException('GGUF metadata type $type');
      }

      final metadata = <String, Object?>{};
      for (var i = 0; i < kvCount; i++) {
        final key = str();
        metadata[key] = value(u32());
      }
      final infos = <(String, List<int>, int, int)>[];
      for (var i = 0; i < tensorCount; i++) {
        final name = str();
        final dims = [for (var d = u32(); d > 0; d--) u64()];
        infos.add((name, dims, u32(), u64()));
      }
      final alignment = (metadata['general.alignment'] ?? 32) as int;
      if (alignment <= 0 || (alignment & (alignment - 1)) != 0) {
        throw const FormatException('invalid GGUF alignment');
      }
      final dataStart = (at + alignment - 1) ~/ alignment * alignment;
      final tensors = <String, GgufTensor>{};
      final unsupportedTypes = <String, int>{};
      for (final (name, dims, typeId, offset) in infos) {
        final type = GgufType.values.where((t) => t.id == typeId).firstOrNull;
        if (type == null) {
          unsupportedTypes[name] = typeId;
          continue; // a type this importer never needs
        }
        final tensor = GgufTensor(name, dims, type, dataStart + offset);
        if (tensors.containsKey(name) ||
            dims.isEmpty ||
            dims.any((n) => n <= 0) ||
            tensor.values % type.blockValues != 0 ||
            offset % alignment != 0 ||
            tensor.offset < dataStart ||
            tensor.offset + tensor.bytes > file.length) {
          throw FormatException('invalid GGUF tensor bounds: $name');
        }
        tensors[name] = tensor;
      }
      return GgufFile._(file, metadata, tensors, unsupportedTypes);
    } catch (_) {
      file.release();
      rethrow;
    }
  }

  final MappedFile _file;
  final Map<String, Object?> metadata;
  final Map<String, GgufTensor> tensors;
  final Map<String, int> _unsupportedTypes;

  Uint8List bytes(GgufTensor t) => bytesRange(t, 0, t.bytes);

  /// A slice of [t]'s raw bytes, starting at [byteOffset] for [byteLength]
  /// bytes, staying within [MappedFile.maxView] even when [t] exceeds it.
  Uint8List bytesRange(GgufTensor t, int byteOffset, int byteLength) {
    if (byteOffset < 0 ||
        byteLength < 0 ||
        byteOffset > t.bytes ||
        byteLength > t.bytes - byteOffset ||
        t.offset < 0 ||
        t.offset + byteOffset + byteLength > _file.length) {
      throw FormatException('GGUF tensor exceeds file: ${t.name}');
    }
    return _file.bytes(t.offset + byteOffset, byteLength);
  }

  GgufTensor tensorAny(String name, List<int> dims) {
    final t = tensors[name];
    if (t == null) {
      final unsupported = _unsupportedTypes[name];
      if (unsupported != null) {
        throw StateError(
          'GGUF tensor $name has unsupported ggml type $unsupported',
        );
      }
      throw StateError('GGUF lacks $name');
    }
    if (t.dims.join(',') != dims.join(',')) {
      throw StateError('$name is ${t.type.name} ${t.dims}, expected $dims');
    }
    return t;
  }

  GgufTensor tensor(String name, GgufType type, List<int> dims) {
    final t = tensorAny(name, dims);
    if (t.type != type) {
      throw StateError(
        '$name is ${t.type.name} ${t.dims}, expected ${type.name} $dims',
      );
    }
    return t;
  }

  /// Releases the mapped GGUF after all tensor views have been consumed.
  /// The mapping is shared by path, so a second close must not give back
  /// another opener's reference.
  void close() {
    if (_closed) return;
    _closed = true;
    _file.release();
  }

  bool _closed = false;

  /// An F32 tensor's values, copied.
  Float32List f32(GgufTensor t) =>
      Float32List.fromList(Float32List.sublistView(bytes(t)));

  /// A floating-point tensor's values (F32, F16 or BF16), widened to float32.
  Float32List readFloats(GgufTensor t) {
    if (t.type == GgufType.f32) return f32(t);
    final raw = bytes(t);
    final out = Float32List(t.values);
    switch (t.type) {
      case GgufType.f16:
        for (var i = 0; i < out.length; i++) {
          out[i] = halfToDouble(raw[2 * i] | raw[2 * i + 1] << 8);
        }
      case GgufType.bf16:
        final words = Uint32List.view(out.buffer);
        for (var i = 0; i < out.length; i++) {
          words[i] = (raw[2 * i] | raw[2 * i + 1] << 8) << 16;
        }
      default:
        throw StateError('${t.name} is ${t.type.name}, expected float tensor');
    }
    return out;
  }
}

/// Q4_0 blocks (half scale, then 16 nibble bytes) split into the engine's
/// nibble and scale arrays (lab_native.c); the nibble order is GGUF's.
CachedMatrix splitQ4_0(Uint8List blocks, int rows, int cols) {
  final count = rows * cols ~/ 32;
  final qs = Uint8List(count * 16);
  final scales = Uint8List(count * 2);
  for (var b = 0; b < count; b++) {
    scales[2 * b] = blocks[18 * b];
    scales[2 * b + 1] = blocks[18 * b + 1];
    qs.setRange(16 * b, 16 * b + 16, blocks, 18 * b + 2);
  }
  return _RawMatrix('q4', rows, cols, qs, scales);
}

/// Extracts the 6-bit sub-block scale and min for sub-block [j] (0..7)
/// from the 12-byte packed `scales` array of a Q4_K / Q5_K super-block
/// (ggml's `get_scale_min_k4`).
(int, int) _scaleMinK4(int j, Uint8List data, int base) {
  if (j < 4) {
    return (data[base + j] & 63, data[base + j + 4] & 63);
  }
  return (
    (data[base + j + 4] & 0x0f) | ((data[base + j - 4] >> 6) << 4),
    (data[base + j + 4] >> 4) | ((data[base + j] >> 6) << 4),
  );
}

/// Dequantizes [count] Q4_K super-blocks (256 values each, 144 bytes)
/// starting at block [first] into [out] at [offset], as ggml's
/// `dequantize_row_q4_K`.
void dequantizeQ4K(
  Uint8List data,
  int first,
  int count,
  Float32List out,
  int offset,
) {
  for (var b = first; b < first + count; b++) {
    final base = b * 144;
    final d = halfToDouble(data[base] | data[base + 1] << 8);
    final dmin = halfToDouble(data[base + 2] | data[base + 3] << 8);
    final scBase = base + 4;
    var q = base + 16;
    var y = offset + (b - first) * 256;
    var isIdx = 0;
    for (var j = 0; j < 256; j += 64) {
      final (sc1, m1) = _scaleMinK4(isIdx, data, scBase);
      final (sc2, m2) = _scaleMinK4(isIdx + 1, data, scBase);
      final d1 = d * sc1;
      final min1 = dmin * m1;
      final d2 = d * sc2;
      final min2 = dmin * m2;
      for (var l = 0; l < 32; l++) {
        out[y + l] = d1 * (data[q + l] & 0x0f) - min1;
      }
      for (var l = 0; l < 32; l++) {
        out[y + 32 + l] = d2 * (data[q + l] >> 4) - min2;
      }
      y += 64;
      q += 32;
      isIdx += 2;
    }
  }
}

/// Dequantizes [count] Q5_K super-blocks (256 values each, 176 bytes)
/// starting at block [first] into [out] at [offset], as ggml's
/// `dequantize_row_q5_K`.
void dequantizeQ5K(
  Uint8List data,
  int first,
  int count,
  Float32List out,
  int offset,
) {
  for (var b = first; b < first + count; b++) {
    final base = b * 176;
    final d = halfToDouble(data[base] | data[base + 1] << 8);
    final dmin = halfToDouble(data[base + 2] | data[base + 3] << 8);
    final scBase = base + 4;
    final qh = base + 16;
    var q = base + 48;
    var y = offset + (b - first) * 256;
    var isIdx = 0;
    var u1 = 1;
    var u2 = 2;
    for (var j = 0; j < 256; j += 64) {
      final (sc1, m1) = _scaleMinK4(isIdx, data, scBase);
      final (sc2, m2) = _scaleMinK4(isIdx + 1, data, scBase);
      final d1 = d * sc1;
      final min1 = dmin * m1;
      final d2 = d * sc2;
      final min2 = dmin * m2;
      for (var l = 0; l < 32; l++) {
        final hi1 = (data[qh + l] & u1) != 0 ? 16 : 0;
        out[y + l] = d1 * ((data[q + l] & 0x0f) + hi1) - min1;
      }
      for (var l = 0; l < 32; l++) {
        final hi2 = (data[qh + l] & u2) != 0 ? 16 : 0;
        out[y + 32 + l] = d2 * ((data[q + l] >> 4) + hi2) - min2;
      }
      y += 64;
      q += 32;
      isIdx += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

/// Dequantizes [count] Q6_K super-blocks (256 values each) starting at
/// block [first] into [out] at [offset], as ggml's dequantize_row_q6_K.
void dequantizeQ6K(
  Uint8List data,
  int first,
  int count,
  Float32List out,
  int offset,
) {
  final sc = Int8List.sublistView(data);
  for (var b = first; b < first + count; b++) {
    final base = b * 210;
    final d = halfToDouble(data[base + 208] | data[base + 209] << 8);
    var y = offset + (b - first) * 256;
    var ql = base, qh = base + 128, s = base + 192;
    for (var half = 0; half < 2; half++) {
      for (var l = 0; l < 32; l++) {
        final i = l ~/ 16;
        final h = data[qh + l];
        final q1 = (data[ql + l] & 15 | (h & 3) << 4) - 32;
        final q2 = (data[ql + l + 32] & 15 | (h >> 2 & 3) << 4) - 32;
        final q3 = (data[ql + l] >> 4 | (h >> 4 & 3) << 4) - 32;
        final q4 = (data[ql + l + 32] >> 4 | (h >> 6 & 3) << 4) - 32;
        out[y + l] = d * sc[s + i] * q1;
        out[y + l + 32] = d * sc[s + i + 2] * q2;
        out[y + l + 64] = d * sc[s + i + 4] * q3;
        out[y + l + 96] = d * sc[s + i + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      s += 8;
    }
  }
}

final class _RawMatrix implements CachedMatrix {
  _RawMatrix(this.format, this.rows, this.cols, this.qsBytes, this.scaleBytes);

  @override
  final String format;
  @override
  final int rows, cols;
  @override
  final Uint8List qsBytes, scaleBytes;
}

/// Q8_0 blocks (half scale, then 32 int8 values) split into the engine's
/// Q8 values and float scales (lab_native.c). Widening the scale is exact,
/// so the matrix is the GGUF's, value for value.
CachedMatrix splitQ8_0(Uint8List blocks, int rows, int cols) {
  final count = rows * cols ~/ 32;
  if (blocks.length != count * 34) {
    throw ArgumentError('Q8_0 data does not hold a [$rows, $cols] matrix');
  }
  final qs = Uint8List(count * 32);
  final scales = Float32List(count);
  for (var b = 0; b < count; b++) {
    scales[b] = halfToDouble(blocks[34 * b] | blocks[34 * b + 1] << 8);
    qs.setRange(32 * b, 32 * b + 32, blocks, 34 * b + 2);
  }
  return _RawMatrix('q8', rows, cols, qs, scales.buffer.asUint8List());
}

/// Writes an engine bundle for the GGUF checkpoint [ggufPath] into
/// [outDir], with config.json and tokenizer.json from the Hugging Face
/// directory [hfDir] (the same model's). Supports LFM3, Qwen3 and Llama,
/// both tied and untied (`output.weight` -> `lm_head.weight`), across F32,
/// F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K and Q6_K tensors.
///
/// When [weights] is omitted, GGUFs with 4-bit body tensors (`Q4_0` or
/// `Q4_K`, such as Liquid's QAD Q4_0 or llama.cpp's Q4_K_M) write a Q4
/// bundle (preserving higher-precision `Q6_K`/`Q5_K`/`Q8_0` body tensors
/// as Q8), while `Q8_0`/`Q6_K`/`Q5_K`/float GGUFs write a Q8 bundle.
/// Passing [weights] explicitly (`WeightFormat.q4` or `WeightFormat.q8`)
/// forces all body matrices to that format. Token embeddings and untied
/// LM heads are always stored as Q8.
///
/// Returns lines comparing each imported tensor family with [hfDir]'s
/// weights (relative L2 difference over layers 0-3), which shows the layout
/// is read right: a transposed or reordered tensor differs by about 1.4.
List<String> importGguf(
  String ggufPath,
  String hfDir,
  String outDir, {
  WeightFormat? weights,
}) {
  if (weights != null && !weights.isNative) {
    throw ArgumentError.value(weights, 'weights', 'expected q8 or q4');
  }
  final gguf = GgufFile.open(ggufPath);
  try {
    final c = TextModelConfig.load(hfDir);
    return switch (gguf.metadata['general.architecture']) {
      'lfm3' => _importLfm3(gguf, ggufPath, c, hfDir, outDir, weights),
      'qwen3' => _importQwen3(gguf, ggufPath, c, hfDir, outDir, weights),
      'llama' => _importLlama(gguf, ggufPath, c, hfDir, outDir, weights),
      final other => throw StateError(
        '$ggufPath holds $other, which this importer does not read',
      ),
    };
  } finally {
    gguf.close();
  }
}

/// Target per-tensor cache format (`'q4'` or `'q8'`) for a GGUF matrix.
String _targetMatrixFormat(
  GgufType source, {
  required WeightFormat bundleWeights,
  required bool explicitWeights,
  required bool keepQ8,
}) {
  if (keepQ8 || bundleWeights == WeightFormat.q8) return 'q8';
  if (explicitWeights) return 'q4';
  // In auto-detected Q4 bundles (e.g. Q4_K_M), preserve higher-precision
  // body tensors (Q6_K / Q5_K / Q8_0) as Q8 instead of losing bits to Q4.
  return switch (source) {
    GgufType.q8_0 || GgufType.q6K || GgufType.q5K => 'q8',
    _ => 'q4',
  };
}

/// Maps a Hugging Face half-split Q/K row index [dstRow] to the interleaved
/// row index that llama.cpp's GGUF converter writes for `llama` models.
int _llamaUnpermuteRow(int dstRow, int headDim) {
  final half = headDim >> 1;
  final head = dstRow ~/ headDim;
  final local = dstRow - head * headDim;
  return head * headDim +
      (local < half ? local << 1 : ((local - half) << 1) + 1);
}

/// Dequantizes [count] rows starting at [firstRow] of matrix [t] (with
/// [cols] columns) into [out] starting at index 0, reading only the needed
/// byte range from [gguf]. When [rowMap] is set, destination row `r` reads
/// GGUF row `rowMap(r)` (used to undo llama.cpp's Q/K RoPE row permutation).
void _dequantizeMatrixRows(
  GgufFile gguf,
  GgufTensor t,
  int firstRow,
  int count,
  int cols,
  Float32List out, {
  int Function(int dstRow)? rowMap,
}) {
  if (rowMap != null) {
    for (var r = 0; r < count; r++) {
      _dequantizeContiguousRows(
        gguf,
        t,
        rowMap(firstRow + r),
        1,
        cols,
        out,
        r * cols,
      );
    }
    return;
  }
  _dequantizeContiguousRows(gguf, t, firstRow, count, cols, out, 0);
}

void _dequantizeContiguousRows(
  GgufFile gguf,
  GgufTensor t,
  int firstRow,
  int count,
  int cols,
  Float32List out,
  int outOffset,
) {
  final blocksPerRow = cols ~/ t.type.blockValues;
  final rowBytes = blocksPerRow * t.type.blockBytes;
  final raw = gguf.bytesRange(t, firstRow * rowBytes, count * rowBytes);
  final values = count * cols;
  switch (t.type) {
    case GgufType.f32:
      final aligned = raw.offsetInBytes % 4 == 0
          ? raw
          : Uint8List.fromList(raw);
      out.setRange(
        outOffset,
        outOffset + values,
        Float32List.sublistView(aligned),
      );
    case GgufType.f16:
      for (var i = 0; i < values; i++) {
        out[outOffset + i] = halfToDouble(raw[2 * i] | raw[2 * i + 1] << 8);
      }
    case GgufType.bf16:
      final words = Uint32List.view(
        out.buffer,
        out.offsetInBytes + outOffset * 4,
        values,
      );
      for (var i = 0; i < values; i++) {
        words[i] = (raw[2 * i] | raw[2 * i + 1] << 8) << 16;
      }
    case GgufType.q4_0:
      final blocks = count * blocksPerRow;
      for (var b = 0; b < blocks; b++) {
        final at = 18 * b;
        final d = halfToDouble(raw[at] | raw[at + 1] << 8);
        for (var k = 0; k < 16; k++) {
          final byte = raw[at + 2 + k];
          out[outOffset + 32 * b + k] = d * ((byte & 15) - 8);
          out[outOffset + 32 * b + k + 16] = d * ((byte >> 4) - 8);
        }
      }
    case GgufType.q8_0:
      final blocks = count * blocksPerRow;
      final q = Int8List.sublistView(raw);
      for (var b = 0; b < blocks; b++) {
        final at = 34 * b;
        final d = halfToDouble(raw[at] | raw[at + 1] << 8);
        for (var k = 0; k < 32; k++) {
          out[outOffset + 32 * b + k] = d * q[at + 2 + k];
        }
      }
    case GgufType.q4K:
      dequantizeQ4K(raw, 0, count * blocksPerRow, out, outOffset);
    case GgufType.q5K:
      dequantizeQ5K(raw, 0, count * blocksPerRow, out, outOffset);
    case GgufType.q6K:
      dequantizeQ6K(raw, 0, count * blocksPerRow, out, outOffset);
  }
}

/// Converts [t] into a [CachedMatrix] of [format] (`'q4'` or `'q8'`),
/// copying Q4_0 -> q4 and Q8_0 -> q8 without re-quantizing and streaming
/// row chunks otherwise so large matrices stay within [MappedFile.maxView].
CachedMatrix _convertGgufMatrix(
  GgufFile gguf,
  GgufTensor t,
  int rows,
  int cols,
  String format, {
  int Function(int dstRow)? rowMap,
}) {
  if (format == 'q4' &&
      t.type == GgufType.q4_0 &&
      t.bytes <= MappedFile.maxView) {
    final raw = gguf.bytes(t);
    if (rowMap == null) return splitQ4_0(raw, rows, cols);
    final rowBlocks = cols ~/ 32;
    final rowBytes = rowBlocks * 18;
    final qs = Uint8List(rows * cols ~/ 2);
    final scales = Uint8List(rows * cols ~/ 32 * 2);
    for (var dst = 0; dst < rows; dst++) {
      final srcBase = rowMap(dst) * rowBytes;
      final dstBlockBase = dst * rowBlocks;
      for (var b = 0; b < rowBlocks; b++) {
        final sAt = srcBase + 18 * b;
        final db = dstBlockBase + b;
        scales[2 * db] = raw[sAt];
        scales[2 * db + 1] = raw[sAt + 1];
        qs.setRange(16 * db, 16 * db + 16, raw, sAt + 2);
      }
    }
    return _RawMatrix('q4', rows, cols, qs, scales);
  }
  if (format == 'q8' &&
      t.type == GgufType.q8_0 &&
      t.bytes <= MappedFile.maxView) {
    final raw = gguf.bytes(t);
    if (rowMap == null) return splitQ8_0(raw, rows, cols);
    final rowBlocks = cols ~/ 32;
    final rowBytes = rowBlocks * 34;
    final qs = Uint8List(rows * cols);
    final scales = Float32List(rows * cols ~/ 32);
    for (var dst = 0; dst < rows; dst++) {
      final srcBase = rowMap(dst) * rowBytes;
      final dstBlockBase = dst * rowBlocks;
      for (var b = 0; b < rowBlocks; b++) {
        final sAt = srcBase + 34 * b;
        final db = dstBlockBase + b;
        scales[db] = halfToDouble(raw[sAt] | raw[sAt + 1] << 8);
        qs.setRange(32 * db, 32 * db + 32, raw, sAt + 2);
      }
    }
    return _RawMatrix('q8', rows, cols, qs, scales.buffer.asUint8List());
  }
  final blocksPerRow = cols ~/ t.type.blockValues;
  final rowBytes = blocksPerRow * t.type.blockBytes;
  final chunk = math.max(1, math.min(1024, MappedFile.maxView ~/ rowBytes));
  return format == 'q4'
      ? NativeQ4Matrix.quantizeRows(
          rows,
          cols,
          (first, count, out) => _dequantizeMatrixRows(
            gguf,
            t,
            first,
            count,
            cols,
            out,
            rowMap: rowMap,
          ),
          chunk: chunk,
        )
      : NativeQ8Matrix.quantizeRows(
          rows,
          cols,
          (first, count, out) => _dequantizeMatrixRows(
            gguf,
            t,
            first,
            count,
            cols,
            out,
            rowMap: rowMap,
          ),
          chunk: chunk,
        );
}

/// Produces float32 values of the first [comparedRows] rows as they will be
/// stored in [format], for [_compare].
Float32List _importedSample(
  GgufFile gguf,
  GgufTensor t,
  int comparedRows,
  int cols,
  String format, {
  int Function(int dstRow)? rowMap,
}) {
  if (rowMap == null && format == 'q4' && t.type == GgufType.q4_0) {
    final rowBytes = cols ~/ 32 * 18;
    return dequantizeQ4_0(
      gguf.bytesRange(t, 0, comparedRows * rowBytes),
      comparedRows * cols,
    );
  }
  if (rowMap == null && format == 'q8' && t.type == GgufType.q8_0) {
    final rowBytes = cols ~/ 32 * 34;
    return _dequantizeQ8(
      splitQ8_0(
        gguf.bytesRange(t, 0, comparedRows * rowBytes),
        comparedRows,
        cols,
      ),
    );
  }
  final raw = Float32List(comparedRows * cols);
  _dequantizeMatrixRows(gguf, t, 0, comparedRows, cols, raw, rowMap: rowMap);
  if ((format == 'q4' && t.type == GgufType.q4_0) ||
      (format == 'q8' && t.type == GgufType.q8_0)) {
    return raw;
  }
  if (format == 'q8') {
    final q = NativeQ8Matrix.quantize(raw, comparedRows, cols);
    try {
      return _dequantizeQ8(q);
    } finally {
      q.free();
    }
  }
  final q = NativeQ4Matrix.quantize(raw, comparedRows, cols);
  try {
    return _dequantizeQ4(q);
  } finally {
    q.free();
  }
}

void _checkMatrixLayout(GgufTensor t, int cols) {
  if (cols % 32 != 0 || cols % t.type.blockValues != 0) {
    throw StateError(
      '${t.name} has $cols columns, which is not a multiple of '
      '${math.max(32, t.type.blockValues)} for ${t.type.name}',
    );
  }
}

List<String> _importLfm3(
  GgufFile gguf,
  String ggufPath,
  TextModelConfig c,
  String hfDir,
  String outDir,
  WeightFormat? requestedWeights,
) {
  final h = c.hiddenSize, f = c.intermediateSize, hd = c.headDim;
  if (c.architecture != ModelArchitecture.lfm3 ||
      gguf.metadata['lfm3.block_count'] != c.numLayers) {
    throw StateError('$ggufPath is not this LFM3 model');
  }
  if (c.tieWordEmbeddings && gguf.tensors.containsKey('output.weight')) {
    throw StateError('$ggufPath has an untied output head');
  }

  final small = <String, (List<int>, Float32List)>{};
  // The cache's matrices, made one at a time while it is written: on a
  // phone the whole set (1.1 GB) does not fit in memory at once.
  final pending =
      <
        (String, String, GgufTensor, int, int, bool)
      >[]; // (cache, hf, t, r, c, keepQ8)
  // Imported tensors keyed by their Hugging Face name, for the comparison.
  final imported = <String, Float32List Function()>{};

  void vector(String gguf_, String hf, List<int> shape) {
    final values = gguf.readFloats(
      gguf.tensorAny(gguf_, shape.reversed.toList()),
    );
    small[hf] = (shape, values);
    imported[hf] = () => values;
  }

  void matrix(
    String gguf_,
    String cacheName,
    String hfName,
    int rows,
    int cols, {
    bool keepQ8 = false,
  }) {
    final t = gguf.tensorAny(gguf_, [cols, rows]);
    _checkMatrixLayout(t, cols);
    pending.add((cacheName, hfName, t, rows, cols, keepQ8));
  }

  for (var i = 0; i < c.numLayers; i++) {
    final g = 'blk.$i.';
    final p = 'model.layers.$i.';
    vector('${g}attn_norm.weight', '${p}operator_norm.weight', [h]);
    if (c.sandwichNorm) {
      vector(
        '${g}post_attention_norm.weight',
        '${p}post_operator_norm.weight',
        [h],
      );
    }
    vector('${g}ffn_norm.weight', '${p}ffn_norm.weight', [h]);
    if (c.sandwichNorm) {
      vector('${g}post_ffw_norm.weight', '${p}post_ffn_norm.weight', [h]);
    }
    final ff = '${p}feed_forward.';
    matrix('${g}ffn_gate.weight', '${ff}w1', '${ff}w1.weight', f, h);
    matrix('${g}ffn_up.weight', '${ff}w3', '${ff}w3.weight', f, h);
    matrix('${g}ffn_down.weight', '${ff}w2', '${ff}w2.weight', h, f);
    if (c.layerTypes[i] == LayerType.conv) {
      final t = gguf.tensorAny('${g}shortconv.conv.weight', [c.convKernel, h]);
      final values = gguf.readFloats(t);
      small['${p}conv.conv.weight'] = ([h, 1, c.convKernel], values);
      imported['${p}conv.conv.weight'] = () => values;
      for (final (gName, hfName, rows) in [
        ('shortconv.in_proj', 'conv.in_proj.weight', 3 * h),
        ('shortconv.out_proj', 'conv.out_proj.weight', h),
      ]) {
        matrix('$g$gName.weight', '$p$hfName', '$p$hfName', rows, h);
      }
    } else {
      final a = '${p}self_attn.';
      vector('${g}attn_q_norm.weight', '${a}q_norm.weight', [hd]);
      vector('${g}attn_k_norm.weight', '${a}k_norm.weight', [hd]);
      for (final (gName, hfName, rows, cols) in [
        ('attn_q', 'q_proj', c.numHeads * hd, h),
        ('attn_k', 'k_proj', c.kvDim, h),
        ('attn_v', 'v_proj', c.kvDim, h),
        ('attn_gate', 'gate_proj', c.numHeads, h),
        ('attn_output', 'o_proj', h, c.numHeads * hd),
      ]) {
        matrix('$g$gName.weight', '$a$hfName', '$a$hfName.weight', rows, cols);
      }
    }
  }
  vector('output_norm.weight', 'model.embedding_norm.weight', [h]);
  matrix(
    'token_embd.weight',
    _embedName,
    _embedName,
    c.vocabSize,
    h,
    keepQ8: true,
  );
  if (!c.tieWordEmbeddings) {
    matrix(
      'output.weight',
      _lmHeadName,
      _lmHeadName,
      c.vocabSize,
      h,
      keepQ8: true,
    );
  }

  final has4BitBody = pending.any(
    (p) => !p.$6 && (p.$3.type == GgufType.q4_0 || p.$3.type == GgufType.q4K),
  );
  final bundleWeights =
      requestedWeights ?? (has4BitBody ? WeightFormat.q4 : WeightFormat.q8);
  final shapes = <(String, String, int, int)>[];
  final produce = <String, CachedMatrix Function()>{};
  for (final (cacheName, hfName, t, rows, cols, keepQ8) in pending) {
    final format = _targetMatrixFormat(
      t.type,
      bundleWeights: bundleWeights,
      explicitWeights: requestedWeights != null,
      keepQ8: keepQ8,
    );
    shapes.add((cacheName, format, rows, cols));
    produce[cacheName] = () => _convertGgufMatrix(gguf, t, rows, cols, format);
    final compared = keepQ8 ? math.min(rows, _comparedEmbedRows) : rows;
    imported[hfName] = () => _importedSample(gguf, t, compared, cols, format);
  }

  Directory(outDir).createSync(recursive: true);
  for (final name in ['config.json', 'tokenizer.json']) {
    File('$hfDir/$name').copySync('$outDir/$name');
  }
  writeSafetensorsF32('$outDir/model.safetensors', small);
  Q8Cache.writeEach(
    '$outDir/${quantizedCacheName(c, bundleWeights)}',
    Q8Cache.keyFor(outDir, weights: bundleWeights.name),
    shapes,
    (name) => produce[name]!(),
    done: (m) {
      if (m is NativeMatrix) m.free();
    },
  );
  return _compare(hfDir, c, imported);
}

List<String> _importQwen3(
  GgufFile gguf,
  String ggufPath,
  TextModelConfig c,
  String hfDir,
  String outDir,
  WeightFormat? requestedWeights,
) {
  final h = c.hiddenSize, f = c.intermediateSize, hd = c.headDim;
  if (c.architecture != ModelArchitecture.qwen3 ||
      gguf.metadata['qwen3.block_count'] != c.numLayers ||
      gguf.metadata['qwen3.embedding_length'] != h ||
      gguf.metadata['qwen3.attention.head_count'] != c.numHeads ||
      gguf.metadata['qwen3.attention.head_count_kv'] != c.numKvHeads ||
      gguf.metadata['qwen3.attention.key_length'] != hd ||
      !_near(gguf.metadata['qwen3.rope.freq_base'], c.fullRope.theta) ||
      !_near(
        gguf.metadata['qwen3.attention.layer_norm_rms_epsilon'],
        c.normEps,
      )) {
    throw StateError('$ggufPath is not this Qwen3 model');
  }
  if (c.tieWordEmbeddings && gguf.tensors.containsKey('output.weight')) {
    throw StateError('$ggufPath has an untied output head');
  }

  final small = <String, (List<int>, Float32List)>{};
  final pending = <(String, String, GgufTensor, int, int, bool)>[];
  // Imported tensors keyed by their Qwen3 name, for the comparison.
  final imported = <String, Float32List Function()>{};

  void vector(String ggufName, String qwen, List<int> shape) {
    final values = gguf.readFloats(
      gguf.tensorAny(ggufName, shape.reversed.toList()),
    );
    small[qwen3TensorName(qwen)] = (shape, values);
    imported[qwen] = () => values;
  }

  void matrix(
    String ggufName,
    String qwen,
    int rows,
    int cols, {
    bool keepQ8 = false,
  }) {
    final t = gguf.tensorAny(ggufName, [cols, rows]);
    _checkMatrixLayout(t, cols);
    final engine = qwen3TensorName(qwen);
    // The cache names matrices without `.weight`, except the embedding and
    // untied LM head.
    final cacheName = engine == _embedName || engine == _lmHeadName
        ? engine
        : engine.substring(0, engine.length - '.weight'.length);
    pending.add((cacheName, qwen, t, rows, cols, keepQ8));
  }

  for (var i = 0; i < c.numLayers; i++) {
    final g = 'blk.$i.';
    final p = 'model.layers.$i.';
    vector('${g}attn_norm.weight', '${p}input_layernorm.weight', [h]);
    vector('${g}ffn_norm.weight', '${p}post_attention_layernorm.weight', [h]);
    vector('${g}attn_q_norm.weight', '${p}self_attn.q_norm.weight', [hd]);
    vector('${g}attn_k_norm.weight', '${p}self_attn.k_norm.weight', [hd]);
    for (final (ggufName, qwen, rows, cols) in [
      ('attn_q', 'self_attn.q_proj', c.numHeads * hd, h),
      ('attn_k', 'self_attn.k_proj', c.kvDim, h),
      ('attn_v', 'self_attn.v_proj', c.kvDim, h),
      ('attn_output', 'self_attn.o_proj', h, c.numHeads * hd),
      ('ffn_gate', 'mlp.gate_proj', f, h),
      ('ffn_up', 'mlp.up_proj', f, h),
      ('ffn_down', 'mlp.down_proj', h, f),
    ]) {
      matrix('$g$ggufName.weight', '$p$qwen.weight', rows, cols);
    }
  }
  vector('output_norm.weight', 'model.norm.weight', [h]);
  matrix('token_embd.weight', _embedName, c.vocabSize, h, keepQ8: true);
  if (!c.tieWordEmbeddings) {
    matrix('output.weight', _lmHeadName, c.vocabSize, h, keepQ8: true);
  }

  final has4BitBody = pending.any(
    (p) => !p.$6 && (p.$3.type == GgufType.q4_0 || p.$3.type == GgufType.q4K),
  );
  final bundleWeights =
      requestedWeights ?? (has4BitBody ? WeightFormat.q4 : WeightFormat.q8);
  final shapes = <(String, String, int, int)>[];
  final produce = <String, CachedMatrix Function()>{};
  for (final (cacheName, qwen, t, rows, cols, keepQ8) in pending) {
    final format = _targetMatrixFormat(
      t.type,
      bundleWeights: bundleWeights,
      explicitWeights: requestedWeights != null,
      keepQ8: keepQ8,
    );
    shapes.add((cacheName, format, rows, cols));
    produce[cacheName] = () => _convertGgufMatrix(gguf, t, rows, cols, format);
    // Embeddings and untied LM heads are compared on their first rows only:
    // the whole table would take gigabytes as floats.
    final compared = keepQ8 ? math.min(rows, _comparedEmbedRows) : rows;
    imported[qwen] = () => _importedSample(gguf, t, compared, cols, format);
  }

  Directory(outDir).createSync(recursive: true);
  for (final name in [
    'config.json',
    'tokenizer.json',
    'generation_config.json',
  ]) {
    final file = File('$hfDir/$name');
    if (file.existsSync() || name != 'generation_config.json') {
      file.copySync('$outDir/$name');
    }
  }
  writeSafetensorsF32('$outDir/model.safetensors', small);
  Q8Cache.writeEach(
    '$outDir/${quantizedCacheName(c, bundleWeights)}',
    Q8Cache.keyFor(outDir, weights: bundleWeights.name),
    shapes,
    (name) => produce[name]!(),
    done: (m) {
      if (m is NativeMatrix) m.free();
    },
  );
  return _compare(hfDir, c, imported);
}

List<String> _importLlama(
  GgufFile gguf,
  String ggufPath,
  TextModelConfig c,
  String hfDir,
  String outDir,
  WeightFormat? requestedWeights,
) {
  final h = c.hiddenSize, f = c.intermediateSize, hd = c.headDim;
  final keyLen = gguf.metadata['llama.attention.key_length'];
  final ropeDim = gguf.metadata['llama.rope.dimension_count'];
  if (c.architecture != ModelArchitecture.llama ||
      gguf.metadata['llama.block_count'] != c.numLayers ||
      gguf.metadata['llama.embedding_length'] != h ||
      gguf.metadata['llama.attention.head_count'] != c.numHeads ||
      gguf.metadata['llama.attention.head_count_kv'] != c.numKvHeads ||
      (keyLen != null && keyLen != hd) ||
      (ropeDim != null && ropeDim != hd) ||
      !_near(gguf.metadata['llama.rope.freq_base'], c.fullRope.theta) ||
      !_near(
        gguf.metadata['llama.attention.layer_norm_rms_epsilon'],
        c.normEps,
      )) {
    throw StateError('$ggufPath is not this Llama model');
  }
  if (c.tieWordEmbeddings && gguf.tensors.containsKey('output.weight')) {
    throw StateError('$ggufPath has an untied output head');
  }

  final small = <String, (List<int>, Float32List)>{};
  final pending =
      <(String, String, GgufTensor, int, int, bool, int Function(int)?)>[];
  final imported = <String, Float32List Function()>{};

  void vector(String ggufName, String hf, List<int> shape) {
    final values = gguf.readFloats(
      gguf.tensorAny(ggufName, shape.reversed.toList()),
    );
    small[llamaTensorName(hf)] = (shape, values);
    imported[hf] = () => values;
  }

  void matrix(
    String ggufName,
    String hf,
    int rows,
    int cols, {
    bool keepQ8 = false,
    int Function(int)? rowMap,
  }) {
    final t = gguf.tensorAny(ggufName, [cols, rows]);
    _checkMatrixLayout(t, cols);
    final engine = llamaTensorName(hf);
    final cacheName = engine == _embedName || engine == _lmHeadName
        ? engine
        : engine.substring(0, engine.length - '.weight'.length);
    pending.add((cacheName, hf, t, rows, cols, keepQ8, rowMap));
  }

  int unpermuteQk(int dstRow) => _llamaUnpermuteRow(dstRow, hd);

  for (var i = 0; i < c.numLayers; i++) {
    final g = 'blk.$i.';
    final p = 'model.layers.$i.';
    vector('${g}attn_norm.weight', '${p}input_layernorm.weight', [h]);
    vector('${g}ffn_norm.weight', '${p}post_attention_layernorm.weight', [h]);
    matrix(
      '${g}attn_q.weight',
      '${p}self_attn.q_proj.weight',
      c.numHeads * hd,
      h,
      rowMap: unpermuteQk,
    );
    matrix(
      '${g}attn_k.weight',
      '${p}self_attn.k_proj.weight',
      c.kvDim,
      h,
      rowMap: unpermuteQk,
    );
    for (final (ggufName, hf, rows, cols) in [
      ('attn_v', 'self_attn.v_proj', c.kvDim, h),
      ('attn_output', 'self_attn.o_proj', h, c.numHeads * hd),
      ('ffn_gate', 'mlp.gate_proj', f, h),
      ('ffn_up', 'mlp.up_proj', f, h),
      ('ffn_down', 'mlp.down_proj', h, f),
    ]) {
      matrix('$g$ggufName.weight', '$p$hf.weight', rows, cols);
    }
  }
  vector('output_norm.weight', 'model.norm.weight', [h]);
  matrix('token_embd.weight', _embedName, c.vocabSize, h, keepQ8: true);
  if (!c.tieWordEmbeddings) {
    matrix('output.weight', _lmHeadName, c.vocabSize, h, keepQ8: true);
  }

  final has4BitBody = pending.any(
    (p) => !p.$6 && (p.$3.type == GgufType.q4_0 || p.$3.type == GgufType.q4K),
  );
  final bundleWeights =
      requestedWeights ?? (has4BitBody ? WeightFormat.q4 : WeightFormat.q8);
  final shapes = <(String, String, int, int)>[];
  final produce = <String, CachedMatrix Function()>{};
  for (final (cacheName, hf, t, rows, cols, keepQ8, rowMap) in pending) {
    final format = _targetMatrixFormat(
      t.type,
      bundleWeights: bundleWeights,
      explicitWeights: requestedWeights != null,
      keepQ8: keepQ8,
    );
    shapes.add((cacheName, format, rows, cols));
    produce[cacheName] = () =>
        _convertGgufMatrix(gguf, t, rows, cols, format, rowMap: rowMap);
    final compared = keepQ8 ? math.min(rows, _comparedEmbedRows) : rows;
    imported[hf] = () =>
        _importedSample(gguf, t, compared, cols, format, rowMap: rowMap);
  }

  Directory(outDir).createSync(recursive: true);
  for (final name in [
    'config.json',
    'tokenizer.json',
    'generation_config.json',
  ]) {
    final file = File('$hfDir/$name');
    if (file.existsSync() || name != 'generation_config.json') {
      file.copySync('$outDir/$name');
    }
  }
  writeSafetensorsF32('$outDir/model.safetensors', small);
  Q8Cache.writeEach(
    '$outDir/${quantizedCacheName(c, bundleWeights)}',
    Q8Cache.keyFor(outDir, weights: bundleWeights.name),
    shapes,
    (name) => produce[name]!(),
    done: (m) {
      if (m is NativeMatrix) m.free();
    },
  );
  return _compare(hfDir, c, imported);
}

const _embedName = 'model.embed_tokens.weight';
const _lmHeadName = 'lm_head.weight';

/// Embedding rows [importGguf] compares, as `_compare` does for LFM3.
const _comparedEmbedRows = 4096;

/// Whether the GGUF's metadata value [gguf] is the config's [value], up to
/// the float32 rounding GGUF stores it with.
bool _near(Object? gguf, double value) =>
    gguf is num && (gguf - value).abs() <= 1e-6 * value.abs();

Float32List _dequantizeQ8(CachedMatrix m) {
  final out = Float32List(m.rows * m.cols);
  final q = Int8List.sublistView(m.qsBytes);
  final s = Float32List.sublistView(m.scaleBytes);
  for (var i = 0; i < out.length; i++) {
    out[i] = q[i] * s[i ~/ 32];
  }
  return out;
}

/// Widens [values] weights of raw GGUF Q4_0 blocks (half scale, then 16
/// nibble bytes, low nibbles first) to float32, as ggml's dequantize_row_q4_0.
Float32List dequantizeQ4_0(Uint8List blocks, int values) {
  if (values % 32 != 0 || blocks.length != values ~/ 32 * 18) {
    throw ArgumentError('Q4_0 data does not hold $values values');
  }
  final out = Float32List(values);
  for (var b = 0; b < values ~/ 32; b++) {
    final at = 18 * b;
    final d = halfToDouble(blocks[at] | blocks[at + 1] << 8);
    for (var k = 0; k < 16; k++) {
      final byte = blocks[at + 2 + k];
      out[32 * b + k] = d * ((byte & 15) - 8);
      out[32 * b + k + 16] = d * ((byte >> 4) - 8);
    }
  }
  return out;
}

Float32List _dequantizeQ4(CachedMatrix m) {
  final out = Float32List(m.rows * m.cols);
  final q = m.qsBytes, s = m.scaleBytes;
  for (var b = 0; b < out.length ~/ 32; b++) {
    final d = halfToDouble(s[2 * b] | s[2 * b + 1] << 8);
    for (var k = 0; k < 16; k++) {
      final byte = q[16 * b + k];
      out[32 * b + k] = d * ((byte & 15) - 8);
      out[32 * b + k + 16] = d * ((byte >> 4) - 8);
    }
  }
  return out;
}

/// Relative L2 differences from the Hugging Face weights, per tensor family
/// (layer numbers folded), over layers 0-3 and the first 4096 embedding
/// rows; empty if [hfDir] has no model.safetensors.
List<String> _compare(
  String hfDir,
  TextModelConfig c,
  Map<String, Float32List Function()> imported,
) {
  final path = '$hfDir/model.safetensors';
  if (!File(path).existsSync()) return [];
  final st = SafetensorsFile.open(path);
  try {
    final sums = <String, (double, double)>{};
    for (final MapEntry(key: name, value: read) in imported.entries) {
      final layer = RegExp(r'layers\.(\d+)\.').firstMatch(name);
      if (layer != null && int.parse(layer[1]!) > 3) continue;
      final info = st.tensors[name];
      if (info == null) continue;
      final ours = read();
      final rows = info.shape.first;
      final rowLength = info.numel ~/ rows;
      final theirs = st.readF32(
        name,
        info.shape,
        rowEnd: math.min(rows, ours.length ~/ rowLength),
      );
      var diff = 0.0, norm = 0.0;
      for (var j = 0; j < theirs.length; j++) {
        final d = ours[j] - theirs[j];
        diff += d * d;
        norm += theirs[j] * theirs[j];
      }
      final family = name.replaceAll(RegExp(r'layers\.\d+\.'), 'layers.N.');
      final (sd, sn) = sums[family] ?? (0.0, 0.0);
      sums[family] = (sd + diff, sn + norm);
    }
    return [
      for (final MapEntry(key: family, value: (d, n)) in sums.entries)
        '${(math.sqrt(d / n)).toStringAsExponential(2)}  $family',
    ]..sort();
  } finally {
    st.close();
  }
}
