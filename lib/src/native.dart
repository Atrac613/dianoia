/// Native Q8 and Q4 matrix products through dart:ffi (stage 5).
///
/// The kernels live in src/c/lab_native.c, built by hook/build.dart into the
/// code asset `package:dianoia/kernels` that the `@Native` functions below
/// bind to. [NativeKernels.load] can instead open a library at a path, with
/// its symbols global, which is how `@Native` falls back to finding them
/// when no asset provides them: `dlopen` does that by default on Apple
/// platforms, and on Android it is asked for explicitly. `@Native` leaf
/// functions accept `TypedData.address`,
/// so activations stay in Dart lists and reach C without a copy; only the
/// weights live in native memory.
///
/// Q8 is llama.cpp's Q8_0 idea in a plain layout: per row, blocks of 32
/// weights share a float scale and store int8 q = round(w / scale). With
/// int8 inputs (the default) each product first quantizes its inputs per
/// block and multiplies int8 pairs with `sdot` (on x86-64, AVX2's
/// equivalent, with the same result); otherwise inputs stay float and int8
/// weights are widened. Rows are split across native threads that share
/// memory, so there are no isolates and no messages.
///
/// Q4 is llama.cpp's Q4_0 (the format of Liquid's quantization-aware
/// distilled LFM3): per block of 32, a half scale d and 4-bit q, worth
/// d * (q - 8). Nibbles and scales are stored apart (lab_native.c).
@DefaultAsset('package:dianoia/kernels')
library;

import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_audio_depthwise', isLeaf: true)
external void _audioDepthwise(
  Pointer<Float> x,
  Pointer<Float> w,
  Pointer<Float> bias,
  Pointer<Float> y,
  int channels,
  int freq,
  int time,
  int first,
  int threads,
);

/// Stride-2 audio convolution in channel, frequency, time order.
void nativeAudioDepthwise(
  Float32List x,
  Float32List w,
  Float32List bias,
  Float32List y, {
  required int channels,
  required int freq,
  required int time,
  required bool first,
}) {
  if (channels <= 0 ||
      freq <= 0 ||
      time <= 0 ||
      x.length != (first ? 1 : channels) * freq * time ||
      w.length != channels * 9 ||
      bias.length != channels ||
      y.length != channels * ((freq + 1) ~/ 2) * ((time + 1) ~/ 2)) {
    throw ArgumentError('audio depthwise convolution: bad shapes');
  }
  _audioDepthwise(
    x.address,
    w.address,
    bias.address,
    y.address,
    channels,
    freq,
    time,
    first ? 1 : 0,
    NativeKernels.instance.threads,
  );
}

@Native<
  Int64 Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_audio_pointwise', isLeaf: true)
external int _audioPointwise(
  Pointer<Float> x,
  Pointer<Float> w,
  Pointer<Float> bias,
  Pointer<Float> y,
  int channels,
  int positions,
  int threads,
);

/// Channel-major 1x1 convolution. Returns false without Accelerate.
bool nativeAudioPointwise(
  Float32List x,
  Float32List w,
  Float32List bias,
  Float32List y, {
  required int channels,
  required int positions,
}) {
  if (channels <= 0 ||
      positions <= 0 ||
      x.length != channels * positions ||
      y.length != x.length ||
      w.length != channels * channels ||
      bias.length != channels) {
    throw ArgumentError('audio pointwise convolution: bad shapes');
  }
  return _audioPointwise(
        x.address,
        w.address,
        bias.address,
        y.address,
        channels,
        positions,
        NativeKernels.instance.threads,
      ) ==
      1;
}

@Native<Pointer<Void> Function(Int64)>(symbol: 'lab_alloc', isLeaf: true)
external Pointer<Void> _alloc(int bytes);

@Native<
  Void Function(Pointer<Float>, Pointer<Int8>, Pointer<Float>, Int64, Int64)
>(symbol: 'lab_quantize_q8', isLeaf: true)
external void _quantizeQ8(
  Pointer<Float> w,
  Pointer<Int8> qs,
  Pointer<Float> scales,
  int rows,
  int cols,
);

@Native<
  Void Function(
    Pointer<Int8>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Int8>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gemm_q8', isLeaf: true)
external void _gemmQ8(
  Pointer<Int8> qs,
  Pointer<Float> scales,
  Pointer<Float> xs,
  Pointer<Int8> xq,
  Pointer<Float> xsc,
  Pointer<Float> ys,
  int rows,
  int cols,
  int n,
  int threads,
  int mode,
);

@Native<
  Void Function(Pointer<Float>, Pointer<Uint8>, Pointer<Uint16>, Int64, Int64)
>(symbol: 'lab_quantize_q4', isLeaf: true)
external void _quantizeQ4(
  Pointer<Float> w,
  Pointer<Uint8> qs,
  Pointer<Uint16> scales,
  int rows,
  int cols,
);

@Native<
  Void Function(
    Pointer<Uint8>,
    Pointer<Uint16>,
    Pointer<Float>,
    Pointer<Int8>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gemm_q4', isLeaf: true)
external void _gemmQ4(
  Pointer<Uint8> qs,
  Pointer<Uint16> scales,
  Pointer<Float> xs,
  Pointer<Int8> xq,
  Pointer<Float> xsc,
  Pointer<Float> ys,
  int rows,
  int cols,
  int n,
  int threads,
  int mode,
);

@Native<Pointer<Void> Function(Pointer<Uint8>, Pointer<Int64>)>(
  symbol: 'lab_map_file',
  isLeaf: true,
)
external Pointer<Void> _mapFile(Pointer<Uint8> path, Pointer<Int64> size);

@Native<Void Function(Pointer<Void>, Int64)>(
  symbol: 'lab_unmap_file',
  isLeaf: true,
)
external void _unmapFile(Pointer<Void> address, int size);

@Native<Void Function(Pointer<Void>, Int64)>(
  symbol: 'lab_evict_file',
  isLeaf: true,
)
external void _evictFile(Pointer<Void> address, int size);

@Native<Void Function(Pointer<Void>)>(symbol: 'lab_free', isLeaf: true)
external void _free(Pointer<Void> p);

@Native<Int64 Function()>(symbol: 'lab_phys_footprint', isLeaf: true)
external int _physFootprint();

@Native<Int64 Function()>(symbol: 'lab_cpu_supported', isLeaf: true)
external int _cpuSupported();

/// The process's physical footprint in bytes (what iOS holds against an
/// app's memory limit); on Windows, its working set; on Linux and Android,
/// its resident set size from /proc; -1 where none is available.
int physFootprint() {
  final footprint = _physFootprint();
  if (footprint >= 0 || !(Platform.isAndroid || Platform.isLinux)) {
    return footprint;
  }
  try {
    final status = File('/proc/self/status').readAsStringSync();
    final kb = RegExp(r'VmRSS:\s*(\d+)').firstMatch(status)?[1];
    return kb == null ? -1 : int.parse(kb) * 1024;
  } on FileSystemException {
    return -1;
  }
}

/// A file mapped read-only into memory by the native library. Its pages are
/// read on first touch and stay clean, so the OS can drop them under memory
/// pressure. Opening a path that is already mapped returns its mapping: an
/// iOS app's address space has room for the 1.95 GB Q8 cache, but not for
/// two copies of it. The opens are counted, each needs a [release], and the
/// last release unmaps the file.
final class MappedFile {
  MappedFile._(this._path, this.address, this.length);

  static final _mapped = <String, MappedFile>{};

  /// Maps [path], or returns null if it cannot be opened, is empty, or
  /// does not fit in the address space.
  static MappedFile? open(String path) {
    if (_mapped[path] case final file?) {
      file._opens++;
      return file;
    }
    final bytes = utf8.encode(path);
    final cPath = NativeKernels.allocate<Uint8>(bytes.length + 1);
    cPath.asTypedList(bytes.length + 1)
      ..setAll(0, bytes)
      ..[bytes.length] = 0;
    final size = NativeKernels.allocate<Int64>(8);
    final p = _mapFile(cPath, size);
    final length = size.value;
    _free(cPath.cast());
    _free(size.cast());
    if (p == nullptr) return null;
    return _mapped[path] = MappedFile._(path, p.cast<Uint8>(), length);
  }

  final String _path;
  final Pointer<Uint8> address;
  final int length;
  int _opens = 1;

  /// Gives back one [open]. After the last, the memory is gone: views of
  /// it, and GPU buffers wrapping it, must not outlive it.
  void release() {
    if (_opens == 0) throw StateError('$_path is not mapped');
    if (--_opens > 0) return;
    _mapped.remove(_path);
    _unmapFile(address.cast(), length);
  }

  /// Gives the resident pages back to the OS, for when a copy of the file
  /// lives elsewhere, such as in GPU memory. The mapping stays valid: a
  /// later read faults its page back in from the file.
  void evict() {
    if (_opens == 0) throw StateError('$_path is not mapped');
    _evictFile(address.cast(), length);
  }

  /// Whether [path] is mapped, for leak checks.
  static bool isMapped(String path) => _mapped.containsKey(path);

  /// The most bytes one [bytes] view may hold: 2^30 - 1, the largest
  /// typed list where pointers are compressed (Flutter on Android and iOS).
  /// Enforced everywhere, so that a view a phone cannot make fails on a Mac
  /// too.
  static const maxView = (1 << 30) - 1;

  Uint8List bytes(int offset, int count) {
    if (count > maxView) {
      throw ArgumentError.value(
        count,
        'count',
        'exceeds the $maxView bytes a typed list holds on phones; view '
            'less of $_path at once',
      );
    }
    return (address + offset).asTypedList(count);
  }
}

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_attention', isLeaf: true)
external void _attention(
  Pointer<Float> q,
  Pointer<Float> keys,
  Pointer<Float> values,
  Pointer<Float> gate,
  Pointer<Float> out,
  int n,
  int position,
  int heads,
  int kvHeads,
  int headDim,
  int window,
  int threads,
);

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_attention_split', isLeaf: true)
external void _attentionSplit(
  Pointer<Float> q,
  Pointer<Float> keys,
  Pointer<Float> values,
  Pointer<Float> gate,
  Pointer<Float> out,
  int n,
  int position,
  int heads,
  int kvHeads,
  int headDim,
  int window,
  int block,
  int threads,
);

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Uint16>,
    Pointer<Uint16>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_attention_f16', isLeaf: true)
external void _attentionF16(
  Pointer<Float> q,
  Pointer<Uint16> keys,
  Pointer<Uint16> values,
  Pointer<Float> gate,
  Pointer<Float> out,
  int n,
  int position,
  int heads,
  int kvHeads,
  int headDim,
  int window,
  int threads,
);

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Uint16>,
    Pointer<Uint16>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_attention_split_f16', isLeaf: true)
external void _attentionSplitF16(
  Pointer<Float> q,
  Pointer<Uint16> keys,
  Pointer<Uint16> values,
  Pointer<Float> gate,
  Pointer<Float> out,
  int n,
  int position,
  int heads,
  int kvHeads,
  int headDim,
  int window,
  int block,
  int threads,
);

@Native<Void Function(Pointer<Float>, Pointer<Uint16>, Int64)>(
  symbol: 'lab_f32_to_f16',
  isLeaf: true,
)
external void _f32ToF16(Pointer<Float> src, Pointer<Uint16> dst, int count);

@Native<Void Function(Pointer<Uint16>, Pointer<Float>, Int64)>(
  symbol: 'lab_f16_to_f32',
  isLeaf: true,
)
external void _f16ToF32(Pointer<Uint16> src, Pointer<Float> dst, int count);

/// dst[dstOffset + i] = half(src[srcOffset + i]) for i < [count], as IEEE
/// half-precision bit patterns rounded to nearest even (lab_f32_to_f16).
void nativeF32ToF16(
  Float32List src,
  int srcOffset,
  Uint16List dst,
  int dstOffset,
  int count,
) {
  if (count == 0) return;
  RangeError.checkValidRange(srcOffset, srcOffset + count, src.length);
  RangeError.checkValidRange(dstOffset, dstOffset + count, dst.length);
  _f32ToF16(
    Float32List.sublistView(src, srcOffset, srcOffset + count).address,
    Uint16List.sublistView(dst, dstOffset, dstOffset + count).address,
    count,
  );
}

/// dst[i] = the float of half bit pattern src[i], for i < src.length.
void nativeF16ToF32(Uint16List src, Float32List dst) {
  if (dst.length < src.length) throw ArgumentError('destination too short');
  if (src.isEmpty) return;
  _f16ToF32(src.address, dst.address, src.length);
}

/// [nativeAttention] over a cache of half bit patterns, whole or [split].
void _attendHalf(
  Float32List q,
  Uint16List keys,
  Uint16List values,
  Float32List? gate,
  Float32List out, {
  required int n,
  required int position,
  required int heads,
  required int kvHeads,
  required int headDim,
  required int window,
  required bool split,
}) {
  if (heads ~/ kvHeads > 8 || headDim > 256) {
    throw ArgumentError(
      'a half KV cache needs at most 8 query heads per KV '
      'head and head_dim 256',
    );
  }
  final threads = NativeKernels.instance.threads;
  final block = nativeAttentionBlock;
  if (split && (block < 1 || block > 512)) {
    throw ArgumentError('attention block of $block keys');
  }
  switch ((split, gate)) {
    case (true, null):
      _attentionSplitF16(
        q.address,
        keys.address,
        values.address,
        nullptr,
        out.address,
        n,
        position,
        heads,
        kvHeads,
        headDim,
        window,
        block,
        threads,
      );
    case (true, final Float32List g):
      _attentionSplitF16(
        q.address,
        keys.address,
        values.address,
        g.address,
        out.address,
        n,
        position,
        heads,
        kvHeads,
        headDim,
        window,
        block,
        threads,
      );
    case (false, null):
      _attentionF16(
        q.address,
        keys.address,
        values.address,
        nullptr,
        out.address,
        n,
        position,
        heads,
        kvHeads,
        headDim,
        window,
        threads,
      );
    case (false, final Float32List g):
      _attentionF16(
        q.address,
        keys.address,
        values.address,
        g.address,
        out.address,
        n,
        position,
        heads,
        kvHeads,
        headDim,
        window,
        threads,
      );
  }
}

/// Passes of at most this many tokens attend by blocks of keys
/// (`lab_attention_split`, [nativeAttentionBlock] keys each) once the last
/// token sees [nativeAttentionSplitFrom] keys or more. The split reads each
/// key once per KV head rather than once per query head and spreads one
/// token over many tasks, but sums in another order, so it starts beyond
/// the lab's reference prompts: shorter passes stay bit-identical to it.
const nativeAttentionSplitTokens = 8;

/// See [nativeAttentionSplitTokens]. 0 turns the split off.
int nativeAttentionSplitFrom = 512;

/// Keys per block of the split, 1 to 512.
int nativeAttentionBlock = 256;

/// Grouped-query attention of [n] tokens at positions [position], ... in C
/// (src/c/lab_native.c, `lab_attention`), with an optional per-head
/// output gate. Shapes as in LayerShard: q and out [n, heads * headDim],
/// keys and values [maxSeq, kvHeads * headDim] already holding this chunk,
/// gate [n, heads] before the sigmoid. [window] 0 is full attention.
void nativeAttention(
  Float32List q,
  TypedData keys,
  TypedData values,
  Float32List? gate,
  Float32List out, {
  required int n,
  required int position,
  required int heads,
  required int kvHeads,
  required int headDim,
  required int window,
}) {
  final kvDim = kvHeads * headDim;
  int lengthOf(TypedData d) => d.lengthInBytes ~/ d.elementSizeInBytes;
  if (q.length < n * heads * headDim ||
      out.length < n * heads * headDim ||
      (gate != null && gate.length < n * heads) ||
      lengthOf(keys) < (position + n) * kvDim ||
      lengthOf(values) < (position + n) * kvDim ||
      heads % kvHeads != 0 ||
      headDim % 4 != 0) {
    throw ArgumentError('native attention: bad shapes');
  }
  final kernels = NativeKernels.instance;
  final threads = kernels.threads;
  final last = position + n - 1;
  final seen = window > 0 && last >= window ? window : last + 1;
  if (keys is Uint16List && values is Uint16List) {
    _attendHalf(
      q,
      keys,
      values,
      gate,
      out,
      n: n,
      position: position,
      heads: heads,
      kvHeads: kvHeads,
      headDim: headDim,
      window: window,
      split:
          n <= nativeAttentionSplitTokens &&
          nativeAttentionSplitFrom > 0 &&
          seen >= nativeAttentionSplitFrom,
    );
    return;
  }
  if (keys is! Float32List || values is! Float32List) {
    throw ArgumentError('native attention: keys and values of another type');
  }
  if (kernels.splits &&
      n <= nativeAttentionSplitTokens &&
      nativeAttentionSplitFrom > 0 &&
      seen >= nativeAttentionSplitFrom &&
      heads ~/ kvHeads <= 8 &&
      headDim <= 256) {
    if (nativeAttentionBlock < 1 || nativeAttentionBlock > 512) {
      throw ArgumentError('attention block of $nativeAttentionBlock keys');
    }
    if (gate == null) {
      _attentionSplit(
        q.address,
        keys.address,
        values.address,
        nullptr,
        out.address,
        n,
        position,
        heads,
        kvHeads,
        headDim,
        window,
        nativeAttentionBlock,
        threads,
      );
    } else {
      _attentionSplit(
        q.address,
        keys.address,
        values.address,
        gate.address,
        out.address,
        n,
        position,
        heads,
        kvHeads,
        headDim,
        window,
        nativeAttentionBlock,
        threads,
      );
    }
    return;
  }
  if (gate == null) {
    _attention(
      q.address,
      keys.address,
      values.address,
      nullptr,
      out.address,
      n,
      position,
      heads,
      kvHeads,
      headDim,
      window,
      threads,
    );
    return;
  }
  _attention(
    q.address,
    keys.address,
    values.address,
    gate.address,
    out.address,
    n,
    position,
    heads,
    kvHeads,
    headDim,
    window,
    threads,
  );
}

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Double,
    Int64,
  )
>(symbol: 'lab_attention_full', isLeaf: true)
external void _attentionFull(
  Pointer<Float> q,
  Pointer<Float> keys,
  Pointer<Float> values,
  Pointer<Float> out,
  int n,
  int heads,
  int kvHeads,
  int headDim,
  double scale,
  int threads,
);

/// Grouped-query attention in which each of [n] tokens attends to all [n]
/// (no mask, no gate), in C (src/c/lab_native.c, `lab_attention_full`):
/// the vision encoder's. q and out are [n, heads * headDim], keys and
/// values [n, kvHeads * headDim]; scores are scaled by [scale].
void nativeFullAttention(
  Float32List q,
  Float32List keys,
  Float32List values,
  Float32List out, {
  required int n,
  required int heads,
  required int kvHeads,
  required int headDim,
  required double scale,
}) {
  final kvDim = kvHeads * headDim;
  if (n < 1 ||
      kvHeads < 1 ||
      q.length < n * heads * headDim ||
      out.length < n * heads * headDim ||
      keys.length < n * kvDim ||
      values.length < n * kvDim ||
      heads % kvHeads != 0 ||
      headDim % 4 != 0) {
    throw ArgumentError('native full attention: bad shapes');
  }
  _attentionFull(
    q.address,
    keys.address,
    values.address,
    out.address,
    n,
    heads,
    kvHeads,
    headDim,
    scale,
    NativeKernels.instance.threads,
  );
}

@Native<Void Function(Pointer<Float>, Pointer<Float>, Int64)>(
  symbol: 'lab_vision_add',
  isLeaf: true,
)
external void _visionAdd(Pointer<Float> x, Pointer<Float> y, int count);

/// Adds a projection into the vision residual stream in place.
void nativeVisionAdd(Float32List x, Float32List y) {
  if (x.isEmpty || x.length != y.length || x.buffer == y.buffer) {
    throw ArgumentError(
      'vision addition needs separate, equal nonempty vectors',
    );
  }
  _visionAdd(x.address, y.address, x.length);
}

@Native<Void Function(Pointer<Float>, Pointer<Float>, Int64, Int64)>(
  symbol: 'lab_vision_silu',
  isLeaf: true,
)
external void _visionSilu(
  Pointer<Float> gate,
  Pointer<Float> up,
  int count,
  int threads,
);

/// Replaces gate with SiLU(gate) * up, rounding the SiLU to float32 first.
void nativeVisionSilu(Float32List gate, Float32List up) {
  if (gate.isEmpty || gate.length != up.length || gate.buffer == up.buffer) {
    throw ArgumentError('vision SiLU needs separate, equal nonempty vectors');
  }
  _visionSilu(
    gate.address,
    up.address,
    gate.length,
    NativeKernels.instance.threads,
  );
}

/// Replaces [x] with SiLU(x), bit-identical to Dart's `x / (1 + exp(-x))`.
void nativeSiluInPlace(Float32List x) {
  if (x.isEmpty) return;
  _visionSilu(x.address, nullptr, x.length, NativeKernels.instance.threads);
}

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Int32>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_vision_conv', isLeaf: true)
external void _visionConv(
  Pointer<Float> bc,
  Pointer<Float> kernel,
  Pointer<Int32> tokens,
  Pointer<Float> out,
  int height,
  int width,
  int channels,
  int k,
  int threads,
);

/// Gated depthwise convolution of [bc] (one row of three channel vectors
/// per patch). [tokens] maps raster positions to the encoder's merge order.
Float32List nativeVisionConv(
  Float32List bc,
  Float32List kernel,
  Int32List tokens, {
  required int width,
  required int kernelSize,
}) {
  final n = tokens.length;
  if (n == 0 ||
      width <= 0 ||
      n % width != 0 ||
      bc.isEmpty ||
      bc.length % (3 * n) != 0 ||
      kernelSize <= 0 ||
      kernelSize.isEven) {
    throw ArgumentError('vision convolution: bad shapes');
  }
  final channels = bc.length ~/ (3 * n);
  final area = kernel.length ~/ channels;
  if (kernel.length % channels != 0 ||
      area % kernelSize != 0 ||
      area ~/ kernelSize != kernelSize) {
    throw ArgumentError('vision convolution: bad kernel shape');
  }
  // Each worker writes a different token. Repeated indices would race.
  final seen = Uint8List(n);
  for (final t in tokens) {
    if (t < 0 || t >= n || seen[t] != 0) {
      throw ArgumentError('vision convolution: invalid token permutation');
    }
    seen[t] = 1;
  }
  final out = Float32List(n * channels);
  _visionConv(
    bc.address,
    kernel.address,
    tokens.address,
    out.address,
    n ~/ width,
    width,
    channels,
    kernelSize,
    NativeKernels.instance.threads,
  );
  return out;
}

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Double,
    Int64,
  )
>(symbol: 'lab_vision_rms_norm', isLeaf: true)
external void _visionRmsNorm(
  Pointer<Float> x,
  Pointer<Float> weight,
  Pointer<Float> out,
  int n,
  int width,
  double eps,
  int threads,
);

/// Normalizes each row independently, including per-head query and key rows.
Float32List nativeVisionRmsNorm(Float32List x, Float32List weight, double eps) {
  final width = weight.length;
  if (width == 0 || x.isEmpty || x.length % width != 0) {
    throw ArgumentError('vision RMSNorm: bad shapes');
  }
  final out = Float32List(x.length);
  _visionRmsNorm(
    x.address,
    weight.address,
    out.address,
    x.length ~/ width,
    width,
    eps,
    NativeKernels.instance.threads,
  );
  return out;
}

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_vision_patch', isLeaf: true)
external void _visionPatch(
  Pointer<Float> x,
  Pointer<Float> weight,
  Pointer<Float> out,
  int n,
  int rows,
  int cols,
  int threads,
);

/// Projects float32 image patches, preserving the reduction order of Dart gemm.
Float32List nativeVisionPatch(Float32List x, Float32List weight, int cols) {
  if (cols <= 0 ||
      cols % 4 != 0 ||
      weight.isEmpty ||
      x.isEmpty ||
      weight.length % cols != 0 ||
      x.length % cols != 0) {
    throw ArgumentError('vision patch projection: bad shapes');
  }
  final n = x.length ~/ cols, rows = weight.length ~/ cols;
  if (n > 0x7fffffffffffffff ~/ rows) {
    throw ArgumentError('vision patch projection: output size overflow');
  }
  final out = Float32List(n * rows);
  _visionPatch(
    x.address,
    weight.address,
    out.address,
    n,
    rows,
    cols,
    NativeKernels.instance.threads,
  );
  return out;
}

@Native<
  Void Function(Pointer<Float>, Pointer<Float>, Int64, Int64, Int64, Int64)
>(symbol: 'lab_vision_rope', isLeaf: true)
external void _visionRope(
  Pointer<Float> x,
  Pointer<Float> table,
  int n,
  int heads,
  int width,
  int threads,
);

/// Rotates [x] in place with one row of cosines then sines per token.
void nativeVisionRope(Float32List x, Float32List table, int headDim) {
  if (headDim <= 0 ||
      headDim % 4 != 0 ||
      table.isEmpty ||
      table.length % headDim != 0 ||
      x.isEmpty ||
      x.length % table.length != 0 ||
      x.buffer == table.buffer) {
    throw ArgumentError('vision RoPE: bad shapes or overlapping storage');
  }
  _visionRope(
    x.address,
    table.address,
    table.length ~/ headDim,
    x.length ~/ table.length,
    headDim,
    NativeKernels.instance.threads,
  );
}

@Native<
  Void Function(
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Double,
    Int64,
  )
>(symbol: 'lab_vision_layer_norm', isLeaf: true)
external void _visionLayerNorm(
  Pointer<Float> x,
  Pointer<Float> weight,
  Pointer<Float> bias,
  Pointer<Float> out,
  int n,
  int width,
  double eps,
  int threads,
);

/// Applies the projector's affine LayerNorm before merging image patches.
Float32List nativeVisionLayerNorm(
  Float32List x,
  Float32List weight,
  Float32List bias,
  double eps,
) {
  final width = weight.length;
  if (width == 0 ||
      bias.length != width ||
      x.isEmpty ||
      x.length % width != 0) {
    throw ArgumentError('vision LayerNorm: bad shapes');
  }
  final out = Float32List(x.length);
  _visionLayerNorm(
    x.address,
    weight.address,
    bias.address,
    out.address,
    x.length ~/ width,
    width,
    eps,
    NativeKernels.instance.threads,
  );
  return out;
}

@Native<Void Function(Pointer<Float>, Int64, Int64)>(
  symbol: 'lab_vision_gelu',
  isLeaf: true,
)
external void _visionGelu(Pointer<Float> x, int count, int threads);

/// Applies the vision projector's erf-based GELU in place.
void nativeVisionGelu(Float32List x) {
  if (x.isEmpty) throw ArgumentError('vision GELU needs a nonempty vector');
  _visionGelu(x.address, x.length, NativeKernels.instance.threads);
}

@Native<
  Void Function(
    Pointer<Uint8>,
    Pointer<Uint8>,
    Pointer<Int32>,
    Pointer<Int32>,
    Pointer<Int32>,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_vision_resize_rgb', isLeaf: true)
external void _visionResizeRgb(
  Pointer<Uint8> src,
  Pointer<Uint8> dst,
  Pointer<Int32> starts,
  Pointer<Int32> offsets,
  Pointer<Int32> weights,
  int height,
  int width,
  int outLen,
  int precision,
  int vertical,
  int threads,
);

/// Runs one separable fixed-point uint8 RGB resize pass in native threads,
/// matching the Dart reference bit for bit.
Uint8List nativeVisionResizeRgb(
  Uint8List src, {
  required int height,
  required int width,
  required Int32List starts,
  required Int32List offsets,
  required Int32List weights,
  required int precision,
  required bool vertical,
}) {
  final outLen = starts.length;
  final axisLen = vertical ? height : width;
  if (height <= 0 ||
      width <= 0 ||
      outLen <= 0 ||
      precision < 1 ||
      precision > 30 ||
      src.length != height * width * 3 ||
      offsets.length != outLen + 1 ||
      offsets[0] != 0 ||
      offsets[outLen] != weights.length) {
    throw ArgumentError('vision RGB resize: bad shapes');
  }
  for (var i = 0; i < outLen; i++) {
    final lo = offsets[i], hi = offsets[i + 1];
    final count = hi - lo;
    final start = starts[i];
    if (count < 0 ||
        hi > weights.length ||
        start < 0 ||
        start + count > axisLen) {
      throw ArgumentError('vision RGB resize: filter entry $i out of range');
    }
  }
  final out = Uint8List((vertical ? outLen * width : height * outLen) * 3);
  _visionResizeRgb(
    src.address,
    out.address,
    starts.address,
    offsets.address,
    weights.address,
    height,
    width,
    outLen,
    precision,
    vertical ? 1 : 0,
    NativeKernels.instance.threads,
  );
  return out;
}

@Native<
  Void Function(
    Pointer<Float>,
    Int64,
    Pointer<Float>,
    Pointer<Int32>,
    Pointer<Int32>,
    Pointer<Float>,
    Pointer<Float>,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_audio_log_mel', isLeaf: true)
external void _audioLogMel(
  Pointer<Float> pcm,
  int pcmLen,
  Pointer<Float> window,
  Pointer<Int32> filterStarts,
  Pointer<Int32> filterOffsets,
  Pointer<Float> filterWeights,
  Pointer<Float> out,
  int frames,
  int melBins,
  int hopSize,
  int threads,
);

/// Extracts normalized log-mel features for 400-sample frames in native
/// threads using a 400-point mixed-radix FFT and sparse mel filter bank.
Float32List nativeAudioLogMel(
  Float32List pcm, {
  required Float32List window,
  required Int32List filterStarts,
  required Int32List filterOffsets,
  required Float32List filterWeights,
  required int frames,
  required int hopSize,
}) {
  const windowSize = 400;
  const bins = windowSize ~/ 2 + 1;
  final melBins = filterStarts.length;
  if (frames < 0 ||
      hopSize <= 0 ||
      melBins <= 0 ||
      window.length != windowSize ||
      filterOffsets.length != melBins + 1 ||
      filterOffsets[0] != 0 ||
      filterOffsets[melBins] != filterWeights.length) {
    throw ArgumentError('audio log-mel: bad shapes');
  }
  for (var m = 0; m < melBins; m++) {
    final lo = filterOffsets[m], hi = filterOffsets[m + 1];
    final count = hi - lo;
    final start = filterStarts[m];
    if (count < 0 ||
        hi > filterWeights.length ||
        start < 0 ||
        start + count > bins) {
      throw ArgumentError('audio log-mel: filter entry $m out of range');
    }
  }
  if (frames == 0) return Float32List(0);
  final pcmBuf = pcm.isEmpty ? Float32List(1) : pcm;
  final weightsBuf = filterWeights.isEmpty ? Float32List(1) : filterWeights;
  final out = Float32List(melBins * frames);
  _audioLogMel(
    pcmBuf.address,
    pcm.length,
    window.address,
    filterStarts.address,
    filterOffsets.address,
    weightsBuf.address,
    out.address,
    frames,
    melBins,
    hopSize,
    NativeKernels.instance.threads,
  );
  return out;
}

/// Process-wide settings of the native kernels.
final class NativeKernels {
  NativeKernels._(
    this.threads,
    this.int8Inputs,
    this.attention,
    this.splits,
    this.halves,
    this.visionOps,
    this.visionPatchNorm,
    this.visionAdd,
    this.visionRope,
    this.visionProjector,
    this.visionResize,
    this.audioFeatures,
  );

  static NativeKernels? _instance;

  static NativeKernels get instance =>
      _instance ??
      (throw StateError('native kernels are not loaded (NativeKernels.load)'));

  static bool get isLoaded => _instance != null;

  /// Enables the kernels: those the package's build hook compiled, or with
  /// [path] the library there (for kernels built outside the package).
  /// [threads] native threads share each product; [int8Inputs] selects the
  /// sdot path; [attention] moves attention to C (see [nativeAttention]).
  static void load(
    String? path, {
    int threads = 4,
    bool int8Inputs = true,
    bool attention = true,
  }) {
    if (path == null) {
      if (!isAvailable) {
        throw StateError(
          'the native kernels are not built for this platform '
          '(${Abi.current()})',
        );
      }
    } else if (Platform.isAndroid) {
      _openGlobal(path);
    }
    // External libraries, including the lab's, may predate newer kernels.
    final library = path == null ? null : DynamicLibrary.open(path);
    bool supports(String symbol) => library?.providesSymbol(symbol) ?? true;
    final splits = supports('lab_attention_split');
    final halves = supports('lab_attention_f16');
    final visionOps =
        supports('lab_vision_conv') && supports('lab_vision_silu');
    _instance = NativeKernels._(
      threads,
      int8Inputs,
      attention,
      splits,
      halves,
      visionOps,
      supports('lab_vision_patch') && supports('lab_vision_rms_norm'),
      supports('lab_vision_add'),
      supports('lab_vision_rope'),
      supports('lab_vision_layer_norm') && supports('lab_vision_gelu'),
      supports('lab_vision_resize_rgb'),
      supports('lab_audio_log_mel'),
    );
  }

  /// Whether the kernels can be called: built for this platform by the
  /// build hook (or already opened from a path), and this CPU has the int8
  /// dot product they are compiled for. Check it before anything else of
  /// the library runs: without the dot product, the kernels stop the app on
  /// an illegal instruction.
  static bool get isAvailable {
    try {
      return _cpuSupported() == 1;
    } on ArgumentError {
      return false;
    }
  }

  /// Android's `dlopen` keeps a library's symbols local unless asked, so the
  /// process-wide lookup that `@Native` falls back to would miss them.
  static void _openGlobal(String path) {
    const rtldNow = 2, rtldGlobal = 0x100;
    final process = DynamicLibrary.process();
    final dlopen = process
        .lookupFunction<
          Pointer<Void> Function(Pointer<Uint8>, Int32),
          Pointer<Void> Function(Pointer<Uint8>, int)
        >('dlopen');
    final malloc = process
        .lookupFunction<
          Pointer<Void> Function(IntPtr),
          Pointer<Void> Function(int)
        >('malloc');
    final bytes = utf8.encode(path);
    final cPath = malloc(bytes.length + 1).cast<Uint8>();
    cPath.asTypedList(bytes.length + 1)
      ..setAll(0, bytes)
      ..[bytes.length] = 0;
    if (dlopen(cPath, rtldNow | rtldGlobal) == nullptr) {
      throw StateError('dlopen($path) failed');
    }
  }

  final int threads;
  final bool int8Inputs;
  final bool attention;

  /// Whether the library has `lab_attention_split` ([nativeAttention]).
  final bool splits;

  /// Whether the library reads and writes a half KV cache
  /// (KvCacheFormat.f16: `lab_f32_to_f16`, `lab_attention_f16`, ...).
  final bool halves;

  /// Older external libraries lack the vision convolution and SiLU kernels.
  final bool visionOps;

  /// Patch projection and batched RMSNorm were added after [visionOps].
  final bool visionPatchNorm;

  /// Whether the library supports in-place vision residual addition.
  final bool visionAdd;

  /// Whether the library can rotate vision queries and keys in place.
  final bool visionRope;

  /// Whether the library includes both projector LayerNorm and GELU.
  final bool visionProjector;

  /// Whether the library includes the separable RGB image resize kernel.
  final bool visionResize;

  /// Whether the library includes the 400-point FFT log-mel audio kernel.
  final bool audioFeatures;

  // Input-quantization scratch, grown on demand.
  Pointer<Int8> _xq = nullptr;
  Pointer<Float> _xsc = nullptr;
  int _capacity = 0;

  void _ensureScratch(int values) {
    if (values <= _capacity) return;
    _xq = _alloc(values).cast<Int8>();
    _xsc = _alloc(values ~/ 32 * 4 + 4).cast<Float>();
    _capacity = values;
  }

  static Pointer<T> allocate<T extends NativeType>(int bytes) {
    final p = _alloc(bytes);
    if (p == nullptr) {
      throw StateError('native allocation of $bytes bytes failed');
    }
    return p.cast<T>();
  }
}

/// What a Q8 cache file stores for one matrix (q8_cache.dart).
abstract interface class CachedMatrix {
  /// `q8` or `q4`.
  String get format;
  int get rows;
  int get cols;

  /// The raw quantized values and scales, as written to the file.
  Uint8List get qsBytes;
  Uint8List get scaleBytes;
}

/// A quantized matrix in native memory that the C kernels multiply.
abstract interface class NativeMatrix implements CachedMatrix {
  /// Releases an owned allocation; mapped matrices must be closed via the cache.
  void free();

  /// ys[t * rows + r] = (W xs[t])[r] for t < n, xs as [n, cols].
  /// [int8Inputs] overrides the process-wide setting (for tests).
  void apply(Float32List xs, Float32List ys, int n, {bool? int8Inputs});

  /// The weight the kernel uses at (r, c), for tests.
  double weightAt(int r, int c);

  /// Adds row [r], dequantized, into [out] starting at [offset].
  void addRow(int r, Float32List out, [int offset = 0]);
}

/// A row-major [rows, cols] matrix quantized to Q8 in native memory.
final class NativeQ8Matrix implements NativeMatrix {
  NativeQ8Matrix._(
    this.rows,
    this.cols,
    this._qs,
    this._scales, {
    bool owned = true,
  }) : _owned = owned;

  factory NativeQ8Matrix.quantize(Float32List w, int rows, int cols) {
    if (cols % 32 != 0) {
      throw ArgumentError('Q8 needs cols to be a multiple of 32, got $cols');
    }
    final qs = NativeKernels.allocate<Int8>(rows * cols);
    final scales = NativeKernels.allocate<Float>(rows * cols ~/ 32 * 4);
    _quantizeQ8(w.address, qs, scales, rows, cols);
    return NativeQ8Matrix._(rows, cols, qs, scales);
  }

  /// Quantizes a matrix too large to hold in float32 at once: [fill] writes
  /// [count] rows starting at row [first] into its list, [chunk] at a time.
  factory NativeQ8Matrix.quantizeRows(
    int rows,
    int cols,
    void Function(int first, int count, Float32List out) fill, {
    int chunk = 1024,
  }) {
    if (cols % 32 != 0) {
      throw ArgumentError('Q8 needs cols to be a multiple of 32, got $cols');
    }
    final qs = NativeKernels.allocate<Int8>(rows * cols);
    final scales = NativeKernels.allocate<Float>(rows * cols ~/ 32 * 4);
    try {
      final buffer = Float32List(chunk * cols);
      for (var first = 0; first < rows; first += chunk) {
        final count = rows - first < chunk ? rows - first : chunk;
        fill(first, count, buffer);
        _quantizeQ8(
          buffer.address,
          qs + first * cols,
          scales + first * cols ~/ 32,
          count,
          cols,
        );
      }
    } catch (_) {
      _free(qs.cast());
      _free(scales.cast());
      rethrow;
    }
    return NativeQ8Matrix._(rows, cols, qs, scales);
  }

  /// Wraps Q8 data that already exists in native memory, such as a mapped
  /// cache file: [qs] holds rows * cols int8, [scales] rows * cols / 32.
  factory NativeQ8Matrix.fromPointers(
    int rows,
    int cols,
    Pointer<Int8> qs,
    Pointer<Float> scales,
  ) => NativeQ8Matrix._(rows, cols, qs, scales, owned: false);

  @override
  String get format => 'q8';
  @override
  final int rows;
  @override
  final int cols;
  final Pointer<Int8> _qs;
  final Pointer<Float> _scales;

  /// Whether the memory was allocated for this matrix (by quantizing), so
  /// that [free] may give it back.
  final bool _owned;
  bool _freed = false;

  int get bytes => rows * cols + rows * cols ~/ 32 * 4;

  /// Frees the memory of a matrix made by quantizing. The matrix must not
  /// be used afterwards.
  @override
  void free() {
    if (!_owned) throw StateError('this matrix does not own its memory');
    if (_freed) return;
    _freed = true;
    _free(_qs.cast());
    _free(_scales.cast());
  }

  @override
  Uint8List get qsBytes => _qs.cast<Uint8>().asTypedList(rows * cols);
  @override
  Uint8List get scaleBytes =>
      _scales.cast<Uint8>().asTypedList(rows * cols ~/ 32 * 4);

  @override
  void apply(Float32List xs, Float32List ys, int n, {bool? int8Inputs}) {
    final k = NativeKernels.instance;
    if (xs.length < n * cols || ys.length < n * rows) {
      throw ArgumentError('Q8 product: bad shapes for n=$n');
    }
    k._ensureScratch(n * cols);
    _gemmQ8(
      _qs,
      _scales,
      xs.address,
      k._xq,
      k._xsc,
      ys.address,
      rows,
      cols,
      n,
      k.threads,
      (int8Inputs ?? k.int8Inputs) ? 1 : 0,
    );
  }

  @override
  double weightAt(int r, int c) =>
      _qs[r * cols + c] * _scales[(r * cols + c) ~/ 32];

  /// Writes row [r], dequantized, into [out] at [offset]: token lookup in
  /// an embedding that exists only as the tied, quantized LM head.
  void dequantizeRow(int r, Float32List out, int offset) {
    // Keep lookup on direct pointers: temporary external typed views crashed
    // in the CPU-to-GPU cache reload regression under the Dart 3.13.5 JIT.
    final start = r * cols;
    for (var c = 0; c < cols; c++) {
      out[offset + c] = _qs[start + c] * _scales[(start + c) >> 5];
    }
  }

  @override
  void addRow(int r, Float32List out, [int offset = 0]) {
    final blocks = cols >> 5;
    final baseBlock = (r * cols) >> 5;
    for (var b = 0; b < blocks; b++) {
      final scale = _scales[baseBlock + b];
      final qBase = (baseBlock + b) << 5;
      final oBase = offset + (b << 5);
      for (var k = 0; k < 32; k++) {
        out[oBase + k] += _qs[qBase + k] * scale;
      }
    }
  }
}

/// A row-major [rows, cols] matrix in Q4 (Q4_0) in native memory.
final class NativeQ4Matrix implements NativeMatrix {
  NativeQ4Matrix._(
    this.rows,
    this.cols,
    this._qs,
    this._scales, {
    bool owned = true,
  }) : _owned = owned;

  /// Copies GGUF Q4_0 blocks without dequantizing or requantizing them.
  /// Each block is a little-endian half scale followed by 16 nibble bytes.
  factory NativeQ4Matrix.fromGgufBlocks(Uint8List blocks, int rows, int cols) {
    if (rows <= 0 ||
        cols <= 0 ||
        cols % 32 != 0 ||
        blocks.length != rows * cols ~/ 32 * 18) {
      throw ArgumentError('invalid Q4_0 blocks for $rows x $cols');
    }
    final qs = NativeKernels.allocate<Uint8>(rows * cols ~/ 2);
    Pointer<Uint16> scales = nullptr;
    try {
      scales = NativeKernels.allocate<Uint16>(rows * cols ~/ 32 * 2);
      final q = qs.asTypedList(rows * cols ~/ 2);
      final s = scales.cast<Uint8>().asTypedList(rows * cols ~/ 32 * 2);
      for (var b = 0; b < rows * cols ~/ 32; b++) {
        s[2 * b] = blocks[18 * b];
        s[2 * b + 1] = blocks[18 * b + 1];
        q.setRange(16 * b, 16 * b + 16, blocks, 18 * b + 2);
      }
      return NativeQ4Matrix._(rows, cols, qs, scales);
    } catch (_) {
      _free(qs.cast());
      if (scales != nullptr) _free(scales.cast());
      rethrow;
    }
  }

  /// Quantizes float weights with llama.cpp's Q4_0 rule.
  factory NativeQ4Matrix.quantize(Float32List w, int rows, int cols) {
    if (cols % 32 != 0) {
      throw ArgumentError('Q4 needs cols to be a multiple of 32, got $cols');
    }
    final qs = NativeKernels.allocate<Uint8>(rows * cols ~/ 2);
    final scales = NativeKernels.allocate<Uint16>(rows * cols ~/ 32 * 2);
    _quantizeQ4(w.address, qs, scales, rows, cols);
    return NativeQ4Matrix._(rows, cols, qs, scales);
  }

  /// Quantizes a matrix too large to hold in float32 at once: [fill] writes
  /// [count] rows starting at row [first] into its list, [chunk] at a time.
  factory NativeQ4Matrix.quantizeRows(
    int rows,
    int cols,
    void Function(int first, int count, Float32List out) fill, {
    int chunk = 1024,
  }) {
    if (cols % 32 != 0) {
      throw ArgumentError('Q4 needs cols to be a multiple of 32, got $cols');
    }
    final qs = NativeKernels.allocate<Uint8>(rows * cols ~/ 2);
    final scales = NativeKernels.allocate<Uint16>(rows * cols ~/ 32 * 2);
    try {
      final buffer = Float32List(chunk * cols);
      for (var first = 0; first < rows; first += chunk) {
        final count = rows - first < chunk ? rows - first : chunk;
        fill(first, count, buffer);
        _quantizeQ4(
          buffer.address,
          qs + first * cols ~/ 2,
          scales + first * cols ~/ 32,
          count,
          cols,
        );
      }
    } catch (_) {
      _free(qs.cast());
      _free(scales.cast());
      rethrow;
    }
    return NativeQ4Matrix._(rows, cols, qs, scales);
  }

  /// Wraps Q4 data in native memory: [qs] holds rows * cols / 2 bytes,
  /// [scales] rows * cols / 32 halves.
  factory NativeQ4Matrix.fromPointers(
    int rows,
    int cols,
    Pointer<Uint8> qs,
    Pointer<Uint16> scales,
  ) => NativeQ4Matrix._(rows, cols, qs, scales, owned: false);

  @override
  String get format => 'q4';
  @override
  final int rows;
  @override
  final int cols;
  final Pointer<Uint8> _qs;
  final Pointer<Uint16> _scales;
  final bool _owned;
  bool _freed = false;

  @override
  void free() {
    if (!_owned) throw StateError('this matrix does not own its memory');
    if (_freed) return;
    _freed = true;
    _free(_qs.cast());
    _free(_scales.cast());
  }

  @override
  Uint8List get qsBytes => _qs.asTypedList(rows * cols ~/ 2);
  @override
  Uint8List get scaleBytes =>
      _scales.cast<Uint8>().asTypedList(rows * cols ~/ 32 * 2);

  @override
  void apply(Float32List xs, Float32List ys, int n, {bool? int8Inputs}) {
    final k = NativeKernels.instance;
    if (xs.length < n * cols || ys.length < n * rows) {
      throw ArgumentError('Q4 product: bad shapes for n=$n');
    }
    k._ensureScratch(n * cols);
    _gemmQ4(
      _qs,
      _scales,
      xs.address,
      k._xq,
      k._xsc,
      ys.address,
      rows,
      cols,
      n,
      k.threads,
      (int8Inputs ?? k.int8Inputs) ? 1 : 0,
    );
  }

  @override
  double weightAt(int r, int c) {
    final i = r * cols + c;
    final block = i ~/ 32, k = i % 32;
    final byte = _qs[block * 16 + k % 16];
    final q = k < 16 ? byte & 15 : byte >> 4;
    return halfToDouble(_scales[block]) * (q - 8);
  }

  @override
  void addRow(int r, Float32List out, [int offset = 0]) {
    final blocks = cols >> 5;
    final baseBlock = (r * cols) >> 5;
    for (var b = 0; b < blocks; b++) {
      final block = baseBlock + b;
      final scale = halfToDouble(_scales[block]);
      final qBase = block << 4;
      final oBase = offset + (b << 5);
      for (var k = 0; k < 16; k++) {
        final byte = _qs[qBase + k];
        out[oBase + k] += scale * ((byte & 15) - 8);
        out[oBase + 16 + k] += scale * ((byte >> 4) - 8);
      }
    }
  }
}

const _halfPow2 = <double>[
  0.0,
  6.103515625e-5, // 2^-14
  1.220703125e-4,
  2.44140625e-4,
  4.8828125e-4,
  9.765625e-4,
  1.953125e-3,
  3.90625e-3,
  7.8125e-3,
  1.5625e-2,
  3.125e-2,
  6.25e-2,
  1.25e-1,
  2.5e-1,
  5.0e-1,
  1.0, // 2^0
  2.0,
  4.0,
  8.0,
  16.0,
  32.0,
  64.0,
  128.0,
  256.0,
  512.0,
  1024.0,
  2048.0,
  4096.0,
  8192.0,
  16384.0,
  32768.0, // 2^15
];

/// An IEEE half-precision bit pattern as a double.
double halfToDouble(int bits) {
  final sign = bits & 0x8000 != 0 ? -1.0 : 1.0;
  final exponent = (bits >> 10) & 0x1f;
  final mantissa = bits & 0x3ff;
  if (exponent == 0) return sign * mantissa * 5.960464477539063e-8; // 2^-24
  if (exponent == 31) {
    return mantissa == 0 ? sign * double.infinity : double.nan;
  }
  return sign * (1 + mantissa / 1024) * _halfPow2[exponent];
}
