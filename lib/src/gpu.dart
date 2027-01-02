/// Whole LFM3 tokens on the GPU: Metal on Apple platforms
/// (src/metal/lab_metal.m), Vulkan on Android and Windows
/// (src/vulkan/lab_vulkan.c).
/// Both export the same C API, `lab_gpu_*`, and the build hook compiles the
/// one for the target into the kernels asset, so this file drives either.
///
/// Stage 5b measured a GPU round trip at about 130 us, so the GPU only pays
/// off when whole tokens go over at once. Dart still runs the show: per
/// chunk of tokens (one when decoding, up to [GpuForward.maxChunk] for a
/// prompt) it writes the embedding rows and RoPE tables into shared memory,
/// encodes every kernel of the forward pass through dart:ffi (one call per
/// kernel) and commits one command buffer. A chunk's matrix products read
/// each weight once per 8 tokens.
///
/// The Q8 or Q4 weights are the mapped cache file, wrapped as GPU memory
/// (without a copy on Metal; on Vulkan a copy, after which the cache's
/// pages are evicted); each matrix is a pair of byte offsets into it. The small
/// float tensors (norm weights, conv kernels) are packed into one buffer.
/// Activations, conv histories and the KV caches are shared-storage
/// buffers, so Dart reads captured hidden states in place; the logits it
/// reads every token are copied out first (see [GpuForward.logits]).
@DefaultAsset('package:dianoia/kernels')
library;

import 'dart:ffi';
import 'dart:io' show Platform;
import 'dart:math' as math;
import 'dart:typed_data';

import 'config.dart';
import 'control_vector.dart';
import 'native.dart';
import 'ops.dart';
import 'q8_cache.dart';
import 'safetensors.dart';

@Native<Int64 Function()>(symbol: 'lab_gpu_init')
external int _init();

@Native<Int64 Function()>(symbol: 'lab_gpu_max_buffer_length', isLeaf: true)
external int _maxBufferLength();

@Native<Int64 Function()>(symbol: 'lab_gpu_max_shared_memory', isLeaf: true)
external int _maxThreadgroupMemory();

@Native<Int64 Function()>(
  symbol: 'lab_gpu_recommended_working_set',
  isLeaf: true,
)
external int _recommendedWorkingSet();

@Native<Int64 Function()>(symbol: 'lab_gpu_thermal_state', isLeaf: true)
external int _thermalState();

@Native<Int64 Function()>(symbol: 'lab_gpu_physical_memory', isLeaf: true)
external int _physicalMemory();

@Native<Void Function(Pointer<Uint8>, Int64)>(
  symbol: 'lab_gpu_device_name',
  isLeaf: true,
)
external void _deviceName(Pointer<Uint8> out, int capacity);

@Native<Int64 Function(Int64)>(symbol: 'lab_gpu_buffer', isLeaf: true)
external int _buffer(int bytes);

@Native<Int64 Function(Int64)>(symbol: 'lab_gpu_readback_buffer', isLeaf: true)
external int _readbackBuffer(int bytes);

@Native<Int64 Function(Pointer<Void>, Int64)>(
  symbol: 'lab_gpu_wrap',
  isLeaf: true,
)
external int _wrap(Pointer<Void> address, int bytes);

@Native<Int64 Function()>(symbol: 'lab_gpu_wrap_copies', isLeaf: true)
external int _wrapCopies();

@Native<Pointer<Void> Function(Int64)>(symbol: 'lab_gpu_contents', isLeaf: true)
external Pointer<Void> _contents(int handle);

@Native<Void Function(Int64)>(symbol: 'lab_gpu_release')
external void _release(int handle);

@Native<Int64 Function()>(symbol: 'lab_gpu_live_buffers', isLeaf: true)
external int _liveBuffers();

@Native<Void Function(Int64)>(symbol: 'lab_gpu_set_decode_rows', isLeaf: true)
external void _setDecodeRows(int rows);

@Native<Int64 Function(Int64)>(symbol: 'lab_gpu_set_gemm_tiles', isLeaf: true)
external int _setGemmTiles(int on);

@Native<Int64 Function(Int64)>(symbol: 'lab_gpu_set_q8_group', isLeaf: true)
external int _setQ8Group(int invocations);

@Native<Int64 Function(Int64)>(symbol: 'lab_gpu_set_q8_vector', isLeaf: true)
external int _setQ8Vector(int on);

@Native<Int64 Function(Int64, Int64, Int64, Int64, Int64)>(
  symbol: 'lab_gpu_register_q8_head',
  isLeaf: true,
)
external int _registerQ8Head(int w, int qs, int rows, int cols, int q4Body);

@Native<Void Function(Int64)>(symbol: 'lab_gpu_set_profiling', isLeaf: true)
external void _setProfiling(int on);

@Native<Int64 Function(Pointer<Double>, Pointer<Int64>, Int64)>(
  symbol: 'lab_gpu_profile',
  isLeaf: true,
)
external int _profile(Pointer<Double> ms, Pointer<Int64> counts, int kinds);

@Native<Double Function()>(symbol: 'lab_gpu_last_ms', isLeaf: true)
external double _lastGpuMs();

@Native<Void Function()>(symbol: 'lab_gpu_begin', isLeaf: true)
external void _begin();

// Not a leaf: it blocks until the GPU finishes.
@Native<Int64 Function(Int64)>(symbol: 'lab_gpu_commit')
external int _commit(int wait);

// Not a leaf: it blocks until the GPU finishes.
@Native<Int64 Function()>(symbol: 'lab_gpu_wait')
external int _waitGpu();

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gpu_enc_matmul_q8', isLeaf: true)
external void _matmulQ8(
  int w,
  int qsOffset,
  int scalesOffset,
  int x,
  int xOffset,
  int y,
  int yOffset,
  int rows,
  int cols,
  int n,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gpu_enc_matmul_q4', isLeaf: true)
external void _matmulQ4(
  int w,
  int qsOffset,
  int scalesOffset,
  int x,
  int xOffset,
  int y,
  int yOffset,
  int rows,
  int cols,
  int n,
);

@Native<
  Void Function(Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64)
>(symbol: 'lab_gpu_enc_matmul_f32', isLeaf: true)
external void _matmulF32(
  int w,
  int wOffset,
  int x,
  int xOffset,
  int y,
  int yOffset,
  int rows,
  int cols,
  int n,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Double,
    Int64,
  )
>(symbol: 'lab_gpu_enc_rms_norm', isLeaf: true)
external void _rmsNorm(
  int x,
  int xOffset,
  int w,
  int wOffset,
  int out,
  int outOffset,
  int rows,
  int cols,
  double eps,
  int accumulate,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Double,
  )
>(symbol: 'lab_gpu_enc_head_norm_rope', isLeaf: true)
external void _headNormRope(
  int x,
  int xOffset,
  int xStride,
  int w,
  int wOffset,
  int rope,
  int ropeOffset,
  int ropeStride,
  int heads,
  int hd,
  int n,
  double eps,
);

@Native<Void Function(Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64)>(
  symbol: 'lab_gpu_enc_conv',
  isLeaf: true,
)
external void _conv(
  int bcx,
  int weight,
  int weightOffset,
  int history,
  int y,
  int width,
  int k,
  int n,
);

@Native<
  Void Function(Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64)
>(symbol: 'lab_gpu_enc_vision_conv', isLeaf: true)
external void _visionConv(
  int bc,
  int weight,
  int weightOffset,
  int tokens,
  int out,
  int height,
  int width,
  int channels,
  int k,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gpu_enc_audio_conv2d', isLeaf: true)
external void _audioConv2d(
  int x,
  int xOffset,
  int w,
  int wOffset,
  int bias,
  int biasOffset,
  int out,
  int outOffset,
  int freq,
  int time,
  int nf,
  int nt,
  int channels,
  int first,
  int applySilu,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gpu_enc_audio_bias_silu', isLeaf: true)
external void _audioBiasSilu(
  int x,
  int xOffset,
  int bias,
  int biasOffset,
  int out,
  int outOffset,
  int freq,
  int time,
  int channels,
  int transpose,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gpu_enc_attention', isLeaf: true)
external void _attention(
  int q,
  int keys,
  int values,
  int gate,
  int out,
  int position,
  int n,
  int heads,
  int kvHeads,
  int hd,
  int window,
);

@Native<
  Void Function(Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64, Int64)
>(symbol: 'lab_gpu_enc_attention_full', isLeaf: true)
external void _attentionFull(
  int q,
  int keys,
  int values,
  int gate,
  int out,
  int n,
  int heads,
  int kvHeads,
  int hd,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gpu_enc_attention_split', isLeaf: true)
external void _attentionSplit(
  int q,
  int keys,
  int values,
  int gate,
  int out,
  int partials,
  int position,
  int n,
  int heads,
  int kvHeads,
  int hd,
  int window,
  int block,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gpu_enc_attention_f16', isLeaf: true)
external void _attentionF16(
  int q,
  int keys,
  int values,
  int gate,
  int out,
  int position,
  int n,
  int heads,
  int kvHeads,
  int hd,
  int window,
);

@Native<
  Void Function(
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
    Int64,
  )
>(symbol: 'lab_gpu_enc_attention_split_f16', isLeaf: true)
external void _attentionSplitF16(
  int q,
  int keys,
  int values,
  int gate,
  int out,
  int partials,
  int position,
  int n,
  int heads,
  int kvHeads,
  int hd,
  int window,
  int block,
);

@Native<Void Function(Int64, Int64, Int64, Int64, Int64)>(
  symbol: 'lab_gpu_enc_f32_to_f16',
  isLeaf: true,
)
external void _f32ToF16(
  int src,
  int srcOffset,
  int dst,
  int dstOffset,
  int count,
);

@Native<Int64 Function()>(symbol: 'lab_gpu_supports_f16', isLeaf: true)
external int _supportsF16();

@Native<Int64 Function()>(symbol: 'lab_gpu_long_attention', isLeaf: true)
external int _longAttention();

@Native<Void Function(Int64, Int64, Int64)>(
  symbol: 'lab_gpu_enc_swiglu',
  isLeaf: true,
)
external void _swiglu(int g, int u, int count);

@Native<Void Function(Int64, Int64, Int64)>(
  symbol: 'lab_gpu_enc_geglu',
  isLeaf: true,
)
external void _geglu(int g, int u, int count);

@Native<Void Function(Int64, Int64, Int64, Int64, Int64)>(
  symbol: 'lab_gpu_enc_copy',
  isLeaf: true,
)
external void _copy(int src, int srcOffset, int dst, int dstOffset, int count);

@Native<Void Function(Int64, Int64, Int64, Int64, Int64)>(
  symbol: 'lab_gpu_enc_add',
  isLeaf: true,
)
external void _add(int src, int srcOffset, int dst, int dstOffset, int count);

@Native<Void Function(Int64, Int64, Int64, Int64, Int64, Int64, Int64, Double)>(
  symbol: 'lab_gpu_enc_steer',
  isLeaf: true,
)
external void _steer(
  int x,
  int xOffset,
  int v,
  int vOffset,
  int rows,
  int cols,
  int mode,
  double scale,
);

/// A control vector on the GPU: its applied vectors, one row of hidden
/// size per layer (zero for layers it does not steer), and which layers it
/// steers.
final class _Steering {
  _Steering(this.buffer, this.layers, this.mode, this.scale);

  final _Buffer buffer;
  final List<bool> layers;
  final int mode;
  final double scale;
}

/// A Q8 or Q4 matrix: the buffer holding it and byte offsets into it.
final class _Matrix {
  const _Matrix(
    this.q4,
    this.buffer,
    this.qs,
    this.scales,
    this.rows,
    this.cols,
  );

  final bool q4;
  final int buffer, qs, scales, rows, cols;

  /// Encodes Y = X W^T for [n] tokens of [x] into [y] at [yOffset].
  void encode(int x, int y, int yOffset, int n) => (q4 ? _matmulQ4 : _matmulQ8)(
    buffer,
    qs,
    scales,
    x,
    0,
    y,
    yOffset,
    rows,
    cols,
    n,
  );
}

final class _Layer {
  _Layer({
    required this.operatorNorm,
    required this.postOperatorNorm,
    required this.ffnNorm,
    required this.postFfnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
  });

  /// Byte offsets of the norm weights in the small-tensor buffer; the
  /// post norms are null without sandwich norms.
  final int operatorNorm, ffnNorm;
  final int? postOperatorNorm, postFfnNorm;
  final _Matrix w1, w3, w2;

  // Conv layers.
  _Matrix? inProj, outProj;
  int convKernel = 0; // byte offset in the small-tensor buffer
  int history = -1; // buffer handle

  // Attention layers.
  _Matrix? q, k, v, gate, o;
  int qNorm = -1,
      kNorm =
          -1; // byte offsets in the small-tensor buffer, or -1 without QK-norm
  int qBias = -1,
      kBias = -1,
      vBias = -1; // byte offsets, or -1 without attention bias
  int keys = -1, values = -1; // buffer handles
  bool sliding = false;
}

/// A shared-storage buffer: its handle and a float view of its memory. One
/// the host reads after every forward pass is a [readback] buffer: on a
/// discrete GPU it lives in the host's memory, since the host reads the
/// GPU's own only uncached.
final class _Buffer {
  _Buffer(int floats, {bool readback = false})
    : handle = _check(
        (readback ? _readbackBuffer : _buffer)(floats * 4),
        floats * 4,
      ),
      length = floats;

  static int _check(int handle, int bytes) => handle >= 0
      ? handle
      : throw StateError('GPU buffer of $bytes bytes failed');

  final int handle;
  final int length;
  late final Float32List view = _contents(
    handle,
  ).cast<Float>().asTypedList(length);
}

final class GpuForward {
  GpuForward._(
    this.config,
    this.maxSeq,
    this.maxChunk,
    this.steers,
    this._splits,
    this.kvCache,
  );

  /// Starts the GPU of the kernels asset, or with [libPath] of the library
  /// there, and prepares [cache]'s weights for it. The native CPU kernels
  /// must already be loaded: they map the cache.
  factory GpuForward.create({
    String? libPath,
    required String modelDir,
    required TextModelConfig config,
    required Q8Cache cache,
    required int maxSeq,
    required int maxChunk,
    KvCacheFormat kvCache = KvCacheFormat.f32,
  }) {
    if (libPath != null) DynamicLibrary.open(libPath);
    if (_init() != 1) throw StateError('the GPU is unavailable');
    if (kvCache == KvCacheFormat.f16) {
      final has =
          libPath == null ||
          DynamicLibrary.open(libPath).providesSymbol('lab_gpu_supports_f16');
      if (!has || _supportsF16() != 1) {
        throw UnsupportedError('this GPU library has no half KV cache');
      }
      if (config.kvDim.isOdd) {
        throw UnsupportedError('a half KV cache needs an even KV width');
      }
    }
    if (config.convKernel > 16) {
      throw UnsupportedError('the GPU path implements conv kernels up to 16');
    }
    // The whole attention kernel keeps one score per key in threadgroup
    // memory, next to its own 128 bytes of scratch. Past that the library
    // attends by tiles of keys, unless it is one from elsewhere (the lab's)
    // that predates them.
    final long =
        (libPath == null ||
            DynamicLibrary.open(
              libPath,
            ).providesSymbol('lab_gpu_long_attention')) &&
        _longAttention() == 1;
    if (!long && maxSeq * 4 + 128 > _maxThreadgroupMemory()) {
      throw ArgumentError('--max-seq=$maxSeq is too long for GPU attention');
    }
    // A GPU library from elsewhere (the lab's, for parity checks) may
    // predate control vectors.
    final steers =
        libPath == null ||
        DynamicLibrary.open(libPath).providesSymbol('lab_gpu_enc_steer');
    if (config.attentionBias && !steers) {
      throw UnsupportedError(
        'attention bias needs lab_gpu_enc_steer in the GPU library',
      );
    }
    // ...or split attention (attentionSplitFrom).
    final splits =
        libPath == null ||
        DynamicLibrary.open(
          libPath,
        ).providesSymbol('lab_gpu_enc_attention_split');
    final gpu = GpuForward._(config, maxSeq, maxChunk, steers, splits, kvCache);
    try {
      gpu._load(modelDir, cache);
    } catch (_) {
      gpu.dispose();
      rethrow;
    }
    // Vulkan copied the weights into GPU memory, so the cache's pages are a
    // second copy of the model. Give them back: the CPU's few reads of the
    // cache, such as embedding rows, fault their pages back in. A library
    // from elsewhere that predates the query wraps without a copy (Metal).
    final tells =
        libPath == null ||
        DynamicLibrary.open(libPath).providesSymbol('lab_gpu_wrap_copies');
    if (tells && _wrapCopies() != 0) cache.file.evict();
    return gpu;
  }

  /// GPU buffers in the process not yet released, for leak checks.
  static int get liveBuffers => _liveBuffers();

  /// Whether the GPU library applies control vectors ([setControlVector]).
  final bool steers;

  /// Whether the GPU library splits attention by blocks of keys.
  final bool _splits;

  /// How the KV cache stores rows. A half cache is written from float32
  /// rows ([_kRows], [_vRows]) by a conversion after K's norm and RoPE.
  final KvCacheFormat kvCache;

  bool get _half => kvCache == KvCacheFormat.f16;

  /// Passes of at most this many tokens attend by blocks of keys
  /// ([attentionBlock] each, every block a GPU workgroup) once the last
  /// token sees [attentionSplitFrom] keys or more; others give each
  /// (query head, token) one workgroup that walks every key. The split sums
  /// in another order, so it starts beyond the lab's reference prompts:
  /// shorter passes stay bit-identical to the lab (with the reference
  /// matrix kernels, [setMatrixChunks]).
  static const attentionSplitTokens = 8;

  /// See [attentionSplitTokens]. 0 turns the split off, the default except
  /// on macOS. An M2 Max's GPU decodes Qwen3-0.6B at 2048 keys in 6.1 ms a
  /// token split against 9.9 whole, but an iPhone 15 Pro Max's no faster
  /// (36.7 against 37.4 ms; 1.7B 67.6 against 68.2): with its few cores, the
  /// whole kernel already reads the cache near the phone's bandwidth. The
  /// Vulkan kernels are untested on a device.
  static int attentionSplitFrom = Platform.isMacOS ? 512 : 0;

  /// Keys per block of the split, [minAttentionBlock] to
  /// [maxAttentionBlock].
  static int attentionBlock = 128;

  /// The smallest [attentionBlock], which sizes the partials buffer.
  static const minAttentionBlock = 64;

  /// The largest [attentionBlock], the Vulkan shader's scores array.
  static const maxAttentionBlock = 256;

  _Steering? _steering;

  /// Applies [vector] in every following [forward], after each layer it
  /// steers and before that layer's capture, or stops with null. Uploads its
  /// vectors to a buffer of its own, released when replaced, cleared or
  /// disposed. Callers make sure no state computed under another vector is
  /// reused (TextModel.setControlVector).
  void setControlVector(ControlVector? vector) {
    if (_disposed) throw StateError('the GPU forward pass is disposed');
    final c = config;
    if (vector != null) {
      if (!steers) {
        throw UnsupportedError('this GPU library has no lab_gpu_enc_steer');
      }
      if (vector.hiddenSize != c.hiddenSize || vector.maxLayer >= c.numLayers) {
        throw ArgumentError('the control vector does not fit this model');
      }
    }
    if (_steering case final old?) {
      _steering = null;
      _owned.remove(old.buffer.handle);
      _release(old.buffer.handle);
    }
    if (vector == null) return;
    final h = c.hiddenSize;
    final buffer = _newBuffer(c.numLayers * h);
    final layers = List.filled(c.numLayers, false);
    for (var l = 0; l < c.numLayers; l++) {
      final v = vector.appliedVector(l);
      if (v == null) continue;
      buffer.view.setAll(l * h, v);
      layers[l] = true;
    }
    _steering = _Steering(
      buffer,
      layers,
      vector.mode == ControlMode.add ? 0 : 1,
      vector.scale,
    );
  }

  /// The buffers this forward pass made, which [dispose] releases.
  final _owned = <int>[];
  bool _disposed = false;

  _Buffer _newBuffer(int floats, {bool readback = false}) {
    final buffer = _Buffer(floats, readback: readback);
    _owned.add(buffer.handle);
    return buffer;
  }

  /// Releases every GPU buffer this forward pass made. The cache it wraps
  /// stays mapped: unmap it after this, never before. Using the forward
  /// pass afterwards throws.
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _owned.forEach(_release);
    _owned.clear();
    _steering = null;
  }

  /// The GPU's name, once a [GpuForward] exists.
  static String get deviceName {
    final scratch = _Buffer._check(_buffer(256), 256);
    try {
      final out = _contents(scratch).cast<Uint8>();
      _deviceName(out, 256);
      final bytes = out.asTypedList(256);
      return String.fromCharCodes(bytes.sublist(0, bytes.indexOf(0)));
    } finally {
      _release(scratch);
    }
  }

  /// Device facts for a measurement record, once a [GpuForward] exists.
  static Map<String, Object> get deviceFacts => {
    'gpu': deviceName,
    'physical_memory': _physicalMemory(),
    'max_buffer_length': _maxBufferLength(),
    'recommended_working_set': _recommendedWorkingSet(),
    'max_threadgroup_memory': _maxThreadgroupMemory(),
  };

  /// The kernel kinds [takeProfile] reports, in the C layer's order.
  static const kernelKinds = [
    'gemv_q8',
    'gemm_q8',
    'gemv_q4',
    'gemm_q4',
    'rms_norm',
    'head_norm_rope',
    'conv',
    'attention',
    'swiglu',
    'copy',
    'quantize',
    'gemm_q8_i8',
    'gemm_q4_i8',
    'gemv_q8_i8',
    'gemv_q4_i8',
    'gemv_q8_i8_vec',
    'steer',
    'add',
  ];

  /// Rows per subgroup (SIMD group on Metal) of the decode kernels: 1, 2 or
  /// 4. Zero selects the reference: the old int8 GEMM on Vulkan, one row on
  /// Metal. On Metal every setting computes the same bits. The default is 4
  /// on Vulkan and 2 on Metal ([restoreDecodeRowsDefault]).
  static set decodeRows(int rows) => _setDecodeRows(rows);

  /// Returns [decodeRows] to the backend's default.
  static void restoreDecodeRowsDefault() => _setDecodeRows(-1);

  /// Whether a chunk of three or more tokens is multiplied by Metal's
  /// SIMD-group matrices, the default where the GPU has them (A14 and M1
  /// on). Off selects the reference: several times slower, but each token's
  /// products equal the one-token kernels', and the lab's, bit for bit.
  /// Returns whether the matrices are in use now: never on Vulkan, which has
  /// one chunk kernel.
  static bool setMatrixChunks(bool on) => _setGemmTiles(on ? 1 : 0) == 1;

  /// See [setMatrixChunks].
  static bool get matrixChunks => _setGemmTiles(-1) == 1;

  /// Q8 decode workgroup size on Vulkan; false if unsupported (Metal too).
  static bool setQ8Workgroup(int invocations) =>
      _setQ8Group(invocations) == invocations;

  /// Overrides scoped automatic selection with scalar/vector Q8 loads.
  /// False if unavailable (including Metal).
  static bool setQ8Vector(bool on) => _setQ8Vector(on ? 1 : 0) == 1;

  /// Restores automatic selection for registered, validated LM heads.
  static bool restoreQ8VectorDefault() => _setQ8Vector(-1) == 1;

  /// GPU copy throughput in GB/s, bytes read plus written, over buffers of
  /// [megabytes]: roughly what the matrix products could reach.
  static double copyBandwidth(int megabytes) {
    final floats = megabytes << 18;
    final from = _Buffer(floats), to = _Buffer(floats);
    var best = 0.0;
    try {
      for (var i = 0; i < 3; i++) {
        _begin();
        _copy(from.handle, 0, to.handle, 0, floats);
        if (_commit(1) != 1) throw StateError('GPU command buffer failed');
        best = math.max(best, 2 * floats * 4 / (_lastGpuMs() / 1000) / 1e9);
      }
    } finally {
      _release(from.handle);
      _release(to.handle);
    }
    return best;
  }

  /// Times each kind of decode matrix across every layer that has one, so
  /// that, unlike [benchmarkDecodeMatrices], no product reads a matrix the
  /// GPU just read: a kind's per-layer matrices one after another, [rounds]
  /// times in one command buffer, the LM head [rounds] times alone. Each
  /// sample is one layout: [rowsVariants] rows per subgroup (0 is the GEMM
  /// path) at each of [workgroups] invocations per Q8 workgroup, the
  /// layouts in a rotating order. The GPU milliseconds are the products'
  /// own, from the per-dispatch profile, without the input quantization.
  /// Each sample's outputs for the last matrix it ran are compared with
  /// the default layout's (the decode rows' default at 128 invocations),
  /// bit for bit.
  List<Map<String, Object?>> benchmarkDecodeShapes({
    int rounds = 4,
    List<int> rowsVariants = const [1, 2, 4],
    List<int> workgroups = const [64, 128, 256],
    void Function(Map<String, Object?> sample)? onSample,
  }) {
    final kinds = <String, List<_Matrix>>{
      for (final (name, pick) in <(String, _Matrix? Function(_Layer))>[
        ('q_proj', (l) => l.q),
        ('k_proj', (l) => l.k),
        ('v_proj', (l) => l.v),
        ('o_proj', (l) => l.o),
        ('ffn_gate', (l) => l.w1),
        ('ffn_up', (l) => l.w3),
        ('ffn_down', (l) => l.w2),
        ('conv_in', (l) => l.inProj),
        ('conv_out', (l) => l.outProj),
      ])
        name: [for (final l in _layers) ?pick(l)],
      'lm_head': [_lmHead],
    }..removeWhere((_, matrices) => matrices.isEmpty);
    final all = kinds.values.expand((m) => m);
    final x = _newBuffer(all.map((w) => w.cols).reduce(math.max));
    final y = _newBuffer(all.map((w) => w.rows).reduce(math.max));
    for (var i = 0; i < x.length; i++) {
      x.view[i] = math.sin(i * 0.17) + 0.25 * math.cos(i * 0.07);
    }
    final layouts = [
      for (final rows in rowsVariants)
        for (final group in workgroups) (rows, group),
    ];
    void run(List<_Matrix> matrices, int times) {
      _begin();
      for (var t = 0; t < times; t++) {
        for (final w in matrices) {
          w.encode(x.handle, y.handle, 0, 1);
        }
      }
      if (_commit(1) != 1) {
        throw StateError('GPU shape benchmark failed');
      }
    }

    Uint32List output(_Matrix w) => Uint32List.fromList(
      y.view.buffer.asUint32List(y.view.offsetInBytes, w.rows),
    );

    final samples = <Map<String, Object?>>[];
    final references = <String, Uint32List>{};
    profiling = true;
    try {
      restoreDecodeRowsDefault();
      setQ8Workgroup(128);
      for (final MapEntry(key: kind, value: matrices) in kinds.entries) {
        run(matrices, 1);
        references[kind] = output(matrices.last);
      }
      for (var round = 0; round < 3; round++) {
        for (var i = 0; i < layouts.length; i++) {
          final (rows, group) = layouts[(i + round * 4) % layouts.length];
          decodeRows = rows;
          // Metal has one workgroup size: its layouts vary rows only.
          if (!setQ8Workgroup(group) && group != 128) continue;
          for (final MapEntry(key: kind, value: matrices) in kinds.entries) {
            run(matrices, 1); // warm this layout
            takeProfile();
            run(matrices, rounds);
            final profile = takeProfile();
            final gemv = profile.entries
                .where((e) => e.key.startsWith('gem'))
                .fold((
                  0.0,
                  0,
                ), (a, e) => (a.$1 + e.value.$1, a.$2 + e.value.$2));
            final w = matrices.last;
            final bits = output(w);
            final reference = references[kind]!;
            var differing = 0;
            for (var r = 0; r < w.rows; r++) {
              if (bits[r] != reference[r]) differing++;
            }
            final bytes = matrices.fold(
              0,
              (sum, m) =>
                  sum +
                  (m.q4 ? m.rows * m.cols * 9 ~/ 16 : m.rows * m.cols * 9 ~/ 8),
            );
            final ms = gemv.$1 / rounds;
            final sample = <String, Object?>{
              'kind': kind,
              'format': w.q4 ? 'q4' : 'q8',
              'matrix_rows': w.rows,
              'matrix_cols': w.cols,
              'matrices': matrices.length,
              'round': round + 1,
              'decode_rows': rows,
              'q8_workgroup': group,
              'gpu_ms_per_matrix': ms / matrices.length,
              'gpu_ms_per_token': ms,
              'gb_per_s': bytes / (ms / 1000) / 1e9,
              'dispatches': gemv.$2 / rounds,
              'differing_outputs': differing,
            };
            samples.add(sample);
            onSample?.call(sample);
          }
        }
      }
    } finally {
      restoreDecodeRowsDefault();
      setQ8Workgroup(128);
      profiling = false;
    }
    return samples;
  }

  /// Isolates representative real weight matrices from model orchestration.
  /// Each sample reuses fixed inputs for [repetitions] products in one
  /// command buffer (one input quantization). This is a cache-reuse probe,
  /// not an estimate of a complete token's memory traffic or latency.
  /// [q8WorkgroupSweep] instead isolates the LM head with four rows per
  /// subgroup and 64/128/256 invocations per workgroup, in six rounds.
  /// [q8VectorSweep] instead alternates scalar/vector loads at 128
  /// invocations, four rows per subgroup, for six rounds.
  List<Map<String, Object?>> benchmarkDecodeMatrices({
    int repetitions = 32,
    bool q8WorkgroupSweep = false,
    bool q8VectorSweep = false,
    void Function(Map<String, Object?> sample)? onSample,
  }) {
    if (repetitions < 1 || repetitions > 256) {
      throw ArgumentError.value(repetitions, 'repetitions', 'must be 1..256');
    }
    if (q8WorkgroupSweep && q8VectorSweep) {
      throw ArgumentError('choose one Q8 experiment');
    }
    final matrices = <String, _Matrix>{
      if (!q8WorkgroupSweep && !q8VectorSweep) 'ffn_up': _layers.first.w1,
      if (!q8WorkgroupSweep && !q8VectorSweep) 'ffn_down': _layers.first.w2,
      'lm_head': _lmHead,
    };
    final x = _newBuffer(matrices.values.map((w) => w.cols).reduce(math.max));
    final y = _newBuffer(matrices.values.map((w) => w.rows).reduce(math.max));
    for (var i = 0; i < x.length; i++) {
      x.view[i] = math.sin(i * 0.17) + 0.25 * math.cos(i * 0.07);
    }
    void run(_Matrix w, int count) {
      _begin();
      for (var i = 0; i < count; i++) {
        w.encode(x.handle, y.handle, 0, 1);
      }
      if (_commit(1) != 1) throw StateError('GPU matrix benchmark failed');
    }

    final samples = <Map<String, Object?>>[];
    final references = <String, Uint32List>{};
    profiling = false;
    try {
      setQ8Vector(false);
      setQ8Workgroup(128);
      decodeRows = 0;
      for (final entry in matrices.entries) {
        run(entry.value, 1);
        references[entry.key] = Uint32List.fromList(
          y.view.buffer.asUint32List(y.view.offsetInBytes, entry.value.rows),
        );
      }
      final orders = q8VectorSweep
          ? [
              [0, 1],
              [1, 0],
              [0, 1],
              [1, 0],
              [0, 1],
              [1, 0],
            ]
          : q8WorkgroupSweep
          ? [
              [64, 128, 256],
              [128, 256, 64],
              [256, 64, 128],
              [256, 128, 64],
              [128, 64, 256],
              [64, 256, 128],
            ]
          : [
              [0, 1, 2, 4],
              [1, 2, 4, 0],
              [2, 4, 0, 1],
              [4, 0, 1, 2],
            ];
      for (var round = 0; round < orders.length; round++) {
        for (final variant in orders[round]) {
          final rows = (q8WorkgroupSweep || q8VectorSweep) ? 4 : variant;
          final workgroup = q8WorkgroupSweep ? variant : 128;
          final vector = q8VectorSweep && variant == 1;
          if (q8VectorSweep && !setQ8Vector(vector)) continue;
          if (q8WorkgroupSweep && !setQ8Workgroup(workgroup)) continue;
          decodeRows = rows;
          for (final entry in matrices.entries) {
            final w = entry.value;
            run(w, 2); // warm this layout and matrix before timing
            final wall = Stopwatch()..start();
            run(w, repetitions);
            final wallMs = wall.elapsedMicroseconds / 1000 / repetitions;
            final gpuMs = _lastGpuMs() / repetitions;
            final bits = y.view.buffer.asUint32List(
              y.view.offsetInBytes,
              w.rows,
            );
            final reference = references[entry.key]!;
            var differing = 0, nonFinite = 0;
            for (var i = 0; i < w.rows; i++) {
              if (bits[i] != reference[i]) differing++;
              if (!y.view[i].isFinite) nonFinite++;
            }
            final sample = <String, Object?>{
              'matrix': entry.key,
              'format': w.q4 ? 'q4' : 'q8',
              'matrix_rows': w.rows,
              'matrix_cols': w.cols,
              'round': round + 1,
              'decode_rows': rows,
              'q8_workgroup': workgroup,
              'q8_vector': vector,
              'repetitions': repetitions,
              'gpu_ms_per_dispatch': gpuMs,
              'wall_ms_per_dispatch': wallMs,
              'differing_outputs': differing,
              'non_finite': nonFinite,
            };
            samples.add(sample);
            onSample?.call(sample);
          }
        }
      }
    } finally {
      restoreDecodeRowsDefault();
      restoreQ8VectorDefault();
      setQ8Workgroup(128);
      profiling = false;
    }
    return samples;
  }

  /// Times every dispatch on the GPU while on, for [takeProfile]. Vulkan
  /// writes timestamps around each; Metal, which has none inside a command
  /// buffer, commits and waits for every dispatch separately, so a forward
  /// pass takes far longer on the wall clock while this is on.
  static set profiling(bool on) => _setProfiling(on ? 1 : 0);

  /// GPU milliseconds and dispatch counts per kernel kind since the last
  /// call; empty if nothing was dispatched while [profiling].
  static Map<String, (double, int)> takeProfile() {
    final n = kernelKinds.length;
    final ms = NativeKernels.allocate<Double>(n * 8);
    final counts = NativeKernels.allocate<Int64>(n * 8);
    final kinds = _profile(ms, counts, n);
    return {
      for (var k = 0; k < kinds && k < n; k++)
        if (counts[k] > 0) kernelKinds[k]: (ms[k], counts[k]),
    };
  }

  /// 0 nominal, 1 fair, 2 serious, 3 critical.
  static int get thermalState => _thermalState();

  /// How many GPU buffers the weights were split into.
  int get weightSegments => _segments;
  int _segments = 0;

  final TextModelConfig config;
  final int maxSeq;

  /// Most tokens one [forward] call takes.
  final int maxChunk;

  late final _Buffer _small;
  late final List<_Layer> _layers;
  late final int _finalNorm;
  late final _Matrix _lmHead;

  /// Whether this instance's Q4-cache LM head is registered for the
  /// validated Pixel 8 vector-load default. Overrides still take precedence.
  late final bool q8VectorHeadDefaultEligible;

  late final _Buffer _x, _a, _m, _bcx, _y, _q, _gate, _attnOut, _g, _u;
  late final _Buffer _normed, _logits, _rope, _residualIn, _capture;

  /// A chunk's K and V rows in float32 before a half cache takes them.
  late final _Buffer _kRows, _vRows;
  // Split attention's per-block results, made on first use (attentionSplitFrom
  // is 0 by default off macOS): [attentionSplitTokens] tokens of every head,
  // blocks of at least [minAttentionBlock] keys up to maxSeq.
  late final _Buffer _partials = _newBuffer(
    math.min(maxChunk, attentionSplitTokens) *
        config.numHeads *
        ((maxSeq + minAttentionBlock - 1) ~/ minAttentionBlock) *
        (config.headDim + 2),
  );
  late final Rope _fullRope = Rope(config.fullRope, config.headDim);
  late final Rope _slidingRope = Rope(config.slidingRope, config.headDim);

  /// The residual stream entering the next [forward], [maxChunk] rows of
  /// hidden size: write the tokens' embeddings here.
  Float32List get residual => _x.view;

  /// Logits of the last token of the last [forward] with logits, or of
  /// [logitsOf], copied out of the GPU's buffer into ordinary memory. On a
  /// phone that buffer is uncached for the CPU: an argmax reading Qwen3's
  /// 151,936 logits there one by one took 21 ms a token on a Pixel 8,
  /// against 1 ms for this bulk copy and 0.3 ms for the argmax after it.
  Float32List get logits => _hostLogits;
  late final Float32List _hostLogits = Float32List(config.vocabSize);

  void _copyLogits() => _hostLogits.setAll(0, _logits.view);

  /// Final-normalized state of the last token computed with logits.
  Float32List get lastHiddenState => _normed.view;

  /// After a [forward] of n tokens with capture: the residual entering
  /// layer 0 (slot 0) and leaving each layer (slot i + 1), n rows each.
  Float32List captured(int slot, int n) {
    final rows = maxChunk * config.hiddenSize;
    return Float32List.sublistView(
      _capture.view,
      slot * rows,
      slot * rows + n * config.hiddenSize,
    );
  }

  /// Totals since the last [clearStats]: [forward] calls and tokens.
  int calls = 0, tokens = 0, dispatches = 0, encodeMicros = 0, gpuMicros = 0;

  void clearStats() =>
      calls = tokens = dispatches = encodeMicros = gpuMicros = 0;

  void _load(String modelDir, Q8Cache cache) {
    final c = config;
    final h = c.hiddenSize;
    final hd = c.headDim;
    final segmentOf = _wrapWeights(cache);
    // Each layer's keys or values: maxSeq rows of floats, or of halves.
    final cacheFloats = _half ? (maxSeq * c.kvDim + 1) ~/ 2 : maxSeq * c.kvDim;

    _Matrix matrix(String name, int rows, int cols) {
      final o = cache.offsets(name, rows, cols);
      if (o == null) throw StateError('cache lacks $name [$rows, $cols]');
      final (buffer, start) = segmentOf[name]!;
      return _Matrix(
        o.format == 'q4',
        buffer,
        o.qs - start,
        o.scales - start,
        rows,
        cols,
      );
    }

    // Small float tensors, packed into one buffer at 16-byte aligned
    // offsets: first collected, then copied in.
    final small = <Float32List>[];
    var smallFloats = 0;
    int place(Float32List values) {
      final offset = smallFloats * 4;
      small.add(values);
      smallFloats += (values.length + 3) ~/ 4 * 4;
      return offset;
    }

    final st = SafetensorsFile.open('$modelDir/model.safetensors');
    try {
      _layers = [];
      for (var i = 0; i < c.numLayers; i++) {
        final p = 'model.layers.$i.';
        final f = '${p}feed_forward.';
        final layer = _Layer(
          operatorNorm: place(st.readF32('${p}operator_norm.weight', [h])),
          postOperatorNorm: c.sandwichNorm
              ? place(st.readF32('${p}post_operator_norm.weight', [h]))
              : null,
          ffnNorm: place(st.readF32('${p}ffn_norm.weight', [h])),
          postFfnNorm: c.sandwichNorm
              ? place(st.readF32('${p}post_ffn_norm.weight', [h]))
              : null,
          w1: matrix('${f}w1', c.intermediateSize, h),
          w3: matrix('${f}w3', c.intermediateSize, h),
          w2: matrix('${f}w2', h, c.intermediateSize),
        );
        if (c.layerTypes[i] == LayerType.conv) {
          layer
            ..inProj = matrix('${p}conv.in_proj.weight', 3 * h, h)
            ..outProj = matrix('${p}conv.out_proj.weight', h, h)
            ..convKernel = place(
              st.readF32('${p}conv.conv.weight', [h, 1, c.convKernel]),
            )
            ..history = _newBuffer((c.convKernel - 1) * h).handle;
        } else {
          final a = '${p}self_attn.';
          layer
            ..q = matrix('${a}q_proj', c.numHeads * hd, h)
            ..k = matrix('${a}k_proj', c.kvDim, h)
            ..v = matrix('${a}v_proj', c.kvDim, h)
            ..gate = c.attentionOutputGate
                ? matrix('${a}gate_proj', c.numHeads, h)
                : null
            ..o = matrix('${a}o_proj', h, c.numHeads * hd)
            ..qNorm = c.qkNorm
                ? place(st.readF32('${a}q_norm.weight', [hd]))
                : -1
            ..kNorm = c.qkNorm
                ? place(st.readF32('${a}k_norm.weight', [hd]))
                : -1
            ..qBias = c.attentionBias
                ? place(st.readF32('${a}q_proj.bias', [c.numHeads * hd]))
                : -1
            ..kBias = c.attentionBias
                ? place(st.readF32('${a}k_proj.bias', [c.kvDim]))
                : -1
            ..vBias = c.attentionBias
                ? place(st.readF32('${a}v_proj.bias', [c.kvDim]))
                : -1
            ..keys = _newBuffer(cacheFloats).handle
            ..values = _newBuffer(cacheFloats).handle
            ..sliding = c.layerTypes[i] == LayerType.slidingAttention;
        }
        _layers.add(layer);
      }
      _finalNorm = place(st.readF32('model.embedding_norm.weight', [h]));
    } finally {
      st.close();
    }
    _small = _newBuffer(smallFloats);
    var at = 0;
    for (final values in small) {
      _small.view.setAll(at, values);
      at += (values.length + 3) ~/ 4 * 4;
    }
    final lmHeadName = c.lmHeadTensorName;
    _lmHead = matrix(lmHeadName, c.vocabSize, h);
    final q4Body = cache.shapes.every((shape) {
      final (name, rows, cols) = shape;
      final isEmbedOrHead =
          name == lmHeadName || name == 'model.embed_tokens.weight';
      return cache.offsets(name, rows, cols)!.format ==
          (isEmbedOrHead ? 'q8' : 'q4');
    });
    q8VectorHeadDefaultEligible =
        _registerQ8Head(
          _lmHead.buffer,
          _lmHead.qs,
          _lmHead.rows,
          _lmHead.cols,
          q4Body ? 1 : 0,
        ) ==
        1;

    // Activations of a chunk: maxChunk rows each.
    final heads = c.numHeads * hd;
    final rows = maxChunk;
    _x = _newBuffer(rows * h);
    _a = _newBuffer(rows * h);
    _m = _newBuffer(rows * h);
    _bcx = _newBuffer(rows * 3 * h);
    _y = _newBuffer(rows * h);
    _q = _newBuffer(rows * heads);
    _gate = _newBuffer(rows * c.numHeads);
    _attnOut = _newBuffer(rows * heads);
    if (_half) {
      _kRows = _newBuffer(rows * c.kvDim);
      _vRows = _newBuffer(rows * c.kvDim);
    }
    _g = _newBuffer(rows * c.intermediateSize);
    _u = _newBuffer(rows * c.intermediateSize);
    _normed = _newBuffer(h);
    _logits = _newBuffer(c.vocabSize, readback: true);
    // Per token: [full cos, full sin, sliding cos, sliding sin], hd / 2 each.
    _rope = _newBuffer(rows * 2 * hd);
    _residualIn = _newBuffer(h);
    _capture = _newBuffer((c.numLayers + 1) * rows * h, readback: true);
  }

  /// Wraps the mapped cache as GPU buffers: one buffer
  /// if the device allows one that large (a Mac does), otherwise
  /// consecutive page-aligned segments, each holding whole matrices.
  /// Returns each matrix's buffer handle and that buffer's file offset.
  Map<String, (int, int)> _wrapWeights(Q8Cache cache) {
    const page = 16384;
    final limit = _maxBufferLength();
    final matrices = [
      for (final (name, rows, cols) in cache.shapes)
        if (config.tieWordEmbeddings || name != 'model.embed_tokens.weight')
          (name, cache.offsets(name, rows, cols)!),
    ]..sort((a, b) => a.$2.qs.compareTo(b.$2.qs));
    final result = <String, (int, int)>{};
    var pending = <String>[];
    var start = 0, end = 0;
    void flush() {
      if (pending.isEmpty) return;
      final handle = _wrap(
        (cache.file.address + start).cast(),
        math.min(end, cache.file.length) - start,
      );
      if (handle < 0) throw StateError('wrapping the weight cache failed');
      _owned.add(handle);
      _segments++;
      for (final name in pending) {
        result[name] = (handle, start);
      }
      pending = [];
    }

    for (final (name, offsets) in matrices) {
      final matrixEnd = offsets.end;
      if (pending.isNotEmpty && matrixEnd - start > limit) flush();
      if (pending.isEmpty) start = offsets.qs ~/ page * page;
      if (matrixEnd - start > limit) {
        throw StateError('$name alone exceeds the largest GPU buffer');
      }
      pending.add(name);
      end = matrixEnd;
    }
    flush();
    return result;
  }

  /// Clears the conv histories for a new sequence. KV cache rows are
  /// written before they are read, so they need no reset.
  void reset() {
    for (final layer in _layers) {
      if (layer.history >= 0) {
        final n = (config.convKernel - 1) * config.hiddenSize;
        _contents(
          layer.history,
        ).cast<Float>().asTypedList(n).fillRange(0, n, 0);
      }
    }
  }

  /// A copy of the conv histories (see [LayerShard.saveState]).
  List<Float32List> saveState() => [
    for (final layer in _layers)
      if (layer.history >= 0) Float32List.fromList(_history(layer)),
  ];

  /// Puts back conv histories from [saveState].
  void restoreState(List<Float32List> state) {
    var i = 0;
    for (final layer in _layers) {
      if (layer.history >= 0) _history(layer).setAll(0, state[i++]);
    }
  }

  /// Views of the state the first [position] tokens left behind, in the
  /// order of LayerShard.stateBlocks: conv histories, then each attention
  /// layer's key and value rows before [position].
  List<TypedData> stateBlocks(int position) {
    final rows = position * config.kvDim;
    TypedData view(int handle) => _half
        ? _contents(handle).cast<Uint16>().asTypedList(rows)
        : _contents(handle).cast<Float>().asTypedList(rows);
    return [
      for (final layer in _layers)
        if (layer.history >= 0) _history(layer),
      for (final layer in _layers)
        if (layer.keys >= 0) ...[view(layer.keys), view(layer.values)],
    ];
  }

  Float32List _history(_Layer layer) => _contents(
    layer.history,
  ).cast<Float>().asTypedList((config.convKernel - 1) * config.hiddenSize);

  /// Runs [n] tokens at positions [position], ... whose embeddings are
  /// already in [residual]: every layer, and with [withLogits] the final
  /// norm and LM head of the last token into [logits]. With [capture], the
  /// residual stream is copied after every layer (see [captured]).
  ///
  /// With [meanwhile] the command buffer is committed without waiting, then
  /// [meanwhile] runs on the CPU while the GPU computes, and the pass waits
  /// for the GPU afterwards, also when [meanwhile] throws. It must not use
  /// the GPU.
  void forward(
    int n,
    int position, {
    required bool withLogits,
    required bool capture,
    void Function()? meanwhile,
  }) {
    if (_disposed) throw StateError('the GPU forward pass is disposed');
    if (n < 1 || n > maxChunk) throw ArgumentError('chunk of $n tokens');
    if (position + n > maxSeq) throw StateError('position exceeds maxSeq');
    final sw = Stopwatch()..start();
    final c = config;
    final h = c.hiddenSize;
    final hd = c.headDim;
    final eps = c.normEps;
    final pair = hd ~/ 2;
    final rope = _rope.view;
    for (var t = 0; t < n; t++) {
      _fullRope.setPosition(position + t);
      _slidingRope.setPosition(position + t);
      final at = t * 4 * pair;
      rope
        ..setAll(at, _fullRope.cos)
        ..setAll(at + pair, _fullRope.sin)
        ..setAll(at + 2 * pair, _slidingRope.cos)
        ..setAll(at + 3 * pair, _slidingRope.sin);
    }

    final steering = _steering;
    var dispatched = 0;
    void matmul(_Matrix w, _Buffer x, int y, [int yOffset = 0]) {
      w.encode(x.handle, y, yOffset, n);
      dispatched++;
    }

    void norm(_Buffer x, int w, _Buffer out, {bool accumulate = false}) {
      _rmsNorm(
        x.handle,
        0,
        _small.handle,
        w,
        out.handle,
        0,
        n,
        h,
        eps,
        accumulate ? 1 : 0,
      );
      dispatched++;
    }

    // Adds the sublayer output in _m to the residual stream, through the
    // post norm [w] where the layer has sandwich norms.
    void residual(int? w) {
      if (w != null) {
        norm(_m, w, _x, accumulate: true);
      } else {
        _add(_m.handle, 0, _x.handle, 0, n * h);
        dispatched++;
      }
    }

    void snapshot(int slot) {
      _copy(_x.handle, 0, _capture.handle, slot * maxChunk * h * 4, n * h);
      dispatched++;
    }

    void headNormRope(
      int x,
      int xOffset,
      int xStride,
      int w,
      int heads,
      int ropeOffset,
    ) {
      _headNormRope(
        x,
        xOffset,
        xStride,
        _small.handle,
        w >= 0 ? w : 0,
        _rope.handle,
        ropeOffset,
        4 * pair,
        heads,
        hd,
        n,
        w >= 0 ? eps : -1.0,
      );
      dispatched++;
    }

    _begin();
    if (capture) snapshot(0);
    for (var i = 0; i < _layers.length; i++) {
      final l = _layers[i];
      norm(_x, l.operatorNorm, _a);
      if (l.inProj != null) {
        matmul(l.inProj!, _a, _bcx.handle);
        _conv(
          _bcx.handle,
          _small.handle,
          l.convKernel,
          l.history,
          _y.handle,
          h,
          c.convKernel,
          n,
        );
        dispatched++;
        matmul(l.outProj!, _y, _m.handle);
      } else {
        // K and V go straight into the chunk's cache rows, or with a half
        // cache into float32 rows that are rounded into it after K's norm
        // and RoPE.
        final ropeOffset = (l.sliding ? 2 * pair : 0) * 4;
        final rows = position * c.kvDim * (_half ? 2 : 4);
        final (kOut, vOut, kvOffset) = _half
            ? (_kRows.handle, _vRows.handle, 0)
            : (l.keys, l.values, rows);
        matmul(l.q!, _a, _q.handle);
        matmul(l.k!, _a, kOut, kvOffset);
        matmul(l.v!, _a, vOut, kvOffset);
        if (l.qBias >= 0) {
          _steer(
            _q.handle,
            0,
            _small.handle,
            l.qBias,
            n,
            c.numHeads * hd,
            0,
            1,
          );
          _steer(kOut, kvOffset, _small.handle, l.kBias, n, c.kvDim, 0, 1);
          _steer(vOut, kvOffset, _small.handle, l.vBias, n, c.kvDim, 0, 1);
          dispatched += 3;
        }
        if (l.gate case final gate?) matmul(gate, _a, _gate.handle);
        headNormRope(
          _q.handle,
          0,
          c.numHeads * hd,
          l.qNorm,
          c.numHeads,
          ropeOffset,
        );
        headNormRope(
          kOut,
          kvOffset,
          c.kvDim,
          l.kNorm,
          c.numKvHeads,
          ropeOffset,
        );
        if (_half) {
          _f32ToF16(_kRows.handle, 0, l.keys, rows, n * c.kvDim);
          _f32ToF16(_vRows.handle, 0, l.values, rows, n * c.kvDim);
          dispatched += 2;
        }
        final window = l.sliding ? c.slidingWindow : 0;
        final last = position + n - 1;
        final seen = window > 0 && last >= window ? window : last + 1;
        final block = attentionBlock;
        if (_splits &&
            c.numHeads ~/ c.numKvHeads <= 8 &&
            n <= attentionSplitTokens &&
            attentionSplitFrom > 0 &&
            seen >= attentionSplitFrom) {
          if (block < minAttentionBlock || block > maxAttentionBlock) {
            throw ArgumentError('attention block of $block keys');
          }
          if (_half) {
            _attentionSplitF16(
              _q.handle,
              l.keys,
              l.values,
              l.gate == null ? -1 : _gate.handle,
              _attnOut.handle,
              _partials.handle,
              position,
              n,
              c.numHeads,
              c.numKvHeads,
              hd,
              window,
              block,
            );
          } else {
            _attentionSplit(
              _q.handle,
              l.keys,
              l.values,
              l.gate == null ? -1 : _gate.handle,
              _attnOut.handle,
              _partials.handle,
              position,
              n,
              c.numHeads,
              c.numKvHeads,
              hd,
              window,
              block,
            );
          }
          dispatched += 2; // the blocks, then their merge
        } else {
          if (_half) {
            _attentionF16(
              _q.handle,
              l.keys,
              l.values,
              l.gate == null ? -1 : _gate.handle,
              _attnOut.handle,
              position,
              n,
              c.numHeads,
              c.numKvHeads,
              hd,
              window,
            );
          } else {
            _attention(
              _q.handle,
              l.keys,
              l.values,
              l.gate == null ? -1 : _gate.handle,
              _attnOut.handle,
              position,
              n,
              c.numHeads,
              c.numKvHeads,
              hd,
              window,
            );
          }
          dispatched++;
        }
        matmul(l.o!, _attnOut, _m.handle);
      }
      residual(l.postOperatorNorm);

      norm(_x, l.ffnNorm, _a);
      matmul(l.w1, _a, _g.handle);
      matmul(l.w3, _a, _u.handle);
      if (c.useGeglu) {
        _geglu(_g.handle, _u.handle, n * c.intermediateSize);
      } else {
        _swiglu(_g.handle, _u.handle, n * c.intermediateSize);
      }
      dispatched++;
      matmul(l.w2, _g, _m.handle);
      residual(l.postFfnNorm);
      // The residual leaving layer i is complete: steer it before the
      // capture, the next layer and the LM head read it.
      if (steering != null && steering.layers[i]) {
        _steer(
          _x.handle,
          0,
          steering.buffer.handle,
          i * h * 4,
          n,
          h,
          steering.mode,
          steering.scale,
        );
        dispatched++;
      }
      if (capture) snapshot(i + 1);
    }
    if (withLogits) {
      _rmsNorm(
        _x.handle,
        (n - 1) * h * 4,
        _small.handle,
        _finalNorm,
        _normed.handle,
        0,
        1,
        h,
        eps,
        0,
      );
      _lmHead.encode(_normed.handle, _logits.handle, 0, 1);
      dispatched += 2;
    }
    encodeMicros += sw.elapsedMicroseconds;
    if (meanwhile == null) {
      _finish();
    } else {
      if (_commit(0) != 1) throw StateError('GPU command buffer failed');
      try {
        meanwhile();
      } finally {
        final ok = _waitGpu() == 1;
        gpuMicros += (_lastGpuMs() * 1000).round();
        if (!ok) throw StateError('GPU command buffer failed');
      }
    }
    if (withLogits) _copyLogits();
    calls++;
    tokens += n;
    dispatches += dispatched;
  }

  /// The final norm and LM head of [residualOut] (a residual leaving the
  /// last layer) into [logits].
  Float32List logitsOf(Float32List residualOut) {
    _residualIn.view.setAll(0, residualOut);
    _begin();
    _rmsNorm(
      _residualIn.handle,
      0,
      _small.handle,
      _finalNorm,
      _normed.handle,
      0,
      1,
      config.hiddenSize,
      config.normEps,
      0,
    );
    _lmHead.encode(_normed.handle, _logits.handle, 0, 1);
    _finish();
    _copyLogits();
    return logits;
  }

  void _finish() {
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    gpuMicros += (_lastGpuMs() * 1000).round();
  }
}

/// Products of quantized matrices on the GPU for work outside the language
/// forward pass, such as the vision encoder's linear layers: each [apply]
/// copies the inputs in, runs one matrix product over all n rows in its own
/// command buffer and copies the outputs back. The GPU computes the same
/// products as the CPU kernels with float inputs, its sums in another
/// order, so the outputs differ from theirs in the last bits.
///
/// The GPU layer encodes one command buffer at a time per process: do not
/// call [apply] while another isolate runs a [GpuForward].
final class GpuLinear {
  GpuLinear._();

  /// Starts the GPU of the kernels asset, or returns null where it does not
  /// start (no GPU, or none the kernels support).
  static GpuLinear? start() => _init() == 1 ? GpuLinear._() : null;

  final _matrices = <String, _Matrix>{};
  final _f32Matrices = <String, _F32Matrix>{};
  final _vectors = <String, _Buffer>{};
  final _owned = <int>[];
  // Shared buffers wrapped from a mapped file stay alive until dispose().
  final _shared = <int>{};
  // Slot 0 holds the input (and reused as attention/FFN output). Slots 1..3
  // hold distinct projection outputs. Slot 4 holds per-image/clip RoPE tables.
  // Slot 5 holds the resident residual stream across layers (readback).
  // Slot 6 holds raster-to-token indices (vision) or 1D conv history (audio).
  // Slot 7 holds a zeroed conv history template for batch audio encoding.
  final _scratch = List<_Buffer?>.filled(11, null);
  bool _visionActive = false;
  bool _disposed = false;

  /// The names of the matrices [upload] or [wrapMapped] registered.
  Iterable<String> get names => _matrices.keys;

  /// Wraps a mapped weight cache [file] as one GPU buffer (zero-copy on Metal;
  /// one copy followed by evicting the mapped pages on Vulkan) and registers
  /// every matrix in [entries]. The caller must keep [file] mapped until
  /// [dispose]. Returns false if the file exceeds the GPU's buffer limit or
  /// cannot be wrapped; the caller can then fall back to [upload].
  bool wrapMapped(
    MappedFile file,
    Map<
      String,
      ({String format, int rows, int cols, int qsOffset, int scalesOffset})
    >
    entries,
  ) {
    _checkOpen();
    if (entries.isEmpty) return false;
    final parsed =
        <String, ({bool q4, int qs, int scales, int rows, int cols})>{};
    for (final e in entries.entries) {
      final info = e.value;
      final q4 = switch (info.format) {
        'q4' => true,
        'q8' => false,
        final f => throw ArgumentError('cannot multiply $f matrices'),
      };
      if (info.rows <= 0 ||
          info.cols <= 0 ||
          info.cols % 32 != 0 ||
          info.qsOffset < 0 ||
          info.scalesOffset < 0 ||
          info.qsOffset % 64 != 0 ||
          info.scalesOffset % 64 != 0) {
        throw ArgumentError('GPU wrap: bad layout for ${e.key}');
      }
      final count = info.rows * info.cols;
      final qsBytes = q4 ? count ~/ 2 : count;
      final scaleBytes = q4 ? count ~/ 16 : count ~/ 8;
      if (info.qsOffset + qsBytes > file.length ||
          info.scalesOffset + scaleBytes > file.length) {
        throw ArgumentError('GPU wrap: ${e.key} exceeds mapped file');
      }
      parsed[e.key] = (
        q4: q4,
        qs: info.qsOffset,
        scales: info.scalesOffset,
        rows: info.rows,
        cols: info.cols,
      );
    }
    if (file.length > _maxBufferLength()) return false;
    final handle = _wrap(file.address.cast(), file.length);
    if (handle < 0) return false;
    _owned.add(handle);
    _shared.add(handle);
    for (final e in parsed.entries) {
      final previous = _matrices[e.key];
      if (previous != null && !_shared.contains(previous.buffer)) {
        _owned.remove(previous.buffer);
        _release(previous.buffer);
      }
      final info = e.value;
      _matrices[e.key] = _Matrix(
        info.q4,
        handle,
        info.qs,
        info.scales,
        info.rows,
        info.cols,
      );
    }
    if (_wrapCopies() != 0) file.evict();
    return true;
  }

  /// Copies a 1D float32 parameter vector (such as a head norm weight) into
  /// a GPU buffer under [name].
  void uploadVector(String name, Float32List values) {
    _checkOpen();
    if (values.isEmpty) {
      throw ArgumentError('GPU vector $name must not be empty');
    }
    final buffer = _Buffer(values.length);
    _owned.add(buffer.handle);
    buffer.view.setAll(0, values);
    final previous = _vectors[name];
    if (previous != null) {
      _owned.remove(previous.handle);
      _release(previous.handle);
    }
    _vectors[name] = buffer;
  }

  /// Copies a 2D float32 matrix (`[rows, cols]`, `cols` a multiple of 4) into
  /// a GPU buffer under [name].
  void uploadFloatMatrix(String name, Float32List values, int rows, int cols) {
    _checkOpen();
    if (rows <= 0 ||
        cols <= 0 ||
        cols % 4 != 0 ||
        values.length != rows * cols) {
      throw ArgumentError(
        'GPU float matrix $name: bad shape ${rows}x$cols for ${values.length} values',
      );
    }
    final buffer = _Buffer(values.length);
    _owned.add(buffer.handle);
    buffer.view.setAll(0, values);
    final previous = _f32Matrices[name];
    if (previous != null) {
      _owned.remove(previous.buffer.handle);
      _release(previous.buffer.handle);
    }
    _f32Matrices[name] = _F32Matrix(buffer, rows, cols);
  }

  /// ys[t * rows + r] = (W xs[t])[r] for t < n, W the float32 matrix
  /// [uploadFloatMatrix] registered as [name] and xs `[n, cols]`.
  void applyF32(String name, Float32List xs, Float32List ys, int n) {
    _checkOpen();
    final w =
        _f32Matrices[name] ??
        (throw ArgumentError('no GPU float matrix named $name'));
    if (n < 1 || xs.length < n * w.cols || ys.length < n * w.rows) {
      throw ArgumentError('GPU float product: bad shapes for n=$n');
    }
    final x = _input(xs, n * w.cols);
    final y = _reserve(1, n * w.rows);
    _begin();
    _matmulF32(w.buffer.handle, 0, x.handle, 0, y.handle, 0, w.rows, w.cols, n);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    ys.setRange(0, n * w.rows, y.view);
  }

  /// Copies [matrix] (Q4 or Q8) into a GPU buffer of its own, under [name].
  void upload(String name, CachedMatrix matrix) {
    _checkOpen();
    final qs = matrix.qsBytes, scales = matrix.scaleBytes;
    final scalesAt = (qs.length + 63) ~/ 64 * 64;
    final bytes = scalesAt + scales.length;
    final handle = _Buffer._check(_buffer(bytes), bytes);
    _owned.add(handle);
    final view = _contents(handle).cast<Uint8>().asTypedList(bytes);
    view
      ..setAll(0, qs)
      ..setAll(scalesAt, scales);
    final previous = _matrices[name];
    if (previous != null && !_shared.contains(previous.buffer)) {
      _owned.remove(previous.buffer);
      _release(previous.buffer);
    }
    _matrices[name] = _Matrix(
      switch (matrix.format) {
        'q4' => true,
        'q8' => false,
        final f => throw ArgumentError('cannot multiply $f matrices'),
      },
      handle,
      0,
      scalesAt,
      matrix.rows,
      matrix.cols,
    );
  }

  /// ys[t * rows + r] = (W xs[t])[r] for t < n, W the matrix [upload]ed
  /// as [name] and xs [n, cols].
  void apply(String name, Float32List xs, Float32List ys, int n) {
    _product(name, xs, n, ys);
  }

  /// Returns a borrowed output, valid only until the next product or disposal.
  /// Consume synchronously, including as the next input. Use [apply] if the
  /// result must survive another product, an await or a yield.
  Float32List applyView(String name, Float32List xs, int n) =>
      _product(name, xs, n, null);

  Float32List _product(String name, Float32List xs, int n, Float32List? ys) {
    _checkOpen();
    final w =
        _matrices[name] ?? (throw ArgumentError('no GPU matrix named $name'));
    if (n < 1 ||
        xs.length < n * w.cols ||
        (ys != null && ys.length < n * w.rows)) {
      throw ArgumentError('GPU product: bad shapes for n=$n');
    }
    final x = _input(xs, n * w.cols);
    final y = _reserve(1, n * w.rows);
    _begin();
    w.encode(x.handle, y.handle, 0, n);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    if (ys == null) return Float32List.sublistView(y.view, 0, n * w.rows);
    ys.setRange(0, n * w.rows, y.view);
    return ys;
  }

  /// Runs two or three products of the same input in one command buffer.
  /// Returns null if a matrix is not uploaded or scratch space is unavailable.
  ///
  /// Results are writable views of GPU storage. Consume them synchronously
  /// before the next product or disposal. One view may serve as the input
  /// of the next product. Never retain the views across an await or yield.
  List<Float32List>? tryApplyGroup(List<String> names, Float32List xs, int n) {
    _checkOpen();
    if (names.length < 2 || names.length > 3 || n < 1) {
      throw ArgumentError('GPU group needs two or three products and n > 0');
    }
    final matrices = <_Matrix>[];
    for (final name in names) {
      final w = _matrices[name];
      if (w == null) return null;
      if (xs.length < n * w.cols ||
          (matrices.isNotEmpty && w.cols != matrices.first.cols)) {
        throw ArgumentError('GPU group: incompatible input for $name');
      }
      matrices.add(w);
    }
    final _Buffer x;
    final outputs = <_Buffer>[];
    try {
      x = _input(xs, n * matrices.first.cols);
      for (final w in matrices) {
        outputs.add(_reserve(outputs.length + 1, n * w.rows));
      }
    } on StateError {
      // Release optional storage before retrying as individual products.
      _drop(2);
      _drop(3);
      return null;
    }
    _begin();
    for (var i = 0; i < matrices.length; i++) {
      matrices[i].encode(x.handle, outputs[i].handle, 0, n);
    }
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    return [
      for (var i = 0; i < matrices.length; i++)
        Float32List.sublistView(outputs[i].view, 0, n * matrices[i].rows),
    ];
  }

  /// Runs a vision attention block (`q_proj`, `k_proj`, `v_proj`, head
  /// RMSNorm + axial RoPE on Q and K, bidirectional full attention, and
  /// `out_proj`) in one command buffer.
  ///
  /// Returns a borrowed output view, valid until the next GPU product or
  /// disposal, or null if a required weight is missing or scratch storage is
  /// unavailable. Never retain the view across an await or yield.
  Float32List? tryVisionAttention({
    required String q,
    required String k,
    required String v,
    required String out,
    required String qNorm,
    required String kNorm,
    required Float32List xs,
    required Float32List rope,
    required int n,
    required int heads,
    required int kvHeads,
    required int headDim,
    required double eps,
  }) {
    _checkOpen();
    if (n < 1 ||
        heads <= 0 ||
        kvHeads <= 0 ||
        heads % kvHeads != 0 ||
        headDim <= 0 ||
        headDim % 4 != 0 ||
        headDim > 512) {
      throw ArgumentError(
        'GPU vision attention: bad shape n=$n heads=$heads/$kvHeads d=$headDim',
      );
    }
    final mq = _matrices[q], mk = _matrices[k], mv = _matrices[v];
    final mo = _matrices[out];
    final wq = _vectors[qNorm], wk = _vectors[kNorm];
    if (mq == null ||
        mk == null ||
        mv == null ||
        mo == null ||
        wq == null ||
        wk == null) {
      return null;
    }
    final qDim = heads * headDim, kvDim = kvHeads * headDim;
    if (mq.rows != qDim ||
        mk.rows != kvDim ||
        mv.rows != kvDim ||
        mk.cols != mq.cols ||
        mv.cols != mq.cols ||
        mo.cols != qDim ||
        wq.length != headDim ||
        wk.length != headDim ||
        xs.length < n * mq.cols ||
        rope.length < n * headDim) {
      throw ArgumentError('GPU vision attention: incompatible tensor shapes');
    }
    final _Buffer xBuf, qBuf, kBuf, vBuf, ropeBuf;
    try {
      // Copy xs before growing any output slot in case xs is a borrowed view.
      xBuf = _reserve(0, math.max(n * mq.cols, n * qDim));
      xBuf.view.setRange(0, n * mq.cols, xs);
      qBuf = _reserve(1, math.max(n * qDim, n * mo.rows));
      kBuf = _reserve(2, n * kvDim);
      vBuf = _reserve(3, n * kvDim);
      ropeBuf = _reserve(4, n * headDim);
      ropeBuf.view.setRange(0, n * headDim, rope);
    } on StateError {
      _drop(2);
      _drop(3);
      _drop(4);
      return null;
    }
    _begin();
    mq.encode(xBuf.handle, qBuf.handle, 0, n);
    mk.encode(xBuf.handle, kBuf.handle, 0, n);
    mv.encode(xBuf.handle, vBuf.handle, 0, n);
    _headNormRope(
      qBuf.handle,
      0,
      qDim,
      wq.handle,
      0,
      ropeBuf.handle,
      0,
      headDim,
      heads,
      headDim,
      n,
      eps,
    );
    _headNormRope(
      kBuf.handle,
      0,
      kvDim,
      wk.handle,
      0,
      ropeBuf.handle,
      0,
      headDim,
      kvHeads,
      headDim,
      n,
      eps,
    );
    // xBuf is no longer read after QKV projections; reuse it for attention output.
    _attentionFull(
      qBuf.handle,
      kBuf.handle,
      vBuf.handle,
      -1,
      xBuf.handle,
      n,
      heads,
      kvHeads,
      headDim,
    );
    // qBuf is no longer read after attention; reuse it for out_proj output.
    mo.encode(xBuf.handle, qBuf.handle, 0, n);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    return Float32List.sublistView(qBuf.view, 0, n * mo.rows);
  }

  /// Runs a vision feed-forward block (`ffn_norm`, `w1`, `w3`, SwiGLU, `w2`)
  /// in one command buffer.
  ///
  /// Returns a borrowed output view, valid until the next GPU product or
  /// disposal, or null if a required weight is missing, the dispatch exceeds
  /// Vulkan's guaranteed workgroup count, or scratch storage is unavailable.
  /// Never retain the view across an await or yield.
  Float32List? tryVisionFfn({
    required String norm,
    required String w1,
    required String w3,
    required String w2,
    required Float32List xs,
    required int n,
    required double eps,
  }) {
    _checkOpen();
    if (n < 1) {
      throw ArgumentError('GPU vision FFN: bad token count n=$n');
    }
    final wn = _vectors[norm];
    final m1 = _matrices[w1], m3 = _matrices[w3], m2 = _matrices[w2];
    if (wn == null || m1 == null || m3 == null || m2 == null) return null;
    final h = m1.cols, inter = m1.rows;
    if (wn.length != h ||
        m3.cols != h ||
        m3.rows != inter ||
        m2.cols != inter ||
        xs.length < n * h) {
      throw ArgumentError('GPU vision FFN: incompatible tensor shapes');
    }
    // Vulkan guarantees at least 65,535 workgroups per dimension; swiglu uses
    // 256 invocations per group.
    if (!(Platform.isMacOS || Platform.isIOS) &&
        (n > 65535 || (n * inter + 255) ~/ 256 > 65535)) {
      return null;
    }
    final _Buffer xBuf, normBuf, gateBuf, upBuf;
    try {
      // Copy xs before growing any output slot in case xs is a borrowed view.
      xBuf = _reserve(0, n * h);
      xBuf.view.setRange(0, n * h, xs);
      normBuf = _reserve(1, math.max(n * h, n * m2.rows));
      gateBuf = _reserve(2, n * inter);
      upBuf = _reserve(3, n * inter);
    } on StateError {
      _drop(2);
      _drop(3);
      return null;
    }
    _begin();
    _rmsNorm(xBuf.handle, 0, wn.handle, 0, normBuf.handle, 0, n, h, eps, 0);
    m1.encode(normBuf.handle, gateBuf.handle, 0, n);
    m3.encode(normBuf.handle, upBuf.handle, 0, n);
    _swiglu(gateBuf.handle, upBuf.handle, n * inter);
    // normBuf is no longer read after w1/w3; reuse it for w2 output.
    m2.encode(gateBuf.handle, normBuf.handle, 0, n);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    return Float32List.sublistView(normBuf.view, 0, n * m2.rows);
  }

  /// Runs a vision 2D gated spatial convolution block (`in_proj`,
  /// `spatial_conv`, `out_proj`) in one command buffer.
  ///
  /// Returns a borrowed output view, valid until the next GPU product or
  /// disposal, or null if a required weight is missing, the dispatch exceeds
  /// Vulkan's guaranteed workgroup count, or scratch storage is unavailable.
  /// Never retain the view across an await or yield.
  Float32List? tryVisionConv({
    required String inProj,
    required String kernel,
    required String outProj,
    required Float32List xs,
    required Int32List rasterToToken,
    required int height,
    required int width,
    required int kernelSize,
  }) {
    _checkOpen();
    final n = height * width;
    if (height < 1 ||
        width < 1 ||
        kernelSize < 1 ||
        kernelSize.isEven ||
        rasterToToken.length != n) {
      throw ArgumentError(
        'GPU vision conv: bad grid ${height}x$width k=$kernelSize',
      );
    }
    final mIn = _matrices[inProj], mOut = _matrices[outProj];
    final wKernel = _vectors[kernel];
    if (mIn == null || mOut == null || wKernel == null) return null;
    final h = mIn.cols;
    if (mIn.rows != 3 * h ||
        mOut.cols != h ||
        wKernel.length != h * kernelSize * kernelSize ||
        xs.length < n * h) {
      throw ArgumentError('GPU vision conv: incompatible tensor shapes');
    }
    for (var i = 0; i < n; i++) {
      final t = rasterToToken[i];
      if (t < 0 || t >= n) {
        throw ArgumentError('GPU vision conv: token index $t out of range');
      }
    }
    if (!(Platform.isMacOS || Platform.isIOS) && n > 65535) return null;
    final _Buffer xBuf, bcBuf, convBuf, tokBuf;
    try {
      // Copy xs before growing any output slot in case xs is a borrowed view.
      xBuf = _reserve(0, math.max(n * h, n * mOut.rows));
      xBuf.view.setRange(0, n * h, xs);
      bcBuf = _reserve(1, n * 3 * h);
      convBuf = _reserve(2, n * h);
      tokBuf = _reserve(6, n);
      Int32List.view(
        tokBuf.view.buffer,
        tokBuf.view.offsetInBytes,
        n,
      ).setRange(0, n, rasterToToken);
    } on StateError {
      _drop(2);
      _drop(6);
      return null;
    }
    _begin();
    mIn.encode(xBuf.handle, bcBuf.handle, 0, n);
    _visionConv(
      bcBuf.handle,
      wKernel.handle,
      0,
      tokBuf.handle,
      convBuf.handle,
      height,
      width,
      h,
      kernelSize,
    );
    // xBuf is no longer read after in_proj; reuse it for out_proj output.
    mOut.encode(convBuf.handle, xBuf.handle, 0, n);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    return Float32List.sublistView(xBuf.view, 0, n * mOut.rows);
  }

  /// Runs every vision layer in [layers] with the residual stream, RoPE table
  /// and raster-to-token table kept resident on the GPU, encoding all layers
  /// (and, when [pixelValues], [patchifier] and [embeddingNorm] are given,
  /// patch projection and embedding norm too) in one command buffer.
  ///
  /// Supply either pre-embedded [xs] (`[n, hiddenSize]`) or raw [pixelValues]
  /// with [patchifier] and [embeddingNorm]. Returns a borrowed view of the
  /// final residual (`[height * width, h]`), valid until the next GPU call or
  /// disposal, or null if a required weight is missing, a resident session is
  /// already active, Vulkan workgroup limits are exceeded, or scratch storage
  /// is unavailable.
  Float32List? tryVisionLayers({
    Float32List? xs,
    Float32List? pixelValues,
    String? patchifier,
    String? embeddingNorm,
    required Float32List? rope,
    required Int32List? rasterToToken,
    required int height,
    required int width,
    required int hiddenSize,
    required int intermediateSize,
    required double eps,
    required List<GpuVisionLayerSpec> layers,
  }) {
    final prepared = _prepareVisionLayers(
      xs: xs,
      pixelValues: pixelValues,
      patchifier: patchifier,
      embeddingNorm: embeddingNorm,
      rope: rope,
      rasterToToken: rasterToToken,
      height: height,
      width: width,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize,
      eps: eps,
      layers: layers,
    );
    if (prepared == null) return null;
    _begin();
    if (prepared.patchifier != null) _encodeVisionEmbed(prepared);
    for (final layer in prepared.layers) {
      _encodeVisionLayer(prepared, layer);
    }
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    return Float32List.sublistView(
      prepared.visionX.view,
      0,
      prepared.n * hiddenSize,
    );
  }

  /// Starts a GPU-resident vision pass so each layer (and optionally the
  /// initial patchifier + embedding norm via [GpuVisionRunner.runEmbed]) runs
  /// in one command buffer without copying the residual stream back to the CPU
  /// between stages. The caller must call [GpuVisionRunner.close] in a
  /// `finally` block, and must not call other [GpuLinear] methods until it
  /// closes.
  ///
  /// Returns null when weights are missing, another resident session is
  /// active, Vulkan limits are exceeded, or scratch storage is unavailable.
  GpuVisionRunner? startVisionLayers({
    Float32List? xs,
    Float32List? pixelValues,
    String? patchifier,
    String? embeddingNorm,
    required Float32List? rope,
    required Int32List? rasterToToken,
    required int height,
    required int width,
    required int hiddenSize,
    required int intermediateSize,
    required double eps,
    required List<GpuVisionLayerSpec> layers,
  }) {
    final prepared = _prepareVisionLayers(
      xs: xs,
      pixelValues: pixelValues,
      patchifier: patchifier,
      embeddingNorm: embeddingNorm,
      rope: rope,
      rasterToToken: rasterToToken,
      height: height,
      width: width,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize,
      eps: eps,
      layers: layers,
    );
    if (prepared == null) return null;
    _visionActive = true;
    return GpuVisionRunner._(this, prepared);
  }

  _PreparedVisionLayers? _prepareVisionLayers({
    required Float32List? xs,
    required Float32List? pixelValues,
    required String? patchifier,
    required String? embeddingNorm,
    required Float32List? rope,
    required Int32List? rasterToToken,
    required int height,
    required int width,
    required int hiddenSize,
    required int intermediateSize,
    required double eps,
    required List<GpuVisionLayerSpec> layers,
  }) {
    _checkOpen();
    if (_visionActive || layers.isEmpty) return null;
    final n = height * width;
    final embedOnGpu = pixelValues != null;
    if (height < 1 ||
        width < 1 ||
        hiddenSize < 32 ||
        intermediateSize < 1 ||
        (!embedOnGpu && (xs == null || xs.length < n * hiddenSize)) ||
        (embedOnGpu && (patchifier == null || embeddingNorm == null))) {
      throw ArgumentError('GPU vision layers: bad dimensions');
    }
    _F32Matrix? mPatch;
    _Buffer? wEmbedNorm;
    if (embedOnGpu) {
      mPatch = _f32Matrices[patchifier!];
      wEmbedNorm = _vectors[embeddingNorm!];
      if (mPatch == null || wEmbedNorm == null) return null;
      if (mPatch.rows != hiddenSize ||
          wEmbedNorm.length != hiddenSize ||
          pixelValues.length < n * mPatch.cols) {
        throw ArgumentError('GPU vision layers: incompatible patchifier shape');
      }
    }
    if (!(Platform.isMacOS || Platform.isIOS) &&
        (n > 65535 ||
            (n * math.max(hiddenSize, intermediateSize) + 255) ~/ 256 >
                65535)) {
      return null;
    }

    var hasConv = false;
    var hasAttn = false;
    var maxKvDim = 0;
    var headDim = 0;
    final resolved = <_ResolvedVisionLayer>[];
    for (final spec in layers) {
      final opNorm = _vectors[spec.operatorNorm];
      final ffnNorm = _vectors[spec.ffnNorm];
      final mOut = _matrices[spec.outProj];
      final w1 = _matrices[spec.w1];
      final w3 = _matrices[spec.w3];
      final w2 = _matrices[spec.w2];
      if (opNorm == null ||
          ffnNorm == null ||
          mOut == null ||
          w1 == null ||
          w3 == null ||
          w2 == null) {
        return null;
      }
      if (opNorm.length != hiddenSize ||
          ffnNorm.length != hiddenSize ||
          mOut.rows != hiddenSize ||
          mOut.cols != hiddenSize ||
          w1.rows != intermediateSize ||
          w1.cols != hiddenSize ||
          w3.rows != intermediateSize ||
          w3.cols != hiddenSize ||
          w2.rows != hiddenSize ||
          w2.cols != intermediateSize) {
        throw ArgumentError('GPU vision layers: incompatible shared shapes');
      }
      if (spec.isConv) {
        hasConv = true;
        final mIn = _matrices[spec.inProj!];
        final wKernel = _vectors[spec.convKernel!];
        if (mIn == null || wKernel == null) return null;
        final k = spec.kernelSize;
        if (k < 1 ||
            k.isEven ||
            mIn.rows != 3 * hiddenSize ||
            mIn.cols != hiddenSize ||
            wKernel.length != hiddenSize * k * k) {
          throw ArgumentError('GPU vision layers: incompatible conv shapes');
        }
        resolved.add(
          _ResolvedVisionLayer.conv(
            opNorm: opNorm,
            inProj: mIn,
            convKernel: wKernel,
            kernelSize: k,
            outProj: mOut,
            ffnNorm: ffnNorm,
            w1: w1,
            w3: w3,
            w2: w2,
          ),
        );
      } else {
        hasAttn = true;
        final d = spec.headDim;
        if (spec.heads <= 0 ||
            spec.kvHeads <= 0 ||
            spec.heads % spec.kvHeads != 0 ||
            d <= 0 ||
            d % 4 != 0 ||
            d > 512 ||
            spec.heads * d != hiddenSize) {
          return null;
        }
        final mq = _matrices[spec.q!];
        final mk = _matrices[spec.k!];
        final mv = _matrices[spec.v!];
        final qNorm = _vectors[spec.qNorm!];
        final kNorm = _vectors[spec.kNorm!];
        if (mq == null ||
            mk == null ||
            mv == null ||
            qNorm == null ||
            kNorm == null) {
          return null;
        }
        final kvDim = spec.kvHeads * d;
        if (mq.rows != hiddenSize ||
            mq.cols != hiddenSize ||
            mk.rows != kvDim ||
            mk.cols != hiddenSize ||
            mv.rows != kvDim ||
            mv.cols != hiddenSize ||
            qNorm.length != d ||
            kNorm.length != d) {
          throw ArgumentError('GPU vision layers: incompatible attn shapes');
        }
        if (headDim == 0) {
          headDim = d;
        } else if (headDim != d) {
          return null;
        }
        if (kvDim > maxKvDim) maxKvDim = kvDim;
        resolved.add(
          _ResolvedVisionLayer.attention(
            opNorm: opNorm,
            q: mq,
            k: mk,
            v: mv,
            qNorm: qNorm,
            kNorm: kNorm,
            heads: spec.heads,
            kvHeads: spec.kvHeads,
            headDim: d,
            outProj: mOut,
            ffnNorm: ffnNorm,
            w1: w1,
            w3: w3,
            w2: w2,
          ),
        );
      }
    }

    if (hasConv) {
      if (rasterToToken == null || rasterToToken.length != n) {
        throw ArgumentError('GPU vision layers: bad rasterToToken length');
      }
      for (var i = 0; i < n; i++) {
        final t = rasterToToken[i];
        if (t < 0 || t >= n) {
          throw ArgumentError('GPU vision layers: token index $t out of range');
        }
      }
    }
    if (hasAttn && (rope == null || rope.length < n * headDim)) {
      throw ArgumentError('GPU vision layers: bad RoPE table length');
    }

    final _Buffer visionX, normBuf, slot1, slot2;
    _Buffer? vBuf, ropeBuf, tokBuf;
    try {
      // Copy input before resizing other scratch slots.
      visionX = _reserve(5, n * hiddenSize, readback: true);
      if (!embedOnGpu) {
        visionX.view.setRange(0, n * hiddenSize, xs!);
      }
      normBuf = _reserve(0, n * hiddenSize);
      final slot1Need = math.max(
        math.max(
          hasConv ? n * 3 * hiddenSize : n * hiddenSize,
          n * intermediateSize,
        ),
        mPatch == null ? 0 : n * mPatch.cols,
      );
      slot1 = _reserve(1, slot1Need);
      if (embedOnGpu) {
        slot1.view.setRange(0, n * mPatch!.cols, pixelValues);
      }
      slot2 = _reserve(2, math.max(n * hiddenSize, n * intermediateSize));
      if (hasAttn) {
        vBuf = _reserve(3, n * maxKvDim);
        ropeBuf = _reserve(4, n * headDim);
        ropeBuf.view.setRange(0, n * headDim, rope!);
      }
      if (hasConv) {
        tokBuf = _reserve(6, n);
        Int32List.view(
          tokBuf.view.buffer,
          tokBuf.view.offsetInBytes,
          n,
        ).setRange(0, n, rasterToToken!);
      }
    } on StateError {
      _drop(2);
      _drop(3);
      _drop(4);
      _drop(5);
      _drop(6);
      return null;
    }

    return _PreparedVisionLayers(
      height: height,
      width: width,
      n: n,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize,
      eps: eps,
      patchifier: mPatch,
      embedNorm: wEmbedNorm,
      visionX: visionX,
      normBuf: normBuf,
      slot1: slot1,
      slot2: slot2,
      vBuf: vBuf,
      ropeBuf: ropeBuf,
      tokBuf: tokBuf,
      layers: resolved,
    );
  }

  void _encodeVisionEmbed(_PreparedVisionLayers p) {
    final m = p.patchifier!;
    _matmulF32(
      m.buffer.handle,
      0,
      p.slot1.handle,
      0,
      p.normBuf.handle,
      0,
      p.hiddenSize,
      m.cols,
      p.n,
    );
    _rmsNorm(
      p.normBuf.handle,
      0,
      p.embedNorm!.handle,
      0,
      p.visionX.handle,
      0,
      p.n,
      p.hiddenSize,
      p.eps,
      0,
    );
  }

  void _encodeVisionLayer(_PreparedVisionLayers p, _ResolvedVisionLayer l) {
    final n = p.n, h = p.hiddenSize, inter = p.intermediateSize, eps = p.eps;
    final x = p.visionX.handle;
    final norm = p.normBuf.handle;
    final s1 = p.slot1.handle;
    final s2 = p.slot2.handle;
    _rmsNorm(x, 0, l.opNorm.handle, 0, norm, 0, n, h, eps, 0);
    if (l.isConv) {
      l.inProj!.encode(norm, s1, 0, n);
      _visionConv(
        s1,
        l.convKernel!.handle,
        0,
        p.tokBuf!.handle,
        s2,
        p.height,
        p.width,
        h,
        l.kernelSize,
      );
      l.outProj.encode(s2, norm, 0, n);
      _add(norm, 0, x, 0, n * h);
    } else {
      final v = p.vBuf!.handle;
      final rope = p.ropeBuf!.handle;
      final d = l.headDim;
      final kvDim = l.kvHeads * d;
      l.q!.encode(norm, s1, 0, n);
      l.k!.encode(norm, s2, 0, n);
      l.v!.encode(norm, v, 0, n);
      _headNormRope(
        s1,
        0,
        h,
        l.qNorm!.handle,
        0,
        rope,
        0,
        d,
        l.heads,
        d,
        n,
        eps,
      );
      _headNormRope(
        s2,
        0,
        kvDim,
        l.kNorm!.handle,
        0,
        rope,
        0,
        d,
        l.kvHeads,
        d,
        n,
        eps,
      );
      // norm is no longer read after QKV projections; reuse it for attention output.
      _attentionFull(s1, s2, v, -1, norm, n, l.heads, l.kvHeads, d);
      // s1 is no longer read after attention; reuse it for out_proj output.
      l.outProj.encode(norm, s1, 0, n);
      _add(s1, 0, x, 0, n * h);
    }
    _rmsNorm(x, 0, l.ffnNorm.handle, 0, norm, 0, n, h, eps, 0);
    l.w1.encode(norm, s1, 0, n);
    l.w3.encode(norm, s2, 0, n);
    _swiglu(s1, s2, n * inter);
    l.w2.encode(s1, norm, 0, n);
    _add(norm, 0, x, 0, n * h);
  }

  /// Runs the 3-stage Conv2d audio downsampling stem and `pre_encode.out`
  /// projection on the GPU in one command buffer.
  ///
  /// Returns a borrowed view of the downsampled output (`[nt3, hiddenSize]`),
  /// valid until the next GPU call or disposal, or null if a required weight is
  /// missing, another resident session is active, device limits are exceeded,
  /// or scratch storage is unavailable.
  Float32List? tryAudioDownsample({
    required Float32List mel,
    required int freq,
    required int time,
    required int hiddenSize,
    required GpuAudioDownsampleSpec spec,
  }) {
    final resolved = _resolveAudioDownsample(
      mel: mel,
      freq: freq,
      time: time,
      hiddenSize: hiddenSize,
      spec: spec,
    );
    if (resolved == null) return null;
    final scratch = _allocAudioDownsampleScratch(resolved, mel);
    if (scratch == null) return null;
    try {
      final _Buffer outBuf;
      try {
        outBuf = _reserve(5, resolved.t3 * hiddenSize, readback: true);
      } on StateError {
        _drop(5);
        return null;
      }
      _begin();
      _encodeAudioDownsample(resolved, scratch, outBuf.handle);
      if (_commit(1) != 1) throw StateError('GPU command buffer failed');
      return Float32List.sublistView(outBuf.view, 0, resolved.t3 * hiddenSize);
    } finally {
      scratch.releaseTemp();
    }
  }

  /// Runs the 3-stage Conv2d audio downsampling stem, `pre_encode.out`, all
  /// audio encoder [layers], and [postNorm] on the GPU in one command buffer,
  /// keeping the residual stream resident across the entire encoder.
  ///
  /// Returns a borrowed view of the normalized output (`[nt3, hiddenSize]`),
  /// valid until the next GPU call or disposal, or null if any required weight
  /// is missing or device limits / scratch storage prevent GPU execution.
  Float32List? tryAudioEncode({
    required Float32List mel,
    required int freq,
    required int time,
    required Float32List? rope,
    required int hiddenSize,
    required int intermediateSize,
    required double eps,
    required String postNorm,
    required GpuAudioDownsampleSpec downsample,
    required List<GpuAudioLayerSpec> layers,
  }) {
    final resolvedDown = _resolveAudioDownsample(
      mel: mel,
      freq: freq,
      time: time,
      hiddenSize: hiddenSize,
      spec: downsample,
    );
    if (resolvedDown == null) return null;
    final prepared = _prepareAudioLayers(
      xs: null,
      rope: rope,
      n: resolvedDown.t3,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize,
      eps: eps,
      postNorm: postNorm,
      layers: layers,
    );
    if (prepared == null) return null;
    final scratch = _allocAudioDownsampleScratch(resolvedDown, mel);
    if (scratch == null) return null;
    try {
      _begin();
      _encodeAudioDownsample(resolvedDown, scratch, prepared.audioX.handle);
      for (final layer in prepared.layers) {
        _encodeAudioLayer(prepared, layer);
      }
      _encodeAudioPostNorm(prepared);
      if (_commit(1) != 1) throw StateError('GPU command buffer failed');
      return Float32List.sublistView(
        prepared.audioX.view,
        0,
        prepared.n * hiddenSize,
      );
    } finally {
      scratch.releaseTemp();
    }
  }

  /// Starts a GPU-resident audio pass covering downsampling, every encoder
  /// layer, and [postNorm] one stage at a time (for stage capture). Call
  /// [GpuAudioRunner.runDownsample] before [GpuAudioRunner.runLayer], and
  /// always call [GpuAudioRunner.close] in a `finally` block.
  GpuAudioRunner? startAudioEncode({
    required Float32List mel,
    required int freq,
    required int time,
    required Float32List? rope,
    required int hiddenSize,
    required int intermediateSize,
    required double eps,
    required String postNorm,
    required GpuAudioDownsampleSpec downsample,
    required List<GpuAudioLayerSpec> layers,
  }) {
    final resolvedDown = _resolveAudioDownsample(
      mel: mel,
      freq: freq,
      time: time,
      hiddenSize: hiddenSize,
      spec: downsample,
    );
    if (resolvedDown == null) return null;
    final prepared = _prepareAudioLayers(
      xs: null,
      rope: rope,
      n: resolvedDown.t3,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize,
      eps: eps,
      postNorm: postNorm,
      layers: layers,
    );
    if (prepared == null) return null;
    final scratch = _allocAudioDownsampleScratch(resolvedDown, mel);
    if (scratch == null) return null;
    _visionActive = true;
    return GpuAudioRunner._(
      this,
      prepared,
      downsample: resolvedDown,
      downsampleScratch: scratch,
    );
  }

  /// Runs every audio encoder layer in [layers] plus [postNorm] with the
  /// residual stream and RoPE table kept resident on the GPU, encoding the
  /// whole clip in one command buffer.
  ///
  /// Returns a borrowed view of the normalized output (`[n, hiddenSize]`),
  /// valid until the next GPU call or disposal, or null if a required weight
  /// is missing, another resident session is active, device limits are
  /// exceeded, or scratch storage is unavailable.
  Float32List? tryAudioLayers({
    required Float32List xs,
    required Float32List? rope,
    required int n,
    required int hiddenSize,
    required int intermediateSize,
    required double eps,
    required String postNorm,
    required List<GpuAudioLayerSpec> layers,
  }) {
    final prepared = _prepareAudioLayers(
      xs: xs,
      rope: rope,
      n: n,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize,
      eps: eps,
      postNorm: postNorm,
      layers: layers,
    );
    if (prepared == null) return null;
    _begin();
    for (final layer in prepared.layers) {
      _encodeAudioLayer(prepared, layer);
    }
    _encodeAudioPostNorm(prepared);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    return Float32List.sublistView(prepared.audioX.view, 0, n * hiddenSize);
  }

  /// Starts a GPU-resident audio pass so each layer and the final [postNorm]
  /// run in one command buffer without copying the residual stream back to
  /// the CPU between layers (for stage capture). The caller must call
  /// [GpuAudioRunner.close] in a `finally` block.
  GpuAudioRunner? startAudioLayers({
    required Float32List xs,
    required Float32List? rope,
    required int n,
    required int hiddenSize,
    required int intermediateSize,
    required double eps,
    required String postNorm,
    required List<GpuAudioLayerSpec> layers,
  }) {
    final prepared = _prepareAudioLayers(
      xs: xs,
      rope: rope,
      n: n,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize,
      eps: eps,
      postNorm: postNorm,
      layers: layers,
    );
    if (prepared == null) return null;
    _visionActive = true;
    return GpuAudioRunner._(this, prepared);
  }

  _ResolvedAudioDownsample? _resolveAudioDownsample({
    required Float32List mel,
    required int freq,
    required int time,
    required int hiddenSize,
    required GpuAudioDownsampleSpec spec,
  }) {
    _checkOpen();
    if (_visionActive) return null;
    final ch = spec.channels;
    if (freq < 1 ||
        time < 1 ||
        ch < 4 ||
        ch % 4 != 0 ||
        hiddenSize < 32 ||
        mel.length < freq * time) {
      return null;
    }
    final f1 = (freq + 1) ~/ 2, t1 = (time + 1) ~/ 2;
    final f2 = (f1 + 1) ~/ 2, t2 = (t1 + 1) ~/ 2;
    final f3 = (f2 + 1) ~/ 2, t3 = (t2 + 1) ~/ 2;
    if (!(Platform.isMacOS || Platform.isIOS) &&
        ((f1 * ch + 255) ~/ 256 > 65535 ||
            t1 > 65535 ||
            (f2 * t2 + 7) ~/ 8 > 65535)) {
      return null;
    }
    final w0 = _vectors[spec.conv0Weight], b0 = _vectors[spec.conv0Bias];
    final w2 = _vectors[spec.conv2Weight], b2 = _vectors[spec.conv2Bias];
    final w3 = _f32Matrices[spec.conv3Weight], b3 = _vectors[spec.conv3Bias];
    final w5 = _vectors[spec.conv5Weight], b5 = _vectors[spec.conv5Bias];
    final w6 = _f32Matrices[spec.conv6Weight], b6 = _vectors[spec.conv6Bias];
    final preW = _matrices[spec.preEncodeWeight];
    final preB = _vectors[spec.preEncodeBias];
    if (w0 == null ||
        b0 == null ||
        w2 == null ||
        b2 == null ||
        w3 == null ||
        b3 == null ||
        w5 == null ||
        b5 == null ||
        w6 == null ||
        b6 == null ||
        preW == null ||
        preB == null) {
      return null;
    }
    if (w0.length != ch * 9 ||
        b0.length != ch ||
        w2.length != ch * 9 ||
        b2.length != ch ||
        w3.rows != ch ||
        w3.cols != ch ||
        b3.length != ch ||
        w5.length != ch * 9 ||
        b5.length != ch ||
        w6.rows != ch ||
        w6.cols != ch ||
        b6.length != ch ||
        preW.rows != hiddenSize ||
        preW.cols != ch * f3 ||
        preB.length != hiddenSize) {
      throw ArgumentError('GPU audio downsample: incompatible weight shapes');
    }
    return _ResolvedAudioDownsample(
      f0: freq,
      t0: time,
      f1: f1,
      t1: t1,
      f2: f2,
      t2: t2,
      f3: f3,
      t3: t3,
      ch: ch,
      hiddenSize: hiddenSize,
      w0: w0,
      b0: b0,
      w2: w2,
      b2: b2,
      w3: w3,
      b3: b3,
      w5: w5,
      b5: b5,
      w6: w6,
      b6: b6,
      preEncodeWeight: preW,
      preEncodeBias: preB,
    );
  }

  // Keep small scratch buffers (<= 16 MB total, covering LiveASR chunks) cached
  // across calls; allocate larger clip buffers temporarily and free them right
  // after commit so long recordings do not hold 100+ MB on mobile devices.
  static const _maxCachedAudioDownsampleFloats = 4 * 1024 * 1024;

  _AudioDownsampleScratch? _allocAudioDownsampleScratch(
    _ResolvedAudioDownsample d,
    Float32List mel,
  ) {
    final inLen = d.f0 * d.t0;
    final aLen = d.f1 * d.t1 * d.ch;
    final bLen = d.f2 * d.t2 * d.ch;
    final maxBytes = math.max(inLen, math.max(aLen, bLen)) * 4;
    if (maxBytes > _maxBufferLength()) return null;
    if (inLen + aLen + bLen <= _maxCachedAudioDownsampleFloats) {
      try {
        final inBuf = _reserve(8, inLen);
        inBuf.view.setRange(0, inLen, mel);
        final bufA = _reserve(9, aLen);
        final bufB = _reserve(10, bLen);
        return _AudioDownsampleScratch(inBuf, bufA, bufB, temporary: false);
      } on StateError {
        _drop(8);
        _drop(9);
        _drop(10);
        return null;
      }
    }
    _Buffer? inBuf, bufA, bufB;
    try {
      inBuf = _Buffer(inLen);
      inBuf.view.setRange(0, inLen, mel);
      bufA = _Buffer(aLen);
      bufB = _Buffer(bLen);
      return _AudioDownsampleScratch(inBuf, bufA, bufB, temporary: true);
    } on StateError {
      if (bufB != null) _release(bufB.handle);
      if (bufA != null) _release(bufA.handle);
      if (inBuf != null) _release(inBuf.handle);
      return null;
    }
  }

  void _encodeAudioDownsample(
    _ResolvedAudioDownsample d,
    _AudioDownsampleScratch s,
    int outHandle,
  ) {
    _audioConv2d(
      s.inBuf.handle,
      0,
      d.w0.handle,
      0,
      d.b0.handle,
      0,
      s.bufA.handle,
      0,
      d.f0,
      d.t0,
      d.f1,
      d.t1,
      d.ch,
      1,
      1,
    );
    _audioConv2d(
      s.bufA.handle,
      0,
      d.w2.handle,
      0,
      d.b2.handle,
      0,
      s.bufB.handle,
      0,
      d.f1,
      d.t1,
      d.f2,
      d.t2,
      d.ch,
      0,
      0,
    );
    _matmulF32(
      d.w3.buffer.handle,
      0,
      s.bufB.handle,
      0,
      s.bufA.handle,
      0,
      d.ch,
      d.ch,
      d.f2 * d.t2,
    );
    _audioBiasSilu(
      s.bufA.handle,
      0,
      d.b3.handle,
      0,
      s.bufA.handle,
      0,
      d.f2,
      d.t2,
      d.ch,
      0,
    );
    _audioConv2d(
      s.bufA.handle,
      0,
      d.w5.handle,
      0,
      d.b5.handle,
      0,
      s.bufB.handle,
      0,
      d.f2,
      d.t2,
      d.f3,
      d.t3,
      d.ch,
      0,
      0,
    );
    _matmulF32(
      d.w6.buffer.handle,
      0,
      s.bufB.handle,
      0,
      s.bufA.handle,
      0,
      d.ch,
      d.ch,
      d.f3 * d.t3,
    );
    _audioBiasSilu(
      s.bufA.handle,
      0,
      d.b6.handle,
      0,
      s.bufB.handle,
      0,
      d.f3,
      d.t3,
      d.ch,
      1,
    );
    d.preEncodeWeight.encode(s.bufB.handle, outHandle, 0, d.t3);
    _steer(outHandle, 0, d.preEncodeBias.handle, 0, d.t3, d.hiddenSize, 0, 1.0);
  }

  _PreparedAudioLayers? _prepareAudioLayers({
    required Float32List? xs,
    required Float32List? rope,
    required int n,
    required int hiddenSize,
    required int intermediateSize,
    required double eps,
    required String postNorm,
    required List<GpuAudioLayerSpec> layers,
  }) {
    _checkOpen();
    if (_visionActive || layers.isEmpty) return null;
    if (n < 1 ||
        hiddenSize < 32 ||
        intermediateSize < 1 ||
        (xs != null && xs.length < n * hiddenSize)) {
      throw ArgumentError('GPU audio layers: bad dimensions');
    }
    if (!(Platform.isMacOS || Platform.isIOS) &&
        (n > 65535 ||
            (n * math.max(hiddenSize, intermediateSize) + 255) ~/ 256 >
                65535)) {
      return null;
    }
    final postNormBuf = _vectors[postNorm];
    if (postNormBuf == null) return null;
    if (postNormBuf.length != hiddenSize) {
      throw ArgumentError('GPU audio layers: incompatible postNorm shape');
    }

    var hasConv = false;
    var hasAttn = false;
    var maxK = 0;
    var maxKvDim = 0;
    var headDim = 0;
    final hasLong = _longAttention() == 1;
    final maxShared = _maxThreadgroupMemory();
    final resolved = <_ResolvedAudioLayer>[];
    for (final spec in layers) {
      final opNorm = _vectors[spec.operatorNorm];
      final ffnNorm = _vectors[spec.ffnNorm];
      final w1 = _matrices[spec.w1];
      final w3 = _matrices[spec.w3];
      final w2 = _matrices[spec.w2];
      if (opNorm == null ||
          ffnNorm == null ||
          w1 == null ||
          w3 == null ||
          w2 == null) {
        return null;
      }
      if (opNorm.length != hiddenSize ||
          ffnNorm.length != hiddenSize ||
          w1.rows != intermediateSize ||
          w1.cols != hiddenSize ||
          w3.rows != intermediateSize ||
          w3.cols != hiddenSize ||
          w2.rows != hiddenSize ||
          w2.cols != intermediateSize) {
        throw ArgumentError('GPU audio layers: incompatible FFN shapes');
      }
      if (spec.isConv) {
        hasConv = true;
        final k = spec.kernelSize;
        if (k < 2 || k > 16) return null;
        final pw1 = _matrices[spec.convPw1!];
        final dw = _vectors[spec.convDw!];
        final pw2 = _matrices[spec.convPw2!];
        if (pw1 == null || dw == null || pw2 == null) return null;
        if (pw1.rows != 3 * hiddenSize ||
            pw1.cols != hiddenSize ||
            dw.length != hiddenSize * k ||
            pw2.rows != hiddenSize ||
            pw2.cols != hiddenSize) {
          throw ArgumentError('GPU audio layers: incompatible conv shapes');
        }
        if (k > maxK) maxK = k;
        resolved.add(
          _ResolvedAudioLayer.conv(
            opNorm: opNorm,
            convPw1: pw1,
            convDw: dw,
            convPw2: pw2,
            kernelSize: k,
            ffnNorm: ffnNorm,
            w1: w1,
            w3: w3,
            w2: w2,
          ),
        );
      } else {
        hasAttn = true;
        final d = spec.headDim;
        if (spec.heads <= 0 ||
            spec.kvHeads <= 0 ||
            spec.heads % spec.kvHeads != 0 ||
            d <= 0 ||
            d % 4 != 0 ||
            d > 512 ||
            spec.heads * d != hiddenSize ||
            spec.window < 0) {
          return null;
        }
        final keysOfLast = spec.window > 0 && n > spec.window ? spec.window : n;
        if (!hasLong && keysOfLast * 4 + 128 > maxShared) return null;
        final mq = _matrices[spec.q!];
        final mk = _matrices[spec.k!];
        final mv = _matrices[spec.v!];
        final mo = _matrices[spec.outProj!];
        final qNorm = _vectors[spec.qNorm!];
        final kNorm = _vectors[spec.kNorm!];
        if (mq == null ||
            mk == null ||
            mv == null ||
            mo == null ||
            qNorm == null ||
            kNorm == null) {
          return null;
        }
        final kvDim = spec.kvHeads * d;
        if (mq.rows != hiddenSize ||
            mq.cols != hiddenSize ||
            mk.rows != kvDim ||
            mk.cols != hiddenSize ||
            mv.rows != kvDim ||
            mv.cols != hiddenSize ||
            mo.rows != hiddenSize ||
            mo.cols != hiddenSize ||
            qNorm.length != d ||
            kNorm.length != d) {
          throw ArgumentError('GPU audio layers: incompatible attn shapes');
        }
        if (headDim == 0) {
          headDim = d;
        } else if (headDim != d) {
          return null;
        }
        if (kvDim > maxKvDim) maxKvDim = kvDim;
        resolved.add(
          _ResolvedAudioLayer.attention(
            opNorm: opNorm,
            q: mq,
            k: mk,
            v: mv,
            outProj: mo,
            qNorm: qNorm,
            kNorm: kNorm,
            heads: spec.heads,
            kvHeads: spec.kvHeads,
            headDim: d,
            window: spec.window,
            ffnNorm: ffnNorm,
            w1: w1,
            w3: w3,
            w2: w2,
          ),
        );
      }
    }

    if (hasAttn && (rope == null || rope.length < n * headDim)) {
      throw ArgumentError('GPU audio layers: bad RoPE table length');
    }

    final _Buffer audioX, normBuf, slot1, slot2;
    _Buffer? vBuf, ropeBuf, convHist, zeroHist;
    try {
      audioX = _reserve(5, n * hiddenSize, readback: true);
      if (xs != null) audioX.view.setRange(0, n * hiddenSize, xs);
      normBuf = _reserve(0, n * hiddenSize);
      slot1 = _reserve(
        1,
        math.max(
          hasConv ? n * 3 * hiddenSize : n * hiddenSize,
          n * intermediateSize,
        ),
      );
      slot2 = _reserve(2, math.max(n * hiddenSize, n * intermediateSize));
      if (hasAttn) {
        vBuf = _reserve(3, n * maxKvDim);
        ropeBuf = _reserve(4, n * headDim);
        ropeBuf.view.setRange(0, n * headDim, rope!);
      }
      if (hasConv) {
        final histLen = (maxK - 1) * hiddenSize;
        convHist = _reserve(6, histLen);
        zeroHist = _reserve(7, histLen);
        zeroHist.view.fillRange(0, histLen, 0.0);
      }
    } on StateError {
      _drop(2);
      _drop(3);
      _drop(4);
      _drop(5);
      _drop(6);
      _drop(7);
      return null;
    }

    return _PreparedAudioLayers(
      n: n,
      hiddenSize: hiddenSize,
      intermediateSize: intermediateSize,
      eps: eps,
      postNorm: postNormBuf,
      audioX: audioX,
      normBuf: normBuf,
      slot1: slot1,
      slot2: slot2,
      vBuf: vBuf,
      ropeBuf: ropeBuf,
      convHist: convHist,
      zeroHist: zeroHist,
      layers: resolved,
    );
  }

  void _encodeAudioLayer(_PreparedAudioLayers p, _ResolvedAudioLayer l) {
    final n = p.n, h = p.hiddenSize, inter = p.intermediateSize, eps = p.eps;
    final x = p.audioX.handle;
    final norm = p.normBuf.handle;
    final s1 = p.slot1.handle;
    final s2 = p.slot2.handle;
    _rmsNorm(x, 0, l.opNorm.handle, 0, norm, 0, n, h, eps, 0);
    if (l.isConv) {
      l.convPw1!.encode(norm, s1, 0, n);
      _copy(
        p.zeroHist!.handle,
        0,
        p.convHist!.handle,
        0,
        (l.kernelSize - 1) * h,
      );
      _conv(
        s1,
        l.convDw!.handle,
        0,
        p.convHist!.handle,
        s2,
        h,
        l.kernelSize,
        n,
      );
      l.convPw2!.encode(s2, norm, 0, n);
      _add(norm, 0, x, 0, n * h);
    } else {
      final v = p.vBuf!.handle;
      final rope = p.ropeBuf!.handle;
      final d = l.headDim;
      final kvDim = l.kvHeads * d;
      l.q!.encode(norm, s1, 0, n);
      l.k!.encode(norm, s2, 0, n);
      l.v!.encode(norm, v, 0, n);
      _headNormRope(
        s1,
        0,
        h,
        l.qNorm!.handle,
        0,
        rope,
        0,
        d,
        l.heads,
        d,
        n,
        eps,
      );
      _headNormRope(
        s2,
        0,
        kvDim,
        l.kNorm!.handle,
        0,
        rope,
        0,
        d,
        l.kvHeads,
        d,
        n,
        eps,
      );
      _attention(s1, s2, v, -1, norm, 0, n, l.heads, l.kvHeads, d, l.window);
      l.outProj!.encode(norm, s1, 0, n);
      _add(s1, 0, x, 0, n * h);
    }
    _rmsNorm(x, 0, l.ffnNorm.handle, 0, norm, 0, n, h, eps, 0);
    l.w1.encode(norm, s1, 0, n);
    l.w3.encode(norm, s2, 0, n);
    _swiglu(s1, s2, n * inter);
    l.w2.encode(s1, norm, 0, n);
    _add(norm, 0, x, 0, n * h);
  }

  void _encodeAudioPostNorm(_PreparedAudioLayers p) {
    final n = p.n, h = p.hiddenSize;
    _rmsNorm(
      p.audioX.handle,
      0,
      p.postNorm.handle,
      0,
      p.normBuf.handle,
      0,
      n,
      h,
      p.eps,
      0,
    );
    _copy(p.normBuf.handle, 0, p.audioX.handle, 0, n * h);
  }

  _Buffer _input(Float32List xs, int count) {
    final x = _reserve(0, count);
    // xs may be a previous output. Copy it before resizing any output.
    x.view.setRange(0, count, xs);
    return x;
  }

  _Buffer _reserve(int slot, int floats, {bool readback = false}) {
    final buffer = _scratch[slot];
    if (buffer != null && buffer.length >= floats) return buffer;
    _drop(slot);
    final grown = _Buffer(floats, readback: readback);
    _owned.add(grown.handle);
    return _scratch[slot] = grown;
  }

  void _drop(int slot) {
    final buffer = _scratch[slot];
    if (buffer == null) return;
    _scratch[slot] = null;
    _owned.remove(buffer.handle);
    _release(buffer.handle);
  }

  void _checkOpen() {
    if (_disposed) throw StateError('the GPU products are disposed');
  }

  /// Releases every GPU buffer. Using this afterwards throws.
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _visionActive = false;
    _owned.forEach(_release);
    _owned.clear();
    _shared.clear();
    _matrices.clear();
    _f32Matrices.clear();
    _vectors.clear();
    _scratch.fillRange(0, _scratch.length, null);
  }
}

final class _F32Matrix {
  const _F32Matrix(this.buffer, this.rows, this.cols);
  final _Buffer buffer;
  final int rows, cols;
}

/// Weight names and parameters for one LFM3-VL vision layer on [GpuLinear].
final class GpuVisionLayerSpec {
  const GpuVisionLayerSpec.conv({
    required this.operatorNorm,
    required this.inProj,
    required this.convKernel,
    required this.outProj,
    required this.ffnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
    required this.kernelSize,
  }) : isConv = true,
       q = null,
       k = null,
       v = null,
       qNorm = null,
       kNorm = null,
       heads = 0,
       kvHeads = 0,
       headDim = 0;

  const GpuVisionLayerSpec.attention({
    required this.operatorNorm,
    required this.q,
    required this.k,
    required this.v,
    required this.qNorm,
    required this.kNorm,
    required this.outProj,
    required this.ffnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
    required this.heads,
    required this.kvHeads,
    required this.headDim,
  }) : isConv = false,
       inProj = null,
       convKernel = null,
       kernelSize = 0;

  final bool isConv;
  final String operatorNorm, outProj, ffnNorm, w1, w3, w2;
  final String? inProj, convKernel, q, k, v, qNorm, kNorm;
  final int kernelSize, heads, kvHeads, headDim;
}

final class _ResolvedVisionLayer {
  const _ResolvedVisionLayer.conv({
    required this.opNorm,
    required this.inProj,
    required this.convKernel,
    required this.kernelSize,
    required this.outProj,
    required this.ffnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
  }) : isConv = true,
       q = null,
       k = null,
       v = null,
       qNorm = null,
       kNorm = null,
       heads = 0,
       kvHeads = 0,
       headDim = 0;

  const _ResolvedVisionLayer.attention({
    required this.opNorm,
    required this.q,
    required this.k,
    required this.v,
    required this.qNorm,
    required this.kNorm,
    required this.heads,
    required this.kvHeads,
    required this.headDim,
    required this.outProj,
    required this.ffnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
  }) : isConv = false,
       inProj = null,
       convKernel = null,
       kernelSize = 0;

  final bool isConv;
  final _Buffer opNorm, ffnNorm;
  final _Matrix outProj, w1, w3, w2;
  final _Matrix? inProj, q, k, v;
  final _Buffer? convKernel, qNorm, kNorm;
  final int kernelSize, heads, kvHeads, headDim;
}

final class _PreparedVisionLayers {
  const _PreparedVisionLayers({
    required this.height,
    required this.width,
    required this.n,
    required this.hiddenSize,
    required this.intermediateSize,
    required this.eps,
    required this.patchifier,
    required this.embedNorm,
    required this.visionX,
    required this.normBuf,
    required this.slot1,
    required this.slot2,
    required this.vBuf,
    required this.ropeBuf,
    required this.tokBuf,
    required this.layers,
  });

  final int height, width, n, hiddenSize, intermediateSize;
  final double eps;
  final _F32Matrix? patchifier;
  final _Buffer? embedNorm;
  final _Buffer visionX, normBuf, slot1, slot2;
  final _Buffer? vBuf, ropeBuf, tokBuf;
  final List<_ResolvedVisionLayer> layers;
}

/// Executes prepared vision layers one command buffer at a time while keeping
/// the residual stream resident on the GPU across layers.
final class GpuVisionRunner {
  GpuVisionRunner._(this._gpu, this._prepared);

  final GpuLinear _gpu;
  final _PreparedVisionLayers _prepared;
  bool _closed = false;

  void _checkOpen() {
    if (_closed) throw StateError('the GPU vision runner is closed');
    _gpu._checkOpen();
  }

  /// Runs the fused patchifier + embedding norm in one command buffer,
  /// populating the resident residual before layer 0.
  void runEmbed() {
    _checkOpen();
    if (_prepared.patchifier == null) {
      throw StateError('vision runner was not prepared with a GPU patchifier');
    }
    _begin();
    _gpu._encodeVisionEmbed(_prepared);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
  }

  /// Runs layer [index] in one command buffer, updating the resident residual.
  void runLayer(int index) {
    _checkOpen();
    _begin();
    _gpu._encodeVisionLayer(_prepared, _prepared.layers[index]);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
  }

  /// Owned copy of the current resident residual (`[n, hiddenSize]`).
  Float32List snapshot() {
    _checkOpen();
    return Float32List.fromList(
      _prepared.visionX.view.sublist(0, _prepared.n * _prepared.hiddenSize),
    );
  }

  /// Borrowed view of the current resident residual (`[n, hiddenSize]`),
  /// valid until the next GPU call or disposal.
  Float32List view() {
    _checkOpen();
    return Float32List.sublistView(
      _prepared.visionX.view,
      0,
      _prepared.n * _prepared.hiddenSize,
    );
  }

  /// Releases the active-session lock on the parent [GpuLinear].
  void close() {
    if (_closed) return;
    _closed = true;
    _gpu._visionActive = false;
  }
}

/// Weight names and parameters for one LFM2 audio encoder layer on [GpuLinear].
final class GpuAudioLayerSpec {
  const GpuAudioLayerSpec.conv({
    required this.operatorNorm,
    required this.convPw1,
    required this.convDw,
    required this.convPw2,
    required this.ffnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
    required this.kernelSize,
  }) : isConv = true,
       q = null,
       k = null,
       v = null,
       qNorm = null,
       kNorm = null,
       outProj = null,
       heads = 0,
       kvHeads = 0,
       headDim = 0,
       window = 0;

  const GpuAudioLayerSpec.attention({
    required this.operatorNorm,
    required this.q,
    required this.k,
    required this.v,
    required this.qNorm,
    required this.kNorm,
    required this.outProj,
    required this.ffnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
    required this.heads,
    required this.kvHeads,
    required this.headDim,
    required this.window,
  }) : isConv = false,
       convPw1 = null,
       convDw = null,
       convPw2 = null,
       kernelSize = 0;

  final bool isConv;
  final String operatorNorm, ffnNorm, w1, w3, w2;
  final String? convPw1, convDw, convPw2, q, k, v, qNorm, kNorm, outProj;
  final int kernelSize, heads, kvHeads, headDim, window;
}

final class _ResolvedAudioLayer {
  const _ResolvedAudioLayer.conv({
    required this.opNorm,
    required this.convPw1,
    required this.convDw,
    required this.convPw2,
    required this.kernelSize,
    required this.ffnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
  }) : isConv = true,
       q = null,
       k = null,
       v = null,
       outProj = null,
       qNorm = null,
       kNorm = null,
       heads = 0,
       kvHeads = 0,
       headDim = 0,
       window = 0;

  const _ResolvedAudioLayer.attention({
    required this.opNorm,
    required this.q,
    required this.k,
    required this.v,
    required this.outProj,
    required this.qNorm,
    required this.kNorm,
    required this.heads,
    required this.kvHeads,
    required this.headDim,
    required this.window,
    required this.ffnNorm,
    required this.w1,
    required this.w3,
    required this.w2,
  }) : isConv = false,
       convPw1 = null,
       convDw = null,
       convPw2 = null,
       kernelSize = 0;

  final bool isConv;
  final _Buffer opNorm, ffnNorm;
  final _Matrix w1, w3, w2;
  final _Matrix? convPw1, convPw2, q, k, v, outProj;
  final _Buffer? convDw, qNorm, kNorm;
  final int kernelSize, heads, kvHeads, headDim, window;
}

final class _PreparedAudioLayers {
  const _PreparedAudioLayers({
    required this.n,
    required this.hiddenSize,
    required this.intermediateSize,
    required this.eps,
    required this.postNorm,
    required this.audioX,
    required this.normBuf,
    required this.slot1,
    required this.slot2,
    required this.vBuf,
    required this.ropeBuf,
    required this.convHist,
    required this.zeroHist,
    required this.layers,
  });

  final int n, hiddenSize, intermediateSize;
  final double eps;
  final _Buffer postNorm, audioX, normBuf, slot1, slot2;
  final _Buffer? vBuf, ropeBuf, convHist, zeroHist;
  final List<_ResolvedAudioLayer> layers;
}

/// Weight names and channel count for the LFM3-Audio 3-stage Conv2d
/// downsampling stem and `pre_encode.out` projection on [GpuLinear].
final class GpuAudioDownsampleSpec {
  const GpuAudioDownsampleSpec({
    required this.conv0Weight,
    required this.conv0Bias,
    required this.conv2Weight,
    required this.conv2Bias,
    required this.conv3Weight,
    required this.conv3Bias,
    required this.conv5Weight,
    required this.conv5Bias,
    required this.conv6Weight,
    required this.conv6Bias,
    required this.preEncodeWeight,
    required this.preEncodeBias,
    required this.channels,
  });

  final String conv0Weight, conv0Bias;
  final String conv2Weight, conv2Bias;
  final String conv3Weight, conv3Bias;
  final String conv5Weight, conv5Bias;
  final String conv6Weight, conv6Bias;
  final String preEncodeWeight, preEncodeBias;
  final int channels;
}

final class _ResolvedAudioDownsample {
  const _ResolvedAudioDownsample({
    required this.f0,
    required this.t0,
    required this.f1,
    required this.t1,
    required this.f2,
    required this.t2,
    required this.f3,
    required this.t3,
    required this.ch,
    required this.hiddenSize,
    required this.w0,
    required this.b0,
    required this.w2,
    required this.b2,
    required this.w3,
    required this.b3,
    required this.w5,
    required this.b5,
    required this.w6,
    required this.b6,
    required this.preEncodeWeight,
    required this.preEncodeBias,
  });

  final int f0, t0, f1, t1, f2, t2, f3, t3, ch, hiddenSize;
  final _Buffer w0, b0, w2, b2, b3, w5, b5, b6, preEncodeBias;
  final _F32Matrix w3, w6;
  final _Matrix preEncodeWeight;
}

final class _AudioDownsampleScratch {
  _AudioDownsampleScratch(
    this.inBuf,
    this.bufA,
    this.bufB, {
    required this.temporary,
  });

  final _Buffer inBuf, bufA, bufB;
  final bool temporary;
  bool _released = false;

  void releaseTemp() {
    if (!temporary || _released) return;
    _released = true;
    _release(bufB.handle);
    _release(bufA.handle);
    _release(inBuf.handle);
  }
}

/// Executes prepared audio encoder layers one command buffer at a time while
/// keeping the residual stream resident on the GPU across layers.
final class GpuAudioRunner {
  GpuAudioRunner._(
    this._gpu,
    this._prepared, {
    _ResolvedAudioDownsample? downsample,
    _AudioDownsampleScratch? downsampleScratch,
  }) : _downsample = downsample,
       _downsampleScratch = downsampleScratch;

  final GpuLinear _gpu;
  final _PreparedAudioLayers _prepared;
  final _ResolvedAudioDownsample? _downsample;
  _AudioDownsampleScratch? _downsampleScratch;
  bool _closed = false;

  void _checkOpen() {
    if (_closed) throw StateError('the GPU audio runner is closed');
    _gpu._checkOpen();
  }

  /// Runs the 3-stage Conv2d downsampling stem and `pre_encode.out` into the
  /// resident buffer in one command buffer.
  void runDownsample() {
    _checkOpen();
    final downsample = _downsample;
    final scratch = _downsampleScratch;
    if (downsample == null || scratch == null) {
      throw StateError('the GPU audio runner has no pending downsampling pass');
    }
    _downsampleScratch = null;
    try {
      _begin();
      _gpu._encodeAudioDownsample(downsample, scratch, _prepared.audioX.handle);
      if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    } finally {
      scratch.releaseTemp();
    }
  }

  /// Runs layer [index] in one command buffer, updating the resident residual.
  void runLayer(int index) {
    _checkOpen();
    _begin();
    _gpu._encodeAudioLayer(_prepared, _prepared.layers[index]);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
  }

  /// Runs the final `post_ln` in one command buffer into the resident buffer.
  void runPostNorm() {
    _checkOpen();
    _begin();
    _gpu._encodeAudioPostNorm(_prepared);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
  }

  /// Owned copy of the current resident buffer (`[n, hiddenSize]`).
  Float32List snapshot() {
    _checkOpen();
    return Float32List.fromList(
      _prepared.audioX.view.sublist(0, _prepared.n * _prepared.hiddenSize),
    );
  }

  /// Borrowed view of the current resident buffer (`[n, hiddenSize]`), valid
  /// until the next GPU call or disposal.
  Float32List view() {
    _checkOpen();
    return Float32List.sublistView(
      _prepared.audioX.view,
      0,
      _prepared.n * _prepared.hiddenSize,
    );
  }

  /// Releases the active-session lock on the parent [GpuLinear].
  void close() {
    if (_closed) return;
    _closed = true;
    _downsampleScratch?.releaseTemp();
    _downsampleScratch = null;
    _gpu._visionActive = false;
  }
}

/// Weights of one Depthformer transformer layer for [GpuDepthformer].
final class GpuDepthformerLayer {
  const GpuDepthformerLayer({
    required this.ln1,
    required this.ln2,
    required this.qNorm,
    required this.kNorm,
    required this.q,
    required this.k,
    required this.v,
    required this.gate,
    required this.out,
    required this.ffnGate,
    required this.ffnUp,
    required this.ffnDown,
  });

  final Float32List ln1, ln2, qNorm, kNorm;
  final CachedMatrix q, k, v, gate, out, ffnGate, ffnUp, ffnDown;
}

final class _DepthLayer {
  const _DepthLayer({
    required this.ln1,
    required this.ln2,
    required this.qNorm,
    required this.kNorm,
    required this.q,
    required this.k,
    required this.v,
    required this.gate,
    required this.out,
    required this.ffnGate,
    required this.ffnUp,
    required this.ffnDown,
  });

  final int ln1, ln2, qNorm, kNorm;
  final _Matrix q, k, v, gate, out, ffnGate, ffnUp, ffnDown;
}

/// Whole MaskGIT Depthformer passes on the GPU in one command buffer per pass:
/// every Q4/Q8 matrix packed into one GPU buffer, every norm/bias/mask/RoPE
/// vector packed into a small-tensor buffer, and persistent activation and
/// readback buffers.
///
/// The GPU layer encodes one command buffer at a time per process: do not call
/// methods on this object while another isolate runs a [GpuForward] or
/// [GpuLinear] (in particular, keep [LiquidCodecStream] on the CPU when
/// overlapped with [TextModel.forward]'s `meanwhile` callback).
final class GpuDepthformer {
  GpuDepthformer._({
    required this.codebooks,
    required this.vocabSize,
    required this.hiddenSize,
    required this.dModel,
    required this.intermediateSize,
    required this.heads,
    required this.kvHeads,
    required this.headDim,
    required this.eps,
    required this.logitStride,
    required List<int> owned,
    required _Matrix projIn,
    required List<_DepthLayer> layers,
    required List<_Matrix> headMatrices,
    required _Buffer small,
    required int projBiasOff,
    required int maskRepeatedOff,
    required int outputNormOff,
    required int headNormOff,
    required int ropeOff,
    required _Buffer hidden,
    required _Buffer projected,
    required _Buffer x,
    required _Buffer a,
    required _Buffer q,
    required _Buffer k,
    required _Buffer v,
    required _Buffer gate,
    required _Buffer attnOut,
    required _Buffer m,
    required _Buffer g,
    required _Buffer u,
    required _Buffer headNormed,
    required _Buffer logits,
  }) : _owned = owned,
       _projIn = projIn,
       _layers = layers,
       _heads = headMatrices,
       _small = small,
       _projBiasOff = projBiasOff,
       _maskRepeatedOff = maskRepeatedOff,
       _outputNormOff = outputNormOff,
       _headNormOff = headNormOff,
       _ropeOff = ropeOff,
       _hidden = hidden,
       _projected = projected,
       _x = x,
       _a = a,
       _q = q,
       _k = k,
       _v = v,
       _gate = gate,
       _attnOut = attnOut,
       _m = m,
       _g = g,
       _u = u,
       _headNormed = headNormed,
       _logits = logits;

  /// Uploads a Depthformer's weights to the GPU and allocates its scratch
  /// buffers, or returns null when the GPU is unavailable or cannot hold the
  /// packed weights.
  static GpuDepthformer? create({
    required int codebooks,
    required int vocabSize,
    required int hiddenSize,
    required int dModel,
    required int intermediateSize,
    required int heads,
    required int kvHeads,
    required int headDim,
    required double eps,
    required CachedMatrix projIn,
    required Float32List projBias,
    required Float32List maskEmbd,
    required Float32List outputNorm,
    required Float32List headNorm,
    required List<CachedMatrix> headMatrices,
    required List<GpuDepthformerLayer> layers,
    required Float32List rope,
  }) {
    if (codebooks < 1 ||
        vocabSize < 1 ||
        hiddenSize < 32 ||
        hiddenSize % 32 != 0 ||
        dModel < 32 ||
        dModel % 32 != 0 ||
        intermediateSize < 32 ||
        intermediateSize % 32 != 0 ||
        heads <= 0 ||
        kvHeads <= 0 ||
        heads % kvHeads != 0 ||
        headDim <= 0 ||
        headDim % 4 != 0 ||
        headDim > 512 ||
        heads * headDim != dModel ||
        layers.isEmpty ||
        headMatrices.length != codebooks ||
        projBias.length != codebooks * dModel ||
        maskEmbd.length != dModel ||
        outputNorm.length != dModel ||
        headNorm.length != codebooks * dModel ||
        rope.length != codebooks * headDim) {
      throw ArgumentError('invalid GPU Depthformer dimensions');
    }
    if (_init() != 1) return null;

    int align64(int n) => (n + 63) ~/ 64 * 64;
    int align16(int n) => (n + 15) ~/ 16 * 16;

    // Measure the packed weight buffer first.
    var weightBytes = 0;
    void measure(CachedMatrix m, int rows, int cols) {
      if (m.format != 'q4' && m.format != 'q8') {
        throw ArgumentError('cannot multiply ${m.format} matrices on GPU');
      }
      if (m.rows != rows || m.cols != cols || cols % 32 != 0) {
        throw ArgumentError('GPU Depthformer matrix shape differs');
      }
      weightBytes = align64(weightBytes + m.qsBytes.length);
      weightBytes = align64(weightBytes + m.scaleBytes.length);
    }

    final kvDim = kvHeads * headDim;
    measure(projIn, codebooks * dModel, hiddenSize);
    for (final l in layers) {
      if (l.ln1.length != dModel ||
          l.ln2.length != dModel ||
          l.qNorm.length != headDim ||
          l.kNorm.length != headDim) {
        throw ArgumentError('GPU Depthformer layer norm shape differs');
      }
      measure(l.q, dModel, dModel);
      measure(l.k, kvDim, dModel);
      measure(l.v, kvDim, dModel);
      measure(l.gate, heads, dModel);
      measure(l.out, dModel, dModel);
      measure(l.ffnGate, intermediateSize, dModel);
      measure(l.ffnUp, intermediateSize, dModel);
      measure(l.ffnDown, dModel, intermediateSize);
    }
    for (final head in headMatrices) {
      measure(head, vocabSize, dModel);
    }
    if (weightBytes > _maxBufferLength()) return null;

    final owned = <int>[];
    try {
      final wHandle = _Buffer._check(_buffer(weightBytes), weightBytes);
      owned.add(wHandle);
      final wView = _contents(wHandle).cast<Uint8>().asTypedList(weightBytes);
      var wAt = 0;
      _Matrix packMatrix(CachedMatrix m) {
        final qsAt = wAt;
        final qs = m.qsBytes;
        wView.setAll(qsAt, qs);
        wAt = align64(qsAt + qs.length);
        final scalesAt = wAt;
        final scales = m.scaleBytes;
        wView.setAll(scalesAt, scales);
        wAt = align64(scalesAt + scales.length);
        return _Matrix(
          m.format == 'q4',
          wHandle,
          qsAt,
          scalesAt,
          m.rows,
          m.cols,
        );
      }

      final projMatrix = packMatrix(projIn);

      // Pack all small float vectors into one 64-byte-aligned buffer.
      var smallFloats = 0;
      final projBiasOff = smallFloats * 4;
      smallFloats = align16(smallFloats + codebooks * dModel);
      final maskRepeatedOff = smallFloats * 4;
      smallFloats = align16(smallFloats + codebooks * dModel);
      final outputNormOff = smallFloats * 4;
      smallFloats = align16(smallFloats + dModel);
      final headNormOff = smallFloats * 4;
      smallFloats = align16(smallFloats + codebooks * dModel);
      final ropeOff = smallFloats * 4;
      smallFloats = align16(smallFloats + codebooks * headDim);
      final layerOffs = <(int, int, int, int)>[];
      for (var i = 0; i < layers.length; i++) {
        final ln1Off = smallFloats * 4;
        smallFloats = align16(smallFloats + dModel);
        final ln2Off = smallFloats * 4;
        smallFloats = align16(smallFloats + dModel);
        final qNormOff = smallFloats * 4;
        smallFloats = align16(smallFloats + headDim);
        final kNormOff = smallFloats * 4;
        smallFloats = align16(smallFloats + headDim);
        layerOffs.add((ln1Off, ln2Off, qNormOff, kNormOff));
      }

      _Buffer alloc(int floats, {bool readback = false}) {
        final b = _Buffer(floats, readback: readback);
        owned.add(b.handle);
        return b;
      }

      final small = alloc(smallFloats);
      final sView = small.view;
      sView.setAll(projBiasOff ~/ 4, projBias);
      for (var cb = 0; cb < codebooks; cb++) {
        sView.setAll(maskRepeatedOff ~/ 4 + cb * dModel, maskEmbd);
      }
      sView.setAll(outputNormOff ~/ 4, outputNorm);
      sView.setAll(headNormOff ~/ 4, headNorm);
      sView.setAll(ropeOff ~/ 4, rope);

      final packedLayers = <_DepthLayer>[];
      for (var i = 0; i < layers.length; i++) {
        final l = layers[i];
        final (ln1Off, ln2Off, qNormOff, kNormOff) = layerOffs[i];
        sView
          ..setAll(ln1Off ~/ 4, l.ln1)
          ..setAll(ln2Off ~/ 4, l.ln2)
          ..setAll(qNormOff ~/ 4, l.qNorm)
          ..setAll(kNormOff ~/ 4, l.kNorm);
        packedLayers.add(
          _DepthLayer(
            ln1: ln1Off,
            ln2: ln2Off,
            qNorm: qNormOff,
            kNorm: kNormOff,
            q: packMatrix(l.q),
            k: packMatrix(l.k),
            v: packMatrix(l.v),
            gate: packMatrix(l.gate),
            out: packMatrix(l.out),
            ffnGate: packMatrix(l.ffnGate),
            ffnUp: packMatrix(l.ffnUp),
            ffnDown: packMatrix(l.ffnDown),
          ),
        );
      }
      final packedHeads = [for (final h in headMatrices) packMatrix(h)];

      // Pad each codebook's logit row to 64 bytes so every head matmul writes
      // to a 64-byte aligned offset regardless of vocabSize.
      final logitStride = align16(vocabSize);
      return GpuDepthformer._(
        codebooks: codebooks,
        vocabSize: vocabSize,
        hiddenSize: hiddenSize,
        dModel: dModel,
        intermediateSize: intermediateSize,
        heads: heads,
        kvHeads: kvHeads,
        headDim: headDim,
        eps: eps,
        logitStride: logitStride,
        owned: owned,
        projIn: projMatrix,
        layers: packedLayers,
        headMatrices: packedHeads,
        small: small,
        projBiasOff: projBiasOff,
        maskRepeatedOff: maskRepeatedOff,
        outputNormOff: outputNormOff,
        headNormOff: headNormOff,
        ropeOff: ropeOff,
        hidden: alloc(hiddenSize),
        projected: alloc(codebooks * dModel, readback: true),
        x: alloc(codebooks * dModel),
        a: alloc(codebooks * dModel),
        q: alloc(codebooks * dModel),
        k: alloc(codebooks * kvDim),
        v: alloc(codebooks * kvDim),
        gate: alloc(codebooks * heads),
        attnOut: alloc(codebooks * dModel),
        m: alloc(codebooks * dModel),
        g: alloc(codebooks * intermediateSize),
        u: alloc(codebooks * intermediateSize),
        headNormed: alloc(dModel),
        logits: alloc(codebooks * logitStride, readback: true),
      );
    } on StateError {
      owned.forEach(_release);
      return null;
    } catch (_) {
      owned.forEach(_release);
      rethrow;
    }
  }

  final int codebooks,
      vocabSize,
      hiddenSize,
      dModel,
      intermediateSize,
      heads,
      kvHeads,
      headDim,
      logitStride;
  final double eps;
  final List<int> _owned;
  final _Matrix _projIn;
  final List<_DepthLayer> _layers;
  final List<_Matrix> _heads;
  final _Buffer _small;
  final int _projBiasOff,
      _maskRepeatedOff,
      _outputNormOff,
      _headNormOff,
      _ropeOff;
  final _Buffer _hidden,
      _projected,
      _x,
      _a,
      _q,
      _k,
      _v,
      _gate,
      _attnOut,
      _m,
      _g,
      _u,
      _headNormed,
      _logits;
  _Buffer? _capture;
  bool _disposed = false;

  void _checkOpen() {
    if (_disposed) throw StateError('the GPU Depthformer is disposed');
  }

  /// Borrowed view of the last `proj_in + bias` result (`[codebooks, dModel]`).
  Float32List get projectedView {
    _checkOpen();
    return _projected.view;
  }

  /// Borrowed input buffer (`[codebooks, dModel]`) populated before [runPass].
  Float32List get inputView {
    _checkOpen();
    return _x.view;
  }

  /// Borrowed logit buffer (`[codebooks, logitStride]`), where codebook `cb`'s
  /// logits occupy `cb * logitStride .. cb * logitStride + vocabSize`.
  Float32List get logitsView {
    _checkOpen();
    return _logits.view;
  }

  /// Runs `proj_in(hidden) + bias` in one command buffer into [projectedView].
  void project(Float32List hidden) {
    _checkOpen();
    if (hidden.length != hiddenSize) {
      throw ArgumentError('invalid Depthformer hidden length');
    }
    _hidden.view.setAll(0, hidden);
    _begin();
    _projIn.encode(_hidden.handle, _projected.handle, 0, 1);
    _add(_small.handle, _projBiasOff, _projected.handle, 0, codebooks * dModel);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
  }

  /// Fuses Pass 0 (`proj_in + bias`, copying to [projectedView], adding
  /// `mask_embd` to every codebook, all transformer layers, `output_norm`, and
  /// the requested [rows] heads) into one command buffer.
  void projectAndRunPass0(Float32List hidden, Iterable<int> rows) {
    _checkOpen();
    if (hidden.length != hiddenSize) {
      throw ArgumentError('invalid Depthformer hidden length');
    }
    final selected = _validateRows(rows);
    _hidden.view.setAll(0, hidden);
    _begin();
    _projIn.encode(_hidden.handle, _projected.handle, 0, 1);
    _add(_small.handle, _projBiasOff, _projected.handle, 0, codebooks * dModel);
    _copy(_projected.handle, 0, _x.handle, 0, codebooks * dModel);
    _add(_small.handle, _maskRepeatedOff, _x.handle, 0, codebooks * dModel);
    _encodePass(selected, capture: false);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
  }

  /// Runs all transformer layers, `output_norm`, and the requested [rows] heads
  /// on [inputView] in one command buffer. When [capture] is given, emits owned
  /// snapshots of `layer.0`..`layer.(L-1)` and `embedding`.
  void runPass(
    Iterable<int> rows, {
    void Function(String, Float32List)? capture,
  }) {
    _checkOpen();
    final selected = _validateRows(rows);
    final capturing = capture != null;
    if (capturing && _capture == null) {
      final buf = _Buffer(
        (_layers.length + 1) * codebooks * dModel,
        readback: true,
      );
      _owned.add(buf.handle);
      _capture = buf;
    }
    _begin();
    _encodePass(selected, capture: capturing);
    if (_commit(1) != 1) throw StateError('GPU command buffer failed');
    if (capturing) {
      final cap = _capture!.view;
      final size = codebooks * dModel;
      for (var i = 0; i < _layers.length; i++) {
        capture(
          'layer.$i',
          Float32List.fromList(cap.sublist(i * size, (i + 1) * size)),
        );
      }
      final embAt = _layers.length * size;
      capture(
        'embedding',
        Float32List.fromList(cap.sublist(embAt, embAt + size)),
      );
    }
  }

  List<int> _validateRows(Iterable<int> rows) {
    final out = rows.toList(growable: false);
    for (final cb in out) {
      if (cb < 0 || cb >= codebooks) {
        throw ArgumentError('invalid depth codebook $cb');
      }
    }
    return out;
  }

  void _encodePass(List<int> rows, {required bool capture}) {
    final n = codebooks, h = dModel, d = headDim, f = intermediateSize;
    final kvDim = kvHeads * d;
    final size = n * h;
    for (var i = 0; i < _layers.length; i++) {
      final l = _layers[i];
      _rmsNorm(_x.handle, 0, _small.handle, l.ln1, _a.handle, 0, n, h, eps, 0);
      l.q.encode(_a.handle, _q.handle, 0, n);
      l.k.encode(_a.handle, _k.handle, 0, n);
      l.v.encode(_a.handle, _v.handle, 0, n);
      l.gate.encode(_a.handle, _gate.handle, 0, n);
      _headNormRope(
        _q.handle,
        0,
        h,
        _small.handle,
        l.qNorm,
        _small.handle,
        _ropeOff,
        d,
        heads,
        d,
        n,
        eps,
      );
      _headNormRope(
        _k.handle,
        0,
        kvDim,
        _small.handle,
        l.kNorm,
        _small.handle,
        _ropeOff,
        d,
        kvHeads,
        d,
        n,
        eps,
      );
      _attentionFull(
        _q.handle,
        _k.handle,
        _v.handle,
        _gate.handle,
        _attnOut.handle,
        n,
        heads,
        kvHeads,
        d,
      );
      l.out.encode(_attnOut.handle, _m.handle, 0, n);
      _add(_m.handle, 0, _x.handle, 0, size);
      _rmsNorm(_x.handle, 0, _small.handle, l.ln2, _a.handle, 0, n, h, eps, 0);
      l.ffnGate.encode(_a.handle, _g.handle, 0, n);
      l.ffnUp.encode(_a.handle, _u.handle, 0, n);
      _swiglu(_g.handle, _u.handle, n * f);
      l.ffnDown.encode(_g.handle, _m.handle, 0, n);
      _add(_m.handle, 0, _x.handle, 0, size);
      if (capture) {
        _copy(_x.handle, 0, _capture!.handle, i * size * 4, size);
      }
    }
    _rmsNorm(
      _x.handle,
      0,
      _small.handle,
      _outputNormOff,
      _a.handle,
      0,
      n,
      h,
      eps,
      0,
    );
    if (capture) {
      _copy(_a.handle, 0, _capture!.handle, _layers.length * size * 4, size);
    }
    for (final cb in rows) {
      _rmsNorm(
        _a.handle,
        cb * h * 4,
        _small.handle,
        _headNormOff + cb * h * 4,
        _headNormed.handle,
        0,
        1,
        h,
        eps,
        0,
      );
      _heads[cb].encode(
        _headNormed.handle,
        _logits.handle,
        cb * logitStride * 4,
        1,
      );
    }
  }

  /// Releases every GPU buffer. Using this afterwards throws.
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _owned.forEach(_release);
    _owned.clear();
    _capture = null;
  }
}
