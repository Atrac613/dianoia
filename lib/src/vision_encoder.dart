/// CPU float32 reference encoder and projector for one LFM3-VL image.
/// Operator structure follows the pinned Liquid AI modeling_lfm3_vl.py.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'gpu.dart';
import 'matmul.dart';
import 'native.dart';
import 'ops.dart';
import 'safetensors.dart';
import 'vision_cache.dart';
import 'vision_config.dart';
import 'vision_image.dart';

/// Correctness-first, synchronous inference. Weights are widened to f32
/// on the Dart heap, except matrices given as native Q4/Q8 blocks, whose
/// products run in the native kernels with float inputs, or on the GPU
/// after [useGpu]; the rest stays on the CPU. This is a lab API,
/// not the optimized on-device path. Images are encoded independently; no
/// cross-image attention or video state. [close] frees native matrices.
final class Lfm3VisionEncoder {
  Lfm3VisionEncoder._(
    this.config,
    this._weights, [
    Map<String, NativeMatrix> native = const {},
  ]) : _native = Map.of(native);

  /// Reads the vision/projector tensors of the checkpoint in [modelDir].
  /// With [quantize], every linear weight but the patchifier's whose width
  /// is a multiple of 32 is quantized to Q8 in native memory as it is read
  /// (the native kernels must be loaded), so its products run in the native
  /// kernels or, after [useGpu], on the GPU, at a quarter of float32's
  /// memory. Quantizing changes the outputs; without it every weight stays
  /// float32 on the Dart heap.
  factory Lfm3VisionEncoder.load(String modelDir, {bool quantize = false}) {
    final c = Lfm3VlConfig.load(modelDir);
    final st = SafetensorsFile.open('$modelDir/model.safetensors');
    try {
      return Lfm3VisionEncoder.fromFile(c, st, quantize: quantize);
    } finally {
      st.close();
    }
  }

  /// Reads from an already open checkpoint. The caller owns [st].
  factory Lfm3VisionEncoder.fromFile(
    Lfm3VlConfig c,
    SafetensorsFile st, {
    required bool quantize,
    VisionCache? cache,
  }) {
    final weights = <String, Float32List>{};
    final native = <String, NativeMatrix>{};
    final shapes = lfm3VisionTensorShapes(c);
    final linears = {
      for (final e in shapes.entries)
        if (quantize &&
            e.value.length == 2 &&
            e.value[1] % 32 == 0 &&
            !e.key.endsWith('patchifier.weight'))
          e.key: e.value,
    };
    final mapping = cache?.read(linears, native);
    try {
      for (final e in shapes.entries) {
        if (native.containsKey(e.key)) continue;
        final values = st.readF32(e.key, e.value);
        if (linears.containsKey(e.key)) {
          native[e.key] = NativeQ8Matrix.quantize(
            values,
            e.value[0],
            e.value[1],
          );
        } else {
          weights[e.key] = values;
        }
      }
      final encoder = Lfm3VisionEncoder.fromWeights(c, weights, native: native);
      if (mapping == null) cache?.write(native);
      encoder._mapping = mapping;
      return encoder;
    } catch (_) {
      _release(native, mapping);
      rethrow;
    }
  }

  /// Uses already widened weights, keyed by the checkpoint names of
  /// [lfm3VisionTensorShapes]. Every tensor must be in exactly one of
  /// [weights] and [native]; [native] holds only 2D linear weights, and the
  /// encoder takes ownership of them.
  factory Lfm3VisionEncoder.fromWeights(
    Lfm3VlConfig config,
    Map<String, Float32List> weights, {
    Map<String, NativeMatrix> native = const {},
  }) {
    final shapes = lfm3VisionTensorShapes(config);
    if (weights.length + native.length != shapes.length) {
      throw ArgumentError('expected ${shapes.length} vision tensors');
    }
    for (final e in shapes.entries) {
      final values = weights[e.key], matrix = native[e.key];
      final ok = values != null
          ? matrix == null && values.length == e.value.fold(1, (a, b) => a * b)
          : matrix != null &&
                e.value.length == 2 &&
                !e.key.endsWith('patchifier.weight') &&
                matrix.rows == e.value[0] &&
                matrix.cols == e.value[1];
      if (!ok) {
        throw ArgumentError('vision tensor ${e.key} differs from its shape');
      }
    }
    return Lfm3VisionEncoder._(config, Map.unmodifiable(weights), native);
  }

  // All matrices share one mapping on a hit. On a miss each owns its buffer.
  static void _release(
    Map<String, NativeMatrix> matrices,
    VisionCacheMapping? mapping,
  ) {
    if (mapping != null) {
      mapping.file.release();
    } else {
      for (final matrix in matrices.values) {
        matrix.free();
      }
    }
  }

  VisionCacheMapping? _mapping;
  final Map<String, NativeMatrix> _native;
  bool _closed = false;

  /// The GPU copies of the native matrices, after [useGpu].
  GpuLinear? _gpu;

  /// Whether the native matrices' products run on the GPU ([useGpu]).
  bool get onGpu => _gpu != null;

  /// Moves the products of the native (Q4 or Q8) matrices to the GPU,
  /// copying them into GPU memory; the CPU copies stay as they are. Returns
  /// whether it did: false without native matrices or where the GPU does not
  /// start. The rest of the encoder stays on the CPU. Outputs then differ
  /// from the CPU kernels' in the last bits. Encode only while no other
  /// isolate runs a GPU forward pass (see GpuLinear).
  bool useGpu() {
    if (_closed) throw StateError('vision encoder is closed');
    if (_gpu != null) return true;
    if (_native.isEmpty) return false;
    final gpu = GpuLinear.start();
    if (gpu == null) return false;
    try {
      final wrapped =
          _mapping != null && gpu.wrapMapped(_mapping!.file, _mapping!.entries);
      for (final e in _native.entries) {
        if (wrapped && _mapping!.entries.containsKey(e.key)) continue;
        gpu.upload(e.key, e.value);
      }
      final c = config.vision;
      final patchDim =
          c.inChannels * c.temporalPatchSize * c.patchSize * c.patchSize;
      if (patchDim % 4 == 0) {
        final patchW = _weights['${_v}patchifier.weight'];
        if (patchW != null) {
          gpu.uploadFloatMatrix(
            '${_v}patchifier.weight',
            patchW,
            c.hiddenSize,
            patchDim,
          );
        }
      }
      for (final e in _weights.entries) {
        if (e.key == '${_v}embedding_norm.weight' ||
            e.key.endsWith('operator_norm.weight') ||
            e.key.endsWith('spatial_conv.weight') ||
            e.key.endsWith('q_layernorm.weight') ||
            e.key.endsWith('k_layernorm.weight') ||
            e.key.endsWith('ffn_norm.weight')) {
          gpu.uploadVector(e.key, e.value);
        }
      }
    } catch (_) {
      gpu.dispose();
      rethrow;
    }
    _gpu = gpu;
    return true;
  }

  /// Frees native matrices and their GPU copies. The encoder cannot be used
  /// afterwards.
  void close() {
    if (_closed) return;
    _closed = true;
    _gpu?.dispose();
    _gpu = null;
    _release(_native, _mapping);
    _mapping = null;
    _native.clear();
  }

  final Lfm3VlConfig config;
  final Map<String, Float32List> _weights;
  List<GpuVisionLayerSpec>? _gpuLayerSpecs;
  static const _v = Lfm3VlConfig.visionPrefix;
  static const _p = Lfm3VlConfig.projectorPrefix;

  List<GpuVisionLayerSpec> get _layerSpecs => _gpuLayerSpecs ??= [
    for (var i = 0; i < config.vision.numLayers; i++)
      if (config.vision.layerTypes[i] == VisionLayerType.conv)
        GpuVisionLayerSpec.conv(
          operatorNorm: '${_v}layers.$i.operator_norm.weight',
          inProj: '${_v}layers.$i.conv.in_proj.weight',
          convKernel: '${_v}layers.$i.conv.spatial_conv.weight',
          outProj: '${_v}layers.$i.conv.out_proj.weight',
          ffnNorm: '${_v}layers.$i.ffn_norm.weight',
          w1: '${_v}layers.$i.feed_forward.w1.weight',
          w3: '${_v}layers.$i.feed_forward.w3.weight',
          w2: '${_v}layers.$i.feed_forward.w2.weight',
          kernelSize: config.vision.convKernelSize,
        )
      else
        GpuVisionLayerSpec.attention(
          operatorNorm: '${_v}layers.$i.operator_norm.weight',
          q: '${_v}layers.$i.self_attn.q_proj.weight',
          k: '${_v}layers.$i.self_attn.k_proj.weight',
          v: '${_v}layers.$i.self_attn.v_proj.weight',
          qNorm: '${_v}layers.$i.self_attn.q_layernorm.weight',
          kNorm: '${_v}layers.$i.self_attn.k_layernorm.weight',
          outProj: '${_v}layers.$i.self_attn.out_proj.weight',
          ffnNorm: '${_v}layers.$i.ffn_norm.weight',
          w1: '${_v}layers.$i.feed_forward.w1.weight',
          w3: '${_v}layers.$i.feed_forward.w3.weight',
          w2: '${_v}layers.$i.feed_forward.w2.weight',
          heads: config.vision.numHeads,
          kvHeads: config.vision.numKvHeads,
          headDim: config.vision.headDim,
        ),
  ];

  ({List<(int, int)> positions, Int32List rasterToToken, int gh, int gw})
  _prepareGeometry(VisionImageInput image) {
    if (_closed) throw StateError('vision encoder is closed');
    final c = config.vision;
    if (c.inChannels != 3 ||
        image.patchSize != c.patchSize ||
        image.temporalPatchSize != c.temporalPatchSize ||
        image.mergeSize != c.spatialMergeSize ||
        image.pixelValues.length != image.patchCount * image.patchDim) {
      throw ArgumentError('image preprocessing does not match vision config');
    }
    final pixels = image.pixelValues;
    for (var i = 0; i < pixels.length; i++) {
      if (!pixels[i].isFinite) {
        throw ArgumentError('image preprocessing does not match vision config');
      }
    }
    final n = image.patchCount;
    final (_, gh, gw) = image.gridThw;
    final positions = <(int, int)>[
      for (var by = 0; by < gh; by += c.spatialMergeSize)
        for (var bx = 0; bx < gw; bx += c.spatialMergeSize)
          for (var dy = 0; dy < c.spatialMergeSize; dy++)
            for (var dx = 0; dx < c.spatialMergeSize; dx++) (by + dy, bx + dx),
    ];
    final rasterToToken = Int32List(n);
    for (var i = 0; i < n; i++) {
      rasterToToken[positions[i].$1 * gw + positions[i].$2] = i;
    }
    return (positions: positions, rasterToToken: rasterToToken, gh: gh, gw: gw);
  }

  Float32List _embedCpu(VisionImageInput image) {
    final c = config.vision;
    final h = c.hiddenSize;
    final n = image.patchCount;
    final x = _linear(
      '${_v}patchifier',
      image.pixelValues,
      h,
      image.patchDim,
      n,
    );
    return _norm(x, '${_v}embedding_norm.weight', h, c.normEps);
  }

  /// Returns [image.imageTokens, config.text.hiddenSize] projected rows,
  /// ready for TextModel.forward's embeddingOverrides. [capture] gets owned
  /// snapshots after embedding norm, each layer and projection.
  Float32List encode(
    VisionImageInput image, {
    void Function(String stage, Float32List rows)? capture,
  }) {
    final c = config.vision;
    final h = c.hiddenSize;
    final n = image.patchCount;
    final geom = _prepareGeometry(image);
    final positions = geom.positions;
    final rasterToToken = geom.rasterToToken;
    final gh = geom.gh, gw = geom.gw;
    final hasAttn = c.layerTypes.contains(VisionLayerType.attention);
    late final rope = _ropeTable(positions, math.max(gh, gw));

    final gpu = _gpu;
    if (capture == null && gpu != null) {
      // Fuse patchifier + embedding_norm + all layers into 1 command buffer.
      final fused = gpu.tryVisionLayers(
        pixelValues: image.pixelValues,
        patchifier: '${_v}patchifier.weight',
        embeddingNorm: '${_v}embedding_norm.weight',
        rope: hasAttn ? rope : null,
        rasterToToken: rasterToToken,
        height: gh,
        width: gw,
        hiddenSize: h,
        intermediateSize: c.intermediateSize,
        eps: c.normEps,
        layers: _layerSpecs,
      );
      if (fused != null) {
        return _projectNormalized(
          _projectorNorm(fused, n, h),
          image.imageTokens,
        );
      }
    }

    // Try GPU-resident runner starting from GPU patchifier + embedding_norm.
    var runner = gpu?.startVisionLayers(
      pixelValues: image.pixelValues,
      patchifier: '${_v}patchifier.weight',
      embeddingNorm: '${_v}embedding_norm.weight',
      rope: hasAttn ? rope : null,
      rasterToToken: rasterToToken,
      height: gh,
      width: gw,
      hiddenSize: h,
      intermediateSize: c.intermediateSize,
      eps: c.normEps,
      layers: _layerSpecs,
    );
    Float32List? x;
    late final Float32List normalized;
    try {
      if (runner != null) {
        runner.runEmbed();
        if (capture != null) capture('embedding', runner.snapshot());
      } else {
        x = _embedCpu(image);
        if (capture != null) capture('embedding', Float32List.fromList(x));
        if (capture == null && gpu != null) {
          final out = gpu.tryVisionLayers(
            xs: x,
            rope: hasAttn ? rope : null,
            rasterToToken: rasterToToken,
            height: gh,
            width: gw,
            hiddenSize: h,
            intermediateSize: c.intermediateSize,
            eps: c.normEps,
            layers: _layerSpecs,
          );
          if (out != null) {
            return _projectNormalized(
              _projectorNorm(out, n, h),
              image.imageTokens,
            );
          }
        }
        runner = gpu?.startVisionLayers(
          xs: x,
          rope: hasAttn ? rope : null,
          rasterToToken: rasterToToken,
          height: gh,
          width: gw,
          hiddenSize: h,
          intermediateSize: c.intermediateSize,
          eps: c.normEps,
          layers: _layerSpecs,
        );
      }
      for (var i = 0; i < c.numLayers; i++) {
        if (runner != null) {
          runner.runLayer(i);
          if (capture != null) capture('layer.$i', runner.snapshot());
        } else {
          _runLayer(x!, i, positions, rasterToToken, gh, gw, () => rope);
          if (capture != null) capture('layer.$i', Float32List.fromList(x));
        }
      }
      normalized = _projectorNorm(runner != null ? runner.view() : x!, n, h);
    } finally {
      runner?.close();
    }
    final result = _projectNormalized(normalized, image.imageTokens);
    capture?.call('projected', Float32List.fromList(result));
    return result;
  }

  /// Same arithmetic as [encode], yielding to the event loop between stages.
  /// [checkCancelled] may throw to abort before the next stage is computed.
  /// A stage itself is synchronous CPU work; run inference in a worker isolate
  /// when integrating with a UI.
  Future<Float32List> encodeAsync(
    VisionImageInput image, {
    void Function(String stage, Float32List rows)? capture,
    void Function()? checkCancelled,
    void Function(int completed, int total)? onProgress,
  }) async {
    await Future<void>.delayed(Duration.zero);
    checkCancelled?.call();
    final c = config.vision;
    final h = c.hiddenSize;
    final n = image.patchCount;
    final total = c.numLayers + 2;
    final geom = _prepareGeometry(image);
    final positions = geom.positions;
    final rasterToToken = geom.rasterToToken;
    final gh = geom.gh, gw = geom.gw;
    final hasAttn = c.layerTypes.contains(VisionLayerType.attention);
    late final rope = _ropeTable(positions, math.max(gh, gw));

    var runner = _gpu?.startVisionLayers(
      pixelValues: image.pixelValues,
      patchifier: '${_v}patchifier.weight',
      embeddingNorm: '${_v}embedding_norm.weight',
      rope: hasAttn ? rope : null,
      rasterToToken: rasterToToken,
      height: gh,
      width: gw,
      hiddenSize: h,
      intermediateSize: c.intermediateSize,
      eps: c.normEps,
      layers: _layerSpecs,
    );
    Float32List? x;
    late final Float32List normalized;
    try {
      if (runner != null) {
        runner.runEmbed();
        if (capture != null) capture('embedding', runner.snapshot());
      } else {
        x = _embedCpu(image);
        if (capture != null) capture('embedding', Float32List.fromList(x));
      }
      onProgress?.call(1, total);
      await Future<void>.delayed(Duration.zero);
      checkCancelled?.call();

      runner ??= _gpu?.startVisionLayers(
        xs: x!,
        rope: hasAttn ? rope : null,
        rasterToToken: rasterToToken,
        height: gh,
        width: gw,
        hiddenSize: h,
        intermediateSize: c.intermediateSize,
        eps: c.normEps,
        layers: _layerSpecs,
      );
      for (var i = 0; i < c.numLayers; i++) {
        if (runner != null) {
          runner.runLayer(i);
          if (capture != null) capture('layer.$i', runner.snapshot());
        } else {
          _runLayer(x!, i, positions, rasterToToken, gh, gw, () => rope);
          if (capture != null) capture('layer.$i', Float32List.fromList(x));
        }
        onProgress?.call(i + 2, total);
        await Future<void>.delayed(Duration.zero);
        checkCancelled?.call();
      }
      normalized = _projectorNorm(runner != null ? runner.view() : x!, n, h);
    } finally {
      runner?.close();
    }
    final result = _projectNormalized(normalized, image.imageTokens);
    capture?.call('projected', Float32List.fromList(result));
    onProgress?.call(total, total);
    await Future<void>.delayed(Duration.zero);
    checkCancelled?.call();
    return result;
  }

  void _runLayer(
    Float32List x,
    int i,
    List<(int, int)> positions,
    Int32List rasterToToken,
    int gh,
    int gw,
    Float32List Function() getRope,
  ) {
    final c = config.vision;
    final h = c.hiddenSize;
    final n = positions.length;
    final prefix = '${_v}layers.$i.';
    final normed = _norm(x, '${prefix}operator_norm.weight', h, c.normEps);
    final mixed = c.layerTypes[i] == VisionLayerType.conv
        ? _conv(normed, '${prefix}conv.', positions, rasterToToken, gh, gw)
        : _attention(normed, '${prefix}self_attn.', getRope());
    _add(x, mixed);
    final f = '${prefix}feed_forward.';
    final ffn = _gpu?.tryVisionFfn(
      norm: '${prefix}ffn_norm.weight',
      w1: '${f}w1.weight',
      w3: '${f}w3.weight',
      w2: '${f}w2.weight',
      xs: x,
      n: n,
      eps: c.normEps,
    );
    if (ffn != null) {
      _add(x, ffn);
    } else {
      final a = _norm(x, '${prefix}ffn_norm.weight', h, c.normEps);
      // Consume both GPU views before the next projection reuses them.
      final pair = _gpu?.tryApplyGroup(
        ['${f}w1.weight', '${f}w3.weight'],
        a,
        n,
      );
      final gate = pair?[0] ?? _linear('${f}w1', a, c.intermediateSize, h, n);
      final up = pair?[1] ?? _linear('${f}w3', a, c.intermediateSize, h, n);
      if (NativeKernels.isLoaded && NativeKernels.instance.visionOps) {
        nativeVisionSilu(gate, up);
      } else {
        for (var j = 0; j < gate.length; j++) {
          gate[j] = gate[j] / (1 + math.exp(-gate[j]));
          gate[j] *= up[j];
        }
      }
      _add(x, _linearView('${f}w2', gate, h, c.intermediateSize, n));
    }
  }

  Float32List _projectNormalized(Float32List normalized, int imageTokens) {
    final projected = _linear(
      '${_p}linear_1',
      normalized,
      config.projectorHiddenSize,
      config.projectorInputSize,
      imageTokens,
      bias: true,
    );
    if (NativeKernels.isLoaded && NativeKernels.instance.visionProjector) {
      nativeVisionGelu(projected);
    } else {
      for (var i = 0; i < projected.length; i++) {
        final value = projected[i];
        projected[i] = 0.5 * value * (1 + _erf(value / math.sqrt2));
      }
    }
    return _linear(
      '${_p}linear_2',
      projected,
      config.text.hiddenSize,
      config.projectorHiddenSize,
      imageTokens,
      bias: true,
    );
  }

  Float32List _projectorNorm(Float32List x, int n, int h) {
    final normW = _weights['${_p}layer_norm.weight']!;
    final normB = _weights['${_p}layer_norm.bias']!;
    if (NativeKernels.isLoaded && NativeKernels.instance.visionProjector) {
      return nativeVisionLayerNorm(x, normW, normB, config.projectorNormEps);
    }
    final normalized = Float32List(x.length);
    for (var t = 0; t < n; t++) {
      var mean = 0.0;
      for (var j = 0; j < h; j++) {
        mean += x[t * h + j];
      }
      mean /= h;
      var variance = 0.0;
      for (var j = 0; j < h; j++) {
        final d = x[t * h + j] - mean;
        variance += d * d;
      }
      final scale = 1 / math.sqrt(variance / h + config.projectorNormEps);
      for (var j = 0; j < h; j++) {
        normalized[t * h + j] =
            (x[t * h + j] - mean) * scale * normW[j] + normB[j];
      }
    }
    return normalized;
  }

  // Only for projections consumed before the next GPU product. In particular,
  // separate gate/up or Q/K/V products must keep their own copies.
  Float32List _linearView(
    String name,
    Float32List x,
    int rows,
    int cols,
    int n,
  ) {
    final gpu = _gpu;
    if (gpu != null && _native.containsKey('$name.weight')) {
      return gpu.applyView('$name.weight', x, n);
    }
    return _linear(name, x, rows, cols, n);
  }

  Float32List _linear(
    String name,
    Float32List x,
    int rows,
    int cols,
    int n, {
    bool bias = false,
  }) {
    if (_closed) throw StateError('vision encoder is closed');
    final w = _weights['$name.weight'];
    if (name == '${_v}patchifier' &&
        cols % 4 == 0 &&
        NativeKernels.isLoaded &&
        NativeKernels.instance.visionPatchNorm) {
      return nativeVisionPatch(x, w!, cols);
    }
    final result = Float32List(n * rows);
    final matrix = _native['$name.weight'];
    if (matrix != null) {
      final gpu = _gpu;
      if (gpu != null) {
        gpu.apply('$name.weight', x, result, n);
      } else {
        matrix.apply(x, result, n, int8Inputs: false);
      }
    } else if (w == null) {
      throw StateError('missing vision weight $name');
    } else if (cols % 4 == 0) {
      gemm(w, x, result, rows, cols, n);
    } else {
      for (var t = 0; t < n; t++) {
        for (var r = 0; r < rows; r++) {
          var sum = 0.0;
          for (var j = 0; j < cols; j++) {
            sum += w[r * cols + j] * x[t * cols + j];
          }
          result[t * rows + r] = sum;
        }
      }
    }
    if (bias) {
      final b = _weights['$name.bias']!;
      for (var i = 0; i < result.length; i++) {
        result[i] += b[i % rows];
      }
    }
    return result;
  }

  Float32List _norm(Float32List x, String name, int width, double eps) {
    final weight = _weights[name]!;
    if (NativeKernels.isLoaded && NativeKernels.instance.visionPatchNorm) {
      return nativeVisionRmsNorm(x, weight, eps);
    }
    final result = Float32List(x.length);
    for (var offset = 0; offset < x.length; offset += width) {
      rmsNorm(x, weight, result, offset, offset, width, eps);
    }
    return result;
  }

  Float32List _conv(
    Float32List x,
    String p,
    List<(int, int)> positions,
    Int32List rasterToToken,
    int gh,
    int gw,
  ) {
    final c = config.vision;
    final h = c.hiddenSize;
    final n = positions.length;
    final k = c.convKernelSize;
    final onGpu = _gpu?.tryVisionConv(
      inProj: '${p}in_proj.weight',
      kernel: '${p}spatial_conv.weight',
      outProj: '${p}out_proj.weight',
      xs: x,
      rasterToToken: rasterToToken,
      height: gh,
      width: gw,
      kernelSize: k,
    );
    if (onGpu != null) return onGpu;
    final bc = _linearView('${p}in_proj', x, 3 * h, h, n);
    final kernel = _weights['${p}spatial_conv.weight']!;
    if (NativeKernels.isLoaded && NativeKernels.instance.visionOps) {
      final mixed = nativeVisionConv(
        bc,
        kernel,
        rasterToToken,
        width: gw,
        kernelSize: k,
      );
      return _linearView('${p}out_proj', mixed, h, h, n);
    }
    final gated = Float32List(n * h);
    for (var t = 0; t < n; t++) {
      for (var j = 0; j < h; j++) {
        gated[t * h + j] = bc[t * 3 * h + j] * bc[t * 3 * h + 2 * h + j];
      }
    }
    final mixed = Float32List(n * h);
    for (var t = 0; t < n; t++) {
      final (y, x) = positions[t];
      for (var channel = 0; channel < h; channel++) {
        var sum = 0.0;
        for (var ky = 0; ky < k; ky++) {
          final row = y + ky - k ~/ 2;
          if (row < 0 || row >= gh) continue;
          for (var kx = 0; kx < k; kx++) {
            final col = x + kx - k ~/ 2;
            if (col < 0 || col >= gw) continue;
            sum +=
                gated[rasterToToken[row * gw + col] * h + channel] *
                kernel[(channel * k + ky) * k + kx];
          }
        }
        mixed[t * h + channel] = sum;
        mixed[t * h + channel] *= bc[t * 3 * h + h + channel];
      }
    }
    return _linearView('${p}out_proj', mixed, h, h, n);
  }

  Float32List _attention(Float32List x, String p, Float32List rope) {
    final c = config.vision;
    final h = c.hiddenSize;
    final d = c.headDim;
    final kv = c.numKvHeads * d;
    final n = x.length ~/ h;
    if (d % 4 == 0 && d <= 512 && c.numHeads * d == h) {
      final projected = _gpu?.tryVisionAttention(
        q: '${p}q_proj.weight',
        k: '${p}k_proj.weight',
        v: '${p}v_proj.weight',
        out: '${p}out_proj.weight',
        qNorm: '${p}q_layernorm.weight',
        kNorm: '${p}k_layernorm.weight',
        xs: x,
        rope: rope,
        n: n,
        heads: c.numHeads,
        kvHeads: c.numKvHeads,
        headDim: d,
        eps: c.normEps,
      );
      if (projected != null) return projected;
    }
    final qkv = _gpu?.tryApplyGroup(
      ['${p}q_proj.weight', '${p}k_proj.weight', '${p}v_proj.weight'],
      x,
      n,
    );
    var q = qkv?[0] ?? _linear('${p}q_proj', x, h, h, n);
    var k = qkv?[1] ?? _linear('${p}k_proj', x, kv, h, n);
    final v = qkv?[2] ?? _linear('${p}v_proj', x, kv, h, n);
    q = _norm(q, '${p}q_layernorm.weight', d, c.normEps);
    k = _norm(k, '${p}k_layernorm.weight', d, c.normEps);
    _rotate(q, c.numHeads, rope);
    _rotate(k, c.numKvHeads, rope);
    final scale = 1 / math.sqrt(d);
    // With the native kernels (and their attention on), C computes the same
    // softmax attention over all n patches on every native thread; its sums
    // run in another order, so the rows differ from the Dart path's in the
    // last bits.
    if (NativeKernels.isLoaded &&
        NativeKernels.instance.attention &&
        d % 4 == 0 &&
        c.numHeads * d == h) {
      final output = Float32List(n * h);
      nativeFullAttention(
        q,
        k,
        v,
        output,
        n: n,
        heads: c.numHeads,
        kvHeads: c.numKvHeads,
        headDim: d,
        scale: scale,
      );
      return _linearView('${p}out_proj', output, h, h, n);
    }
    // Per head, scores = K q and output = V^T p as batched matrix products
    // over all n patches; each key/value head is gathered once per group.
    final output = Float32List(n * h);
    final qh = Float32List(n * d), kh = Float32List(n * d);
    final vt = Float32List(d * n), oh = Float32List(n * d);
    final scores = Float32List(n * n);
    final group = c.numHeads ~/ c.numKvHeads;
    for (var kvHead = 0; kvHead < c.numKvHeads; kvHead++) {
      for (var s = 0; s < n; s++) {
        for (var j = 0; j < d; j++) {
          kh[s * d + j] = k[s * kv + kvHead * d + j];
          vt[j * n + s] = v[s * kv + kvHead * d + j];
        }
      }
      for (var head = kvHead * group; head < (kvHead + 1) * group; head++) {
        for (var t = 0; t < n; t++) {
          qh.setRange(t * d, (t + 1) * d, q, t * h + head * d);
        }
        gemm(kh, qh, scores, n, d, n);
        for (var t = 0; t < n; t++) {
          final row = t * n;
          var maximum = double.negativeInfinity;
          for (var s = 0; s < n; s++) {
            scores[row + s] *= scale;
            maximum = math.max(maximum, scores[row + s]);
          }
          var total = 0.0;
          for (var s = 0; s < n; s++) {
            scores[row + s] = math.exp(scores[row + s] - maximum);
            total += scores[row + s];
          }
          for (var s = 0; s < n; s++) {
            scores[row + s] /= total;
          }
        }
        if (n % 4 == 0) {
          gemm(vt, scores, oh, d, n, n);
        } else {
          for (var t = 0; t < n; t++) {
            for (var j = 0; j < d; j++) {
              var sum = 0.0;
              for (var s = 0; s < n; s++) {
                sum += scores[t * n + s] * vt[j * n + s];
              }
              oh[t * d + j] = sum;
            }
          }
        }
        for (var t = 0; t < n; t++) {
          output.setRange(t * h + head * d, t * h + (head + 1) * d, oh, t * d);
        }
      }
    }
    return _linearView('${p}out_proj', output, h, h, n);
  }

  // One row per token in merge order: cos(y), cos(x), sin(y), sin(x).
  Float32List _ropeTable(List<(int, int)> positions, int extent) {
    final d = config.vision.headDim;
    final half = d ~/ 2;
    final quarter = d ~/ 4;
    final f32 = Float32List(1);
    final frequencies = Float32List(quarter);
    for (var j = 0; j < quarter; j++) {
      f32[0] = 2 * j / half;
      f32[0] = math.pow(config.vision.ropeTheta, f32[0]).toDouble();
      frequencies[j] = 1 / f32[0];
    }
    // Both axes use the same frequencies. Keep the original float32
    // rounding of the angle and of both trigonometric results.
    final axis = Float32List(extent * half);
    for (var i = 0; i < extent; i++) {
      for (var j = 0; j < quarter; j++) {
        f32[0] = frequencies[j] * i;
        axis[i * half + j] = math.cos(f32[0]);
        axis[i * half + quarter + j] = math.sin(f32[0]);
      }
    }
    final table = Float32List(positions.length * d);
    for (var t = 0; t < positions.length; t++) {
      final (y, x) = positions[t];
      for (var j = 0; j < quarter; j++) {
        table[t * d + j] = axis[y * half + j];
        table[t * d + quarter + j] = axis[x * half + j];
        table[t * d + half + j] = axis[y * half + quarter + j];
        table[t * d + half + quarter + j] = axis[x * half + quarter + j];
      }
    }
    return table;
  }

  void _rotate(Float32List values, int heads, Float32List table) {
    final d = config.vision.headDim;
    if (NativeKernels.isLoaded && NativeKernels.instance.visionRope) {
      nativeVisionRope(values, table, d);
      return;
    }
    final half = d ~/ 2;
    for (var row = 0; row < table.length; row += d) {
      for (var head = 0; head < heads; head++) {
        for (var j = 0; j < half; j++) {
          final cos = table[row + j], sin = table[row + half + j];
          final at = row * heads + head * d + j;
          final a = values[at], b = values[at + half];
          values[at] = a * cos - b * sin;
          values[at + half] = b * cos + a * sin;
        }
      }
    }
  }
}

void _add(Float32List x, Float32List y) {
  if (NativeKernels.isLoaded && NativeKernels.instance.visionAdd) {
    nativeVisionAdd(x, y);
    return;
  }
  for (var i = 0; i < x.length; i++) {
    x[i] += y[i];
  }
}

// Abramowitz-Stegun 7.1.26, maximum absolute error about 1.5e-7.
// Used for the exact-erf GELU formula, rather than the tanh GELU variant.
double _erf(double value) {
  final x = value.abs();
  final t = 1 / (1 + 0.3275911 * x);
  final polynomial =
      (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t -
                  0.284496736) *
              t +
          0.254829592) *
      t;
  final result = 1 - polynomial * math.exp(-x * x);
  return value < 0 ? -result : result;
}

/// Required vision/projector checkpoint tensor names and shapes for I/O.
Map<String, List<int>> lfm3VisionTensorShapes(Lfm3VlConfig config) {
  final c = config.vision;
  final h = c.hiddenSize;
  const v = Lfm3VlConfig.visionPrefix, p = Lfm3VlConfig.projectorPrefix;
  final result = <String, List<int>>{
    '${v}patchifier.weight': [
      h,
      c.inChannels * c.temporalPatchSize * c.patchSize * c.patchSize,
    ],
    '${v}embedding_norm.weight': [h],
    '${p}layer_norm.weight': [h],
    '${p}layer_norm.bias': [h],
    '${p}linear_1.weight': [
      config.projectorHiddenSize,
      config.projectorInputSize,
    ],
    '${p}linear_1.bias': [config.projectorHiddenSize],
    '${p}linear_2.weight': [config.text.hiddenSize, config.projectorHiddenSize],
    '${p}linear_2.bias': [config.text.hiddenSize],
  };
  for (var i = 0; i < c.numLayers; i++) {
    final b = '${v}layers.$i.';
    result['${b}operator_norm.weight'] = [h];
    result['${b}ffn_norm.weight'] = [h];
    result['${b}feed_forward.w1.weight'] = [c.intermediateSize, h];
    result['${b}feed_forward.w3.weight'] = [c.intermediateSize, h];
    result['${b}feed_forward.w2.weight'] = [h, c.intermediateSize];
    if (c.layerTypes[i] == VisionLayerType.conv) {
      result['${b}conv.in_proj.weight'] = [3 * h, h];
      result['${b}conv.out_proj.weight'] = [h, h];
      result['${b}conv.spatial_conv.weight'] = [
        h,
        1,
        c.convKernelSize,
        c.convKernelSize,
      ];
    } else {
      final a = '${b}self_attn.';
      result['${a}q_proj.weight'] = [h, h];
      result['${a}k_proj.weight'] = [c.numKvHeads * c.headDim, h];
      result['${a}v_proj.weight'] = [c.numKvHeads * c.headDim, h];
      result['${a}out_proj.weight'] = [h, h];
      result['${a}q_layernorm.weight'] = [c.headDim];
      result['${a}k_layernorm.weight'] = [c.headDim];
    }
  }
  return result;
}
