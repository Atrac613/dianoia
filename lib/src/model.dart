/// The text forward pass in float32: the main-isolate side.
///
/// The structure follows `modeling_lfm3.py` (see
/// docs/lfm3_1.7b_architecture.md). Every layer is
///
///     h += post_operator_norm(mixer(operator_norm(h)))
///     h += post_ffn_norm(ffn(ffn_norm(h)))
///
/// where the mixer is a gated short convolution or attention. Bundles name
/// their tensors as LFM3 checkpoints do, whatever the architecture: other
/// families are renamed to those names when they are imported. This class
/// owns the residual stream, the norms and token lookup; the mixers and
/// FFNs, with their weights and state, live in layer shards (shard.dart)
/// run by a [LayerExecutor]. A prompt goes through the layers in chunks of
/// up to [maxChunk] tokens; decoding is a chunk of one.
///
/// On the GPU ([load]'s `gpu`: Metal or Vulkan) the whole forward pass of a
/// chunk runs on the GPU instead (gpu.dart), and this class only looks
/// up embeddings and keeps the position.
///
/// The model remembers the tokens it has seen ([history]) and can save its
/// state at positions ([checkpoint]). [prefill] uses both: a prompt that
/// extends what the model has seen costs only its new tokens, and one that
/// diverges restarts from the last checkpoint before the divergence.
library;

import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'config.dart';
import 'control_vector.dart';
import 'executor.dart';
import 'gpu.dart';
import 'native.dart';
import 'ops.dart';
import 'q8_cache.dart';
import 'quant.dart';
import 'safetensors.dart';
import 'shard.dart';

final class _LayerNorms {
  _LayerNorms(this.operator, this.postOperator, this.ffn, this.postFfn);

  final Float32List operator, ffn;
  final Float32List? postOperator, postFfn;
}

/// Older name of [TextModel], from when LFM3 was the only family.
typedef Lfm3Model = TextModel;

final class TextModel {
  TextModel._(
    this.config,
    this._embedBf16,
    this._embedQ8,
    this._norms,
    this._finalNorm,
    this._executor,
    this._gpu,
    this._stateKey,
    this.maxSeq,
    this.maxChunk,
    this._cache,
    this._embedFile,
    this.kvCache,
  );

  /// Loads the model.
  ///
  /// With [workers] = 0 a single layer shard runs in this isolate. With
  /// [workers] > 0 the layers are split into that many shards, one per
  /// worker isolate (tensor parallel; see shard.dart). [weights] quantizes
  /// every matrix, the tied LM head included, at load time, except those
  /// whose tensor name contains an entry of [keepF32]. For Q8 and Q4
  /// ([WeightFormat.isNative]), [q8CachePath]
  /// names a cache file: mapped if it matches this checkpoint, written
  /// after quantizing otherwise.
  ///
  /// With the native kernels loaded, the bf16 embedding table is mapped
  /// from model.safetensors instead of read, so it costs no heap.
  ///
  /// [gpu] runs every token on the GPU from the cache (built first if
  /// missing), so it needs Q8 or Q4 weights, a cache path and the native
  /// kernels, which map the cache. [gpuLib] does too, with the GPU layer of
  /// the library at that path instead of the package's kernels asset.
  ///
  /// [maxChunk] is how many tokens of a prompt one pass takes. On the GPU a
  /// pass is one command buffer, which can hold up drawing the screen while
  /// it runs: on an iPhone 15 Pro Max chunks of 128 or 256 read prompts 6%
  /// faster at most and keep the GPU two or four times as long. An M2 Max
  /// gains 10 to 40%.
  ///
  /// [kvCache] stores the KV cache in float32 or half precision; null takes
  /// [KvCacheFormat.defaultFor] the model where native kernels with a half
  /// cache are loaded (the package's are), [workers] is 0 and there is no
  /// [gpuLib], on the CPU or Metal, and float32 otherwise. A half cache
  /// needs such kernels and no workers.
  static Future<TextModel> load(
    String modelDir, {
    int maxSeq = 4096,
    int maxChunk = 64,
    int workers = 0,
    WeightFormat weights = WeightFormat.f32,
    List<String> keepF32 = const [],
    String? q8CachePath,
    bool gpu = false,
    String? gpuLib,
    KvCacheFormat? kvCache,
  }) async {
    final onGpu = gpu || gpuLib != null;
    if (onGpu && (!weights.isNative || q8CachePath == null || workers > 0)) {
      throw ArgumentError(
        'the GPU needs --weights=q8 or q4, a cache and --workers=0',
      );
    }
    if (weights.isNative && workers > 0) {
      // Native kernels already split each product across native threads;
      // isolates on top would oversubscribe the cores.
      throw ArgumentError(
        '--weights=${weights.name} runs in one isolate; use --workers=0',
      );
    }
    final c = TextModelConfig.load(modelDir);
    final kv =
        kvCache ??
        // Vulkan's half kernels have not run on a device yet.
        (NativeKernels.isLoaded &&
                NativeKernels.instance.halves &&
                workers == 0 &&
                gpuLib == null &&
                (!onGpu || Platform.isMacOS || Platform.isIOS)
            ? KvCacheFormat.defaultFor(c)
            : KvCacheFormat.f32);
    if (kv == KvCacheFormat.f16 &&
        (!NativeKernels.isLoaded ||
            !NativeKernels.instance.halves ||
            workers > 0)) {
      throw ArgumentError(
        'a half KV cache needs native kernels that have it and --workers=0',
      );
    }
    final h = c.hiddenSize;
    final st = SafetensorsFile.open('$modelDir/model.safetensors');
    final List<_LayerNorms> norms;
    final Float32List finalNorm;
    // Token lookup reads the bf16 patterns, which widen to exactly the
    // checkpoint's floats at half the memory of a float32 table.
    Uint16List? embedBf16;
    MappedFile? embedFile;
    try {
      norms = [
        for (var i = 0; i < c.numLayers; i++)
          _LayerNorms(
            st.readF32('model.layers.$i.operator_norm.weight', [h]),
            c.sandwichNorm
                ? st.readF32('model.layers.$i.post_operator_norm.weight', [h])
                : null,
            st.readF32('model.layers.$i.ffn_norm.weight', [h]),
            c.sandwichNorm
                ? st.readF32('model.layers.$i.post_ffn_norm.weight', [h])
                : null,
          ),
      ];
      finalNorm = st.readF32('model.embedding_norm.weight', [h]);
      // A bundle imported from GGUF (`lfm3 import-gguf`) has no bf16
      // embedding: tokens are then looked up in the Q8 LM head below.
      if (st.tensors.containsKey(_embedName)) {
        final mapped = _mapEmbedding(modelDir, st, c);
        embedFile = mapped?.$1;
        embedBf16 = mapped?.$2 ?? st.readBf16Bits(_embedName, [c.vocabSize, h]);
      }
    } finally {
      st.close();
    }
    String? cacheKey;
    Q8Cache? cache;
    Map<String, NativeMatrix>? built;
    // Whatever fails from here gives back the mappings made so far.
    try {
      if (weights.isNative && q8CachePath != null) {
        cacheKey = Q8Cache.keyFor(modelDir, weights: weights.name);
        cache = Q8Cache.open(q8CachePath, cacheKey);
        if (cache == null) built = {};
      }
      // What a saved state depends on: the checkpoint, the weights, and the
      // backend, whose arithmetic differs in the last bits.
      final native = NativeKernels.isLoaded ? NativeKernels.instance : null;
      final backend = onGpu
          ? 'gpu ${Platform.operatingSystem}'
          : 'cpu inputs=${weights.isNative && native!.int8Inputs ? 'int8' : 'f32'}'
                ' attention=${native?.attention == true ? 'c' : 'dart'}';
      final stateKey =
          '${Q8Cache.keyFor(modelDir, weights: weights.name)} '
          '${weights.name} keep=${keepF32.join(',')} $backend'
          '${kv == KvCacheFormat.f16 ? ' kv=f16' : ''}';
      NativeQ8Matrix? embedQ8;
      if (embedBf16 == null) {
        embedQ8 = switch (cache?.matrix(_embedName, c.vocabSize, h)) {
          final NativeQ8Matrix m => m,
          _ => throw StateError(
            'model.safetensors lacks the embedding and no Q8 cache holds it',
          ),
        };
      }
      if (onGpu) {
        if (cache == null) {
          // Quantize through the CPU loader once to build the cache.
          LayerShard.load(
            modelDir,
            index: 0,
            shards: 1,
            maxSeq: 1,
            maxChunk: 1,
            format: weights,
            keepF32: keepF32,
            q8Built: built,
          );
          Q8Cache.write(q8CachePath!, cacheKey!, built!);
          cache = Q8Cache.open(q8CachePath, cacheKey)!;
        }
        final gpu = GpuForward.create(
          libPath: gpuLib,
          modelDir: modelDir,
          config: c,
          cache: cache,
          maxSeq: maxSeq,
          maxChunk: maxChunk,
          kvCache: kv,
        );
        return TextModel._(
          c,
          embedBf16,
          embedQ8,
          norms,
          finalNorm,
          null,
          gpu,
          stateKey,
          maxSeq,
          maxChunk,
          cache,
          embedFile,
          kv,
        );
      }
      final LayerExecutor executor = workers == 0
          ? LocalExecutor(
              LayerShard.load(
                modelDir,
                index: 0,
                shards: 1,
                maxSeq: maxSeq,
                maxChunk: maxChunk,
                format: weights,
                keepF32: keepF32,
                q8Cache: cache,
                q8Built: built,
                kvCache: kv,
              ),
            )
          : await PooledExecutor.spawn(
              modelDir,
              workers: workers,
              maxSeq: maxSeq,
              maxChunk: maxChunk,
              format: weights,
              keepF32: keepF32,
            );
      if (built != null) Q8Cache.write(q8CachePath!, cacheKey!, built);
      return TextModel._(
        c,
        embedBf16,
        embedQ8,
        norms,
        finalNorm,
        executor,
        null,
        stateKey,
        maxSeq,
        maxChunk,
        cache,
        embedFile,
        kv,
      );
    } catch (_) {
      cache?.close();
      embedFile?.release();
      rethrow;
    }
  }

  /// A mapping of model.safetensors and the bf16 embedding inside it, or
  /// null without the native kernels.
  static (MappedFile, Uint16List)? _mapEmbedding(
    String modelDir,
    SafetensorsFile st,
    TextModelConfig c,
  ) {
    if (!NativeKernels.isLoaded) return null;
    final info = st.tensors['model.embed_tokens.weight'];
    if (info == null || info.dtype != 'BF16') return null;
    final offset = st.dataStart + info.begin;
    if (offset.isOdd || info.numel != c.vocabSize * c.hiddenSize) return null;
    final file = MappedFile.open('$modelDir/model.safetensors');
    if (file == null) return null;
    return (
      file,
      (file.address + offset).cast<Uint16>().asTypedList(info.numel),
    );
  }

  final TextModelConfig config;
  final int maxSeq;

  /// How the KV cache stores keys and values.
  final KvCacheFormat kvCache;

  /// Largest number of tokens [forward] pushes through the layers at once.
  final int maxChunk;

  /// [V, H] embedding as bf16 bit patterns, for token lookup only.
  final Uint16List? _embedBf16;

  /// The tied embedding as the Q8 LM head, when there is no bf16 copy.
  final NativeQ8Matrix? _embedQ8;

  static const _embedName = 'model.embed_tokens.weight';
  final List<_LayerNorms> _norms;
  final Float32List _finalNorm;
  final LayerExecutor? _executor;

  /// The GPU forward pass, when loaded with a GPU library.
  final GpuForward? _gpu;

  /// Identifies the states [saveState] writes for this model, weights and
  /// backend; [loadState] refuses others.
  final String _stateKey;

  /// [_stateKey] and the active control vector: a state computed under one
  /// vector does not hold under another.
  String get _currentStateKey => switch (_control) {
    null => _stateKey,
    final c => '$_stateKey control=${c.fingerprint}',
  };

  /// The control vector steering the forward pass, or null.
  ControlVector? get controlVector => _control;
  ControlVector? _control;

  /// How many [forward] calls are running; the vector may not change then.
  int _forwarding = 0;

  /// Steers every following forward pass with [vector] (experimental), or
  /// stops steering with null. See control_vector.dart.
  ///
  /// The KV rows, conv histories and checkpoints of a sequence hold only
  /// under the vector they were computed with, so a different vector needs
  /// an empty sequence: throws [StateError] unless [length] is 0 (call
  /// [reset] first) or the vector steers exactly as the current one.
  /// [reset] keeps the vector; [saveState] records it, and [loadState]
  /// refuses a state saved under any other.
  ///
  /// Both paths apply vectors; the GPU's sum for project mode is in float32
  /// in another order, so its rows differ from the CPU's in the last bits.
  /// Throws [ArgumentError] for a vector of another hidden size or with
  /// directions past the last layer, and [UnsupportedError] on a GPU
  /// library without the kernel (`gpuLib` of an older build).
  void setControlVector(ControlVector? vector) {
    _checkOpen();
    if (vector != null) {
      if (_gpu case final gpu? when !gpu.steers) {
        throw UnsupportedError(
          'the GPU library has no control-vector kernel (lab_gpu_enc_steer)',
        );
      }
      if (vector.hiddenSize != config.hiddenSize ||
          vector.maxLayer >= config.numLayers) {
        throw ArgumentError(
          'the control vector has hidden size ${vector.hiddenSize} and '
          'directions up to layer ${vector.maxLayer}; the model has '
          '${config.hiddenSize} and ${config.numLayers} layers',
        );
      }
    }
    if (vector?.fingerprint == _control?.fingerprint) {
      _control = vector;
      return;
    }
    if (length != 0 || _checkpoints.isNotEmpty || _forwarding != 0) {
      throw StateError(
        'the control vector changes only on an empty sequence; reset first',
      );
    }
    _gpu?.setControlVector(vector);
    _control = vector;
  }

  GpuForward? get gpu => _gpu;

  /// Number of tokens processed so far, i.e. the position of the next one.
  int length = 0;

  /// The tokens processed so far, by position.
  /// A -1 marks a position supplied through an embedding override; text
  /// prefix reuse must stop before it, including after saving/restoring state.
  List<int> get history => List.unmodifiable(_history);
  final _history = <int>[];

  /// Per position, the key [forward] was given for an embedding override
  /// there, or null: lets [prefill] reuse positions fed the same embedding.
  final _embeddingKeys = <Object?>[];

  /// Saved states by position (see [checkpoint]).
  final _checkpoints = <int, Object>{};

  /// How many checkpoints [checkpoint] keeps: the earliest (usually the
  /// end of the system prompt) and the latest others.
  static const maxCheckpoints = 16;

  // The residual stream and normalized inputs of one chunk: [maxChunk, H].
  late final Float32List _x = Float32List(maxChunk * config.hiddenSize);
  late final Float32List _a = Float32List(maxChunk * config.hiddenSize);
  late final Float32List _m = Float32List(maxChunk * config.hiddenSize);
  late final Float32List _normed = Float32List(config.hiddenSize);
  late final Float32List _logits =
      _gpu?.logits ?? Float32List(config.vocabSize);
  bool _hasHiddenState = false;

  /// Final-normalized state of the last forward/logitsOf computation.
  /// A borrowed view, valid until the next computation or close. TTS uses
  /// this rather than logits to condition its depth decoder.
  Float32List get lastHiddenState {
    _checkOpen();
    if (!_hasHiddenState) throw StateError('no computed hidden state');
    return _gpu?.lastHiddenState ?? _normed;
  }

  /// The logits of the last token fed with logits. On the GPU this is a
  /// view of GPU memory: do not read it after [close].
  Float32List get logits {
    _checkOpen();
    return _logits;
  }

  /// The mapped weight cache, and the mapping of model.safetensors that
  /// holds the bf16 embedding, which [close] gives back.
  final Q8Cache? _cache;
  final MappedFile? _embedFile;

  bool _closed = false;

  /// Whether [close] has run.
  bool get isClosed => _closed;

  void _checkOpen() {
    if (_closed) throw StateError('the model is closed');
  }

  /// Frees what the model holds: its GPU buffers, its worker isolates and
  /// its mappings of the weight cache and model.safetensors, in that order
  /// (the GPU wraps the cache). Afterwards the model throws StateError.
  /// Matrices quantized at load time, without a cache, stay allocated: only
  /// the command-line tool loads that way, and it exits.
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    _gpu?.dispose();
    await _executor?.close();
    _cache?.close();
    _embedFile?.release();
  }

  /// Timing of the shard calls, for profiling (empty on the GPU).
  late final ExecutorStats executorStats = _executor?.stats ?? ExecutorStats();

  /// Clears all state so the next call starts a new sequence.
  Future<void> reset() async {
    _checkOpen();
    _hasHiddenState = false;
    length = 0;
    _history.clear();
    _embeddingKeys.clear();
    _checkpoints.clear();
    _gpu?.reset();
    await _executor?.reset();
  }

  /// Feeds the prompt [ids] for a new reply, reusing what the model has
  /// already computed: the longest common prefix of [ids] and [history]
  /// if [history] does not go past it, else the state at the latest
  /// checkpoint inside it, else nothing. A model without conv layers keeps
  /// the common prefix either way. At least the last token is always
  /// fed, so [logits] are the prompt's. Saves checkpoints at [checkpoints]
  /// (positions in [ids], such as the end of the system prompt) and at the
  /// end of the prompt. Returns how many tokens were reused.
  ///
  /// [embeddingOverrides] replaces token lookup at positions of [ids], as
  /// in [forward]. Such a position is reused only if it was fed an override
  /// under an equal key in [embeddingKeys] (positions in [ids]); without a
  /// key it is always fed again. A key promises that equal keys stand for
  /// equal embeddings, such as one image's rows in one conversation.
  ///
  /// Each token's arithmetic does not depend on how tokens are chunked, so
  /// the logits are the same as feeding [ids] from scratch.
  Future<int> prefill(
    List<int> ids, {
    Iterable<int> checkpoints = const [],
    Map<int, Float32List> embeddingOverrides = const {},
    Map<int, Object> embeddingKeys = const {},
  }) async {
    final common = await restorePromptPrefix(
      ids,
      embeddingOverrides: embeddingOverrides,
      embeddingKeys: embeddingKeys,
    );
    final stops = {
      for (final p in checkpoints)
        if (p > common && p < ids.length) p,
      ids.length,
    }.toList()..sort();
    var at = common;
    for (final stop in stops) {
      await forward(
        ids.sublist(at, stop),
        computeLogits: stop == ids.length,
        embeddingOverrides: {
          for (final e in embeddingOverrides.entries)
            if (e.key >= at && e.key < stop) e.key - at: e.value,
        },
        embeddingKeys: {
          for (final e in embeddingKeys.entries)
            if (e.key >= at && e.key < stop) e.key - at: e.value,
        },
      );
      await checkpoint();
      at = stop;
    }
    return common;
  }

  /// Keeps a matching prompt prefix or rewinds to a matching checkpoint for
  /// callers that feed the rest themselves. Leaves at least the last token
  /// to be fed. The embedding arguments follow [prefill]'s key rules.
  Future<int> restorePromptPrefix(
    List<int> ids, {
    Map<int, Float32List> embeddingOverrides = const {},
    Map<int, Object> embeddingKeys = const {},
  }) async {
    _checkOpen();
    if (ids.isEmpty) throw ArgumentError('empty prompt');
    if (embeddingKeys.keys.any((p) => !embeddingOverrides.containsKey(p))) {
      throw ArgumentError('every embedding key needs an override');
    }
    bool same(int i) {
      if (!embeddingOverrides.containsKey(i)) return _history[i] == ids[i];
      final key = embeddingKeys[i];
      return key != null && _history[i] == -1 && _embeddingKeys[i] == key;
    }

    var common = 0;
    final limit = math.min(_history.length, ids.length - 1);
    while (common < limit && same(common)) {
      common++;
    }
    if (common < length) {
      // Without conv layers the KV rows are the whole state, and those
      // before any position stay valid: rewind to the divergence itself.
      final start = _attentionOnly
          ? common
          : _checkpoints.keys.where((p) => p <= common).fold(0, math.max);
      await _rewind(start);
      common = start;
    }
    return common;
  }

  /// Whether every layer is attention, so that the state at a position is
  /// just the KV rows before it.
  late final bool _attentionOnly = !config.layerTypes.contains(LayerType.conv);

  /// Saves the state at the current position, for [prefill] to return to.
  /// Costs a copy of the conv histories (640 KB for LFM3-1.7B); a no-op
  /// with worker isolates.
  Future<void> checkpoint() async {
    _checkOpen();
    if (length == 0 || _checkpoints.containsKey(length)) return;
    final state = _gpu?.saveState() ?? await _executor!.saveState();
    if (state == null) return;
    _checkpoints[length] = state;
    if (_checkpoints.length > maxCheckpoints) {
      final positions = _checkpoints.keys.toList()..sort();
      _checkpoints.remove(positions[1]);
    }
  }

  /// Writes the state at the current position to [path]: the tokens, the
  /// KV rows before it and the conv histories, about 45 KB per token for
  /// LFM3-1.7B (34 MB for a 761-token system prompt with tools). A later
  /// process on the same model, weights and backend can [loadState] it
  /// instead of computing those tokens. Written through a temporary file
  /// and a rename, so a reader never sees half a state.
  ///
  /// Layout: magic `LFM3ST01`, a little-endian u64 header length, a JSON
  /// header (version, key, tokens, block lengths), zero padding to a
  /// multiple of 64, then the blocks of [_stateBlocks] in order: floats,
  /// and halves for the KV rows of a half cache.
  Future<void> saveState(String path) async {
    _checkOpen();
    final blocks =
        _stateBlocks(length) ??
        (throw UnsupportedError('worker isolates do not save states'));
    final header = utf8.encode(
      jsonEncode({
        'version': _stateVersion,
        'key': _currentStateKey,
        'tokens': _history,
        'blocks': [for (final b in blocks) _elements(b)],
      }),
    );
    final temp = File('$path.partial');
    final out = temp.openSync(mode: FileMode.write);
    try {
      final prefix = ByteData(16);
      for (var i = 0; i < 8; i++) {
        prefix.setUint8(i, _stateMagic.codeUnitAt(i));
      }
      prefix.setUint64(8, header.length, Endian.little);
      out
        ..writeFromSync(prefix.buffer.asUint8List())
        ..writeFromSync(header)
        ..writeFromSync(Uint8List(_padTo64(16 + header.length)));
      for (final b in blocks) {
        out.writeFromSync(
          b.buffer.asUint8List(b.offsetInBytes, b.lengthInBytes),
        );
      }
    } finally {
      out.closeSync();
    }
    temp.renameSync(path);
  }

  /// Restores a state written by [saveState] for this model, weights and
  /// backend, and checkpoints it. Returns false, with the model reset, if
  /// [path] is missing, malformed or written for anything else.
  Future<bool> loadState(String path) async {
    _checkOpen();
    await reset();
    final file = File(path);
    if (!file.existsSync()) return false;
    final input = file.openSync();
    try {
      final prefix = input.readSync(16);
      if (prefix.length < 16 ||
          String.fromCharCodes(prefix.sublist(0, 8)) != _stateMagic) {
        return false;
      }
      final headerLength = ByteData.sublistView(
        prefix,
      ).getUint64(8, Endian.little);
      final header =
          jsonDecode(utf8.decode(input.readSync(headerLength)))
              as Map<String, Object?>;
      final tokens = (header['tokens'] as List).cast<int>();
      if (header['version'] != _stateVersion ||
          header['key'] != _currentStateKey ||
          tokens.isEmpty ||
          tokens.length > maxSeq) {
        return false;
      }
      final blocks = _stateBlocks(tokens.length);
      final lengths = (header['blocks'] as List).cast<int>();
      if (blocks == null ||
          blocks.length != lengths.length ||
          Iterable.generate(
            blocks.length,
          ).any((i) => _elements(blocks[i]) != lengths[i])) {
        return false;
      }
      input.setPositionSync(16 + headerLength + _padTo64(16 + headerLength));
      for (final b in blocks) {
        final bytes = b.buffer.asUint8List(b.offsetInBytes, b.lengthInBytes);
        var done = 0;
        while (done < bytes.length) {
          final n = input.readIntoSync(bytes, done);
          if (n <= 0) {
            await reset();
            return false;
          }
          done += n;
        }
      }
      length = tokens.length;
      _history.addAll(tokens);
      _embeddingKeys.addAll(List.filled(tokens.length, null));
      await checkpoint();
      return true;
    } on FormatException {
      await reset();
      return false;
    } finally {
      input.closeSync();
    }
  }

  static const _stateMagic = 'LFM3ST01';
  static const _stateVersion = 1;

  static int _padTo64(int offset) => (64 - offset % 64) % 64;

  /// Elements of a state block: floats, or halves of a half KV cache.
  static int _elements(TypedData block) =>
      block.lengthInBytes ~/ block.elementSizeInBytes;

  List<TypedData>? _stateBlocks(int position) =>
      _gpu?.stateBlocks(position) ?? _executor!.stateBlocks(position);

  /// Returns to the state at checkpoint [position] (0: the empty state).
  /// KV cache rows past it are overwritten before they are read again.
  Future<void> _rewind(int position) async {
    if (position == 0) {
      await reset();
      return;
    }
    // An attention-only model has nothing to restore: later KV rows are
    // simply overwritten.
    if (!_attentionOnly) {
      final state = _checkpoints[position]!;
      if (_gpu case final gpu?) {
        gpu.restoreState(state as List<Float32List>);
      } else {
        await _executor!.restoreState(state);
      }
    }
    length = position;
    _history.length = position;
    _embeddingKeys.length = position;
    _checkpoints.removeWhere((p, _) => p > position);
  }

  /// Feeds one token at position [length] and advances.
  Future<void> step(int token, {bool computeLogits = true}) =>
      forward([token], computeLogits: computeLogits);

  /// Feeds [tokens] at positions [length], [length] + 1, ... and advances.
  ///
  /// [capture] receives, per chunk, the residual stream entering layer 0
  /// (slot 0) and leaving each layer (slot i + 1), as `count` rows of hidden
  /// size starting at position `first`. With [computeLogits] the last
  /// token's logits are left in [logits].
  /// [embeddingOverrides] replaces token lookup at zero-based positions in
  /// this call with projected multimodal features of [TextModelConfig.hiddenSize].
  /// Positions are relative to [tokens], not the current sequence length.
  /// Such positions are recorded as -1 in [history] so text-only [prefill]
  /// cannot reuse state conditioned on a different image. [embeddingKeys]
  /// names the embedding at override positions for a later [prefill], which
  /// reuses them only under an equal key.
  ///
  /// [meanwhile] runs once, on the CPU, while the last chunk computes on the
  /// GPU (after the whole call on the CPU path), for work that does not
  /// depend on this pass, such as decoding audio already generated. It must
  /// not use the GPU or this model. If it throws, the pass still completes
  /// and the error is rethrown.
  Future<void> forward(
    List<int> tokens, {
    void Function(int slot, int first, Float32List rows, int count)? capture,
    bool computeLogits = true,
    Map<int, Float32List> embeddingOverrides = const {},
    Map<int, Object> embeddingKeys = const {},
    void Function()? meanwhile,
  }) async {
    _checkOpen();
    if (embeddingKeys.keys.any((p) => !embeddingOverrides.containsKey(p))) {
      throw ArgumentError('every embedding key needs an override');
    }
    final overrides = <int, Float32List>{};
    for (final entry in embeddingOverrides.entries) {
      if (entry.key < 0 || entry.key >= tokens.length) {
        throw RangeError.range(entry.key, 0, tokens.length - 1, 'position');
      }
      if (entry.value.length != config.hiddenSize ||
          entry.value.any((v) => !v.isFinite)) {
        throw ArgumentError(
          'embedding at ${entry.key} must contain ${config.hiddenSize} finite values',
        );
      }
      // CPU executors can yield between chunks: own the inputs throughout.
      overrides[entry.key] = Float32List.fromList(entry.value);
    }
    if (length + tokens.length > maxSeq) {
      throw StateError('sequence exceeds maxSeq=$maxSeq');
    }
    if (tokens.isNotEmpty) _hasHiddenState = false;
    _forwarding++;
    Object? meanwhileError;
    StackTrace? meanwhileTrace;
    var ran = false;
    void guarded() {
      ran = true;
      try {
        meanwhile!();
      } catch (e, s) {
        meanwhileError = e;
        meanwhileTrace = s;
      }
    }

    try {
      await _forward(
        tokens,
        capture,
        computeLogits,
        overrides,
        meanwhile == null ? null : guarded,
      );
      _embeddingKeys.addAll([
        for (var t = 0; t < tokens.length; t++)
          overrides.containsKey(t) ? embeddingKeys[t] : null,
      ]);
      // The CPU path, or no tokens: the work runs after the pass.
      if (meanwhile != null && !ran) guarded();
      if (meanwhileError case final e?) {
        Error.throwWithStackTrace(e, meanwhileTrace!);
      }
    } on Object catch (e) {
      if (identical(e, meanwhileError)) rethrow;
      // A chunk that failed partway (a GPU command buffer the system
      // rejected, a worker isolate that died) may have advanced the conv
      // histories and KV rows without [length] and [history]: forget the
      // sequence, so no later prefill reuses state that no longer matches.
      if (!_closed) {
        try {
          await reset();
        } on Object {
          // The original error says more than a failed reset.
        }
      }
      rethrow;
    } finally {
      _forwarding--;
    }
  }

  Future<void> _forward(
    List<int> tokens,
    void Function(int slot, int first, Float32List rows, int count)? capture,
    bool computeLogits,
    Map<int, Float32List> overrides,
    void Function()? meanwhile,
  ) async {
    final gpu = _gpu;
    if (gpu != null) {
      final h = config.hiddenSize;
      for (var start = 0; start < tokens.length; start += maxChunk) {
        final n = math.min(maxChunk, tokens.length - start);
        for (var t = 0; t < n; t++) {
          final override = overrides[start + t];
          if (override == null) {
            _embed(tokens[start + t], gpu.residual, t * h);
          } else {
            gpu.residual.setRange(t * h, (t + 1) * h, override);
          }
        }
        gpu.forward(
          n,
          length,
          withLogits: computeLogits && start + n == tokens.length,
          capture: capture != null,
          meanwhile: start + n == tokens.length ? meanwhile : null,
        );
        if (capture != null) {
          for (var slot = 0; slot <= config.numLayers; slot++) {
            capture(slot, length, gpu.captured(slot, n), n);
          }
        }
        length += n;
        _history.addAll([
          for (var t = start; t < start + n; t++)
            overrides.containsKey(t) ? -1 : tokens[t],
        ]);
      }
      if (computeLogits && tokens.isNotEmpty) _hasHiddenState = true;
      return;
    }
    for (var start = 0; start < tokens.length; start += maxChunk) {
      final end = math.min(start + maxChunk, tokens.length);
      await _forwardChunk(
        tokens.sublist(start, end),
        capture,
        overrides,
        start,
      );
    }
    if (computeLogits && tokens.isNotEmpty) {
      final h = config.hiddenSize;
      final last = (tokens.length - 1) % maxChunk;
      await logitsOf(Float32List.sublistView(_x, last * h, (last + 1) * h));
    }
  }

  /// Applies the final norm and the tied LM head to one residual vector,
  /// leaving the result in [logits].
  Future<Float32List> logitsOf(Float32List residual) async {
    _checkOpen();
    if (_gpu != null) {
      final result = _gpu.logitsOf(residual);
      _hasHiddenState = true;
      return result;
    }
    rmsNorm(
      residual,
      _finalNorm,
      _normed,
      0,
      0,
      config.hiddenSize,
      config.normEps,
    );
    await _executor!.lmHead(_normed, logits);
    _hasHiddenState = true;
    return logits;
  }

  Future<void> _forwardChunk(
    List<int> tokens,
    void Function(int slot, int first, Float32List rows, int count)? capture,
    Map<int, Float32List> overrides,
    int start,
  ) async {
    final n = tokens.length;
    final h = config.hiddenSize;
    final executor = _executor!;
    final control = _control;
    for (var t = 0; t < n; t++) {
      final override = overrides[start + t];
      if (override == null) {
        _embed(tokens[t], _x, t * h);
      } else {
        _x.setRange(t * h, (t + 1) * h, override);
      }
    }
    capture?.call(0, length, _x, n);

    for (var i = 0; i < _norms.length; i++) {
      final norms = _norms[i];
      _normRows(_x, norms.operator, _a, n);
      _m.setAll(0, await executor.mixer(i, _a, n, length));
      if (norms.postOperator != null) _normRows(_m, norms.postOperator!, _m, n);
      _addInto(_x, _m, n * h);

      _normRows(_x, norms.ffn, _a, n);
      _m.setAll(0, await executor.ffn(i, _a, n));
      if (norms.postFfn != null) _normRows(_m, norms.postFfn!, _m, n);
      _addInto(_x, _m, n * h);
      // The residual leaving layer i is complete: steer it before anything
      // (the capture, the next layer, the logits) reads it.
      control?.apply(_x, n, i);
      capture?.call(i + 1, length, _x, n);
    }
    length += n;
    _history.addAll([
      for (var t = 0; t < n; t++)
        overrides.containsKey(start + t) ? -1 : tokens[t],
    ]);
  }

  /// Writes token [token]'s embedding row into [out] at [offset].
  void _embed(int token, Float32List out, int offset) {
    final h = config.hiddenSize;
    final bf16 = _embedBf16;
    if (bf16 == null) {
      _embedQ8!.dequantizeRow(token, out, offset);
    } else {
      final bits = Uint32List.sublistView(out);
      final src = token * h;
      for (var j = 0; j < h; j++) {
        bits[offset + j] = bf16[src + j] << 16;
      }
    }
    final scale = config.embeddingScale;
    if (scale != 1.0) {
      for (var j = 0; j < h; j++) {
        out[offset + j] = out[offset + j] * scale;
      }
    }
  }

  void _normRows(Float32List x, Float32List weight, Float32List out, int n) {
    final h = config.hiddenSize;
    for (var t = 0; t < n; t++) {
      rmsNorm(x, weight, out, t * h, t * h, h, config.normEps);
    }
  }

  static void _addInto(Float32List x, Float32List m, int count) {
    for (var j = 0; j < count; j++) {
      x[j] = x[j] + m[j];
    }
  }
}
