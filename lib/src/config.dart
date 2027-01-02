/// The subset of a text model's config.json the engine implements.
///
/// The engine runs one family of decoder layers: a mixer (a gated short
/// convolution or grouped-query attention with QK-norm and RoPE) and a
/// SwiGLU FFN, each behind an RMSNorm and optionally followed by another
/// (sandwich norms). [TextModelConfig.architecture] names the checkpoint
/// family whose config.json and tensor names were read.
library;

import 'dart:convert';
import 'dart:io';

enum LayerType { conv, fullAttention, slidingAttention }

/// The checkpoint families the engine reads.
enum ModelArchitecture { lfm3, qwen3, llama, qwen2 }

/// How the KV cache stores keys and values. Attention reads every cached
/// row for each token, so deep into a conversation a token reads more of
/// the cache than of the weights where every layer is attention (Qwen3,
/// Llama).
enum KvCacheFormat {
  /// float32, as the lab computes: LFM3's default, whose cache is small.
  f32,

  /// IEEE half precision, rounded to nearest even as rows are written and
  /// widened to float32 as they are read: half the memory and the bytes
  /// read. Qwen3's and Llama's default.
  f16;

  /// The default for [config]'s family.
  static KvCacheFormat defaultFor(TextModelConfig config) =>
      config.architecture != ModelArchitecture.lfm3 ? f16 : f32;
}

/// Llama 3.1 / 3.2 smooth RoPE frequency scaling (`rope_type: "llama3"`).
final class Llama3RopeScaling {
  const Llama3RopeScaling({
    required this.factor,
    required this.lowFreqFactor,
    required this.highFreqFactor,
    required this.originalMaxPositionEmbeddings,
  });

  final double factor;
  final double lowFreqFactor;
  final double highFreqFactor;
  final int originalMaxPositionEmbeddings;
}

final class RopeSpec {
  const RopeSpec(
    this.theta,
    this.partialRotaryFactor, {
    this.llama3Scaling,
    this.freqFactors,
  });

  final double theta;

  /// Fraction of head_dim whose pairs rotate; the rest get zero frequency.
  final double partialRotaryFactor;

  /// Optional Llama 3 frequency scaling applied to base inverse frequencies.
  final Llama3RopeScaling? llama3Scaling;

  /// Optional per-pair frequency divisors (`inv_freq[j] /= freqFactors[j]`),
  /// as llama.cpp stores in `rope_freqs.weight` for Llama 3.1 / 3.2 GGUFs.
  final List<double>? freqFactors;
}

/// Older name of [TextModelConfig], from when LFM3 was the only family.
typedef Lfm3Config = TextModelConfig;

final class TextModelConfig {
  TextModelConfig._({
    required this.architecture,
    required this.hiddenSize,
    required this.intermediateSize,
    required this.numHeads,
    required this.numKvHeads,
    required this.headDim,
    required this.vocabSize,
    required this.convKernel,
    required this.slidingWindow,
    required this.normEps,
    required this.layerTypes,
    required this.fullRope,
    required this.slidingRope,
    required this.sandwichNorm,
    required this.attentionOutputGate,
    required this.qkNorm,
    required this.attentionBias,
    required this.tieWordEmbeddings,
    required this.eosTokenIds,
  });

  /// Reads `config.json` in [modelDir], adding the end-of-reply tokens of
  /// `generation_config.json` when there is one (Qwen3 ends replies with
  /// either `<|im_end|>` or `<|endoftext|>`, but config.json names one).
  factory TextModelConfig.load(String modelDir) {
    final generation = File('$modelDir/generation_config.json');
    return TextModelConfig.fromJson(
      jsonDecode(File('$modelDir/config.json').readAsStringSync())
          as Map<String, Object?>,
      extraEosTokenIds: generation.existsSync()
          ? switch ((jsonDecode(generation.readAsStringSync())
                as Map)['eos_token_id']) {
              final List ids => ids.cast<int>(),
              final int id => [id],
              _ => const [],
            }
          : const [],
    );
  }

  /// Parses a standalone text configuration, including a VL text_config.
  /// [extraEosTokenIds] join config.json's own, after them.
  factory TextModelConfig.fromJson(
    Map<String, Object?> json, {
    List<int> extraEosTokenIds = const [],
  }) {
    final config = TextModelConfig._parse(json);
    final extra = [
      for (final id in extraEosTokenIds)
        if (!config.eosTokenIds.contains(id)) id,
    ];
    if (config.eosTokenIds.isEmpty && extra.isEmpty) {
      throw const FormatException(
        'config.json: no eos_token_id here or in generation_config.json',
      );
    }
    return extra.isEmpty ? config : config._withEos(extra);
  }

  TextModelConfig _withEos(List<int> extra) => TextModelConfig._(
    architecture: architecture,
    hiddenSize: hiddenSize,
    intermediateSize: intermediateSize,
    numHeads: numHeads,
    numKvHeads: numKvHeads,
    headDim: headDim,
    vocabSize: vocabSize,
    convKernel: convKernel,
    slidingWindow: slidingWindow,
    normEps: normEps,
    layerTypes: layerTypes,
    fullRope: fullRope,
    slidingRope: slidingRope,
    sandwichNorm: sandwichNorm,
    attentionOutputGate: attentionOutputGate,
    qkNorm: qkNorm,
    attentionBias: attentionBias,
    tieWordEmbeddings: tieWordEmbeddings,
    eosTokenIds: List.unmodifiable([...eosTokenIds, ...extra]),
  );

  static TextModelConfig _parse(Map<String, Object?> json) {
    T field<T>(String key) {
      final value = json[key];
      if (value is! T) {
        throw FormatException('config.json: $key is $value, expected $T');
      }
      return value;
    }

    // Fail loudly on anything this engine does not implement rather than
    // producing plausible but wrong text.
    switch (field<String>('model_type')) {
      case 'lfm3':
        break;
      case 'qwen3':
        return _qwen3(json, field);
      case 'llama':
        return _llama(json, field);
      case 'qwen2':
        return _qwen2(json, field);
      case final type:
        throw FormatException('config.json: unsupported model_type $type');
    }
    if (field<bool>('conv_bias') != false) {
      throw const FormatException(
        'config.json: only bias-free convs are supported',
      );
    }

    final rope = field<Map<String, Object?>>('rope_parameters');
    RopeSpec ropeFor(String layerType) {
      final spec = rope[layerType] as Map<String, Object?>;
      if (spec['rope_type'] != 'default') {
        throw FormatException('config.json: unsupported rope for $layerType');
      }
      return RopeSpec(
        (spec['rope_theta'] as num).toDouble(),
        ((spec['partial_rotary_factor'] ?? 1.0) as num).toDouble(),
      );
    }

    final layerTypes = [
      for (final type in field<List<Object?>>('layer_types'))
        switch (type) {
          'conv' => LayerType.conv,
          'full_attention' => LayerType.fullAttention,
          'sliding_attention' => LayerType.slidingAttention,
          _ => throw FormatException('config.json: unknown layer type $type'),
        },
    ];
    if (layerTypes.length != field<int>('num_hidden_layers')) {
      throw const FormatException('config.json: layer_types length mismatch');
    }

    final eos = json['eos_token_id'];
    return TextModelConfig._(
      architecture: ModelArchitecture.lfm3,
      hiddenSize: field<int>('hidden_size'),
      intermediateSize: field<int>('intermediate_size'),
      numHeads: field<int>('num_attention_heads'),
      numKvHeads: field<int>('num_key_value_heads'),
      headDim: field<int>('head_dim'),
      vocabSize: field<int>('vocab_size'),
      convKernel: field<int>('conv_L_cache'),
      slidingWindow: field<int>('sliding_window'),
      normEps: field<num>('norm_eps').toDouble(),
      layerTypes: layerTypes,
      fullRope: ropeFor('full_attention'),
      slidingRope: ropeFor('sliding_attention'),
      sandwichNorm: field<bool>('use_sandwich_norm'),
      attentionOutputGate: true,
      qkNorm: true,
      attentionBias: false,
      tieWordEmbeddings: field<bool>('tie_word_embeddings'),
      eosTokenIds: List.unmodifiable(_eosIds(eos)),
    );
  }

  /// Qwen3 dense: every layer full attention with QK-norm, no output gate
  /// and no sandwich norms.
  static TextModelConfig _qwen3(
    Map<String, Object?> json,
    T Function<T>(String key) field,
  ) {
    final tied = field<bool>('tie_word_embeddings');
    if (json['attention_bias'] == true ||
        json['use_sliding_window'] == true ||
        json['rope_scaling'] != null) {
      throw const FormatException(
        'config.json: attention bias, sliding windows and rope scaling are '
        'not supported',
      );
    }
    if (json['hidden_act'] case final act? when act != 'silu') {
      throw FormatException('config.json: unsupported hidden_act $act');
    }
    // Newer transformers move rope_theta into rope_parameters.
    final ropeParameters = json['rope_parameters'];
    final theta = ropeParameters is Map
        ? ropeParameters['rope_theta']
        : json['rope_theta'];
    if (ropeParameters is Map &&
        (ropeParameters['rope_type'] ?? 'default') != 'default') {
      throw const FormatException('config.json: unsupported rope_type');
    }
    if (theta is! num) {
      throw const FormatException('config.json: rope_theta is missing');
    }
    final rope = RopeSpec(theta.toDouble(), 1);
    final eos = json['eos_token_id'];
    return TextModelConfig._(
      architecture: ModelArchitecture.qwen3,
      hiddenSize: field<int>('hidden_size'),
      intermediateSize: field<int>('intermediate_size'),
      numHeads: field<int>('num_attention_heads'),
      numKvHeads: field<int>('num_key_value_heads'),
      headDim: field<int>('head_dim'),
      vocabSize: field<int>('vocab_size'),
      convKernel: 0,
      slidingWindow: 0,
      normEps: field<num>('rms_norm_eps').toDouble(),
      layerTypes: List.filled(
        field<int>('num_hidden_layers'),
        LayerType.fullAttention,
        growable: false,
      ),
      fullRope: rope,
      slidingRope: rope,
      sandwichNorm: false,
      attentionOutputGate: false,
      qkNorm: true,
      attentionBias: false,
      tieWordEmbeddings: tied,
      eosTokenIds: List.unmodifiable(_eosIds(eos)),
    );
  }

  /// Llama 3 / 3.1 / 3.2 dense: every layer ungated full attention without
  /// QK-norm or sandwich norms, optional Llama 3 RoPE frequency scaling.
  static TextModelConfig _llama(
    Map<String, Object?> json,
    T Function<T>(String key) field,
  ) {
    if (json['attention_bias'] == true || json['mlp_bias'] == true) {
      throw const FormatException(
        'config.json: attention_bias and mlp_bias are not supported',
      );
    }
    if (json['hidden_act'] case final act? when act != 'silu') {
      throw FormatException('config.json: unsupported hidden_act $act');
    }
    final hiddenSize = field<int>('hidden_size');
    final numHeads = field<int>('num_attention_heads');
    final numKvHeads = json['num_key_value_heads'] is int
        ? json['num_key_value_heads'] as int
        : numHeads;
    final int headDim;
    if (json['head_dim'] case final int hd) {
      headDim = hd;
    } else {
      if (hiddenSize % numHeads != 0) {
        throw const FormatException(
          'config.json: hidden_size is not divisible by num_attention_heads',
        );
      }
      headDim = hiddenSize ~/ numHeads;
    }
    final tied = switch (json['tie_word_embeddings']) {
      final bool b => b,
      null => false,
      final other => throw FormatException(
        'config.json: tie_word_embeddings is $other, expected bool',
      ),
    };
    final ropeParameters = json['rope_parameters'];
    final theta = ropeParameters is Map
        ? ropeParameters['rope_theta']
        : json['rope_theta'];
    if (theta is! num) {
      throw const FormatException('config.json: rope_theta is missing');
    }
    final scalingRaw = ropeParameters is Map
        ? ropeParameters
        : json['rope_scaling'];
    Llama3RopeScaling? scaling;
    List<double>? freqFactors;
    if (scalingRaw != null) {
      if (scalingRaw is! Map) {
        throw const FormatException('config.json: invalid rope_scaling');
      }
      final ropeType =
          scalingRaw['rope_type'] ?? scalingRaw['type'] ?? 'default';
      if (ropeType == 'llama3') {
        final factor = scalingRaw['factor'];
        final low = scalingRaw['low_freq_factor'];
        final high = scalingRaw['high_freq_factor'];
        final orig = scalingRaw['original_max_position_embeddings'];
        if (factor is! num ||
            low is! num ||
            high is! num ||
            orig is! int ||
            factor <= 0 ||
            high <= low ||
            orig <= 0) {
          throw const FormatException(
            'config.json: invalid llama3 rope_scaling parameters',
          );
        }
        scaling = Llama3RopeScaling(
          factor: factor.toDouble(),
          lowFreqFactor: low.toDouble(),
          highFreqFactor: high.toDouble(),
          originalMaxPositionEmbeddings: orig,
        );
      } else if (ropeType == 'freq_factors') {
        final rawFactors = scalingRaw['factors'];
        if (rawFactors is! List || rawFactors.length != headDim ~/ 2) {
          throw const FormatException(
            'config.json: invalid rope freq_factors length',
          );
        }
        final parsed = <double>[];
        for (final entry in rawFactors) {
          if (entry is! num || !entry.isFinite || entry <= 0) {
            throw const FormatException(
              'config.json: invalid rope freq_factors value',
            );
          }
          parsed.add(entry.toDouble());
        }
        freqFactors = List.unmodifiable(parsed);
      } else if (ropeType != 'default') {
        throw FormatException('config.json: unsupported rope_type $ropeType');
      }
    }
    final rope = RopeSpec(
      theta.toDouble(),
      1,
      llama3Scaling: scaling,
      freqFactors: freqFactors,
    );
    final eos = json['eos_token_id'];
    return TextModelConfig._(
      architecture: ModelArchitecture.llama,
      hiddenSize: hiddenSize,
      intermediateSize: field<int>('intermediate_size'),
      numHeads: numHeads,
      numKvHeads: numKvHeads,
      headDim: headDim,
      vocabSize: field<int>('vocab_size'),
      convKernel: 0,
      slidingWindow: 0,
      normEps: field<num>('rms_norm_eps').toDouble(),
      layerTypes: List.filled(
        field<int>('num_hidden_layers'),
        LayerType.fullAttention,
        growable: false,
      ),
      fullRope: rope,
      slidingRope: rope,
      sandwichNorm: false,
      attentionOutputGate: false,
      qkNorm: false,
      attentionBias: false,
      tieWordEmbeddings: tied,
      eosTokenIds: List.unmodifiable(_eosIds(eos)),
    );
  }

  /// Qwen2 / Qwen2.5 dense: every layer ungated full attention with Q/K/V
  /// biases, no QK-norm and no sandwich norms.
  static TextModelConfig _qwen2(
    Map<String, Object?> json,
    T Function<T>(String key) field,
  ) {
    if (json['use_sliding_window'] == true || json['rope_scaling'] != null) {
      throw const FormatException(
        'config.json: sliding windows and rope scaling are not supported',
      );
    }
    if (json['hidden_act'] case final act? when act != 'silu') {
      throw FormatException('config.json: unsupported hidden_act $act');
    }
    final hiddenSize = field<int>('hidden_size');
    final numHeads = field<int>('num_attention_heads');
    final numKvHeads = json['num_key_value_heads'] is int
        ? json['num_key_value_heads'] as int
        : numHeads;
    final int headDim;
    if (json['head_dim'] case final int hd) {
      headDim = hd;
    } else {
      if (hiddenSize % numHeads != 0) {
        throw const FormatException(
          'config.json: hidden_size is not divisible by num_attention_heads',
        );
      }
      headDim = hiddenSize ~/ numHeads;
    }
    final tied = switch (json['tie_word_embeddings']) {
      final bool b => b,
      null => false,
      final other => throw FormatException(
        'config.json: tie_word_embeddings is $other, expected bool',
      ),
    };
    final ropeParameters = json['rope_parameters'];
    final theta = ropeParameters is Map
        ? ropeParameters['rope_theta']
        : json['rope_theta'];
    if (ropeParameters is Map &&
        (ropeParameters['rope_type'] ?? 'default') != 'default') {
      throw const FormatException('config.json: unsupported rope_type');
    }
    if (theta is! num) {
      throw const FormatException('config.json: rope_theta is missing');
    }
    final rope = RopeSpec(theta.toDouble(), 1);
    final eos = json['eos_token_id'];
    return TextModelConfig._(
      architecture: ModelArchitecture.qwen2,
      hiddenSize: hiddenSize,
      intermediateSize: field<int>('intermediate_size'),
      numHeads: numHeads,
      numKvHeads: numKvHeads,
      headDim: headDim,
      vocabSize: field<int>('vocab_size'),
      convKernel: 0,
      slidingWindow: 0,
      normEps: field<num>('rms_norm_eps').toDouble(),
      layerTypes: List.filled(
        field<int>('num_hidden_layers'),
        LayerType.fullAttention,
        growable: false,
      ),
      fullRope: rope,
      slidingRope: rope,
      sandwichNorm: false,
      attentionOutputGate: false,
      qkNorm: false,
      attentionBias: true,
      tieWordEmbeddings: tied,
      eosTokenIds: List.unmodifiable(_eosIds(eos)),
    );
  }

  final ModelArchitecture architecture;
  final int hiddenSize;
  final int intermediateSize;
  final int numHeads;
  final int numKvHeads;
  final int headDim;
  final int vocabSize;
  final int convKernel;
  final int slidingWindow;
  final double normEps;
  final List<LayerType> layerTypes;
  final RopeSpec fullRope;
  final RopeSpec slidingRope;
  final bool sandwichNorm;

  /// Whether attention layers scale each head's output by
  /// sigmoid(gate_proj(x)) before o_proj.
  final bool attentionOutputGate;

  /// Whether attention layers apply per-head RMSNorm to Q and K before RoPE.
  final bool qkNorm;

  /// Whether attention layers add biases to Q, K and V projections (Qwen2.5).
  final bool attentionBias;

  /// Whether the LM head shares weights with `model.embed_tokens.weight`.
  /// When false, the LM head is stored separately under `lm_head.weight`.
  final bool tieWordEmbeddings;

  /// The tensor name holding the LM head matrix.
  String get lmHeadTensorName =>
      tieWordEmbeddings ? 'model.embed_tokens.weight' : 'lm_head.weight';

  /// Tokens that end a reply, the first being config.json's own.
  final List<int> eosTokenIds;

  /// The first of [eosTokenIds].
  int get eosTokenId => eosTokenIds.first;

  bool isEos(int token) => eosTokenIds.contains(token);

  int get numLayers => layerTypes.length;
  int get kvDim => numKvHeads * headDim;
}

/// config.json's `eos_token_id`, one id or a list. Without one the reply's
/// end comes from generation_config.json alone, which
/// [TextModelConfig.load] adds; a config that has neither is rejected
/// there.
List<int> _eosIds(Object? eos) => List.unmodifiable(switch (eos) {
  final List ids => ids.cast<int>(),
  final int id => [id],
  null => const <int>[],
  _ => throw FormatException('config.json: invalid eos_token_id $eos'),
});
