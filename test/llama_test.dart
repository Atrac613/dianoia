// Llama 3 / 3.1 / 3.2 support: config parsing, Llama 3 RoPE frequency scaling,
// chat template, HF import, GGUF Q/K un-permutation (Q8_0 and Q4_K_M), and
// CPU / Metal GPU parity without QK-norm.
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:dianoia/src/model_loading.dart'
    show autoPrefersCpu, defaultContextLength;
import 'package:test/test.dart';

import 'support/gguf_fixture.dart';
import 'support/synthetic_qwen3.dart';
import 'support/synthetic_tokenizer.dart';
import 'support/synthetic_vision.dart';

Map<String, Object?> _llama32Config({
  bool tieWordEmbeddings = true,
  int hiddenSize = 2048,
  int numHeads = 32,
  int numKvHeads = 8,
  int? headDim,
  Map<String, Object?>? ropeScaling = const {
    'factor': 32.0,
    'high_freq_factor': 4.0,
    'low_freq_factor': 1.0,
    'original_max_position_embeddings': 8192,
    'rope_type': 'llama3',
  },
}) => {
  'architectures': ['LlamaForCausalLM'],
  'attention_bias': false,
  'bos_token_id': 128000,
  'eos_token_id': [128001, 128008, 128009],
  'head_dim': ?headDim,
  'hidden_act': 'silu',
  'hidden_size': hiddenSize,
  'intermediate_size': 8192,
  'mlp_bias': false,
  'model_type': 'llama',
  'num_attention_heads': numHeads,
  'num_hidden_layers': 2,
  'num_key_value_heads': numKvHeads,
  'rms_norm_eps': 1e-5,
  'rope_scaling': ropeScaling,
  'rope_theta': 500000.0,
  'tie_word_embeddings': tieWordEmbeddings,
  'vocab_size': 128256,
};

void _writeSyntheticLlama(
  String dir, {
  required bool tieWordEmbeddings,
  int hiddenSize = 32,
  int vocabSize = 272,
  bool llama3RopeScaling = true,
}) {
  const heads = 4, kvHeads = 2, layers = 2;
  final headDim = hiddenSize ~/ heads;
  final hf = Directory(dir)..createSync(recursive: true);
  File('${hf.path}/config.json').writeAsStringSync(
    jsonEncode({
      'model_type': 'llama',
      'hidden_act': 'silu',
      'hidden_size': hiddenSize,
      'intermediate_size': 2 * hiddenSize,
      'num_attention_heads': heads,
      'num_key_value_heads': kvHeads,
      'num_hidden_layers': layers,
      'vocab_size': vocabSize,
      'rms_norm_eps': 1e-5,
      'rope_theta': 500000.0,
      'rope_scaling': llama3RopeScaling
          ? {
              'factor': 32.0,
              'high_freq_factor': 4.0,
              'low_freq_factor': 1.0,
              'original_max_position_embeddings': 8192,
              'rope_type': 'llama3',
            }
          : null,
      'tie_word_embeddings': tieWordEmbeddings,
      'attention_bias': false,
      'mlp_bias': false,
      'eos_token_id': [1],
    }),
  );
  final shapes = <String, Object?>{
    'model.embed_tokens.weight': [vocabSize, hiddenSize],
    'model.norm.weight': [hiddenSize],
  };
  if (!tieWordEmbeddings) {
    shapes['lm_head.weight'] = [vocabSize, hiddenSize];
  }
  for (var i = 0; i < layers; i++) {
    final p = 'model.layers.$i.';
    shapes['${p}input_layernorm.weight'] = [hiddenSize];
    shapes['${p}post_attention_layernorm.weight'] = [hiddenSize];
    shapes['${p}self_attn.q_proj.weight'] = [heads * headDim, hiddenSize];
    shapes['${p}self_attn.k_proj.weight'] = [kvHeads * headDim, hiddenSize];
    shapes['${p}self_attn.v_proj.weight'] = [kvHeads * headDim, hiddenSize];
    shapes['${p}self_attn.o_proj.weight'] = [hiddenSize, heads * headDim];
    shapes['${p}mlp.gate_proj.weight'] = [2 * hiddenSize, hiddenSize];
    shapes['${p}mlp.up_proj.weight'] = [2 * hiddenSize, hiddenSize];
    shapes['${p}mlp.down_proj.weight'] = [hiddenSize, 2 * hiddenSize];
  }
  writeSyntheticVisionWeights(
    '${hf.path}/model.safetensors',
    shapes,
    bf16: true,
  );
  writeSyntheticTokenizer(hf.path);
}

/// Permutes Hugging Face half-split Q/K rows into llama.cpp's interleaved
/// complex-pair GGUF layout (inverse of `_llamaUnpermuteRow`).
Float32List _permuteLlamaQk(
  Float32List values,
  int rows,
  int cols,
  int headDim,
) {
  final out = Float32List(values.length);
  final half = headDim ~/ 2;
  final heads = rows ~/ headDim;
  for (var h = 0; h < heads; h++) {
    for (var j = 0; j < half; j++) {
      final src0 = (h * headDim + j) * cols;
      final src1 = (h * headDim + half + j) * cols;
      final dst0 = (h * headDim + 2 * j) * cols;
      final dst1 = (h * headDim + 2 * j + 1) * cols;
      out.setRange(dst0, dst0 + cols, values, src0);
      out.setRange(dst1, dst1 + cols, values, src1);
    }
  }
  return out;
}

const _llamaGgufNames = {
  'input_layernorm': 'attn_norm',
  'post_attention_layernorm': 'ffn_norm',
  'self_attn.q_proj': 'attn_q',
  'self_attn.k_proj': 'attn_k',
  'self_attn.v_proj': 'attn_v',
  'self_attn.o_proj': 'attn_output',
  'mlp.gate_proj': 'ffn_gate',
  'mlp.up_proj': 'ffn_up',
  'mlp.down_proj': 'ffn_down',
};

void _writeSyntheticLlamaGguf(
  String hfDir,
  String path, {
  GgufType Function(String ggufName, List<int> shape)? typeFor,
}) {
  final c = TextModelConfig.load(hfDir);
  final st = SafetensorsFile.open('$hfDir/model.safetensors');
  try {
    final tensors = <(String, List<int>, GgufType, Uint8List)>[];
    for (final MapEntry(key: name, value: info) in st.tensors.entries) {
      var values = st.readF32(name, info.shape);
      final layer = RegExp(
        r'^model\.layers\.(\d+)\.(.+)\.weight$',
      ).firstMatch(name);
      final ggufName = switch (name) {
        'model.embed_tokens.weight' => 'token_embd.weight',
        'lm_head.weight' => 'output.weight',
        'model.norm.weight' => 'output_norm.weight',
        _ => 'blk.${layer![1]}.${_llamaGgufNames[layer[2]]!}.weight',
      };
      if (ggufName.endsWith('attn_q.weight') ||
          ggufName.endsWith('attn_k.weight')) {
        values = _permuteLlamaQk(
          values,
          info.shape[0],
          info.shape[1],
          c.headDim,
        );
      }
      final type =
          typeFor?.call(ggufName, info.shape) ??
          (info.shape.length == 1 ? GgufType.f32 : GgufType.q8_0);
      final payload = switch (type) {
        GgufType.f32 => values.buffer.asUint8List(),
        GgufType.f16 => encodeF16(values),
        GgufType.bf16 => encodeBf16(values),
        GgufType.q4_0 => quantizeQ4_0(values),
        GgufType.q5_0 => quantizeQ5_0(values),
        GgufType.q8_0 => quantizeQ8_0(values),
        GgufType.q4K => quantizeQ4K(values),
        GgufType.q5K => quantizeQ5K(values),
        GgufType.q6K => quantizeQ6K(values),
      };
      tensors.add((ggufName, info.shape, type, payload));
    }
    writeTestGguf(path, {
      'general.architecture': 'llama',
      'llama.block_count': c.numLayers,
      'llama.embedding_length': c.hiddenSize,
      'llama.attention.head_count': c.numHeads,
      'llama.attention.head_count_kv': c.numKvHeads,
      'llama.rope.dimension_count': c.headDim,
      'llama.rope.freq_base': c.fullRope.theta,
      'llama.attention.layer_norm_rms_epsilon': c.normEps,
    }, tensors);
  } finally {
    st.close();
  }
}

void main() {
  group('Llama config', () {
    test(
      'parses Llama 3.2 tied config with inferred head_dim and rope_scaling',
      () {
        final c = TextModelConfig.fromJson(_llama32Config());
        expect(c.architecture, ModelArchitecture.llama);
        expect(c.headDim, 64); // inferred from 2048 / 32
        expect(c.qkNorm, isFalse);
        expect(c.sandwichNorm, isFalse);
        expect(c.attentionOutputGate, isFalse);
        expect(c.tieWordEmbeddings, isTrue);
        expect(c.lmHeadTensorName, 'model.embed_tokens.weight');
        expect(c.fullRope.theta, 500000.0);
        expect(c.fullRope.llama3Scaling, isNotNull);
        expect(c.fullRope.llama3Scaling!.factor, 32.0);
        expect(c.eosTokenIds, [128001, 128008, 128009]);
        expect(KvCacheFormat.defaultFor(c), KvCacheFormat.f16);
        expect(defaultContextLength(c), 4096);
        expect(defaultContextLength(c, halfCache: false), 2048);
        expect(autoPrefersCpu(c, android: true), isFalse);
      },
    );

    test(
      'defaults tie_word_embeddings to false and accepts null rope_scaling',
      () {
        final json = _llama32Config(ropeScaling: null)
          ..remove('tie_word_embeddings');
        final c = TextModelConfig.fromJson(json);
        expect(c.tieWordEmbeddings, isFalse);
        expect(c.lmHeadTensorName, 'lm_head.weight');
        expect(c.fullRope.llama3Scaling, isNull);
      },
    );

    for (final (key, value) in [
      ('attention_bias', true),
      ('mlp_bias', true),
      ('hidden_act', 'gelu'),
      ('rope_scaling', {'rope_type': 'yarn', 'factor': 4.0}),
    ]) {
      test('rejects $key: $value', () {
        final json = _llama32Config()..[key] = value;
        expect(
          () => TextModelConfig.fromJson(json),
          throwsA(isA<FormatException>()),
        );
      });
    }
  });

  group('Llama 3 RoPE frequency scaling', () {
    test(
      'matches Hugging Face _compute_llama3_parameters across all bands',
      () {
        const hd = 128;
        const theta = 500000.0;
        const scaling = Llama3RopeScaling(
          factor: 8.0,
          lowFreqFactor: 1.0,
          highFreqFactor: 4.0,
          originalMaxPositionEmbeddings: 8192,
        );
        final base = Rope(const RopeSpec(theta, 1), hd);
        final scaled = Rope(
          const RopeSpec(theta, 1, llama3Scaling: scaling),
          hd,
        );
        const lowWavelen = 8192 / 1.0;
        const highWavelen = 8192 / 4.0;
        var highBand = 0, smoothBand = 0, lowBand = 0;
        for (var j = 0; j < hd ~/ 2; j++) {
          final orig = base.invFreq[j];
          final wavelen = 2 * math.pi / orig;
          if (wavelen < highWavelen) {
            highBand++;
            expect(scaled.invFreq[j], orig);
          } else if (wavelen > lowWavelen) {
            lowBand++;
            expect(scaled.invFreq[j], closeTo(orig / 8.0, orig * 1e-6));
          } else {
            smoothBand++;
            final smooth = (8192 / wavelen - 1.0) / (4.0 - 1.0);
            final expected = (1 - smooth) * orig / 8.0 + smooth * orig;
            expect(scaled.invFreq[j], closeTo(expected, expected * 1e-6));
          }
        }
        expect(highBand, greaterThan(0));
        expect(smoothBand, greaterThan(0));
        expect(lowBand, greaterThan(0));
      },
    );
  });

  group('Llama3ChatFormat', () {
    test('renders system, multi-turn, tools and generation prompt', () {
      const format = Llama3ChatFormat();
      expect(
        format.render(const [], addGenerationPrompt: false),
        '<|begin_of_text|>',
      );
      final prompt = format.render([
        {'role': 'system', 'content': 'Be brief.'},
        {'role': 'user', 'content': 'Hi'},
        {'role': 'assistant', 'content': 'Hello!'},
        {'role': 'user', 'content': '2+2?'},
      ]);
      expect(
        prompt,
        '<|begin_of_text|>'
        '<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>'
        '<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>'
        '<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|>'
        '<|start_header_id|>user<|end_header_id|>\n\n2+2?<|eot_id|>'
        '<|start_header_id|>assistant<|end_header_id|>\n\n',
      );

      final withTools = format.render(
        [
          {'role': 'user', 'content': 'Weather?'},
          {
            'role': 'assistant',
            'content': '',
            'tool_calls': [
              {
                'function': {
                  'name': 'weather',
                  'arguments': {'city': 'Tokyo'},
                },
              },
            ],
          },
          {'role': 'tool', 'content': '{"temp": 22}'},
        ],
        tools: [
          {
            'type': 'function',
            'function': {'name': 'weather'},
          },
        ],
      );
      expect(withTools, contains('<|start_header_id|>system<|end_header_id|>'));
      expect(
        withTools,
        contains(
          '<|start_header_id|>ipython<|end_header_id|>\n\n{"temp": 22}<|eot_id|>',
        ),
      );
      expect(
        withTools,
        contains('{"name": "weather", "parameters": {"city": "Tokyo"}}'),
      );
    });

    test('parses plain replies and JSON tool calls', () {
      const format = Llama3ChatFormat();
      final plain = format.parseReply('42<|eot_id|>trailing');
      expect(plain.reasoning, isNull);
      expect(plain.content, '42');
      expect(plain.toolCalls, isEmpty);

      final call = format.parseReply(
        '<|python_tag|>{"name": "calc", "parameters": {"x": 3, "op": "sq"}}<|eom_id|>',
      );
      expect(call.content, isEmpty);
      expect(call.toolCalls, hasLength(1));
      expect(call.toolCalls.first.name, 'calc');
      expect(call.toolCalls.first.arguments, {'x': '3', 'op': 'sq'});
    });
  });

  group('llamaTensorName', () {
    test('maps Llama tensors and rejects q_norm/k_norm', () {
      expect(
        llamaTensorName('model.embed_tokens.weight'),
        'model.embed_tokens.weight',
      );
      expect(llamaTensorName('lm_head.weight'), 'lm_head.weight');
      expect(
        llamaTensorName('model.norm.weight'),
        'model.embedding_norm.weight',
      );
      expect(
        llamaTensorName('model.layers.0.self_attn.q_proj.weight'),
        'model.layers.0.self_attn.q_proj.weight',
      );
      expect(
        llamaTensorName('model.layers.0.mlp.gate_proj.weight'),
        'model.layers.0.feed_forward.w1.weight',
      );
      expect(
        () => llamaTensorName('model.layers.0.self_attn.q_norm.weight'),
        throwsFormatException,
      );
    });
  });

  group('Llama execution and GGUF import', () {
    late Directory root;
    setUpAll(() {
      root = Directory.systemTemp.createTempSync('dianoia-llama-');
      NativeKernels.load(null, threads: 2);
    });
    tearDownAll(() => root.deleteSync(recursive: true));

    test(
      'untied Llama HF bundle matches F32, sharded workers, CPU and GPU',
      () async {
        final hf = '${root.path}/hf-untied';
        _writeSyntheticLlama(hf, tieWordEmbeddings: false);
        final imported = '${root.path}/imported-untied';
        importHfCheckpoint(hf, imported);

        final f32 = await TextModel.load(
          imported,
          maxSeq: 32,
          kvCache: KvCacheFormat.f32,
        );
        addTearDown(f32.close);
        await f32.forward([2, 3, 4], computeLogits: true);
        final refLogits = Float32List.fromList(f32.logits);

        final sharded = await TextModel.load(imported, maxSeq: 32, workers: 2);
        addTearDown(sharded.close);
        await sharded.forward([2, 3, 4], computeLogits: true);
        for (var i = 0; i < refLogits.length; i++) {
          expect(sharded.logits[i], closeTo(refLogits[i], 1e-5));
        }

        final bundle = '${root.path}/hf-q4-bundle';
        await buildTextBundle(
          hf,
          bundle,
          stagingDir: '${root.path}/hf-stage',
          weights: WeightFormat.q4,
        );
        expect(File('$bundle/llama-q4.cache').existsSync(), isTrue);

        NativeKernels.load(null, threads: 2, int8Inputs: false);
        addTearDown(() => NativeKernels.load(null, threads: 2));
        final cpu = await TextModel.load(
          bundle,
          maxSeq: 32,
          weights: WeightFormat.q4,
          q8CachePath: '$bundle/llama-q4.cache',
        );
        addTearDown(cpu.close);
        await cpu.forward([2, 3, 4], computeLogits: true);
        final cpuLogits = Float32List.fromList(cpu.logits);

        if (Platform.isMacOS || Platform.isIOS) {
          final gpu = await TextModel.load(
            bundle,
            maxSeq: 32,
            weights: WeightFormat.q4,
            q8CachePath: '$bundle/llama-q4.cache',
            gpu: true,
          );
          addTearDown(gpu.close);
          await gpu.forward([2, 3, 4], computeLogits: true);
          for (var i = 0; i < cpuLogits.length; i++) {
            expect(gpu.logits[i], closeTo(cpuLogits[i], 1e-3));
          }
        }
      },
    );

    test('imports Llama Q8_0 GGUF un-permuting Q/K rows losslessly', () async {
      final hf = '${root.path}/gguf-q8-hf';
      _writeSyntheticLlama(hf, tieWordEmbeddings: true);
      final ggufPath = '${root.path}/llama-q8.gguf';
      _writeSyntheticLlamaGguf(hf, ggufPath);

      final bundle = '${root.path}/gguf-q8-bundle';
      final lines = importGguf(ggufPath, hf, bundle);
      // 11 tensor families (3 norms + 7 layer matrices + embed; no q_norm/k_norm).
      expect(lines, hasLength(11));
      for (final line in lines) {
        final [diff, family] = line.trim().split(RegExp(r'\s+'));
        // If Q/K un-permutation were wrong, q_proj / k_proj would be ~1.4.
        expect(
          double.parse(diff),
          family.contains('norm') ? 0 : lessThan(0.02),
          reason: family,
        );
      }

      // Verify Q8_0 bundle opens with LocalModel and runs a chat turn.
      final local = await LocalModel.load(
        bundle,
        backend: InferenceBackend.cpu,
        contextLength: 256,
        threads: 2,
      );
      addTearDown(local.close);
      final turn = await local.chat(maxNewTokens: 2).send({
        'role': 'user',
        'content': 'hi',
      });
      expect(turn.generatedTokens, greaterThan(0));
    });

    test('imports untied Llama Q4_K_M GGUF and matches CPU and GPU', () async {
      final hf = '${root.path}/gguf-q4km-hf';
      _writeSyntheticLlama(hf, tieWordEmbeddings: false, hiddenSize: 256);
      final ggufPath = '${root.path}/llama-q4km.gguf';
      _writeSyntheticLlamaGguf(
        hf,
        ggufPath,
        typeFor: (name, shape) {
          if (shape.length == 1) return GgufType.f32;
          if (name == 'output.weight' || name.endsWith('attn_v.weight')) {
            return GgufType.q6K;
          }
          return GgufType.q4K;
        },
      );

      final bundle = '${root.path}/gguf-q4km-bundle';
      final lines = importGguf(ggufPath, hf, bundle);
      expect(lines, hasLength(12)); // 11 families + lm_head.weight
      for (final line in lines) {
        final [diff, family] = line.trim().split(RegExp(r'\s+'));
        final rel = double.parse(diff);
        if (family.contains('norm')) {
          expect(rel, 0, reason: family);
        } else if (family.contains('v_proj') || family == 'lm_head.weight') {
          expect(rel, lessThan(0.03), reason: family);
        } else {
          expect(rel, lessThan(0.15), reason: family);
        }
      }

      final cache = Q8Cache.open(
        '$bundle/llama-q4.cache',
        Q8Cache.keyFor(bundle, weights: 'q4'),
      )!;
      addTearDown(cache.close);
      expect(
        cache.offsets('model.layers.0.self_attn.q_proj', 256, 256)?.format,
        'q4',
      );
      expect(
        cache.offsets('model.layers.0.self_attn.v_proj', 128, 256)?.format,
        'q8',
      );
      expect(cache.offsets('lm_head.weight', 272, 256)?.format, 'q8');

      NativeKernels.load(null, threads: 2, int8Inputs: false);
      addTearDown(() => NativeKernels.load(null, threads: 2));
      final cpu = await TextModel.load(
        bundle,
        maxSeq: 64,
        weights: WeightFormat.q4,
        q8CachePath: '$bundle/llama-q4.cache',
      );
      addTearDown(cpu.close);
      await cpu.forward([2, 3, 4], computeLogits: true);
      final cpuLogits = Float32List.fromList(cpu.logits);

      if (Platform.isMacOS || Platform.isIOS) {
        final gpu = await TextModel.load(
          bundle,
          maxSeq: 64,
          weights: WeightFormat.q4,
          q8CachePath: '$bundle/llama-q4.cache',
          gpu: true,
        );
        addTearDown(gpu.close);
        await gpu.forward([2, 3, 4], computeLogits: true);
        for (var i = 0; i < cpuLogits.length; i++) {
          expect(gpu.logits[i], closeTo(cpuLogits[i], 1e-3));
        }
      }
    });
  }, skip: NativeKernels.isAvailable ? false : 'requires native kernels');
}
