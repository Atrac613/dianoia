import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/gguf_fixture.dart';
import 'support/gpu_host.dart';

Uint8List _f32Bytes(List<double> values) =>
    Float32List.fromList(values).buffer.asUint8List();

Uint8List _q8Bytes(int rows, int cols, int seed) {
  final values = Float32List(rows * cols);
  for (var i = 0; i < values.length; i++) {
    values[i] = math.sin(seed + i * 0.13) * 0.15;
  }
  final q = NativeQ8Matrix.quantize(values, rows, cols);
  try {
    final blocks = rows * (cols ~/ 32);
    final out = Uint8List(blocks * 34);
    final scales = Float32List.sublistView(q.scaleBytes);
    final halves = Uint16List(blocks);
    nativeF32ToF16(scales, 0, halves, 0, blocks);
    final qs = q.qsBytes;
    for (var b = 0; b < blocks; b++) {
      final h = halves[b];
      out[b * 34] = h & 0xff;
      out[b * 34 + 1] = (h >> 8) & 0xff;
      out.setRange(b * 34 + 2, b * 34 + 34, qs, b * 32);
    }
    return out;
  } finally {
    q.free();
  }
}

Uint8List _q4Bytes(int rows, int cols, int seed) {
  final values = Float32List(rows * cols);
  for (var i = 0; i < values.length; i++) {
    values[i] = math.cos(seed + i * 0.17) * 0.15;
  }
  final q = NativeQ4Matrix.quantize(values, rows, cols);
  try {
    final blocks = rows * (cols ~/ 32);
    final out = Uint8List(blocks * 18);
    final halves = Uint16List.sublistView(q.scaleBytes);
    final qs = q.qsBytes;
    for (var b = 0; b < blocks; b++) {
      final h = halves[b];
      out[b * 18] = h & 0xff;
      out[b * 18 + 1] = (h >> 8) & 0xff;
      out.setRange(b * 18 + 2, b * 18 + 18, qs, b * 16);
    }
    return out;
  } finally {
    q.free();
  }
}

/// Builds a synthetic SentencePiece vocabulary with special tokens, `\n`,
/// `'  '`, all 256 byte fallback tokens `<0x00>`..`<0xFF>`, and common pieces.
({List<String> tokens, List<double> scores, List<int> types})
_syntheticSpmVocab() {
  final tokens = <String>[
    '<pad>',
    '<eos>',
    '<bos>',
    '<unk>',
    '<start_of_turn>',
    '<end_of_turn>',
    '\n',
    '  ',
  ];
  final scores = <double>[
    -1000.0,
    -1000.0,
    -1000.0,
    -1000.0,
    -1000.0,
    -1000.0,
    -1000.0,
    -1000.0,
  ];
  final types = <int>[3, 3, 3, 3, 3, 3, 4, 4];
  for (var b = 0; b < 256; b++) {
    final hex = b.toRadixString(16).toUpperCase().padLeft(2, '0');
    tokens.add('<0x$hex>');
    scores.add(0.0);
    types.add(6);
  }
  // Single ASCII printable characters + '▁'.
  for (var cp = 33; cp <= 126; cp++) {
    tokens.add(String.fromCharCode(cp));
    scores.add(-500.0 - cp);
    types.add(1);
  }
  tokens.add('\u2581');
  scores.add(-400.0);
  types.add(1);

  // Merged subwords with distinct SentencePiece scores (higher merges first).
  const pieces = [
    ('He', -10.0),
    ('ll', -12.0),
    ('Hell', -8.0),
    ('Hello', -5.0),
    ('\u2581w', -15.0),
    ('\u2581wo', -14.0),
    ('\u2581wor', -13.0),
    ('\u2581worl', -11.0),
    ('\u2581world', -6.0),
    ('us', -20.0),
    ('use', -19.0),
    ('user', -7.0),
    ('mo', -22.0),
    ('mod', -21.0),
    ('mode', -18.0),
    ('model', -9.0),
    ('\u2581Hi', -4.0),
    ('ab', -30.0),
    ('bc', -30.0), // tie with 'ab': leftmost index wins
  ];
  for (final (piece, score) in pieces) {
    tokens.add(piece);
    scores.add(score);
    types.add(1);
  }
  return (tokens: tokens, scores: scores, types: types);
}

void main() {
  group('TextModelConfig (Gemma 3)', () {
    Map<String, Object?> baseConfig() => {
      'model_type': 'gemma3_text',
      'hidden_activation': 'gelu_pytorch_tanh',
      'hidden_size': 1152,
      'intermediate_size': 6912,
      'num_hidden_layers': 12,
      'num_attention_heads': 4,
      'num_key_value_heads': 1,
      'head_dim': 256,
      'vocab_size': 262144,
      'sliding_window': 512,
      'sliding_window_pattern': 6,
      'rms_norm_eps': 1e-6,
      'rope_theta': 1000000.0,
      'rope_local_base_freq': 10000.0,
      'tie_word_embeddings': true,
      'eos_token_id': [1, 106],
    };

    test('parses 5:1 sliding/full pattern, dual RoPE, GeGLU, and scale', () {
      final c = TextModelConfig.fromJson(baseConfig());
      expect(c.architecture, ModelArchitecture.gemma3);
      expect(c.sandwichNorm, isTrue);
      expect(c.qkNorm, isTrue);
      expect(c.attentionOutputGate, isFalse);
      expect(c.attentionBias, isFalse);
      expect(c.useGeglu, isTrue);
      expect(c.embeddingScale, closeTo(math.sqrt(1152), 1e-12));
      expect(c.fullRope.theta, 1000000.0);
      expect(c.slidingRope.theta, 10000.0);
      expect(c.slidingWindow, 512);
      expect(KvCacheFormat.defaultFor(c), KvCacheFormat.f16);
      expect(c.eosTokenIds, [1, 106]);
      expect(c.layerTypes.length, 12);
      for (var i = 0; i < 12; i++) {
        expect(
          c.layerTypes[i],
          (i == 5 || i == 11)
              ? LayerType.fullAttention
              : LayerType.slidingAttention,
        );
      }
    });

    test('accepts multimodal gemma3 wrapper with text_config', () {
      final c = TextModelConfig.fromJson({
        'model_type': 'gemma3',
        'text_config': baseConfig(),
      });
      expect(c.architecture, ModelArchitecture.gemma3);
      expect(c.hiddenSize, 1152);
    });

    test('rejects unsupported activation, rope_scaling, or attn scalar', () {
      expect(
        () => TextModelConfig.fromJson({...baseConfig(), 'hidden_act': 'silu'}),
        throwsFormatException,
      );
      expect(
        () => TextModelConfig.fromJson({
          ...baseConfig(),
          'rope_scaling': {'rope_type': 'linear', 'factor': 8.0},
        }),
        throwsFormatException,
      );
      expect(
        () => TextModelConfig.fromJson({
          ...baseConfig(),
          'query_pre_attn_scalar': 168,
        }),
        throwsFormatException,
      );
    });
  });

  group('gemma3TensorName', () {
    test('maps every Gemma 3 layer tensor to engine names', () {
      expect(
        gemma3TensorName('model.norm.weight'),
        'model.embedding_norm.weight',
      );
      expect(
        gemma3TensorName('model.layers.0.input_layernorm.weight'),
        'model.layers.0.operator_norm.weight',
      );
      expect(
        gemma3TensorName('model.layers.0.post_attention_layernorm.weight'),
        'model.layers.0.post_operator_norm.weight',
      );
      expect(
        gemma3TensorName('model.layers.0.pre_feedforward_layernorm.weight'),
        'model.layers.0.ffn_norm.weight',
      );
      expect(
        gemma3TensorName('model.layers.0.post_feedforward_layernorm.weight'),
        'model.layers.0.post_ffn_norm.weight',
      );
      expect(
        gemma3TensorName('model.layers.3.mlp.gate_proj.weight'),
        'model.layers.3.feed_forward.w1.weight',
      );
      expect(
        gemma3TensorName('model.layers.3.self_attn.q_norm.weight'),
        'model.layers.3.self_attn.q_norm.weight',
      );
      expect(
        () => gemma3TensorName('model.layers.0.unknown.weight'),
        throwsFormatException,
      );
    });
  });

  group('SentencePiece BPE tokenizer', () {
    late Directory temp;
    late BpeTokenizer tokenizer;

    setUp(() {
      temp = Directory.systemTemp.createTempSync('dianoia-spm-');
      final spm = _syntheticSpmVocab();
      final vocab = <String, int>{};
      final added = <Map<String, Object?>>[];
      for (var i = 0; i < spm.tokens.length; i++) {
        if (spm.types[i] == 3) {
          added.add({'id': i, 'content': spm.tokens[i], 'special': true});
        } else if (spm.types[i] == 4) {
          added.add({'id': i, 'content': spm.tokens[i], 'special': false});
        } else {
          vocab[spm.tokens[i]] = i;
        }
      }
      File('${temp.path}/tokenizer.json').writeAsStringSync(
        jsonEncode({
          'version': '1.0',
          'added_tokens': added,
          'model': {
            'type': 'SentencePiece',
            'byte_fallback': true,
            'add_space_prefix': false,
            'vocab': vocab,
            'scores': spm.scores,
          },
        }),
      );
      tokenizer = BpeTokenizer.load(temp.path);
    });

    tearDown(() => temp.deleteSync(recursive: true));

    test(
      'merges by score, breaks ties left-to-right, and round-trips UTF-8 bytes',
      () {
        final prompt =
            '<bos><start_of_turn>user\nHello world!  日本語🌍<end_of_turn>\n'
            '<start_of_turn>model\n';
        final ids = tokenizer.encode(prompt);
        expect(ids.first, 2); // <bos>
        expect(ids[1], 4); // <start_of_turn>
        expect(ids.contains(6), isTrue); // '\n' user-defined
        expect(ids.contains(7), isTrue); // '  ' user-defined
        expect(tokenizer.decode(ids), prompt);
        expect(
          tokenizer.decode(ids, skipSpecialTokens: true),
          'user\nHello world!  日本語🌍\nmodel\n',
        );

        // Tie breaking on equal score ('ab' vs 'bc' in 'abc'): leftmost ('ab') wins.
        final abc = tokenizer.encode('abc');
        expect(abc.length, 2);
        expect(tokenizer.decode([abc[0]]), 'ab');
        expect(tokenizer.decode([abc[1]]), 'c');

        // addedTokenIn flags special tokens but ignores user-defined whitespace.
        expect(tokenizer.addedTokenIn('Hello\n  world'), isNull);
        expect(tokenizer.addedTokenIn('stop <end_of_turn>'), '<end_of_turn>');
      },
    );
  });

  group('Gemma3ChatFormat', () {
    const format = Gemma3ChatFormat();

    test(
      'renders system prefix on first user turn and model assistant turns',
      () {
        final rendered = format.render([
          {'role': 'system', 'content': 'Answer briefly.'},
          {'role': 'user', 'content': 'Hi'},
          {'role': 'assistant', 'content': 'Hello!'},
          {'role': 'user', 'content': 'Bye'},
        ]);
        expect(
          rendered,
          '<bos><start_of_turn>user\nAnswer briefly.\n\nHi<end_of_turn>\n'
          '<start_of_turn>model\nHello!<end_of_turn>\n'
          '<start_of_turn>user\nBye<end_of_turn>\n'
          '<start_of_turn>model\n',
        );
      },
    );

    test('parses fenced and bare JSON tool calls cleanly', () {
      final fenced = format.parseReply(
        'Checking.\n```tool_call\n{"name":"weather","arguments":{"city":"Kyoto"}}\n```',
      );
      expect(fenced.content, 'Checking.');
      expect(fenced.toolCalls, hasLength(1));
      expect(fenced.toolCalls.first.name, 'weather');
      expect(fenced.toolCalls.first.arguments, {'city': 'Kyoto'});

      final plain = format.parseReply('Tokyo is the capital of Japan.');
      expect(plain.toolCalls, isEmpty);
      expect(plain.content, 'Tokyo is the capital of Japan.');
    });
  });

  group('Standalone Gemma 3 GGUF import and CPU/GPU parity', () {
    late Directory temp;
    late String outDir;

    setUp(() {
      temp = Directory.systemTemp.createTempSync('dianoia-gemma3-');
      if (!NativeKernels.isAvailable) return;
      NativeKernels.load(null, threads: 2);

      final spm = _syntheticSpmVocab();
      const h = 64, f = 128, heads = 2, kvHeads = 1, hd = 32, layers = 6;
      final vocabSize = spm.tokens.length;
      final ggufPath = '${temp.path}/gemma3-synth.gguf';

      final tensors = <(String, List<int>, GgufType, Uint8List)>[
        (
          'token_embd.weight',
          [vocabSize, h],
          GgufType.q8_0,
          _q8Bytes(vocabSize, h, 1),
        ),
        (
          'output_norm.weight',
          [h],
          GgufType.f32,
          _f32Bytes([for (var j = 0; j < h; j++) 1.0 + j * 0.01]),
        ),
      ];
      for (var i = 0; i < layers; i++) {
        final g = 'blk.$i.';
        final norm = _f32Bytes([
          for (var j = 0; j < h; j++) 1.0 + ((i + j) % 5) * 0.05,
        ]);
        final qkNorm = _f32Bytes([
          for (var j = 0; j < hd; j++) 1.0 + ((i + j) % 3) * 0.1,
        ]);
        tensors.addAll([
          ('${g}attn_norm.weight', [h], GgufType.f32, norm),
          ('${g}post_attention_norm.weight', [h], GgufType.f32, norm),
          ('${g}ffn_norm.weight', [h], GgufType.f32, norm),
          ('${g}post_ffw_norm.weight', [h], GgufType.f32, norm),
          ('${g}attn_q_norm.weight', [hd], GgufType.f32, qkNorm),
          ('${g}attn_k_norm.weight', [hd], GgufType.f32, qkNorm),
          (
            '${g}attn_q.weight',
            [heads * hd, h],
            GgufType.q8_0,
            _q8Bytes(heads * hd, h, 10 + i * 7),
          ),
          (
            '${g}attn_k.weight',
            [kvHeads * hd, h],
            GgufType.q8_0,
            _q8Bytes(kvHeads * hd, h, 11 + i * 7),
          ),
          (
            '${g}attn_v.weight',
            [kvHeads * hd, h],
            GgufType.q8_0,
            _q8Bytes(kvHeads * hd, h, 12 + i * 7),
          ),
          (
            '${g}attn_output.weight',
            [h, heads * hd],
            GgufType.q4_0,
            _q4Bytes(h, heads * hd, 13 + i * 7),
          ),
          (
            '${g}ffn_gate.weight',
            [f, h],
            GgufType.q4_0,
            _q4Bytes(f, h, 14 + i * 7),
          ),
          (
            '${g}ffn_up.weight',
            [f, h],
            GgufType.q4_0,
            _q4Bytes(f, h, 15 + i * 7),
          ),
          (
            '${g}ffn_down.weight',
            [h, f],
            GgufType.q8_0,
            _q8Bytes(h, f, 16 + i * 7),
          ),
        ]);
      }

      writeTestGguf(ggufPath, {
        'general.architecture': 'gemma3',
        'gemma3.embedding_length': h,
        'gemma3.feed_forward_length': f,
        'gemma3.block_count': layers,
        'gemma3.attention.head_count': heads,
        'gemma3.attention.head_count_kv': kvHeads,
        'gemma3.attention.key_length': hd,
        'gemma3.attention.sliding_window': 4,
        'gemma3.attention.layer_norm_rms_epsilon': 1e-6,
        'gemma3.rope.freq_base': 1000000.0,
        'tokenizer.ggml.model': 'llama',
        'tokenizer.ggml.tokens': spm.tokens,
        'tokenizer.ggml.scores': spm.scores,
        'tokenizer.ggml.token_type': spm.types,
        'tokenizer.ggml.bos_token_id': 2,
        'tokenizer.ggml.eos_token_id': 1,
        'tokenizer.ggml.add_space_prefix': false,
      }, tensors);

      outDir = '${temp.path}/out';
      final report = importGguf(ggufPath, null, outDir);
      expect(report, isEmpty);
      expect(File('$outDir/gemma3-q4.cache').existsSync(), isTrue);
    });

    tearDown(() => temp.deleteSync(recursive: true));

    test('imports standalone GGUF and runs CPU chat via LocalModel', () async {
      final model = await LocalModel.load(
        outDir,
        backend: InferenceBackend.cpu,
        contextLength: 64,
        threads: 2,
      );
      try {
        expect(model.backend, InferenceBackend.cpu);
        final chat = model.chat(maxNewTokens: 4);
        final turn = await chat.send({
          'role': 'user',
          'content': 'Hello world',
        });
        expect(turn.generatedTokens, greaterThan(0));
      } finally {
        await model.close();
      }
    });

    test(
      'GPU forward matches CPU logits across sliding/full attention and GeGLU with zero leaks',
      () async {
        NativeKernels.load(null, threads: 2, int8Inputs: false);
        addTearDown(() => NativeKernels.load(null, threads: 2));
        final liveBefore = GpuForward.liveBuffers;
        final cpu = await TextModel.load(
          outDir,
          maxSeq: 64,
          weights: WeightFormat.q4,
          q8CachePath: '$outDir/gemma3-q4.cache',
          kvCache: KvCacheFormat.f32,
        );
        final gpu = await TextModel.load(
          outDir,
          maxSeq: 64,
          weights: WeightFormat.q4,
          q8CachePath: '$outDir/gemma3-q4.cache',
          kvCache: KvCacheFormat.f32,
          gpu: true,
        );
        try {
          expect(gpu.gpu, isNotNull);
          final tokenizer = BpeTokenizer.load(outDir);
          final prompt = tokenizer.encode(
            '<bos><start_of_turn>user\nHello world!<end_of_turn>\n'
            '<start_of_turn>model\n',
          );
          await cpu.forward(prompt);
          await gpu.forward(prompt);
          var num = 0.0, den = 0.0;
          for (var i = 0; i < cpu.logits.length; i++) {
            final d = gpu.logits[i] - cpu.logits[i];
            num += d * d;
            den += cpu.logits[i] * cpu.logits[i];
          }
          expect(math.sqrt(num / den), lessThan(1e-3));

          int argmax(Float32List logits) {
            var best = 0;
            for (var i = 1; i < logits.length; i++) {
              if (logits[i] > logits[best]) best = i;
            }
            return best;
          }

          // Decode past the sliding window (window = 4) to exercise both
          // sliding and full attention layers on GPU.
          for (var step = 0; step < 3; step++) {
            final next = argmax(cpu.logits);
            expect(argmax(gpu.logits), next, reason: 'step $step');
            await cpu.step(next);
            await gpu.step(next);
          }
        } finally {
          await gpu.close();
          await cpu.close();
        }
        expect(GpuForward.liveBuffers, liveBefore);
      },
      skip: gpuStarts ? false : gpuDoesNotStartSkip,
    );
  }, skip: NativeKernels.isAvailable ? false : 'native kernels unavailable');
}
