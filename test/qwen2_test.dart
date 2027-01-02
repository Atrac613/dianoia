// Qwen2 / Qwen2.5 support: config parsing, Qwen2ChatFormat, Q5_0 decoding,
// Q/K/V projection biases on CPU (single & sharded) and Metal GPU (_steer),
// HF import, and standalone single-file Q4_K_M/Q5_0 GGUF import.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:dianoia/src/model_loading.dart' show defaultContextLength;
import 'package:test/test.dart';

import 'support/gguf_fixture.dart';
import 'support/synthetic_qwen3.dart';
import 'support/synthetic_tokenizer.dart';
import 'support/synthetic_vision.dart';

Map<String, Object?> _qwen25Config({bool tieWordEmbeddings = true}) => {
  'architectures': ['Qwen2ForCausalLM'],
  'bos_token_id': 151643,
  'eos_token_id': 151645,
  'hidden_act': 'silu',
  'hidden_size': 1536,
  'intermediate_size': 8960,
  'model_type': 'qwen2',
  'num_attention_heads': 12,
  'num_hidden_layers': 2,
  'num_key_value_heads': 2,
  'rms_norm_eps': 1e-6,
  'rope_theta': 1000000.0,
  'sliding_window': 32768,
  'tie_word_embeddings': tieWordEmbeddings,
  'use_sliding_window': false,
  'vocab_size': 151936,
};

void _writeSyntheticQwen2(
  String dir, {
  required bool tieWordEmbeddings,
  int hiddenSize = 32,
  int vocabSize = 272,
}) {
  const heads = 4, kvHeads = 2, layers = 2;
  final headDim = hiddenSize ~/ heads;
  final hf = Directory(dir)..createSync(recursive: true);
  File('${hf.path}/config.json').writeAsStringSync(
    jsonEncode({
      'model_type': 'qwen2',
      'hidden_act': 'silu',
      'hidden_size': hiddenSize,
      'intermediate_size': 2 * hiddenSize,
      'num_attention_heads': heads,
      'num_key_value_heads': kvHeads,
      'num_hidden_layers': layers,
      'vocab_size': vocabSize,
      'rms_norm_eps': 1e-6,
      'rope_theta': 1000000.0,
      'use_sliding_window': false,
      'tie_word_embeddings': tieWordEmbeddings,
      'eos_token_id': [259, 257],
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
    shapes['${p}self_attn.q_proj.bias'] = [heads * headDim];
    shapes['${p}self_attn.k_proj.bias'] = [kvHeads * headDim];
    shapes['${p}self_attn.v_proj.bias'] = [kvHeads * headDim];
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

(List<String>, List<int>) _qwen2Vocab() {
  final visible = [
    for (var i = 33; i <= 126; i++) i,
    for (var i = 161; i <= 172; i++) i,
    for (var i = 174; i <= 255; i++) i,
  ];
  var extra = 256;
  final tokens = <String>[
    for (var byte = 0; byte < 256; byte++)
      String.fromCharCode(visible.contains(byte) ? byte : extra++),
  ];
  final types = List<int>.filled(256, 1, growable: true);
  for (final (tok, tt) in const [
    ('hi', 1), // 256
    ('<|endoftext|>', 3), // 257
    ('<|im_start|>', 3), // 258
    ('<|im_end|>', 3), // 259
  ]) {
    tokens.add(tok);
    types.add(tt);
  }
  while (tokens.length < 272) {
    tokens.add('[PAD${tokens.length}]');
    types.add(5);
  }
  return (tokens, types);
}

void main() {
  test('dequantizeQ5_0 matches ggml block_q5_0 bit layout', () {
    final data = Uint8List(2 * 22);
    final view = ByteData.sublistView(data);
    // Block 1 at byte 22: d = 0.5 (0x3800), arbitrary 32-bit qh mask and nibbles.
    const base = 22;
    view.setUint16(base, 0x3800, Endian.little);
    const qh = 0xA5C35A3C;
    view.setUint32(base + 2, qh, Endian.little);
    for (var j = 0; j < 16; j++) {
      data[base + 6 + j] = ((j * 3 + 1) & 0x0f) | (((j * 5 + 2) & 0x0f) << 4);
    }
    final out = Float32List(36);
    dequantizeQ5_0(data, 1, 1, out, 4);
    for (var j = 0; j < 16; j++) {
      final byte = data[base + 6 + j];
      final x0 = ((byte & 0x0f) | (((qh >> j) & 1) << 4)) - 16;
      final x1 = ((byte >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16;
      expect(out[4 + j], closeTo(0.5 * x0, 1e-6));
      expect(out[4 + j + 16], closeTo(0.5 * x1, 1e-6));
    }
  });

  group('Qwen2 config', () {
    test(
      'parses Qwen2.5 tied and untied configs with QKV bias and no QK-norm',
      () {
        final tied = TextModelConfig.fromJson(_qwen25Config());
        expect(tied.architecture, ModelArchitecture.qwen2);
        expect(tied.headDim, 128); // inferred from 1536 / 12
        expect(tied.attentionBias, isTrue);
        expect(tied.qkNorm, isFalse);
        expect(tied.sandwichNorm, isFalse);
        expect(tied.attentionOutputGate, isFalse);
        expect(tied.tieWordEmbeddings, isTrue);
        expect(KvCacheFormat.defaultFor(tied), KvCacheFormat.f16);
        expect(defaultContextLength(tied), 4096);

        final untied = TextModelConfig.fromJson(
          _qwen25Config(tieWordEmbeddings: false),
        );
        expect(untied.tieWordEmbeddings, isFalse);
        expect(untied.lmHeadTensorName, 'lm_head.weight');
      },
    );

    for (final (key, value) in [
      ('use_sliding_window', true),
      ('rope_scaling', {'rope_type': 'yarn', 'factor': 4.0}),
      ('hidden_act', 'gelu'),
    ]) {
      test('rejects $key: $value', () {
        final json = _qwen25Config()..[key] = value;
        expect(
          () => TextModelConfig.fromJson(json),
          throwsA(isA<FormatException>()),
        );
      });
    }
  });

  group('Qwen2ChatFormat', () {
    test('renders ChatML with default system, tools and no think block', () {
      const format = Qwen2ChatFormat();
      final prefix = format.render(const [], addGenerationPrompt: false);
      final prompt = format.render([
        {'role': 'user', 'content': 'Hi'},
      ]);
      expect(prompt.startsWith(prefix), isTrue);
      expect(
        prompt,
        '<|im_start|>system\n$qwen2DefaultSystem<|im_end|>\n'
        '<|im_start|>user\nHi<|im_end|>\n'
        '<|im_start|>assistant\n',
      );
      expect(prompt, isNot(contains('<think>')));

      final reply = format.parseReply(
        '<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 2}}\n'
        '</tool_call><|im_end|>',
      );
      expect(reply.reasoning, isNull);
      expect(reply.content, isEmpty);
      expect(reply.toolCalls, hasLength(1));
      expect(reply.toolCalls.first.name, 'add');
      expect(reply.toolCalls.first.arguments, {'a': '1', 'b': '2'});
    });
  });

  group('qwen2TensorName', () {
    test('maps QKV biases and rejects o_proj.bias and q_norm', () {
      expect(
        qwen2TensorName('model.layers.0.self_attn.q_proj.bias'),
        'model.layers.0.self_attn.q_proj.bias',
      );
      expect(
        qwen2TensorName('model.layers.0.self_attn.k_proj.bias'),
        'model.layers.0.self_attn.k_proj.bias',
      );
      expect(
        qwen2TensorName('model.layers.0.self_attn.v_proj.bias'),
        'model.layers.0.self_attn.v_proj.bias',
      );
      expect(
        () => qwen2TensorName('model.layers.0.self_attn.o_proj.bias'),
        throwsFormatException,
      );
      expect(
        () => qwen2TensorName('model.layers.0.self_attn.q_norm.weight'),
        throwsFormatException,
      );
    });
  });

  group('Qwen2.5 execution and GGUF import', () {
    late Directory root;
    setUpAll(() {
      root = Directory.systemTemp.createTempSync('dianoia-qwen2-');
      NativeKernels.load(null, threads: 2);
    });
    tearDownAll(() => root.deleteSync(recursive: true));

    test(
      'untied Qwen2.5 applies QKV biases consistently across F32, sharded workers, CPU and GPU',
      () async {
        final hf = '${root.path}/hf-qwen2';
        _writeSyntheticQwen2(hf, tieWordEmbeddings: false);
        final imported = '${root.path}/imported-qwen2';
        importHfCheckpoint(hf, imported);

        final f32 = await TextModel.load(
          imported,
          maxSeq: 32,
          kvCache: KvCacheFormat.f32,
        );
        addTearDown(f32.close);
        await f32.forward([2, 3, 4], computeLogits: true);
        final refLogits = Float32List.fromList(f32.logits);

        // Multi-worker sharding slices q/k/v biases across isolates.
        final sharded = await TextModel.load(imported, maxSeq: 32, workers: 2);
        addTearDown(sharded.close);
        await sharded.forward([2, 3, 4], computeLogits: true);
        for (var i = 0; i < refLogits.length; i++) {
          expect(sharded.logits[i], closeTo(refLogits[i], 1e-5));
        }

        // Packed Q4 bundle runs QKV biases on CPU and Metal GPU (_steer mode 0).
        final bundle = '${root.path}/qwen2-q4-bundle';
        await buildTextBundle(
          hf,
          bundle,
          stagingDir: '${root.path}/qwen2-stage',
          weights: WeightFormat.q4,
        );
        expect(File('$bundle/qwen2-q4.cache').existsSync(), isTrue);

        NativeKernels.load(null, threads: 2, int8Inputs: false);
        addTearDown(() => NativeKernels.load(null, threads: 2));
        final cpu = await TextModel.load(
          bundle,
          maxSeq: 32,
          weights: WeightFormat.q4,
          q8CachePath: '$bundle/qwen2-q4.cache',
        );
        addTearDown(cpu.close);
        await cpu.forward([2, 3, 4], computeLogits: true);
        final cpuLogits = Float32List.fromList(cpu.logits);

        if (Platform.isMacOS || Platform.isIOS) {
          final gpu = await TextModel.load(
            bundle,
            maxSeq: 32,
            weights: WeightFormat.q4,
            q8CachePath: '$bundle/qwen2-q4.cache',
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

    test(
      'imports standalone Qwen2.5 Q4_K_M + Q5_0 GGUF without HF directory and matches CPU and GPU',
      () async {
        final hf = '${root.path}/gguf-qwen2-hf';
        _writeSyntheticQwen2(hf, tieWordEmbeddings: false, hiddenSize: 256);

        const names = {
          'input_layernorm.weight': 'attn_norm.weight',
          'post_attention_layernorm.weight': 'ffn_norm.weight',
          'self_attn.q_proj.weight': 'attn_q.weight',
          'self_attn.k_proj.weight': 'attn_k.weight',
          'self_attn.v_proj.weight': 'attn_v.weight',
          'self_attn.o_proj.weight': 'attn_output.weight',
          'self_attn.q_proj.bias': 'attn_q.bias',
          'self_attn.k_proj.bias': 'attn_k.bias',
          'self_attn.v_proj.bias': 'attn_v.bias',
          'mlp.gate_proj.weight': 'ffn_gate.weight',
          'mlp.up_proj.weight': 'ffn_up.weight',
          'mlp.down_proj.weight': 'ffn_down.weight',
        };
        final st = SafetensorsFile.open('$hf/model.safetensors');
        final tensors = <(String, List<int>, GgufType, Uint8List)>[];
        try {
          for (final MapEntry(key: name, value: info) in st.tensors.entries) {
            final vals = st.readF32(name, info.shape);
            final layer = RegExp(
              r'^model\.layers\.(\d+)\.(.+)$',
            ).firstMatch(name);
            final ggufName = switch (name) {
              'model.embed_tokens.weight' => 'token_embd.weight',
              'lm_head.weight' => 'output.weight',
              'model.norm.weight' => 'output_norm.weight',
              _ => 'blk.${layer![1]}.${names[layer[2]]!}',
            };
            if (info.shape.length == 1) {
              tensors.add((
                ggufName,
                info.shape,
                GgufType.f32,
                vals.buffer.asUint8List(),
              ));
            } else if (ggufName == 'output.weight' ||
                ggufName.endsWith('attn_v.weight')) {
              tensors.add((
                ggufName,
                info.shape,
                GgufType.q6K,
                quantizeQ6K(vals),
              ));
            } else if (ggufName == 'blk.0.attn_k.weight') {
              tensors.add((
                ggufName,
                info.shape,
                GgufType.q5_0,
                quantizeQ5_0(vals),
              ));
            } else {
              tensors.add((
                ggufName,
                info.shape,
                GgufType.q4K,
                quantizeQ4K(vals),
              ));
            }
          }
        } finally {
          st.close();
        }

        final (tokens, types) = _qwen2Vocab();
        final ggufPath = '${root.path}/qwen25-q4km.gguf';
        writeTestGguf(ggufPath, {
          'general.architecture': 'qwen2',
          'qwen2.block_count': 2,
          'qwen2.embedding_length': 256,
          'qwen2.feed_forward_length': 512,
          'qwen2.attention.head_count': 4,
          'qwen2.attention.head_count_kv': 2,
          'qwen2.rope.freq_base': 1000000.0,
          'qwen2.attention.layer_norm_rms_epsilon': 1e-6,
          'tokenizer.ggml.model': 'gpt2',
          'tokenizer.ggml.pre': 'qwen2',
          'tokenizer.ggml.tokens': tokens,
          'tokenizer.ggml.token_type': types,
          'tokenizer.ggml.merges': ['h i'],
          'tokenizer.ggml.eos_token_id': 259,
        }, tensors);

        // Standalone single-file import (hfDir == null).
        final outDir = '${root.path}/qwen25-standalone';
        importGguf(ggufPath, null, outDir);

        final cfg = TextModelConfig.load(outDir);
        expect(cfg.architecture, ModelArchitecture.qwen2);
        expect(cfg.attentionBias, isTrue);
        expect(cfg.tieWordEmbeddings, isFalse);
        expect(cfg.eosTokenIds, [259, 257]);

        final cache = Q8Cache.open(
          '$outDir/qwen2-q4.cache',
          Q8Cache.keyFor(outDir, weights: 'q4'),
        )!;
        addTearDown(cache.close);
        expect(
          cache.offsets('model.layers.0.self_attn.q_proj', 256, 256)?.format,
          'q4',
        );
        expect(
          cache.offsets('model.layers.0.self_attn.k_proj', 128, 256)?.format,
          'q8',
        ); // Q5_0 preserved as Q8
        expect(
          cache.offsets('model.layers.0.self_attn.v_proj', 128, 256)?.format,
          'q8',
        ); // Q6_K preserved as Q8
        expect(cache.offsets('lm_head.weight', 272, 256)?.format, 'q8');

        NativeKernels.load(null, threads: 2, int8Inputs: false);
        addTearDown(() => NativeKernels.load(null, threads: 2));
        final cpu = await TextModel.load(
          outDir,
          maxSeq: 64,
          weights: WeightFormat.q4,
          q8CachePath: '$outDir/qwen2-q4.cache',
        );
        addTearDown(cpu.close);
        await cpu.forward([258, 256, 259], computeLogits: true);
        final cpuLogits = Float32List.fromList(cpu.logits);

        if (Platform.isMacOS || Platform.isIOS) {
          final gpu = await TextModel.load(
            outDir,
            maxSeq: 64,
            weights: WeightFormat.q4,
            q8CachePath: '$outDir/qwen2-q4.cache',
            gpu: true,
          );
          addTearDown(gpu.close);
          await gpu.forward([258, 256, 259], computeLogits: true);
          for (var i = 0; i < cpuLogits.length; i++) {
            expect(gpu.logits[i], closeTo(cpuLogits[i], 1e-3));
          }
        }

        NativeKernels.load(null, threads: 2);
        final local = await LocalModel.load(
          outDir,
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
      },
    );
  }, skip: NativeKernels.isAvailable ? false : 'requires native kernels');
}
