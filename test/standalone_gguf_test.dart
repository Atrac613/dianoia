// Standalone single-file GGUF import (hfDir == null): lazy GGUF metadata
// arrays, config.json and tokenizer.json synthesis, Llama rope_freqs.weight,
// and fail-loud guards.
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/gguf_fixture.dart';
import 'support/synthetic_qwen3.dart';
import 'support/synthetic_vision.dart';

/// Builds GPT-2 byte-level tokens (256 base bytes + [extra] tokens with types).
(List<String>, List<int>) _byteLevelVocab(
  List<(String, int)> extra, {
  int padTo = 272,
}) {
  final visible = [
    for (var i = 33; i <= 126; i++) i,
    for (var i = 161; i <= 172; i++) i,
    for (var i = 174; i <= 255; i++) i,
  ];
  var nextExtra = 256;
  final tokens = <String>[
    for (var byte = 0; byte < 256; byte++)
      String.fromCharCode(visible.contains(byte) ? byte : nextExtra++),
  ];
  final types = List<int>.filled(256, 1, growable: true);
  for (final (tok, tt) in extra) {
    tokens.add(tok);
    types.add(tt);
  }
  while (tokens.length < padTo) {
    tokens.add('[PAD${tokens.length}]');
    types.add(5); // UNUSED
  }
  return (tokens, types);
}

void main() {
  group('standalone GGUF import', () {
    late Directory root;
    setUpAll(() {
      root = Directory.systemTemp.createTempSync('dianoia-standalone-gguf-');
      NativeKernels.load(null, threads: 2);
    });
    tearDownAll(() => root.deleteSync(recursive: true));

    test('GgufFile lazily decodes string and int metadata arrays', () {
      final path = '${root.path}/arrays.gguf';
      writeTestGguf(path, {
        'general.architecture': 'qwen3',
        'tokenizer.ggml.tokens': ['a', 'b', '<|im_end|>'],
        'tokenizer.ggml.token_type': [1, 1, 3],
      }, const []);
      final gguf = GgufFile.open(path);
      addTearDown(gguf.close);
      expect(gguf.metadata['tokenizer.ggml.tokens'], 3);
      expect(gguf.stringArray('tokenizer.ggml.tokens'), [
        'a',
        'b',
        '<|im_end|>',
      ]);
      expect(gguf.intArray('tokenizer.ggml.token_type'), [1, 1, 3]);
      expect(gguf.stringArray('missing'), isNull);
      expect(gguf.intArray('missing'), isNull);
      expect(
        () => gguf.intArray('tokenizer.ggml.tokens'),
        throwsFormatException,
      );
      expect(
        () => gguf.stringArray('tokenizer.ggml.token_type'),
        throwsFormatException,
      );
    });

    test(
      'imports standalone Qwen3 GGUF without HF directory and matches HF import',
      () async {
        final hf = '${root.path}/qwen3-hf';
        writeSyntheticQwen3(hf);
        final (tokens, types) = _byteLevelVocab([
          ('hi', 1), // merged normal token (id 256)
          ('<|endoftext|>', 3), // id 257 (CONTROL -> special: true)
          ('<|im_start|>', 3), // id 258
          ('<|im_end|>', 3), // id 259
          ('<think>', 4), // id 260 (USER_DEFINED -> special: false)
          ('</think>', 4), // id 261
        ]);

        final st = SafetensorsFile.open('$hf/model.safetensors');
        final tensors = <(String, List<int>, GgufType, Uint8List)>[];
        try {
          const names = {
            'input_layernorm': 'attn_norm',
            'post_attention_layernorm': 'ffn_norm',
            'self_attn.q_proj': 'attn_q',
            'self_attn.k_proj': 'attn_k',
            'self_attn.v_proj': 'attn_v',
            'self_attn.o_proj': 'attn_output',
            'self_attn.q_norm': 'attn_q_norm',
            'self_attn.k_norm': 'attn_k_norm',
            'mlp.gate_proj': 'ffn_gate',
            'mlp.up_proj': 'ffn_up',
            'mlp.down_proj': 'ffn_down',
          };
          for (final MapEntry(key: name, value: info) in st.tensors.entries) {
            final vals = st.readF32(name, info.shape);
            final layer = RegExp(
              r'^model\.layers\.(\d+)\.(.+)\.weight$',
            ).firstMatch(name);
            final ggufName = switch (name) {
              'model.embed_tokens.weight' => 'token_embd.weight',
              'model.norm.weight' => 'output_norm.weight',
              _ => 'blk.${layer![1]}.${names[layer[2]]!}.weight',
            };
            tensors.add(
              info.shape.length == 1
                  ? (
                      ggufName,
                      info.shape,
                      GgufType.f32,
                      vals.buffer.asUint8List(),
                    )
                  : (ggufName, info.shape, GgufType.q8_0, quantizeQ8_0(vals)),
            );
          }
        } finally {
          st.close();
        }

        final ggufPath = '${root.path}/qwen3-standalone.gguf';
        writeTestGguf(ggufPath, {
          'general.architecture': 'qwen3',
          'qwen3.block_count': 2,
          'qwen3.embedding_length': 32,
          'qwen3.feed_forward_length': 64,
          'qwen3.attention.head_count': 4,
          'qwen3.attention.head_count_kv': 2,
          'qwen3.attention.key_length': 8,
          'qwen3.rope.freq_base': 1000000.0,
          'qwen3.attention.layer_norm_rms_epsilon': 1e-6,
          'tokenizer.ggml.model': 'gpt2',
          'tokenizer.ggml.pre': 'qwen2',
          'tokenizer.ggml.tokens': tokens,
          'tokenizer.ggml.token_type': types,
          'tokenizer.ggml.merges': ['h i'],
          'tokenizer.ggml.eos_token_id': 259,
        }, tensors);

        final standaloneDir = '${root.path}/qwen3-standalone-out';
        final diff = importGguf(ggufPath, null, standaloneDir);
        expect(diff, isEmpty);

        final cfg = TextModelConfig.load(standaloneDir);
        expect(cfg.architecture, ModelArchitecture.qwen3);
        expect(cfg.vocabSize, 272);
        expect(cfg.eosTokenIds, [259, 257]); // <|im_end|>, <|endoftext|>

        final tok = BpeTokenizer.load(standaloneDir);
        // Merge 'h i' -> 256, CONTROL special, USER_DEFINED non-special, UNUSED absent.
        expect(tok.encode('hi'), [256]);
        expect(tok.encode('<|im_start|>hi<|im_end|>'), [258, 256, 259]);
        expect(
          tok.decode([258, 260, 256, 261, 259], skipSpecialTokens: true),
          '<think>hi</think>',
        );
        expect(tok.addedTokenId('[PAD262]'), isNull);

        // Logits match importing the exact same GGUF with hfDir bit-for-bit.
        final hfOut = '${root.path}/qwen3-with-hf';
        importGguf(ggufPath, hf, hfOut);
        final mStandalone = await TextModel.load(
          standaloneDir,
          maxSeq: 64,
          weights: WeightFormat.q8,
          q8CachePath: '$standaloneDir/qwen3-q8.cache',
        );
        addTearDown(mStandalone.close);
        final mHf = await TextModel.load(
          hfOut,
          maxSeq: 64,
          weights: WeightFormat.q8,
          q8CachePath: '$hfOut/qwen3-q8.cache',
        );
        addTearDown(mHf.close);
        await mStandalone.forward([258, 256, 259], computeLogits: true);
        await mHf.forward([258, 256, 259], computeLogits: true);
        expect(mStandalone.logits, mHf.logits);

        // Opens directly through LocalModel and runs a chat turn.
        final local = await LocalModel.load(
          standaloneDir,
          backend: InferenceBackend.cpu,
          contextLength: 128,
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

    test(
      'imports standalone untied Llama 3 Q4_K_M GGUF with rope_freqs.weight',
      () async {
        const h = 256,
            f = 512,
            heads = 4,
            kvHeads = 2,
            hd = 64,
            layers = 2,
            vocab = 272;
        final shapes = <String, Object?>{
          'model.embed_tokens.weight': [vocab, h],
          'lm_head.weight': [vocab, h],
          'model.norm.weight': [h],
        };
        for (var i = 0; i < layers; i++) {
          final p = 'model.layers.$i.';
          shapes['${p}input_layernorm.weight'] = [h];
          shapes['${p}post_attention_layernorm.weight'] = [h];
          shapes['${p}self_attn.q_proj.weight'] = [heads * hd, h];
          shapes['${p}self_attn.k_proj.weight'] = [kvHeads * hd, h];
          shapes['${p}self_attn.v_proj.weight'] = [kvHeads * hd, h];
          shapes['${p}self_attn.o_proj.weight'] = [h, heads * hd];
          shapes['${p}mlp.gate_proj.weight'] = [f, h];
          shapes['${p}mlp.up_proj.weight'] = [f, h];
          shapes['${p}mlp.down_proj.weight'] = [h, f];
        }
        final stPath = '${root.path}/llama-src.safetensors';
        writeSyntheticVisionWeights(stPath, shapes, bf16: true);

        // Compute exact Llama 3.1/3.2 rope_freqs.weight = base_inv / scaled_inv.
        const theta = 500000.0;
        const llama3Scaling = Llama3RopeScaling(
          factor: 8.0,
          lowFreqFactor: 1.0,
          highFreqFactor: 4.0,
          originalMaxPositionEmbeddings: 8192,
        );
        final baseRope = Rope(const RopeSpec(theta, 1), hd);
        final scaledRope = Rope(
          const RopeSpec(theta, 1, llama3Scaling: llama3Scaling),
          hd,
        );
        final ropeFactors = Float32List(hd ~/ 2);
        for (var j = 0; j < hd ~/ 2; j++) {
          ropeFactors[j] = baseRope.invFreq[j] / scaledRope.invFreq[j];
        }

        Float32List permuteQk(Float32List v, int rows, int cols) {
          final out = Float32List(v.length);
          final half = hd ~/ 2;
          for (var head = 0; head < rows ~/ hd; head++) {
            for (var j = 0; j < half; j++) {
              out.setRange(
                (head * hd + 2 * j) * cols,
                (head * hd + 2 * j + 1) * cols,
                v,
                (head * hd + j) * cols,
              );
              out.setRange(
                (head * hd + 2 * j + 1) * cols,
                (head * hd + 2 * j + 2) * cols,
                v,
                (head * hd + half + j) * cols,
              );
            }
          }
          return out;
        }

        final st = SafetensorsFile.open(stPath);
        final tensors = <(String, List<int>, GgufType, Uint8List)>[];
        try {
          const names = {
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
          for (final MapEntry(key: name, value: info) in st.tensors.entries) {
            var vals = st.readF32(name, info.shape);
            final layer = RegExp(
              r'^model\.layers\.(\d+)\.(.+)\.weight$',
            ).firstMatch(name);
            final ggufName = switch (name) {
              'model.embed_tokens.weight' => 'token_embd.weight',
              'lm_head.weight' => 'output.weight',
              'model.norm.weight' => 'output_norm.weight',
              _ => 'blk.${layer![1]}.${names[layer[2]]!}.weight',
            };
            if (ggufName.endsWith('attn_q.weight') ||
                ggufName.endsWith('attn_k.weight')) {
              vals = permuteQk(vals, info.shape[0], info.shape[1]);
            }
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
        tensors.add((
          'rope_freqs.weight',
          [hd ~/ 2],
          GgufType.f32,
          ropeFactors.buffer.asUint8List(),
        ));

        final (tokens, types) = _byteLevelVocab([
          ('<|begin_of_text|>', 3), // 256
          ('<|end_of_text|>', 3), // 257
          ('<|start_header_id|>', 3), // 258
          ('<|end_header_id|>', 3), // 259
          ('<|eom_id|>', 3), // 260
          ('<|eot_id|>', 3), // 261
        ]);

        final ggufPath = '${root.path}/llama3-standalone.gguf';
        writeTestGguf(ggufPath, {
          'general.architecture': 'llama',
          'llama.block_count': layers,
          'llama.embedding_length': h,
          'llama.feed_forward_length': f,
          'llama.attention.head_count': heads,
          'llama.attention.head_count_kv': kvHeads,
          'llama.rope.dimension_count': hd,
          'llama.rope.freq_base': theta,
          'llama.attention.layer_norm_rms_epsilon': 1e-5,
          'tokenizer.ggml.model': 'gpt2',
          'tokenizer.ggml.pre': 'llama-bpe',
          'tokenizer.ggml.tokens': tokens,
          'tokenizer.ggml.token_type': types,
          'tokenizer.ggml.merges': const <String>[],
          'tokenizer.ggml.eos_token_id': 261,
        }, tensors);

        final outDir = '${root.path}/llama3-standalone-out';
        importGguf(ggufPath, null, outDir);

        final cfg = TextModelConfig.load(outDir);
        expect(cfg.architecture, ModelArchitecture.llama);
        expect(cfg.tieWordEmbeddings, isFalse);
        expect(cfg.eosTokenIds, [261, 260, 257]);
        // Synthesized freq_factors reproduces Llama3RopeScaling invFreq exactly.
        final importedRope = Rope(cfg.fullRope, hd);
        for (var j = 0; j < hd ~/ 2; j++) {
          expect(
            importedRope.invFreq[j],
            closeTo(
              scaledRope.invFreq[j],
              math.max(1e-7, scaledRope.invFreq[j] * 1e-6),
            ),
          );
        }

        NativeKernels.load(null, threads: 2, int8Inputs: false);
        addTearDown(() => NativeKernels.load(null, threads: 2));
        final cpu = await TextModel.load(
          outDir,
          maxSeq: 64,
          weights: WeightFormat.q4,
          q8CachePath: '$outDir/llama-q4.cache',
        );
        addTearDown(cpu.close);
        await cpu.forward([256, 258, 72, 259], computeLogits: true);
        final cpuLogits = Float32List.fromList(cpu.logits);

        if (Platform.isMacOS || Platform.isIOS) {
          final gpu = await TextModel.load(
            outDir,
            maxSeq: 64,
            weights: WeightFormat.q4,
            q8CachePath: '$outDir/llama-q4.cache',
            gpu: true,
          );
          addTearDown(gpu.close);
          await gpu.forward([256, 258, 72, 259], computeLogits: true);
          for (var i = 0; i < cpuLogits.length; i++) {
            expect(gpu.logits[i], closeTo(cpuLogits[i], 1e-3));
          }
        }
      },
    );

    test(
      'fails loudly on LFM3 missing partial_rotary_factor, attention bias, and non-gpt2 tokenizers',
      () {
        // 1. LFM3 without partial_rotary_factor requires --model.
        final lfmPath = '${root.path}/lfm3-no-partial.gguf';
        writeTestGguf(
          lfmPath,
          {
            'general.architecture': 'lfm3',
            'lfm3.block_count': 2,
            'lfm3.embedding_length': 32,
            'lfm3.feed_forward_length': 64,
            'lfm3.attention.head_count': 4,
            'lfm3.attention.key_length': 8,
            'tokenizer.ggml.eos_token_id': 1,
          },
          [
            ('token_embd.weight', [32, 32], GgufType.q8_0, Uint8List(32 * 34)),
          ],
        );
        expect(
          () => importGguf(lfmPath, null, '${root.path}/bad-lfm3'),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('partial_rotary_factor'),
            ),
          ),
        );

        // 2. Attention bias tensor rejected loudly.
        final biasPath = '${root.path}/bias.gguf';
        writeTestGguf(
          biasPath,
          {'general.architecture': 'qwen3', 'tokenizer.ggml.eos_token_id': 1},
          [
            ('token_embd.weight', [32, 32], GgufType.q8_0, Uint8List(32 * 34)),
            ('blk.0.attn_q.bias', [32], GgufType.f32, Uint8List(32 * 4)),
          ],
        );
        expect(
          () => importGguf(biasPath, null, '${root.path}/bad-bias'),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('attn_q.bias'),
            ),
          ),
        );

        // 3. Unsupported tokenizer model (e.g. WordPiece / bert) rejected loudly.
        final spPath = '${root.path}/sp.gguf';
        writeTestGguf(
          spPath,
          {
            'general.architecture': 'llama',
            'llama.block_count': 1,
            'llama.embedding_length': 32,
            'llama.feed_forward_length': 64,
            'llama.attention.head_count': 4,
            'llama.attention.layer_norm_rms_epsilon': 1e-5,
            'tokenizer.ggml.model': 'bert',
            'tokenizer.ggml.tokens': ['a'],
            'tokenizer.ggml.merges': const <String>[],
            'tokenizer.ggml.eos_token_id': 0,
          },
          [
            ('token_embd.weight', [32, 32], GgufType.q8_0, Uint8List(32 * 34)),
          ],
        );
        expect(
          () => importGguf(spPath, null, '${root.path}/bad-sp'),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('tokenizer model bert'),
            ),
          ),
        );

        // 4. Verify serialized config JSON from ggufConfigJson is valid UTF-8 JSON.
        final gguf = GgufFile.open(spPath);
        addTearDown(gguf.close);
        final encoded = jsonEncode(ggufConfigJson(gguf));
        expect(
          TextModelConfig.fromJson(
            jsonDecode(encoded) as Map<String, Object?>,
          ).architecture,
          ModelArchitecture.llama,
        );
      },
    );
  }, skip: NativeKernels.isAvailable ? false : 'requires native kernels');
}
