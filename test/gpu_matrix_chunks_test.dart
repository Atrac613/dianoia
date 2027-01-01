import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/gpu_host.dart';
import 'support/synthetic_tokenizer.dart';
import 'support/synthetic_vision.dart';

/// Metal's SIMD-group matrix kernels for chunks of tokens, against the
/// reference kernels they replaced (GpuForward.setMatrixChunks).
void main() {
  final hasMatrices =
      NativeKernels.isAvailable &&
      gpuStarts &&
      GpuForward.setMatrixChunks(true);

  group(
    'matrix chunks',
    () {
      late GpuLinear gpu;
      final random = math.Random(11);
      Float32List values(int count) => Float32List.fromList([
        for (var i = 0; i < count; i++) random.nextDouble() * 2 - 1,
      ]);
      CachedMatrix quantize(String format, int rows, int cols) {
        final w = values(rows * cols);
        final matrix = format == 'q4'
            ? NativeQ4Matrix.quantize(w, rows, cols)
            : NativeQ8Matrix.quantize(w, rows, cols);
        addTearDown(matrix.free);
        return matrix;
      }

      Float32List apply(Float32List xs, int rows, int n) {
        final ys = Float32List(n * rows);
        gpu.apply('m', xs, ys, n);
        return ys;
      }

      setUpAll(() {
        NativeKernels.load(null, threads: 4);
        gpu = GpuLinear.start()!;
      });
      tearDown(() => GpuForward.setMatrixChunks(true));
      tearDownAll(() => gpu.dispose());

      // Token counts for each shape of tile, whole and cut short, by row
      // counts that fill their last tile and that do not.
      for (final format in ['q4', 'q8']) {
        for (final (rows, cols) in [(128, 96), (75, 160), (9, 32)]) {
          test('agree with the reference: $format $rows x $cols', () {
            gpu.upload('m', quantize(format, rows, cols));
            for (final n in [2, 3, 7, 8, 16, 17, 31, 64, 65, 100, 128]) {
              final xs = values(n * cols);
              GpuForward.setMatrixChunks(false);
              final expected = apply(xs, rows, n);
              GpuForward.setMatrixChunks(true);
              final actual = apply(xs, rows, n);
              // The sum of |w x| is at most cols, each term rounding by
              // 2^-24 of it at worst.
              final tolerance = cols * cols * math.pow(2, -24);
              for (var i = 0; i < actual.length; i++) {
                expect(
                  actual[i],
                  closeTo(expected[i], tolerance),
                  reason: 'n=$n, token ${i ~/ rows}, row ${i % rows}',
                );
              }
            }
          });
        }

        // From three tokens on; one or two go through other kernels.
        test("a token's products do not depend on its chunk: $format", () {
          const rows = 75, cols = 160, total = 130;
          gpu.upload('m', quantize(format, rows, cols));
          final xs = values(total * cols);
          final whole = apply(xs, rows, total);
          for (final (start, n) in [
            (0, 3),
            (3, 8),
            (5, 13),
            (40, 16),
            (1, 17),
            (90, 40),
            (7, 64),
            (64, 66),
          ]) {
            final part = apply(
              Float32List.sublistView(xs, start * cols, (start + n) * cols),
              rows,
              n,
            );
            expect(
              part.buffer.asUint32List(),
              whole.buffer.asUint32List().sublist(
                start * rows,
                (start + n) * rows,
              ),
              reason: 'tokens $start to ${start + n}',
            );
          }
        });

        // tool/lab_parity.sh relies on this.
        test('the reference equals one token at a time: $format', () {
          const rows = 64, cols = 96, n = 20;
          gpu.upload('m', quantize(format, rows, cols));
          final xs = values(n * cols);
          expect(GpuForward.setMatrixChunks(false), isFalse);
          final chunk = apply(xs, rows, n);
          for (var t = 0; t < n; t++) {
            final one = apply(
              Float32List.sublistView(xs, t * cols, (t + 1) * cols),
              rows,
              1,
            );
            expect(
              one.buffer.asUint32List(),
              chunk.buffer.asUint32List().sublist(t * rows, (t + 1) * rows),
              reason: 'token $t',
            );
          }
        });
      }

      for (final (label, kvCache, gated, window) in [
        ('causal f16 ungated', KvCacheFormat.f16, false, 0),
        ('causal f32 gated sliding window', KvCacheFormat.f32, true, 24),
      ]) {
        test('tiled causal attention matches reference: $label', () async {
          final dir = Directory.systemTemp.createTempSync(
            'dianoia_causal_tiles_',
          );
          addTearDown(() => dir.deleteSync(recursive: true));
          const h = 256, f = 256, heads = 2, kvHeads = 1, hd = 128, vocab = 64;
          File('${dir.path}/config.json').writeAsStringSync(
            jsonEncode(
              gated
                  ? {
                      'model_type': 'lfm3',
                      'bos_token_id': 1,
                      'eos_token_id': 2,
                      'pad_token_id': 0,
                      'hidden_size': h,
                      'intermediate_size': f,
                      'num_hidden_layers': 1,
                      'num_attention_heads': heads,
                      'num_key_value_heads': kvHeads,
                      'head_dim': hd,
                      'vocab_size': vocab,
                      'norm_eps': 1e-5,
                      'conv_L_cache': 3,
                      'conv_bias': false,
                      'max_position_embeddings': 256,
                      'sliding_window': window > 0 ? window : 256,
                      'use_sandwich_norm': true,
                      'tie_word_embeddings': true,
                      'layer_types': [
                        window > 0 ? 'sliding_attention' : 'full_attention',
                      ],
                      'rope_parameters': {
                        'full_attention': {
                          'partial_rotary_factor': 1.0,
                          'rope_theta': 1000000.0,
                          'rope_type': 'default',
                        },
                        'sliding_attention': {
                          'rope_theta': 10000.0,
                          'rope_type': 'default',
                        },
                      },
                    }
                  : {
                      'model_type': 'qwen3',
                      'hidden_act': 'silu',
                      'hidden_size': h,
                      'intermediate_size': f,
                      'num_attention_heads': heads,
                      'num_key_value_heads': kvHeads,
                      'head_dim': hd,
                      'num_hidden_layers': 1,
                      'vocab_size': vocab,
                      'rms_norm_eps': 1e-6,
                      'rope_theta': 1000000,
                      'rope_scaling': null,
                      'tie_word_embeddings': true,
                      'attention_bias': false,
                      'use_sliding_window': false,
                      'eos_token_id': 1,
                    },
            ),
          );
          writeSyntheticTokenizer(dir.path);
          final shapes = <String, Object?>{
            'model.embed_tokens.weight': [vocab, h],
            'model.embedding_norm.weight': [h],
            'model.layers.0.operator_norm.weight': [h],
            'model.layers.0.ffn_norm.weight': [h],
            'model.layers.0.self_attn.q_proj.weight': [heads * hd, h],
            'model.layers.0.self_attn.k_proj.weight': [kvHeads * hd, h],
            'model.layers.0.self_attn.v_proj.weight': [kvHeads * hd, h],
            'model.layers.0.self_attn.o_proj.weight': [h, heads * hd],
            'model.layers.0.self_attn.q_norm.weight': [hd],
            'model.layers.0.self_attn.k_norm.weight': [hd],
            if (gated) 'model.layers.0.self_attn.gate_proj.weight': [heads, h],
            if (gated) 'model.layers.0.post_operator_norm.weight': [h],
            'model.layers.0.feed_forward.w1.weight': [f, h],
            'model.layers.0.feed_forward.w3.weight': [f, h],
            'model.layers.0.feed_forward.w2.weight': [h, f],
            if (gated) 'model.layers.0.post_ffn_norm.weight': [h],
          };
          writeSyntheticVisionWeights(
            '${dir.path}/model.safetensors',
            shapes,
            bf16: true,
          );
          final cachePath = '${dir.path}/lfm3-q8.cache';
          final cpu = await TextModel.load(
            dir.path,
            maxSeq: 128,
            weights: WeightFormat.q8,
            q8CachePath: cachePath,
          );
          await cpu.close();

          final model = await TextModel.load(
            dir.path,
            maxSeq: 128,
            maxChunk: 64,
            weights: WeightFormat.q8,
            q8CachePath: cachePath,
            gpu: true,
            kvCache: kvCache,
          );
          addTearDown(model.close);

          // Exercise n=16, 17, 33, 40 across causal and sliding-window tiles.
          const chunks = [16, 17, 33, 40];
          Future<Float32List> run(bool tiled) async {
            GpuForward.setMatrixChunks(tiled);
            await model.reset();
            var pos = 0;
            for (final len in chunks) {
              final ids = [for (var i = 0; i < len; i++) (pos + i) % vocab];
              pos += len;
              await model.forward(ids, computeLogits: pos == 106);
            }
            return Float32List.fromList(model.logits);
          }

          final ref = await run(false);
          final tiled1 = await run(true);
          final tiled2 = await run(true);
          expect(
            Uint32List.sublistView(tiled2),
            orderedEquals(Uint32List.sublistView(tiled1)),
          );
          var sumSq = 0.0, refSq = 0.0;
          for (var i = 0; i < ref.length; i++) {
            expect(tiled1[i].isFinite, isTrue);
            final d = tiled1[i] - ref[i];
            sumSq += d * d;
            refSq += ref[i] * ref[i];
          }
          expect(math.sqrt(sumSq / refSq), lessThan(1e-4));
        });
      }
    },
    skip: !NativeKernels.isAvailable
        ? 'requires native kernels'
        : !hostHasGpu
        ? noGpuSkip
        : !gpuStarts
        ? gpuDoesNotStartSkip
        : hasMatrices
        ? false
        : 'this GPU has no SIMD-group matrices',
  );
}
