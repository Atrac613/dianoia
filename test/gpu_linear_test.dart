import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/gpu_host.dart';

void main() {
  group(
    'GpuLinear',
    () {
      late GpuLinear gpu;
      final random = math.Random(5);
      Float32List values(int count) => Float32List.fromList([
        for (var i = 0; i < count; i++) random.nextDouble() * 2 - 1,
      ]);

      setUpAll(() {
        NativeKernels.load(null, threads: 4);
        gpu = GpuLinear.start()!;
      });
      tearDownAll(() => gpu.dispose());

      // Row and token counts that do not divide into the GEMM's tiles.
      for (final (format, rows, cols, n) in [
        ('q4', 64, 64, 1),
        ('q4', 70, 96, 13),
        ('q8', 36, 64, 9),
        ('q8', 128, 128, 40),
      ]) {
        test('matches the CPU kernels: $format $rows x $cols, n=$n', () {
          final w = values(rows * cols);
          final matrix = format == 'q4'
              ? NativeQ4Matrix.quantize(w, rows, cols)
              : NativeQ8Matrix.quantize(w, rows, cols);
          addTearDown(matrix.free);
          gpu.upload('m', matrix);
          final xs = values(n * cols);
          final cpu = Float32List(n * rows), onGpu = Float32List(n * rows);
          matrix.apply(xs, cpu, n, int8Inputs: false);
          gpu.apply('m', xs, onGpu, n);
          for (var i = 0; i < cpu.length; i++) {
            expect(onGpu[i], closeTo(cpu[i], 1e-4 + 1e-5 * cpu[i].abs()));
          }
        });
      }

      test('grows its buffers and keeps earlier matrices', () {
        final small = NativeQ4Matrix.quantize(values(32 * 32), 32, 32);
        final large = NativeQ4Matrix.quantize(values(64 * 256), 64, 256);
        addTearDown(small.free);
        addTearDown(large.free);
        gpu
          ..upload('small', small)
          ..upload('large', large);
        for (final (name, m, n) in [
          ('small', small, 3),
          ('large', large, 50),
          ('small', small, 7),
        ]) {
          final xs = values(n * m.cols);
          final cpu = Float32List(n * m.rows), onGpu = Float32List(n * m.rows);
          m.apply(xs, cpu, n, int8Inputs: false);
          gpu.apply(name, xs, onGpu, n);
          for (var i = 0; i < cpu.length; i++) {
            expect(onGpu[i], closeTo(cpu[i], 1e-4 + 1e-5 * cpu[i].abs()));
          }
        }
      });

      test('grouped products match individual dispatches bit for bit', () {
        final live = GpuForward.liveBuffers;
        final group = GpuLinear.start()!;
        addTearDown(group.dispose);
        final q = NativeQ8Matrix.quantize(values(64 * 64), 64, 64);
        final k = NativeQ4Matrix.quantize(values(32 * 64), 32, 64);
        final v = NativeQ8Matrix.quantize(values(32 * 64), 32, 64);
        addTearDown(q.free);
        addTearDown(k.free);
        addTearDown(v.free);
        group
          ..upload('q', q)
          ..upload('k', k)
          ..upload('v', v);
        for (final n in [1, 41, 9]) {
          final xs = values(n * 64);
          final names = ['q', 'k', 'v'];
          final expected = [
            Float32List(n * 64),
            Float32List(n * 32),
            Float32List(n * 32),
          ];
          for (var i = 0; i < names.length; i++) {
            group.apply(names[i], xs, expected[i], n);
          }
          final actual = group.tryApplyGroup(names, xs, n)!;
          expect(actual.length, 3);
          for (var i = 0; i < names.length; i++) {
            expect(
              Uint32List.sublistView(actual[i]),
              orderedEquals(Uint32List.sublistView(expected[i])),
            );
          }
          final pair = group.tryApplyGroup(['k', 'v'], xs, n)!;
          nativeVisionSilu(pair[0], pair[1]);
          nativeVisionSilu(expected[1], expected[2]);
          expect(pair[0], orderedEquals(expected[1]));
          expect(pair[1], orderedEquals(expected[2]));
          expect(GpuForward.liveBuffers, live + 7);
        }
        group.dispose();
        expect(GpuForward.liveBuffers, live);
        expect(
          () => group.tryApplyGroup(['k', 'v'], values(64), 1),
          throwsStateError,
        );
      });

      test('copies a borrowed input before growing the output', () {
        final group = GpuLinear.start()!;
        addTearDown(group.dispose);
        final a = NativeQ8Matrix.quantize(values(32 * 64), 32, 64);
        final b = NativeQ8Matrix.quantize(values(128 * 32), 128, 32);
        addTearDown(a.free);
        addTearDown(b.free);
        group
          ..upload('a', a)
          ..upload('b', b);
        final xs = values(3 * 64);
        expect(group.tryApplyGroup(['a', 'missing'], xs, 3), isNull);
        expect(
          () => group.tryApplyGroup(['a', 'b'], xs, 3),
          throwsArgumentError,
        );
        expect(
          () => group.tryApplyGroup(['a', 'a'], xs, 4),
          throwsArgumentError,
        );
        expect(() => group.tryApplyGroup(['a'], xs, 3), throwsArgumentError);
        final pair = group.tryApplyGroup(['a', 'a'], xs, 3)!;
        final copy = Float32List.fromList(pair.first);
        final actual = Float32List(3 * 128), expected = Float32List(3 * 128);
        group.apply('b', pair.first, actual, 3);
        group.apply('b', copy, expected, 3);
        expect(actual, orderedEquals(expected));
      });

      test('borrowed products feed residuals without extra GPU buffers', () {
        final live = GpuForward.liveBuffers;
        final other = GpuLinear.start()!;
        addTearDown(other.dispose);
        final m = NativeQ8Matrix.quantize(values(64 * 64), 64, 64);
        addTearDown(m.free);
        other.upload('m', m);
        for (final n in [1, 41, 9]) {
          final xs = values(n * 64);
          final copy = Float32List(xs.length);
          other.apply('m', xs, copy, n);
          final view = other.applyView('m', xs, n);
          final residual = values(xs.length);
          final expected = Float32List.fromList(residual);
          for (var i = 0; i < expected.length; i++) {
            expected[i] += copy[i];
          }
          nativeVisionAdd(residual, view);
          expect(
            Uint32List.sublistView(residual),
            orderedEquals(Uint32List.sublistView(expected)),
          );
          final next = Float32List.fromList(other.applyView('m', view, n));
          expect(next, orderedEquals(other.applyView('m', copy, n)));
          expect(GpuForward.liveBuffers, live + 3);
        }
        expect(
          () => other.applyView('missing', values(64), 1),
          throwsArgumentError,
        );
        expect(() => other.applyView('m', values(63), 1), throwsArgumentError);
        other.dispose();
        expect(GpuForward.liveBuffers, live);
        expect(() => other.applyView('m', values(64), 1), throwsStateError);
      });

      test('rejects unknown matrices and short lists', () {
        final m = NativeQ4Matrix.quantize(values(32 * 32), 32, 32);
        addTearDown(m.free);
        gpu.upload('m', m);
        expect(
          () => gpu.apply('missing', Float32List(32), Float32List(32), 1),
          throwsArgumentError,
        );
        expect(
          () => gpu.apply('m', Float32List(32), Float32List(32), 2),
          throwsArgumentError,
        );
      });

      test(
        'vision attention runs QKV, norm, RoPE, attention and out on GPU',
        () {
          final live = GpuForward.liveBuffers;
          final layer = GpuLinear.start()!;
          addTearDown(layer.dispose);
          for (final (format, n, heads, kvHeads, d) in [
            ('q8', 1, 2, 1, 16),
            ('q8', 9, 4, 2, 16),
            ('q4', 41, 8, 4, 32),
            ('q8', 64, 16, 8, 64),
          ]) {
            final h = heads * d, kv = kvHeads * d;
            NativeMatrix make(int rows, int cols) {
              final w = values(rows * cols);
              return format == 'q4'
                  ? NativeQ4Matrix.quantize(w, rows, cols)
                  : NativeQ8Matrix.quantize(w, rows, cols);
            }

            final mq = make(h, h), mk = make(kv, h), mv = make(kv, h);
            final mo = make(h, h);
            addTearDown(() {
              mq.free();
              mk.free();
              mv.free();
              mo.free();
            });
            final qNorm = values(d), kNorm = values(d);
            layer
              ..upload('q', mq)
              ..upload('k', mk)
              ..upload('v', mv)
              ..upload('o', mo)
              ..uploadVector('qn', qNorm)
              ..uploadVector('kn', kNorm);

            final xs = values(n * h);
            final rope = Float32List(n * d);
            for (var t = 0; t < n; t++) {
              for (var j = 0; j < d ~/ 2; j++) {
                final angle = (t + 1) * (j + 1) * 0.03;
                rope[t * d + j] = math.cos(angle);
                rope[t * d + d ~/ 2 + j] = math.sin(angle);
              }
            }
            const eps = 1e-5;

            final qCpu = Float32List(n * h);
            final kCpu = Float32List(n * kv);
            final vCpu = Float32List(n * kv);
            mq.apply(xs, qCpu, n, int8Inputs: false);
            mk.apply(xs, kCpu, n, int8Inputs: false);
            mv.apply(xs, vCpu, n, int8Inputs: false);
            final qNormed = nativeVisionRmsNorm(qCpu, qNorm, eps);
            final kNormed = nativeVisionRmsNorm(kCpu, kNorm, eps);
            nativeVisionRope(qNormed, rope, d);
            nativeVisionRope(kNormed, rope, d);
            final attnCpu = Float32List(n * h);
            nativeFullAttention(
              qNormed,
              kNormed,
              vCpu,
              attnCpu,
              n: n,
              heads: heads,
              kvHeads: kvHeads,
              headDim: d,
              scale: 1 / math.sqrt(d),
            );
            final expected = Float32List(n * h);
            mo.apply(attnCpu, expected, n, int8Inputs: false);

            final actual = layer.tryVisionAttention(
              q: 'q',
              k: 'k',
              v: 'v',
              out: 'o',
              qNorm: 'qn',
              kNorm: 'kn',
              xs: xs,
              rope: rope,
              n: n,
              heads: heads,
              kvHeads: kvHeads,
              headDim: d,
              eps: eps,
            )!;
            expect(actual.length, expected.length);
            for (var i = 0; i < expected.length; i++) {
              expect(
                actual[i],
                closeTo(expected[i], 2e-3 + 2e-3 * expected[i].abs()),
                reason: '$format n=$n heads=$heads/$kvHeads d=$d index $i',
              );
            }
          }
          layer.dispose();
          expect(GpuForward.liveBuffers, live);
        },
      );

      test('vision attention tiles past threadgroup memory', () {
        final live = GpuForward.liveBuffers;
        final layer = GpuLinear.start()!;
        addTearDown(layer.dispose);
        // Exceeds both Metal's 8,160-key and Vulkan's 4,096-key whole kernel.
        const n = 8200, heads = 1, kvHeads = 1, d = 32;
        final id = Float32List(d * d);
        for (var i = 0; i < d; i++) {
          id[i * d + i] = 1;
        }
        final mq = NativeQ8Matrix.quantize(id, d, d);
        final mk = NativeQ8Matrix.quantize(id, d, d);
        final mv = NativeQ8Matrix.quantize(id, d, d);
        final mo = NativeQ8Matrix.quantize(id, d, d);
        addTearDown(() {
          mq.free();
          mk.free();
          mv.free();
          mo.free();
        });
        final ones = Float32List(d)..fillRange(0, d, 1);
        final rope = Float32List(n * d);
        for (var t = 0; t < n; t++) {
          for (var j = 0; j < d ~/ 2; j++) {
            rope[t * d + j] = 1;
          }
        }
        layer
          ..upload('q', mq)
          ..upload('k', mk)
          ..upload('v', mv)
          ..upload('o', mo)
          ..uploadVector('qn', ones)
          ..uploadVector('kn', ones);
        final xs = values(n * d);
        final actual = Float32List.fromList(
          layer.tryVisionAttention(
            q: 'q',
            k: 'k',
            v: 'v',
            out: 'o',
            qNorm: 'qn',
            kNorm: 'kn',
            xs: xs,
            rope: rope,
            n: n,
            heads: heads,
            kvHeads: kvHeads,
            headDim: d,
            eps: 1e-5,
          )!,
        );
        // Check representative rows against direct double-precision attention
        // on the normalized Q/K and raw V (matrices are identity).
        final qk = nativeVisionRmsNorm(xs, ones, 1e-5);
        final scale = 1 / math.sqrt(d);
        for (final t in [0, 17, 2048, 4096, n - 1]) {
          final scores = Float64List(n);
          var maxScore = double.negativeInfinity;
          for (var s = 0; s < n; s++) {
            var dot = 0.0;
            for (var j = 0; j < d; j++) {
              dot += qk[t * d + j] * qk[s * d + j];
            }
            scores[s] = dot * scale;
            if (scores[s] > maxScore) maxScore = scores[s];
          }
          var total = 0.0;
          for (var s = 0; s < n; s++) {
            scores[s] = math.exp(scores[s] - maxScore);
            total += scores[s];
          }
          for (var j = 0; j < d; j++) {
            var sum = 0.0;
            for (var s = 0; s < n; s++) {
              sum += scores[s] * xs[s * d + j];
            }
            final expected = sum / total;
            expect(
              actual[t * d + j],
              closeTo(expected, 1e-4 + 1e-4 * expected.abs()),
              reason: 'token $t dim $j',
            );
          }
        }
        layer.dispose();
        expect(GpuForward.liveBuffers, live);
      });

      test(
        'vision attention validates inputs, aliasing and missing weights',
        () {
          final live = GpuForward.liveBuffers;
          final layer = GpuLinear.start()!;
          addTearDown(layer.dispose);
          final m = NativeQ8Matrix.quantize(values(32 * 32), 32, 32);
          addTearDown(m.free);
          final norm = values(16);
          final xs = values(5 * 32);
          final rope = Float32List(5 * 16);
          for (var t = 0; t < 5; t++) {
            for (var j = 0; j < 8; j++) {
              rope[t * 16 + j] = 1;
            }
          }
          expect(
            () => layer.uploadVector('empty', Float32List(0)),
            throwsArgumentError,
          );
          layer
            ..upload('q', m)
            ..upload('k', m)
            ..upload('v', m)
            ..upload('o', m)
            ..uploadVector('qn', norm);
          // Missing kNorm returns null.
          expect(
            layer.tryVisionAttention(
              q: 'q',
              k: 'k',
              v: 'v',
              out: 'o',
              qNorm: 'qn',
              kNorm: 'kn',
              xs: xs,
              rope: rope,
              n: 5,
              heads: 2,
              kvHeads: 2,
              headDim: 16,
              eps: 1e-5,
            ),
            isNull,
          );
          // Re-uploading a vector replaces and releases the old buffer.
          layer
            ..uploadVector('kn', values(16))
            ..uploadVector('kn', norm);
          // Borrowed view as xs must match an owned copy.
          final view = layer.applyView('q', xs, 5);
          final copy = Float32List.fromList(view);
          final fromView = Float32List.fromList(
            layer.tryVisionAttention(
              q: 'q',
              k: 'k',
              v: 'v',
              out: 'o',
              qNorm: 'qn',
              kNorm: 'kn',
              xs: view,
              rope: rope,
              n: 5,
              heads: 2,
              kvHeads: 2,
              headDim: 16,
              eps: 1e-5,
            )!,
          );
          final fromCopy = layer.tryVisionAttention(
            q: 'q',
            k: 'k',
            v: 'v',
            out: 'o',
            qNorm: 'qn',
            kNorm: 'kn',
            xs: copy,
            rope: rope,
            n: 5,
            heads: 2,
            kvHeads: 2,
            headDim: 16,
            eps: 1e-5,
          )!;
          expect(fromView, orderedEquals(fromCopy));
          expect(
            () => layer.tryVisionAttention(
              q: 'q',
              k: 'k',
              v: 'v',
              out: 'o',
              qNorm: 'qn',
              kNorm: 'kn',
              xs: xs,
              rope: rope,
              n: 5,
              heads: 2,
              kvHeads: 2,
              headDim: 14,
              eps: 1e-5,
            ),
            throwsArgumentError,
          );
          layer.dispose();
          expect(GpuForward.liveBuffers, live);
        },
      );

      test('vision FFN runs RMSNorm, w1, w3, SwiGLU and w2 on GPU', () {
        final live = GpuForward.liveBuffers;
        final layer = GpuLinear.start()!;
        addTearDown(layer.dispose);
        for (final (format, n, h, inter) in [
          ('q8', 1, 32, 64),
          ('q8', 9, 64, 160),
          ('q4', 41, 128, 320),
          ('q8', 64, 1024, 2560),
        ]) {
          NativeMatrix make(int rows, int cols) {
            final w = Float32List.fromList([
              for (var i = 0; i < rows * cols; i++)
                (random.nextDouble() - 0.5) * 0.2,
            ]);
            return format == 'q4'
                ? NativeQ4Matrix.quantize(w, rows, cols)
                : NativeQ8Matrix.quantize(w, rows, cols);
          }

          final m1 = make(inter, h), m3 = make(inter, h), m2 = make(h, inter);
          addTearDown(() {
            m1.free();
            m3.free();
            m2.free();
          });
          final norm = values(h);
          layer
            ..upload('w1', m1)
            ..upload('w3', m3)
            ..upload('w2', m2)
            ..uploadVector('norm', norm);
          final xs = values(n * h);
          const eps = 1e-5;

          final normed = nativeVisionRmsNorm(xs, norm, eps);
          final gate = Float32List(n * inter), up = Float32List(n * inter);
          m1.apply(normed, gate, n, int8Inputs: false);
          m3.apply(normed, up, n, int8Inputs: false);
          nativeVisionSilu(gate, up);
          final expected = Float32List(n * h);
          m2.apply(gate, expected, n, int8Inputs: false);

          final actual = layer.tryVisionFfn(
            norm: 'norm',
            w1: 'w1',
            w3: 'w3',
            w2: 'w2',
            xs: xs,
            n: n,
            eps: eps,
          )!;
          expect(actual.length, expected.length);
          for (var i = 0; i < expected.length; i++) {
            expect(
              actual[i],
              closeTo(expected[i], 2e-3 + 2e-3 * expected[i].abs()),
              reason: '$format n=$n h=$h inter=$inter index $i',
            );
          }
        }
        // Missing weight returns null; borrowed input view matches owned copy.
        final m = NativeQ8Matrix.quantize(values(32 * 32), 32, 32);
        addTearDown(m.free);
        final norm = values(32);
        final xs = values(5 * 32);
        layer
          ..upload('m1', m)
          ..upload('m3', m)
          ..upload('m2', m)
          ..uploadVector('n', norm);
        expect(
          layer.tryVisionFfn(
            norm: 'missing',
            w1: 'm1',
            w3: 'm3',
            w2: 'm2',
            xs: xs,
            n: 5,
            eps: 1e-5,
          ),
          isNull,
        );
        expect(
          () => layer.tryVisionFfn(
            norm: 'n',
            w1: 'm1',
            w3: 'm3',
            w2: 'm2',
            xs: xs,
            n: 0,
            eps: 1e-5,
          ),
          throwsArgumentError,
        );
        final view = layer.applyView('m1', xs, 5);
        final copy = Float32List.fromList(view);
        final fromView = Float32List.fromList(
          layer.tryVisionFfn(
            norm: 'n',
            w1: 'm1',
            w3: 'm3',
            w2: 'm2',
            xs: view,
            n: 5,
            eps: 1e-5,
          )!,
        );
        final fromCopy = layer.tryVisionFfn(
          norm: 'n',
          w1: 'm1',
          w3: 'm3',
          w2: 'm2',
          xs: copy,
          n: 5,
          eps: 1e-5,
        )!;
        expect(fromView, orderedEquals(fromCopy));
        layer.dispose();
        expect(GpuForward.liveBuffers, live);
      });

      test('vision encoder on GPU matches CPU quantized encoder', () {
        final live = GpuForward.liveBuffers;
        final config = Lfm3VlConfig.fromJson({
          'model_type': 'lfm3_vl',
          'tie_word_embeddings': true,
          'projector_bias': true,
          'projector_hidden_act': 'gelu',
          'image_token_id': 1,
          'video_token_id': 4,
          'vision_start_token_id': 2,
          'vision_end_token_id': 3,
          'downsample_factor': 2,
          'projector_hidden_size': 64,
          'projector_layer_norm_eps': 1e-5,
          'text_config': {
            'model_type': 'lfm3',
            'bos_token_id': 5,
            'eos_token_id': 6,
            'pad_token_id': 0,
            'hidden_size': 64,
            'intermediate_size': 128,
            'num_hidden_layers': 1,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'head_dim': 16,
            'vocab_size': 32,
            'norm_eps': 1e-5,
            'conv_L_cache': 3,
            'conv_bias': false,
            'max_position_embeddings': 256,
            'sliding_window': 16,
            'use_sandwich_norm': true,
            'tie_word_embeddings': true,
            'layer_types': ['full_attention'],
            'rope_parameters': {
              'full_attention': {
                'partial_rotary_factor': 0.5,
                'rope_theta': 1000000.0,
                'rope_type': 'default',
              },
              'sliding_attention': {
                'rope_theta': 10000.0,
                'rope_type': 'default',
              },
            },
          },
          'vision_config': {
            'model_type': 'lfm3_vl_vision',
            'hidden_size': 64,
            'intermediate_size': 128,
            'num_hidden_layers': 2,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'patch_size': 2,
            'spatial_merge_size': 2,
            'temporal_patch_size': 2,
            'in_channels': 3,
            'conv_kernel_size': 3,
            'norm_eps': 1e-5,
            'layer_types': ['conv', 'full_attention'],
            'rope_parameters': {'rope_theta': 10000.0, 'rope_type': 'axial'},
          },
        });
        final shapes = lfm3VisionTensorShapes(config);
        final weightsCpu = <String, Float32List>{};
        final nativeCpu = <String, NativeMatrix>{};
        final weightsGpu = <String, Float32List>{};
        final nativeGpu = <String, NativeMatrix>{};
        for (final e in shapes.entries) {
          final count = e.value.fold(1, (a, b) => a * b);
          final data = Float32List.fromList([
            for (var i = 0; i < count; i++) (random.nextDouble() - 0.5) * 0.25,
          ]);
          if (e.value.length == 2 &&
              e.value[1] % 32 == 0 &&
              !e.key.endsWith('patchifier.weight')) {
            nativeCpu[e.key] = NativeQ8Matrix.quantize(
              data,
              e.value[0],
              e.value[1],
            );
            nativeGpu[e.key] = NativeQ8Matrix.quantize(
              data,
              e.value[0],
              e.value[1],
            );
          } else {
            weightsCpu[e.key] = data;
            weightsGpu[e.key] = Float32List.fromList(data);
          }
        }
        final cpuEnc = Lfm3VisionEncoder.fromWeights(
          config,
          weightsCpu,
          native: nativeCpu,
        );
        final gpuEnc = Lfm3VisionEncoder.fromWeights(
          config,
          weightsGpu,
          native: nativeGpu,
        );
        addTearDown(() {
          cpuEnc.close();
          gpuEnc.close();
        });
        expect(gpuEnc.useGpu(), isTrue);
        final processor = Lfm3ImageProcessor(
          patchSize: 2,
          mergeSize: 2,
          temporalPatchSize: 2,
          minPixels: 16,
          maxPixels: 4096,
        );
        final rgb = Uint8List.fromList([
          for (var i = 0; i < 16 * 12 * 3; i++) (i * 29 + 11) & 0xff,
        ]);
        final image = processor.prepareRgb(rgb, height: 12, width: 16);
        final cpuStages = <String, Float32List>{};
        final gpuStages = <String, Float32List>{};
        final expected = cpuEnc.encode(
          image,
          capture: (s, r) => cpuStages[s] = r,
        );
        final actual = gpuEnc.encode(
          image,
          capture: (s, r) => gpuStages[s] = r,
        );
        expect(gpuStages.keys, orderedEquals(cpuStages.keys));
        for (final stage in cpuStages.keys) {
          final a = gpuStages[stage]!, b = cpuStages[stage]!;
          for (var i = 0; i < b.length; i++) {
            expect(
              a[i],
              closeTo(b[i], 2e-3 + 2e-3 * b[i].abs()),
              reason: '$stage index $i',
            );
          }
        }
        expect(actual.length, expected.length);
        gpuEnc.close();
        expect(GpuForward.liveBuffers, live);
      });

      test('wrapMapped shares one GPU buffer across cached matrices', () {
        final dir = Directory.systemTemp.createTempSync('dianoia_gpu_wrap');
        addTearDown(() => dir.deleteSync(recursive: true));
        final m1 = NativeQ8Matrix.quantize(values(1 * 32), 1, 32);
        final m2 = NativeQ8Matrix.quantize(values(3 * 64), 3, 64);
        final m3 = NativeQ8Matrix.quantize(values(64 * 64), 64, 64);
        addTearDown(() {
          m1.free();
          m2.free();
          m3.free();
        });
        final cache = VisionCache(dir.path, 'w', 'c');
        cache.write({'a': m1, 'b': m2, 'c': m3});
        final mapped = <String, NativeMatrix>{};
        final mapping = cache.read({
          'a': [1, 32],
          'b': [3, 64],
          'c': [64, 64],
        }, mapped)!;
        addTearDown(mapping.file.release);
        for (final entry in mapping.entries.values) {
          expect(entry.qsOffset % 64, 0);
          expect(entry.scalesOffset % 64, 0);
        }

        final live = GpuForward.liveBuffers;
        final wrapped = GpuLinear.start()!;
        addTearDown(wrapped.dispose);
        expect(wrapped.wrapMapped(mapping.file, mapping.entries), isTrue);
        // All three matrices share one wrapped GPU buffer.
        expect(GpuForward.liveBuffers, live + 1);

        final uploaded = GpuLinear.start()!;
        addTearDown(uploaded.dispose);
        uploaded
          ..upload('a', m1)
          ..upload('b', m2)
          ..upload('c', m3);
        for (final (name, rows, cols, n) in [
          ('a', 1, 32, 7),
          ('b', 3, 64, 13),
          ('c', 64, 64, 19),
        ]) {
          final xs = values(n * cols);
          final actual = Float32List(n * rows);
          final expected = Float32List(n * rows);
          wrapped.apply(name, xs, actual, n);
          uploaded.apply(name, xs, expected, n);
          expect(
            Uint32List.sublistView(actual),
            orderedEquals(Uint32List.sublistView(expected)),
            reason: name,
          );
        }

        // Replacing one wrapped matrix leaves the shared buffer intact for others.
        final replacement = NativeQ8Matrix.quantize(values(1 * 32), 1, 32);
        addTearDown(replacement.free);
        wrapped.upload('a', replacement);
        final xsC = values(5 * 64);
        final afterC = Float32List(5 * 64), expectedC = Float32List(5 * 64);
        wrapped.apply('c', xsC, afterC, 5);
        uploaded.apply('c', xsC, expectedC, 5);
        expect(
          Uint32List.sublistView(afterC),
          orderedEquals(Uint32List.sublistView(expectedC)),
        );

        // Invalid layouts throw without allocating GPU buffers.
        final beforeInvalid = GpuForward.liveBuffers;
        expect(
          () => wrapped.wrapMapped(mapping.file, {
            'bad': (
              format: 'q8',
              rows: 1,
              cols: 32,
              qsOffset: 32,
              scalesOffset: 64,
            ),
          }),
          throwsArgumentError,
        );
        expect(
          () => wrapped.wrapMapped(mapping.file, {
            'bad': (
              format: 'q8',
              rows: 1,
              cols: 32,
              qsOffset: 0,
              scalesOffset: mapping.file.length,
            ),
          }),
          throwsArgumentError,
        );
        expect(
          () => wrapped.wrapMapped(mapping.file, {
            'bad': (
              format: 'f32',
              rows: 1,
              cols: 32,
              qsOffset: 0,
              scalesOffset: 64,
            ),
          }),
          throwsArgumentError,
        );
        expect(GpuForward.liveBuffers, beforeInvalid);

        uploaded.dispose();
        wrapped.dispose();
        expect(GpuForward.liveBuffers, live);
      });

      test('vision encoder wraps cached Q8 matrices in one GPU buffer', () {
        final dir = Directory.systemTemp.createTempSync('dianoia_vision_wrap');
        addTearDown(() => dir.deleteSync(recursive: true));
        final config = Lfm3VlConfig.fromJson({
          'model_type': 'lfm3_vl',
          'tie_word_embeddings': true,
          'projector_bias': true,
          'projector_hidden_act': 'gelu',
          'image_token_id': 1,
          'video_token_id': 4,
          'vision_start_token_id': 2,
          'vision_end_token_id': 3,
          'downsample_factor': 2,
          'projector_hidden_size': 64,
          'projector_layer_norm_eps': 1e-5,
          'text_config': {
            'model_type': 'lfm3',
            'bos_token_id': 5,
            'eos_token_id': 6,
            'pad_token_id': 0,
            'hidden_size': 64,
            'intermediate_size': 128,
            'num_hidden_layers': 1,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'head_dim': 16,
            'vocab_size': 32,
            'norm_eps': 1e-5,
            'conv_L_cache': 3,
            'conv_bias': false,
            'max_position_embeddings': 256,
            'sliding_window': 16,
            'use_sandwich_norm': true,
            'tie_word_embeddings': true,
            'layer_types': ['full_attention'],
            'rope_parameters': {
              'full_attention': {
                'partial_rotary_factor': 0.5,
                'rope_theta': 1000000.0,
                'rope_type': 'default',
              },
              'sliding_attention': {
                'rope_theta': 10000.0,
                'rope_type': 'default',
              },
            },
          },
          'vision_config': {
            'model_type': 'lfm3_vl_vision',
            'hidden_size': 64,
            'intermediate_size': 128,
            'num_hidden_layers': 2,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'patch_size': 2,
            'spatial_merge_size': 2,
            'temporal_patch_size': 2,
            'in_channels': 3,
            'conv_kernel_size': 3,
            'norm_eps': 1e-5,
            'layer_types': ['conv', 'full_attention'],
            'rope_parameters': {'rope_theta': 10000.0, 'rope_type': 'axial'},
          },
        });
        final shapes = lfm3VisionTensorShapes(config);
        final tensors = <String, (List<int>, Float32List)>{
          for (final e in shapes.entries)
            e.key: (
              e.value,
              Float32List.fromList([
                for (var i = 0; i < e.value.fold(1, (a, b) => a * b); i++)
                  (random.nextDouble() - 0.5) * 0.25,
              ]),
            ),
        };
        final weightsPath = '${dir.path}/model.safetensors';
        writeSafetensorsF32(weightsPath, tensors);
        final cache = VisionCache(dir.path, 'weights-sha', 'config-sha');
        final processor = Lfm3ImageProcessor(
          patchSize: 2,
          mergeSize: 2,
          temporalPatchSize: 2,
          minPixels: 16,
          maxPixels: 4096,
        );
        final image = processor.prepareRgb(
          Uint8List.fromList([
            for (var i = 0; i < 16 * 12 * 3; i++) (i * 29 + 11) & 0xff,
          ]),
          height: 12,
          width: 16,
        );

        // First load quantizes and writes vision-q8.cache; uploads per matrix.
        final live = GpuForward.liveBuffers;
        final st1 = SafetensorsFile.open(weightsPath);
        final first = Lfm3VisionEncoder.fromFile(
          config,
          st1,
          quantize: true,
          cache: cache,
        );
        st1.close();
        expect(first.useGpu(), isTrue);
        final uncachedBuffers = GpuForward.liveBuffers - live;
        final expected = first.encode(image);
        first.close();
        expect(GpuForward.liveBuffers, live);

        // Second load maps vision-q8.cache and wraps all Q8 matrices in one buffer.
        final st2 = SafetensorsFile.open(weightsPath);
        final second = Lfm3VisionEncoder.fromFile(
          config,
          st2,
          quantize: true,
          cache: cache,
        );
        st2.close();
        expect(second.useGpu(), isTrue);
        final cachedBuffers = GpuForward.liveBuffers - live;
        // 14 quantized linear matrices collapsed from 14 buffers to 1.
        expect(cachedBuffers, uncachedBuffers - 13);
        final actual = second.encode(image);
        expect(
          Uint32List.sublistView(actual),
          orderedEquals(Uint32List.sublistView(expected)),
        );
        second.close();
        expect(GpuForward.liveBuffers, live);
        expect(MappedFile.isMapped(cache.path), isFalse);
      });

      test('tiled full attention matches reference kernel across shapes', () {
        for (final (n, heads, kvHeads, hd) in [
          (32, 4, 2, 64),
          (33, 4, 2, 64),
          (65, 8, 4, 64),
          (96, 4, 4, 128),
          (70, 4, 2, 128),
        ]) {
          final h = heads * hd;
          final kv = kvHeads * hd;
          final qW = NativeQ8Matrix.quantize(values(h * h), h, h);
          final kW = NativeQ8Matrix.quantize(values(kv * h), kv, h);
          final vW = NativeQ8Matrix.quantize(values(kv * h), kv, h);
          final oW = NativeQ8Matrix.quantize(values(h * h), h, h);
          addTearDown(() {
            qW.free();
            kW.free();
            vW.free();
            oW.free();
          });
          final qNorm = Float32List.fromList([
            for (var i = 0; i < hd; i++) 0.9 + (i % 7) * 0.03,
          ]);
          final kNorm = Float32List.fromList([
            for (var i = 0; i < hd; i++) 1.05 - (i % 5) * 0.04,
          ]);
          final rope = Float32List(n * hd);
          for (var t = 0; t < n; t++) {
            for (var i = 0; i < hd ~/ 2; i++) {
              final angle = (t + 1) * (i + 1) * 0.031;
              rope[t * hd + i] = math.cos(angle);
              rope[t * hd + hd ~/ 2 + i] = math.sin(angle);
            }
          }
          final xs = values(n * h);
          final local = GpuLinear.start()!;
          addTearDown(local.dispose);
          local
            ..upload('q', qW)
            ..upload('k', kW)
            ..upload('v', vW)
            ..upload('o', oW)
            ..uploadVector('qn', qNorm)
            ..uploadVector('kn', kNorm);

          GpuForward.setMatrixChunks(false);
          final ref = local.tryVisionAttention(
            q: 'q',
            k: 'k',
            v: 'v',
            out: 'o',
            qNorm: 'qn',
            kNorm: 'kn',
            xs: xs,
            rope: rope,
            n: n,
            heads: heads,
            kvHeads: kvHeads,
            headDim: hd,
            eps: 1e-5,
          )!;
          final refCopy = Float32List.fromList(ref);
          GpuForward.setMatrixChunks(true);
          addTearDown(() => GpuForward.setMatrixChunks(true));
          final tiled = Float32List.fromList(
            local.tryVisionAttention(
              q: 'q',
              k: 'k',
              v: 'v',
              out: 'o',
              qNorm: 'qn',
              kNorm: 'kn',
              xs: xs,
              rope: rope,
              n: n,
              heads: heads,
              kvHeads: kvHeads,
              headDim: hd,
              eps: 1e-5,
            )!,
          );
          final tiledAgain = local.tryVisionAttention(
            q: 'q',
            k: 'k',
            v: 'v',
            out: 'o',
            qNorm: 'qn',
            kNorm: 'kn',
            xs: xs,
            rope: rope,
            n: n,
            heads: heads,
            kvHeads: kvHeads,
            headDim: hd,
            eps: 1e-5,
          )!;
          expect(
            Uint32List.sublistView(tiledAgain),
            orderedEquals(Uint32List.sublistView(tiled)),
            reason: 'deterministic n=$n heads=$heads kvHeads=$kvHeads hd=$hd',
          );
          var sumSq = 0.0, refSq = 0.0;
          for (var i = 0; i < refCopy.length; i++) {
            final d = tiled[i] - refCopy[i];
            sumSq += d * d;
            refSq += refCopy[i] * refCopy[i];
          }
          expect(
            math.sqrt(sumSq / refSq),
            lessThan(1e-5),
            reason: 'n=$n heads=$heads kvHeads=$kvHeads hd=$hd',
          );
        }
      });

      test('vision conv runs in_proj, 2D spatial conv and out_proj on GPU', () {
        final live = GpuForward.liveBuffers;
        final layer = GpuLinear.start()!;
        addTearDown(layer.dispose);
        for (final (format, gh, gw, h, k) in [
          ('q8', 4, 4, 32, 3),
          ('q4', 6, 4, 64, 3),
          ('q8', 6, 8, 96, 5),
        ]) {
          final n = gh * gw;
          NativeMatrix make(int rows, int cols) {
            final w = values(rows * cols);
            return format == 'q4'
                ? NativeQ4Matrix.quantize(w, rows, cols)
                : NativeQ8Matrix.quantize(w, rows, cols);
          }

          final mIn = make(3 * h, h), mOut = make(h, h);
          addTearDown(() {
            mIn.free();
            mOut.free();
          });
          final kernel = values(h * k * k);
          layer
            ..upload('in', mIn)
            ..upload('out', mOut)
            ..uploadVector('k', kernel);

          // Non-raster merge-order permutation (2x2 blocks).
          final positions = <(int, int)>[
            for (var by = 0; by < gh; by += 2)
              for (var bx = 0; bx < gw; bx += 2)
                for (var dy = 0; dy < 2; dy++)
                  for (var dx = 0; dx < 2; dx++) (by + dy, bx + dx),
          ];
          final rasterToToken = Int32List(n);
          for (var i = 0; i < n; i++) {
            rasterToToken[positions[i].$1 * gw + positions[i].$2] = i;
          }

          final xs = values(n * h);
          final bcCpu = Float32List(n * 3 * h);
          mIn.apply(xs, bcCpu, n, int8Inputs: false);
          final convCpu = nativeVisionConv(
            bcCpu,
            kernel,
            rasterToToken,
            width: gw,
            kernelSize: k,
          );
          final expected = Float32List(n * h);
          mOut.apply(convCpu, expected, n, int8Inputs: false);

          final actual = layer.tryVisionConv(
            inProj: 'in',
            kernel: 'k',
            outProj: 'out',
            xs: xs,
            rasterToToken: rasterToToken,
            height: gh,
            width: gw,
            kernelSize: k,
          )!;
          for (var i = 0; i < expected.length; i++) {
            expect(
              actual[i],
              closeTo(expected[i], 5e-4 + 5e-4 * expected[i].abs()),
              reason: '$format ${gh}x$gw h=$h k=$k index $i',
            );
          }
        }
        expect(
          layer.tryVisionConv(
            inProj: 'missing',
            kernel: 'k',
            outProj: 'out',
            xs: values(4 * 96),
            rasterToToken: Int32List.fromList([0, 1, 2, 3]),
            height: 2,
            width: 2,
            kernelSize: 5,
          ),
          isNull,
        );
        expect(
          () => layer.tryVisionConv(
            inProj: 'in',
            kernel: 'k',
            outProj: 'out',
            xs: values(4 * 96),
            rasterToToken: Int32List.fromList([0, 1, 2, 4]),
            height: 2,
            width: 2,
            kernelSize: 5,
          ),
          throwsArgumentError,
        );
        layer.dispose();
        expect(GpuForward.liveBuffers, live);
      });

      test(
        'resident GPU vision layers match CPU, capture, encodeAsync and cancel',
        () async {
          final dir = Directory.systemTemp.createTempSync('dianoia-vres-');
          addTearDown(() => dir.deleteSync(recursive: true));
          final config = Lfm3VlConfig.fromJson({
            'model_type': 'lfm3_vl',
            'tie_word_embeddings': true,
            'projector_bias': true,
            'projector_hidden_act': 'gelu',
            'image_token_id': 1,
            'video_token_id': 4,
            'vision_start_token_id': 2,
            'vision_end_token_id': 3,
            'downsample_factor': 2,
            'projector_hidden_size': 64,
            'projector_layer_norm_eps': 1e-6,
            'text_config': {
              'model_type': 'lfm3',
              'bos_token_id': 5,
              'eos_token_id': 6,
              'pad_token_id': 0,
              'hidden_size': 64,
              'intermediate_size': 128,
              'num_hidden_layers': 1,
              'num_attention_heads': 4,
              'num_key_value_heads': 2,
              'head_dim': 16,
              'vocab_size': 32,
              'norm_eps': 1e-5,
              'conv_L_cache': 3,
              'conv_bias': false,
              'max_position_embeddings': 256,
              'sliding_window': 16,
              'use_sandwich_norm': true,
              'tie_word_embeddings': true,
              'layer_types': ['full_attention'],
              'rope_parameters': {
                'full_attention': {
                  'partial_rotary_factor': 0.5,
                  'rope_theta': 1000000.0,
                  'rope_type': 'default',
                },
                'sliding_attention': {
                  'rope_theta': 10000.0,
                  'rope_type': 'default',
                },
              },
            },
            'vision_config': {
              'model_type': 'lfm3_vl_vision',
              'hidden_size': 64,
              'intermediate_size': 128,
              'num_hidden_layers': 4,
              'num_attention_heads': 4,
              'num_key_value_heads': 2,
              'patch_size': 2,
              'spatial_merge_size': 2,
              'temporal_patch_size': 2,
              'in_channels': 3,
              'conv_kernel_size': 3,
              'norm_eps': 1e-5,
              'layer_types': [
                'conv',
                'full_attention',
                'conv',
                'full_attention',
              ],
              'rope_parameters': {'rope_theta': 10000.0, 'rope_type': 'axial'},
            },
          });
          final shapes = lfm3VisionTensorShapes(config);
          final tensors = <String, (List<int>, Float32List)>{
            for (final e in shapes.entries)
              e.key: (
                e.value,
                Float32List.fromList([
                  for (var i = 0; i < e.value.fold(1, (a, b) => a * b); i++)
                    (random.nextDouble() - 0.5) * 0.25,
                ]),
              ),
          };
          final weightsPath = '${dir.path}/model.safetensors';
          writeSafetensorsF32(weightsPath, tensors);
          final processor = Lfm3ImageProcessor(
            patchSize: 2,
            mergeSize: 2,
            temporalPatchSize: 2,
            minPixels: 16,
            maxPixels: 4096,
          );
          final image = processor.prepareRgb(
            Uint8List.fromList([
              for (var i = 0; i < 16 * 12 * 3; i++) (i * 31 + 7) & 0xff,
            ]),
            height: 12,
            width: 16,
          );

          final live = GpuForward.liveBuffers;
          final stCpu = SafetensorsFile.open(weightsPath);
          final cpuEnc = Lfm3VisionEncoder.fromFile(
            config,
            stCpu,
            quantize: true,
          );
          stCpu.close();
          addTearDown(cpuEnc.close);

          final stGpu = SafetensorsFile.open(weightsPath);
          final gpuEnc = Lfm3VisionEncoder.fromFile(
            config,
            stGpu,
            quantize: true,
          );
          stGpu.close();
          try {
            expect(gpuEnc.useGpu(), isTrue);
            final cpuOut = cpuEnc.encode(image);
            final gpuOut = gpuEnc.encode(image);
            for (var i = 0; i < cpuOut.length; i++) {
              expect(
                gpuOut[i],
                closeTo(cpuOut[i], 3e-4 + 3e-5 * cpuOut[i].abs()),
                reason: 'index $i',
              );
            }

            // Capture path (per-layer resident runner) matches single-CB encode bit-identically.
            final stages = <String>[];
            final capturedOut = gpuEnc.encode(
              image,
              capture: (s, rows) {
                stages.add(s);
                expect(rows.every((v) => v.isFinite), isTrue);
              },
            );
            expect(stages, [
              'embedding',
              'layer.0',
              'layer.1',
              'layer.2',
              'layer.3',
              'projected',
            ]);
            expect(
              Uint32List.sublistView(capturedOut),
              orderedEquals(Uint32List.sublistView(gpuOut)),
            );

            // encodeAsync matches bit-identically and reports every stage.
            final progress = <(int, int)>[];
            final asyncOut = await gpuEnc.encodeAsync(
              image,
              onProgress: (c, t) => progress.add((c, t)),
            );
            expect(progress, [(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)]);
            expect(
              Uint32List.sublistView(asyncOut),
              orderedEquals(Uint32List.sublistView(gpuOut)),
            );

            // Cancellation mid-encode releases the resident session lock cleanly.
            var cancel = false;
            await expectLater(
              gpuEnc.encodeAsync(
                image,
                onProgress: (c, t) {
                  if (c == 3) cancel = true;
                },
                checkCancelled: () {
                  if (cancel) throw StateError('cancelled');
                },
              ),
              throwsStateError,
            );
            final afterCancel = gpuEnc.encode(image);
            expect(
              Uint32List.sublistView(afterCancel),
              orderedEquals(Uint32List.sublistView(gpuOut)),
            );
          } finally {
            gpuEnc.close();
          }
          expect(GpuForward.liveBuffers, live);
        },
      );

      test('float32 GEMM matches CPU across scalar and tiled shapes', () {
        final live = GpuForward.liveBuffers;
        final local = GpuLinear.start()!;
        addTearDown(local.dispose);
        addTearDown(() => GpuForward.setMatrixChunks(true));
        for (final (rows, cols, n) in [
          (32, 24, 1),
          (64, 24, 13),
          (70, 64, 9),
          (65, 64, 65),
          (128, 96, 40),
          (130, 128, 70),
        ]) {
          final w = values(rows * cols);
          final xs = values(n * cols);
          final cpu = Float32List(n * rows);
          gemm(w, xs, cpu, rows, cols, n);
          local.uploadFloatMatrix('f32', w, rows, cols);

          for (final tiled in [false, true]) {
            GpuForward.setMatrixChunks(tiled);
            final onGpu = Float32List(n * rows);
            local.applyF32('f32', xs, onGpu, n);
            for (var i = 0; i < cpu.length; i++) {
              expect(
                onGpu[i],
                closeTo(cpu[i], 1e-4 + 1e-5 * cpu[i].abs()),
                reason: 'f32 ${rows}x$cols n=$n tiled=$tiled index $i',
              );
            }
          }
        }
        expect(
          () => local.uploadFloatMatrix('bad', Float32List(6), 2, 3),
          throwsArgumentError,
        );
        local.dispose();
        expect(GpuForward.liveBuffers, live);
      });

      test('frees its buffers once and then refuses work', () {
        final live = GpuForward.liveBuffers;
        final other = GpuLinear.start()!;
        final m = NativeQ8Matrix.quantize(values(32 * 32), 32, 32);
        addTearDown(m.free);
        other.upload('m', m);
        other.apply('m', values(32), Float32List(32), 1);
        expect(GpuForward.liveBuffers, live + 3);
        other
          ..dispose()
          ..dispose();
        expect(GpuForward.liveBuffers, live);
        expect(
          () => other.apply('m', values(32), Float32List(32), 1),
          throwsStateError,
        );
      });
    },
    skip: !NativeKernels.isAvailable
        ? 'requires native kernels'
        : !hostHasGpu
        ? noGpuSkip
        : gpuStarts
        ? false
        : gpuDoesNotStartSkip,
  );
}
