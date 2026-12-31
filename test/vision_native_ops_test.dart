import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

void main() {
  group('native vision operations', () {
    final random = math.Random(74);
    Float32List values(int size) => Float32List.fromList([
      for (var i = 0; i < size; i++) random.nextDouble() * 8 - 4,
    ]);

    test('residual addition preserves float32 rounding and view bounds', () {
      NativeKernels.load(null);
      expect(NativeKernels.instance.visionAdd, isTrue);
      for (final n in [1, 15, 16, 17, 12347]) {
        final x = values(n + 2);
        final y = values(n + 3);
        final original = Float32List.fromList(y);
        final expected = Float32List.fromList(x);
        for (var i = 0; i < n; i++) {
          expected[i + 1] += y[i + 2];
        }
        nativeVisionAdd(
          Float32List.sublistView(x, 1, n + 1),
          Float32List.sublistView(y, 2, n + 2),
        );
        expect(
          Uint32List.sublistView(x),
          orderedEquals(Uint32List.sublistView(expected)),
        );
        expect(y, orderedEquals(original));
      }
    });

    test('residual addition rejects empty, unequal or aliased inputs', () {
      final x = values(8);
      expect(() => nativeVisionAdd(values(0), values(0)), throwsArgumentError);
      expect(() => nativeVisionAdd(x, values(7)), throwsArgumentError);
      expect(
        () => nativeVisionAdd(x, Float32List.sublistView(x)),
        throwsArgumentError,
      );
    });

    for (final threads in [1, 4]) {
      for (final (n, rows, cols) in [
        (1, 3, 4),
        (3, 8, 36),
        (4, 2, 24),
        (5, 7, 68),
        (6, 6, 32),
        (19, 10, 100),
        (20, 32, 1536),
      ]) {
        test('patch projection $n x $rows x $cols, $threads threads', () {
          NativeKernels.load(null, threads: threads);
          expect(NativeKernels.instance.visionPatchNorm, isTrue);
          final input = values(n * cols);
          final weight = values(rows * cols);
          final expected = Float32List(n * rows);
          gemm(weight, input, expected, rows, cols, n);
          final actual = nativeVisionPatch(input, weight, cols);
          expect(
            Uint32List.sublistView(actual),
            orderedEquals(Uint32List.sublistView(expected)),
          );
        });
      }

      test('RMSNorm preserves row order and rounding, $threads threads', () {
        NativeKernels.load(null, threads: threads);
        for (final width in [1, 7, 64, 1024]) {
          final x = values(13 * width)..fillRange(0, width, 0);
          final weight = values(width);
          const eps = 1e-5;
          final expected = Float32List(x.length);
          for (var i = 0; i < x.length; i += width) {
            rmsNorm(x, weight, expected, i, i, width, eps);
          }
          final actual = nativeVisionRmsNorm(x, weight, eps);
          expect(
            Uint32List.sublistView(actual),
            orderedEquals(Uint32List.sublistView(expected)),
            reason: 'width $width',
          );
        }
      });

      test('SiLU preserves the intermediate rounding, $threads threads', () {
        NativeKernels.load(null, threads: threads);
        final gate = values(12347)..setAll(0, [-1000, -0.0, 0, 1000]);
        final up = values(gate.length);
        final expected = Float32List.fromList(gate);
        for (var i = 0; i < gate.length; i++) {
          expected[i] = gate[i] / (1 + math.exp(-gate[i]));
          expected[i] *= up[i];
        }
        nativeVisionSilu(gate, up);
        expect(
          Uint32List.sublistView(gate),
          orderedEquals(Uint32List.sublistView(expected)),
        );
      });

      for (final (height, width, h, k) in [
        (1, 1, 1, 1),
        (2, 3, 17, 5),
        (3, 5, 129, 3),
        (4, 6, 1024, 3),
      ]) {
        test(
          'convolution ${height}x$width, channels $h, kernel $k, $threads threads',
          () {
            NativeKernels.load(null, threads: threads);
            final n = height * width;
            final tokens = Int32List.fromList(
              List.generate(n, (i) => i)..shuffle(random),
            );
            final bc = values(n * 3 * h);
            final kernel = values(h * k * k);
            final gated = Float32List(n * h);
            for (var t = 0; t < n; t++) {
              for (var c = 0; c < h; c++) {
                gated[t * h + c] =
                    bc[t * 3 * h + c] * bc[t * 3 * h + 2 * h + c];
              }
            }
            final expected = Float32List(n * h);
            for (var i = 0; i < n; i++) {
              final t = tokens[i];
              for (var c = 0; c < h; c++) {
                var sum = 0.0;
                for (var j = 0; j < k * k; j++) {
                  final row = i ~/ width + j ~/ k - k ~/ 2;
                  final col = i % width + j % k - k ~/ 2;
                  if (row < 0 || row >= height || col < 0 || col >= width) {
                    continue;
                  }
                  sum +=
                      gated[tokens[row * width + col] * h + c] *
                      kernel[c * k * k + j];
                }
                expected[t * h + c] = sum;
                expected[t * h + c] *= bc[t * 3 * h + h + c];
              }
            }
            final actual = nativeVisionConv(
              bc,
              kernel,
              tokens,
              width: width,
              kernelSize: k,
            );
            expect(
              Uint32List.sublistView(actual),
              orderedEquals(Uint32List.sublistView(expected)),
            );
          },
        );
      }
    }

    test('invalid shapes and token permutations fail before dispatch', () {
      NativeKernels.load(null);
      void conv({
        List<int> order = const [0, 1],
        int width = 2,
        int size = 3,
        int weights = 9,
      }) {
        nativeVisionConv(
          Float32List(6),
          Float32List(weights),
          Int32List.fromList(order),
          width: width,
          kernelSize: size,
        );
      }

      for (final order in [
        [0, 0],
        [-1, 0],
        [0, 2],
        <int>[],
      ]) {
        expect(() => conv(order: order), throwsArgumentError);
      }
      expect(() => conv(width: 3), throwsArgumentError);
      expect(() => conv(size: 2, weights: 4), throwsArgumentError);
      expect(() => conv(weights: 8), throwsArgumentError);
      expect(
        () => nativeVisionSilu(Float32List(1), Float32List(2)),
        throwsArgumentError,
      );
      for (final cols in [0, -4, 2, 8, 16]) {
        expect(
          () => nativeVisionPatch(values(12), values(16), cols),
          throwsArgumentError,
        );
      }
      expect(
        () => nativeVisionPatch(values(12), values(15), 4),
        throwsArgumentError,
      );
      expect(
        () => nativeVisionRmsNorm(values(7), values(3), 1e-5),
        throwsArgumentError,
      );
      expect(
        () => nativeVisionRmsNorm(values(7), values(0), 1e-5),
        throwsArgumentError,
      );
      final gate = Float32List(3);
      expect(() => nativeVisionSilu(gate, gate), throwsArgumentError);
    });
  }, skip: NativeKernels.isAvailable ? false : 'native kernels unavailable');
}
