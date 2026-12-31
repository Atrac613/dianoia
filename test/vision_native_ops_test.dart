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

    for (final threads in [1, 4]) {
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
      final gate = Float32List(3);
      expect(() => nativeVisionSilu(gate, gate), throwsArgumentError);
    });
  }, skip: NativeKernels.isAvailable ? false : 'native kernels unavailable');
}
