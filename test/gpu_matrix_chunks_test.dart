import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/gpu_host.dart';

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
