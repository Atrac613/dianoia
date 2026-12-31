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
