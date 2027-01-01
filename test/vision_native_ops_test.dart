import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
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

    test('RoPE and projector kernels reject invalid shapes', () {
      final x = values(16);
      expect(() => nativeVisionRope(x, x, 8), throwsArgumentError);
      expect(() => nativeVisionRope(x, values(0), 4), throwsArgumentError);
      expect(() => nativeVisionRope(x, values(8), 0), throwsArgumentError);
      expect(() => nativeVisionRope(x, values(8), 2), throwsArgumentError);
      expect(() => nativeVisionRope(x, values(12), 4), throwsArgumentError);
      expect(() => nativeVisionRope(x, values(8), 12), throwsArgumentError);
      expect(
        () => nativeVisionLayerNorm(x, values(3), values(3), 1e-5),
        throwsArgumentError,
      );
      expect(
        () => nativeVisionLayerNorm(x, values(4), values(3), 1e-5),
        throwsArgumentError,
      );
      expect(() => nativeVisionGelu(values(0)), throwsArgumentError);
    });

    for (final threads in [1, 4]) {
      test('axial RoPE shares one table across heads, $threads threads', () {
        NativeKernels.load(null, threads: threads);
        expect(NativeKernels.instance.visionRope, isTrue);
        for (final d in [4, 12, 64]) {
          final table = values(17 * d);
          final original = Float32List.fromList(table);
          final half = d ~/ 2;
          for (final heads in [1, 3, 8, 16]) {
            final x = values(17 * heads * d);
            final expected = Float32List(x.length);
            for (var t = 0; t < 17; t++) {
              for (var j = 0; j < half; j++) {
                final c = table[t * d + j], s = table[t * d + half + j];
                for (var h = 0; h < heads; h++) {
                  final at = (t * heads + h) * d + j;
                  final a = x[at], b = x[at + half];
                  expected[at] = a * c - b * s;
                  expected[at + half] = b * c + a * s;
                }
              }
            }
            nativeVisionRope(x, table, d);
            expect(
              Uint32List.sublistView(x),
              orderedEquals(Uint32List.sublistView(expected)),
            );
            expect(table, orderedEquals(original));
          }
        }
      });

      test(
        'projector LayerNorm rounds after the affine transform, $threads threads',
        () {
          NativeKernels.load(null, threads: threads);
          expect(NativeKernels.instance.visionProjector, isTrue);
          for (final width in [1, 7, 1024]) {
            final x = values(13 * width)..fillRange(0, width, 2);
            final w = values(width), b = values(width);
            const eps = 1e-5;
            final expected = Float32List(x.length);
            for (var i = 0; i < x.length; i += width) {
              final row = x.sublist(i, i + width);
              final mean = row.reduce((a, b) => a + b) / width;
              var variance = 0.0;
              for (final value in row) {
                variance += (value - mean) * (value - mean);
              }
              final scale = 1 / math.sqrt(variance / width + eps);
              for (var j = 0; j < width; j++) {
                expected[i + j] = (row[j] - mean) * scale * w[j] + b[j];
              }
            }
            final actual = nativeVisionLayerNorm(x, w, b, eps);
            expect(
              Uint32List.sublistView(actual),
              orderedEquals(Uint32List.sublistView(expected)),
            );
          }
        },
      );

      test(
        'projector GELU preserves rounding and view bounds, $threads threads',
        () {
          NativeKernels.load(null, threads: threads);
          final x = values(12347)..setAll(1, [-1000, -0.0, 0, 1000]);
          final expected = Float32List.fromList(x);
          for (var i = 1; i < x.length - 1; i++) {
            final v = x[i], a = v.abs() / math.sqrt2;
            final t = 1 / (1 + 0.3275911 * a);
            final polynomial =
                ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
                            0.284496736) *
                        t +
                    0.254829592) *
                t;
            final erf = 1 - polynomial * math.exp(-a * a);
            expected[i] = 0.5 * v * (1 + (v < 0 ? -erf : erf));
          }
          nativeVisionGelu(Float32List.sublistView(x, 1, x.length - 1));
          expect(
            Uint32List.sublistView(x),
            orderedEquals(Uint32List.sublistView(expected)),
          );
        },
      );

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

      test(
        'SiLU handles tile tails and rounding boundaries, $threads threads',
        () {
          NativeKernels.load(null, threads: threads);
          for (final count in [1, 255, 256, 257, 1025, 4099]) {
            final storage = values(count + 2);
            final gate = Float32List.sublistView(storage, 1, count + 1);
            final up = values(count);
            // These inputs place SiLU on opposite sides of float32 midpoints
            // within a few dozen binary64 ULPs on Apple silicon.
            gate[0] = 10.384642601013184;
            gate[count - 1] = -0.8966186046600342;
            if (count > 256) {
              gate[255] = -0.0;
              gate[256] = 0.29185619950294495;
            }
            if (count > 1024) {
              gate.setAll(768, [-80, 80, -81, 81, -1000, 1000, 1e-39, -1e-39]);
            }
            final expected = Float32List.fromList(storage);
            for (var i = 0; i < count; i++) {
              expected[i + 1] = gate[i] / (1 + math.exp(-gate[i]));
              expected[i + 1] *= up[i];
            }
            nativeVisionSilu(gate, up);
            expect(
              Uint32List.sublistView(storage),
              orderedEquals(Uint32List.sublistView(expected)),
              reason: 'count $count',
            );
          }
        },
      );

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
      expect(
        () => nativeVisionResizeRgb(
          Uint8List(12),
          height: 2,
          width: 2,
          starts: Int32List.fromList([0]),
          offsets: Int32List.fromList([0, 1]),
          weights: Int32List.fromList([1]),
          precision: 0,
          vertical: false,
        ),
        throwsArgumentError,
      );
      expect(
        () => nativeVisionResizeRgb(
          Uint8List(12),
          height: 2,
          width: 2,
          starts: Int32List.fromList([1]),
          offsets: Int32List.fromList([0, 2]),
          weights: Int32List.fromList([1, 1]),
          precision: 1,
          vertical: false,
        ),
        throwsArgumentError,
      );
      expect(
        () => nativeVisionResizeRgb(
          Uint8List(12),
          height: 2,
          width: 2,
          starts: Int32List.fromList([0, 0]),
          offsets: Int32List.fromList([0, 2, 1]),
          weights: Int32List.fromList([1]),
          precision: 1,
          vertical: true,
        ),
        throwsArgumentError,
      );
    });

    for (final threads in [1, 4]) {
      test('RGB resize matches Dart fixed-point arithmetic bit for bit, '
          '$threads threads', () {
        NativeKernels.load(null, threads: threads);
        expect(NativeKernels.instance.visionResize, isTrue);
        for (final (h, w, outLen, vertical, precision, scale) in [
          (7, 13, 5, false, 14, 1),
          (19, 113, 11, true, 16, 1), // row_bytes = 339 > 256 tile
          (5, 11, 23, false, 15, 1), // upscale
          // Large weights exercise the int64 accumulator fallback.
          (3, 4, 2, false, 24, 1 << 20),
          (4, 5, 2, true, 24, 1 << 20),
        ]) {
          final src = Uint8List.fromList([
            for (var i = 0; i < h * w * 3; i++) (i * 53 + 17) & 0xff,
          ]);
          final axisLen = vertical ? h : w;
          final starts = Int32List(outLen);
          final offsets = Int32List(outLen + 1);
          final weightsList = <int>[];
          for (var i = 0; i < outLen; i++) {
            final start = i % axisLen;
            final count = math.min(4, axisLen - start);
            starts[i] = start;
            for (var k = 0; k < count; k++) {
              // Include negative weights and overshoot past 255.
              final sign = k == 0 ? -1 : 1;
              weightsList.add(sign * ((k + 1) * 1900 + i * 31) * scale);
            }
            offsets[i + 1] = weightsList.length;
          }
          final weights = Int32List.fromList(weightsList);
          final actual = nativeVisionResizeRgb(
            src,
            height: h,
            width: w,
            starts: starts,
            offsets: offsets,
            weights: weights,
            precision: precision,
            vertical: vertical,
          );
          final outH = vertical ? outLen : h;
          final outW = vertical ? w : outLen;
          final expected = Uint8List(outH * outW * 3);
          final half = 1 << (precision - 1);
          for (var y = 0; y < outH; y++) {
            for (var x = 0; x < outW; x++) {
              final pos = vertical ? y : x;
              final start = starts[pos];
              final lo = offsets[pos], hi = offsets[pos + 1];
              for (var c = 0; c < 3; c++) {
                var sum = half;
                for (var k = lo; k < hi; k++) {
                  final idx = vertical
                      ? ((start + k - lo) * w + x) * 3 + c
                      : (y * w + start + k - lo) * 3 + c;
                  sum += src[idx] * weights[k];
                }
                expected[(y * outW + x) * 3 + c] = (sum >> precision).clamp(
                  0,
                  255,
                );
              }
            }
          }
          expect(actual, orderedEquals(expected));
        }
      });
    }

    test('native RGB resize reproduces every upstream image oracle hash', () {
      NativeKernels.load(null, threads: 4);
      expect(NativeKernels.instance.visionResize, isTrue);
      final oracle =
          jsonDecode(
                File(
                  'test/fixtures/vision/image_oracle.json',
                ).readAsStringSync(),
              )
              as Map<String, Object?>;
      for (final item in oracle['cases'] as List) {
        final c = item as Map<String, Object?>;
        final h = c['height'] as int, w = c['width'] as int;
        final processor = Lfm3ImageProcessor(
          patchSize: c['patch_size'] as int,
          minPixels: c['min_pixels'] as int,
          maxPixels: c['max_pixels'] as int,
        );
        final rgb = Uint8List.fromList([
          for (var i = 0; i < h * w * 3; i++) (i * 37 + (i ~/ 7) * 13) % 256,
        ]);
        final result = processor.prepareRgb(rgb, height: h, width: w);
        final bytes = ByteData(result.pixelValues.lengthInBytes);
        for (var i = 0; i < result.pixelValues.length; i++) {
          bytes.setFloat32(i * 4, result.pixelValues[i], Endian.little);
        }
        expect(
          sha256.convert(bytes.buffer.asUint8List()).toString(),
          c['sha256'],
          reason: c['name'] as String,
        );
      }
    });
  }, skip: NativeKernels.isAvailable ? false : 'native kernels unavailable');
}
