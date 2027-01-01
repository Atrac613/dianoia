import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/synthetic_vision.dart';

void _near(Float32List actual, List expected, String stage) {
  expect(actual.length, expected.length, reason: stage);
  var maxError = 0.0;
  for (var i = 0; i < actual.length; i++) {
    final value = (expected[i] as num).toDouble();
    final error = (actual[i] - value).abs();
    maxError = math.max(maxError, error);
    expect(
      actual[i].isFinite && error <= 2e-5 + 2e-5 * value.abs(),
      isTrue,
      reason: '$stage index $i: ${actual[i]} vs $value, max error $maxError',
    );
  }
}

void main() {
  final oracle =
      jsonDecode(
            File('test/fixtures/vision/encoder_oracle.json').readAsStringSync(),
          )
          as Map<String, Object?>;
  late Directory directory;
  late Lfm3VisionEncoder encoder;
  setUp(() {
    directory = Directory.systemTemp.createTempSync('dianoia_vision_encoder');
    File(
      '${directory.path}/config.json',
    ).writeAsStringSync(jsonEncode(oracle['config']));
    writeSyntheticVisionWeights(
      '${directory.path}/model.safetensors',
      oracle['shapes'] as Map<String, Object?>,
    );
    encoder = Lfm3VisionEncoder.load(directory.path);
  });
  tearDown(() => directory.deleteSync(recursive: true));

  for (final item in oracle['cases'] as List) {
    final c = item as Map<String, Object?>;
    final grid = (c['grid'] as List).cast<int>();
    test('upstream encoder and projector intermediate outputs: $grid', () {
      final stages = c['stages'] as Map<String, Object?>;
      final seen = <String>[];
      final image = syntheticVisionImage(grid[0], grid[1]);
      final input = Float32List.fromList(image.pixelValues);
      final result = encoder.encode(
        image,
        capture: (stage, rows) {
          _near(rows, stages[stage] as List, stage);
          seen.add(stage);
          // Observers receive snapshots, not mutable model state.
          rows.fillRange(0, rows.length, double.nan);
        },
      );
      expect(seen, ['embedding', 'layer.0', 'layer.1', 'layer.2', 'projected']);
      expect(result.length, image.imageTokens * encoder.config.text.hiddenSize);
      _near(result, stages['projected'] as List, 'result');
      expect(image.pixelValues, orderedEquals(input));
      expect(encoder.encode(image), orderedEquals(result));
    });
  }

  test('async encoding preserves outputs and yields between stages', () async {
    final input = syntheticVisionImage(4, 6);
    final expected = encoder.encode(input);
    var yielded = false;
    Future<void>.delayed(Duration.zero, () => yielded = true);
    final progress = <(int, int)>[];
    final actual = await encoder.encodeAsync(
      input,
      onProgress: (completed, total) => progress.add((completed, total)),
    );
    expect(progress, [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]);
    expect(yielded, isTrue);
    expect(actual, orderedEquals(expected));
  });

  test('async encoding stops at cancellation before the next layer', () async {
    var cancelled = false;
    final seen = <String>[];
    await expectLater(
      encoder.encodeAsync(
        syntheticVisionImage(4, 6),
        capture: (stage, rows) {
          seen.add(stage);
          if (stage == 'layer.0') cancelled = true;
        },
        checkCancelled: () {
          if (cancelled) throw StateError('cancelled');
        },
      ),
      throwsStateError,
    );
    expect(seen, ['embedding', 'layer.0']);
  });

  test('without native matrices the encoder stays on the CPU', () {
    expect(encoder.useGpu(), isFalse);
    expect(encoder.onGpu, isFalse);
  });

  test('mismatched preprocessing and nonfinite pixels are rejected', () {
    expect(
      () => encoder.encode(syntheticVisionImage(2, 2, patch: 4)),
      throwsArgumentError,
    );
    final image = syntheticVisionImage(2, 2);
    image.pixelValues[0] = double.nan;
    expect(() => encoder.encode(image), throwsArgumentError);
  });

  test('closed encoder rejects encode and encodeAsync immediately', () async {
    encoder.close();
    final bad = syntheticVisionImage(2, 2);
    bad.pixelValues[0] = double.nan;
    expect(() => encoder.encode(bad), throwsStateError);
    await expectLater(encoder.encodeAsync(bad), throwsStateError);
  });

  test('missing and incorrect weight shapes fail while loading', () {
    final shapes = Map<String, Object?>.from(oracle['shapes'] as Map);
    shapes.remove('model.multi_modal_projector.linear_2.bias');
    writeSyntheticVisionWeights('${directory.path}/model.safetensors', shapes);
    expect(() => Lfm3VisionEncoder.load(directory.path), throwsArgumentError);
    shapes['model.multi_modal_projector.linear_2.bias'] = [1];
    writeSyntheticVisionWeights('${directory.path}/model.safetensors', shapes);
    expect(() => Lfm3VisionEncoder.load(directory.path), throwsArgumentError);
  });
}
