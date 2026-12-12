// GPU attention split by blocks of keys (attention_split, attention_merge)
// against the whole kernel, through a Qwen3 model deep enough into its cache
// to split, and past what the whole kernel holds in threadgroup memory,
// where it attends by tiles of keys (attention_long). Point DIANOIA_QWEN3_DIR at a Qwen3 bundle holding its Q8 cache
// (qwen3-q8.cache, written by `dianoia pack`) to run it.
import 'dart:io';
import 'dart:math' as math;

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

void main() {
  final dir = Platform.environment['DIANOIA_QWEN3_DIR'];
  final cache = dir == null ? null : '$dir/qwen3-q8.cache';
  final skip = cache == null || !File(cache).existsSync()
      ? 'set DIANOIA_QWEN3_DIR to a Qwen3 bundle with qwen3-q8.cache'
      : null;

  for (final kv in KvCacheFormat.values) {
    test(
      'split attention matches the whole kernel, ${kv.name} cache',
      () async {
        if (!NativeKernels.isLoaded) NativeKernels.load(null);
        final model = await TextModel.load(
          dir!,
          maxSeq: 1024,
          weights: WeightFormat.q8,
          q8CachePath: cache,
          gpu: true,
          kvCache: kv,
        );
        final from = GpuForward.attentionSplitFrom;
        final block = GpuForward.attentionBlock;
        try {
          const depth = 700;
          final prompt = [
            for (var i = 0; i < depth; i++) 1000 + (7 * i) % 9000,
          ];
          for (var i = 0; i < depth; i += 256) {
            await model.forward(
              prompt.sublist(i, math.min(depth, i + 256)),
              computeLogits: false,
            );
          }
          // One token, and a chunk whose tokens see different numbers of keys.
          Future<List<double>> logits(List<int> tokens) async {
            await model.restorePromptPrefix([...prompt, 0]);
            await model.forward(tokens);
            return List.of(model.logits);
          }

          for (final tokens in [
            [5000],
            [5000, 5001, 5002],
          ]) {
            GpuForward.attentionSplitFrom = 0;
            final whole = await logits(tokens);
            for (final b in [
              GpuForward.minAttentionBlock,
              GpuForward.maxAttentionBlock,
            ]) {
              GpuForward.attentionSplitFrom = 512;
              GpuForward.attentionBlock = b;
              final split = await logits(tokens);
              var worst = 0.0;
              for (var i = 0; i < whole.length; i++) {
                worst = math.max(worst, (whole[i] - split[i]).abs());
              }
              // A half cache rounds each new K and V row, so a last-bit change
              // in one layer's attention can move a row of the next by a step
              // of a half (2^-11 relative): 1e-3 then, not float32's 1e-4.
              final tolerance = kv == KvCacheFormat.f16 ? 2e-3 : 1e-4;
              expect(
                worst,
                lessThan(tolerance),
                reason: '$tokens, blocks of $b',
              );
            }
          }
        } finally {
          GpuForward.attentionSplitFrom = from;
          GpuForward.attentionBlock = block;
          await model.close();
        }
      },
      skip: skip,
    );
  }

  for (final kv in KvCacheFormat.values) {
    test('tiled attention past threadgroup memory matches the split, '
        '${kv.name} cache', () async {
      if (!NativeKernels.isLoaded) NativeKernels.load(null);
      // 32 KB of threadgroup memory hold 8,160 scores.
      const depth = 9000;
      final model = await TextModel.load(
        dir!,
        maxSeq: depth + 64,
        weights: WeightFormat.q8,
        q8CachePath: cache,
        gpu: true,
        kvCache: kv,
      );
      final from = GpuForward.attentionSplitFrom;
      try {
        final prompt = [for (var i = 0; i < depth; i++) 1000 + (7 * i) % 9000];
        for (var i = 0; i < depth; i += 256) {
          await model.forward(
            prompt.sublist(i, math.min(depth, i + 256)),
            computeLogits: false,
          );
        }
        Future<List<double>> logits(List<int> tokens) async {
          await model.restorePromptPrefix([...prompt, 0]);
          await model.forward(tokens);
          return List.of(model.logits);
        }

        for (final tokens in [
          [5000],
          [5000, 5001, 5002],
        ]) {
          GpuForward.attentionSplitFrom = 0;
          final tiled = await logits(tokens);
          GpuForward.attentionSplitFrom = 512;
          final split = await logits(tokens);
          var worst = 0.0;
          for (var i = 0; i < tiled.length; i++) {
            worst = math.max(worst, (tiled[i] - split[i]).abs());
          }
          final tolerance = kv == KvCacheFormat.f16 ? 2e-3 : 1e-4;
          expect(worst, lessThan(tolerance), reason: '$tokens');
        }
      } finally {
        GpuForward.attentionSplitFrom = from;
        await model.close();
      }
    }, skip: skip);
  }
}
