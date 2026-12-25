// The state-reuse check of chatbench, on the synthetic backbone of the vision
// fixture. It runs on the reference kernels, a setting of the whole process,
// so it must leave the earlier selection in place, also when it fails.
import 'dart:io';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/gpu_host.dart';
import 'support/vision_model_fixture.dart';

void main() {
  final native = NativeKernels.isAvailable;

  for (final gpu in [false, true]) {
    group(
      'chatbench on the ${gpu ? 'GPU' : 'CPU'}',
      () {
        late Directory root;
        late TextModel model;
        late BpeTokenizer tokenizer;

        setUpAll(() async {
          root = Directory.systemTemp.createTempSync('dianoia-chatbench-');
          await prepareVisionFixture(root);
          final backbone = '${root.path}/backbone';
          NativeKernels.load(null, threads: 4);
          model = await TextModel.load(
            backbone,
            maxSeq: 2048,
            weights: WeightFormat.q8,
            q8CachePath: '$backbone/lfm3-q8.cache',
            gpu: gpu,
          );
          tokenizer = BpeTokenizer.load(backbone);
        });

        tearDownAll(() async {
          await model.close();
          root.deleteSync(recursive: true);
        });

        const spec = <String, Object?>{
          'tools': <String, Object?>{},
          'cases': [
            {'prompt': 'hi', 'expect': null},
          ],
        };
        (bool, int, int) kernels() => (
          gpu && GpuForward.matrixChunks,
          GpuForward.attentionSplitFrom,
          nativeAttentionSplitFrom,
        );
        Future<Map<String, Object?>> run(String statePath) =>
            chatBench(model, tokenizer, spec, (_) {}, statePath: statePath);

        test('finds reused state equal and restores the kernels', () async {
          final before = kernels();
          final record = await run('${root.path}/chat.state');
          expect(record['identical_logits'], isTrue);
          expect(kernels(), before);
        });

        test('restores the kernels when the check fails', () async {
          final before = kernels();
          await expectLater(
            run('${root.path}/missing/chat.state'),
            throwsA(isA<FileSystemException>()),
          );
          expect(kernels(), before);
        });
      },
      skip: !native
          ? 'requires native kernels'
          : !gpu
          ? false
          : !hostHasGpu
          ? noGpuSkip
          : !gpuStarts
          ? gpuDoesNotStartSkip
          : false,
    );
  }
}
