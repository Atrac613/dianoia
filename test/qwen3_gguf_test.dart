// Importing Qwen3 GGUFs (Q8_0, Q4_K_M, Q5_K_M, untied output.weight):
// tiny synthetic checkpoints written as llama.cpp lays them out.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/gguf_fixture.dart';
import 'support/synthetic_qwen3.dart';

void main() {
  test(
    'dequantizeQ4K matches ggml super-block layout across all 8 sub-blocks',
    () {
      // 2 super-blocks (512 values) so first > 0 and offset > 0 are exercised too.
      final data = Uint8List(2 * 144);
      final view = ByteData.sublistView(data);
      // Block 1 (at byte 144): d = 0.5 (0x3800), dmin = 0.25 (0x3400).
      const b1 = 144;
      view.setUint16(b1, 0x3800, Endian.little);
      view.setUint16(b1 + 2, 0x3400, Endian.little);
      // Scales and mins covering both j < 4 and j >= 4 (with high 2 bits set).
      final scales = [3, 17, 45, 63, 12, 37, 51, 62];
      final mins = [1, 19, 33, 55, 5, 28, 49, 60];
      for (var j = 0; j < 4; j++) {
        data[b1 + 4 + j] = scales[j] & 63;
        data[b1 + 4 + j + 4] = mins[j] & 63;
      }
      for (var j = 4; j < 8; j++) {
        data[b1 + 4 + j + 4] = (scales[j] & 0x0f) | ((mins[j] & 0x0f) << 4);
        data[b1 + 4 + j - 4] |= (scales[j] >> 4) << 6;
        data[b1 + 4 + j] |= (mins[j] >> 4) << 6;
      }
      for (var i = 0; i < 128; i++) {
        final lo = (i * 3 + 1) & 0x0f;
        final hi = (i * 5 + 7) & 0x0f;
        data[b1 + 16 + i] = lo | (hi << 4);
      }

      final out = Float32List(260);
      dequantizeQ4K(data, 1, 1, out, 4);
      for (var g = 0; g < 4; g++) {
        final d1 = 0.5 * scales[2 * g];
        final m1 = 0.25 * mins[2 * g];
        final d2 = 0.5 * scales[2 * g + 1];
        final m2 = 0.25 * mins[2 * g + 1];
        for (var l = 0; l < 32; l++) {
          final byte = data[b1 + 16 + 32 * g + l];
          expect(out[4 + 64 * g + l], closeTo(d1 * (byte & 0x0f) - m1, 1e-6));
          expect(
            out[4 + 64 * g + 32 + l],
            closeTo(d2 * (byte >> 4) - m2, 1e-6),
          );
        }
      }
    },
  );

  test(
    'dequantizeQ5K matches ggml super-block layout with all 8 high-bit planes',
    () {
      final data = Uint8List(176);
      final view = ByteData.sublistView(data);
      view.setUint16(0, 0x3800, Endian.little); // d = 0.5
      view.setUint16(2, 0x3400, Endian.little); // dmin = 0.25
      final scales = [2, 14, 39, 61, 9, 34, 48, 59];
      final mins = [4, 11, 29, 52, 7, 22, 43, 63];
      for (var j = 0; j < 4; j++) {
        data[4 + j] = scales[j] & 63;
        data[4 + j + 4] = mins[j] & 63;
      }
      for (var j = 4; j < 8; j++) {
        data[4 + j + 4] = (scales[j] & 0x0f) | ((mins[j] & 0x0f) << 4);
        data[4 + j - 4] |= (scales[j] >> 4) << 6;
        data[4 + j] |= (mins[j] >> 4) << 6;
      }
      for (var l = 0; l < 32; l++) {
        data[16 + l] = (l * 19 + 5) & 0xff; // qh
      }
      for (var i = 0; i < 128; i++) {
        data[48 + i] = ((i * 7 + 3) & 0x0f) | (((i * 11 + 2) & 0x0f) << 4);
      }

      final out = Float32List(256);
      dequantizeQ5K(data, 0, 1, out, 0);
      for (var g = 0; g < 4; g++) {
        final d1 = 0.5 * scales[2 * g];
        final m1 = 0.25 * mins[2 * g];
        final d2 = 0.5 * scales[2 * g + 1];
        final m2 = 0.25 * mins[2 * g + 1];
        final u1 = 1 << (2 * g);
        final u2 = 1 << (2 * g + 1);
        for (var l = 0; l < 32; l++) {
          final byte = data[48 + 32 * g + l];
          final qh = data[16 + l];
          final q1 = (byte & 0x0f) + ((qh & u1) != 0 ? 16 : 0);
          final q2 = (byte >> 4) + ((qh & u2) != 0 ? 16 : 0);
          expect(out[64 * g + l], closeTo(d1 * q1 - m1, 1e-6));
          expect(out[64 * g + 32 + l], closeTo(d2 * q2 - m2, 1e-6));
        }
      }
    },
  );

  test('Q8_0 blocks split into values and widened scales', () {
    final values = Float32List.fromList([
      for (var i = 0; i < 64; i++) (i - 20) / 16,
    ]);
    final blocks = quantizeQ8_0(values);
    final m = splitQ8_0(blocks, 2, 32);
    expect(m.format, 'q8');
    final qs = Int8List.sublistView(m.qsBytes);
    final scales = Float32List.sublistView(m.scaleBytes);
    for (var b = 0; b < 2; b++) {
      expect(scales[b], halfToDouble(blocks[34 * b] | blocks[34 * b + 1] << 8));
      for (var k = 0; k < 32; k++) {
        expect(qs[32 * b + k], Int8List.sublistView(blocks)[34 * b + 2 + k]);
        expect(qs[32 * b + k] * scales[b], closeTo(values[32 * b + k], 0.02));
      }
    }
  });

  group('import', () {
    late Directory root;
    setUpAll(() {
      root = Directory.systemTemp.createTempSync('dianoia-qwen3-gguf-');
      writeSyntheticQwen3('${root.path}/hf');
      writeSyntheticQwen3Gguf('${root.path}/hf', '${root.path}/model.gguf');
      NativeKernels.load(null, threads: 2);
    });
    tearDownAll(() => root.deleteSync(recursive: true));

    test('keeps the GGUF values and opens with LocalModel', () async {
      final bundle = '${root.path}/bundle';
      final lines = importGguf(
        '${root.path}/model.gguf',
        '${root.path}/hf',
        bundle,
      );
      // Vectors are exact; matrices differ from bf16 by Q8 rounding only.
      expect(lines, hasLength(13));
      for (final line in lines) {
        final [diff, family] = line.trim().split(RegExp(r'\s+'));
        expect(
          double.parse(diff),
          family.contains('norm') ? 0 : lessThan(0.02),
          reason: family,
        );
      }
      expect(
        Directory(
          bundle,
        ).listSync().map((e) => e.uri.pathSegments.last).toSet(),
        {
          'config.json',
          'tokenizer.json',
          'model.safetensors',
          'qwen3-q8.cache',
        },
      );

      final cache = Q8Cache.open(
        '$bundle/qwen3-q8.cache',
        Q8Cache.keyFor(bundle),
      )!;
      final gguf = GgufFile.open('${root.path}/model.gguf');
      addTearDown(gguf.close);
      final blocks = gguf.bytes(gguf.tensors['blk.1.ffn_down.weight']!);
      final down = cache.matrix('model.layers.1.feed_forward.w2', 32, 64)!;
      expect(down.qsBytes, splitQ8_0(blocks, 32, 64).qsBytes);
      expect(down.scaleBytes, splitQ8_0(blocks, 32, 64).scaleBytes);

      final model = await LocalModel.load(
        bundle,
        backend: InferenceBackend.cpu,
        contextLength: 64,
        threads: 2,
      );
      addTearDown(model.close);
      final turn = await model.chat(maxNewTokens: 2).send({
        'role': 'user',
        'content': 'hi',
      });
      expect(turn.generatedTokens, greaterThan(0));
    });

    for (final (what, key, value) in [
      ('layers', 'num_hidden_layers', 3),
      ('RoPE base', 'rope_theta', 10000),
      ('norm epsilon', 'rms_norm_eps', 1e-5),
    ]) {
      test('rejects a GGUF of a Qwen3 with other $what', () {
        final other = '${root.path}/other-${what.replaceAll(' ', '-')}';
        Directory(other).createSync();
        for (final name in ['config.json', 'tokenizer.json']) {
          File('${root.path}/hf/$name').copySync('$other/$name');
        }
        final config = File('$other/config.json');
        final json = jsonDecode(config.readAsStringSync()) as Map;
        expect(json, contains(key));
        config.writeAsStringSync(jsonEncode({...json, key: value}));
        expect(
          () => importGguf('${root.path}/model.gguf', other, '${root.path}/x'),
          throwsA(isA<StateError>()),
        );
      });
    }

    test('parses the header of a GGUF over 1 GiB', () {
      // Phones view at most MappedFile.maxView bytes at once; the header
      // parse must not view the whole file. Sparse, so cheap on disk.
      final big = '${root.path}/big.gguf';
      File('${root.path}/model.gguf').copySync(big);
      File(big).openSync(mode: FileMode.append)
        ..truncateSync(MappedFile.maxView + 4096)
        ..closeSync();
      final gguf = GgufFile.open(big);
      addTearDown(gguf.close);
      expect(gguf.metadata['general.architecture'], 'qwen3');
      expect(gguf.tensors, contains('token_embd.weight'));
      final mapped = MappedFile.open(big)!;
      addTearDown(mapped.release);
      expect(
        () => mapped.bytes(0, MappedFile.maxView + 1),
        throwsArgumentError,
      );
    });

    test(
      'imports untied Q4_K_M Qwen3 GGUF preserving Q6_K tensors and runs on CPU and GPU',
      () async {
        final hf = '${root.path}/q4km-hf';
        writeSyntheticQwen3(hf, tieWordEmbeddings: false, hiddenSize: 256);
        final ggufPath = '${root.path}/q4km.gguf';
        writeSyntheticQwen3Gguf(
          hf,
          ggufPath,
          typeFor: (name, shape) {
            if (shape.length == 1) {
              if (name == 'blk.0.attn_norm.weight') return GgufType.f16;
              if (name == 'blk.1.attn_norm.weight') return GgufType.bf16;
              return GgufType.f32;
            }
            if (name == 'output.weight' ||
                name.endsWith('attn_v.weight') ||
                name == 'blk.1.ffn_down.weight') {
              return GgufType.q6K;
            }
            return GgufType.q4K;
          },
        );

        final bundle = '${root.path}/q4km-bundle';
        final lines = importGguf(ggufPath, hf, bundle);
        expect(lines, hasLength(14)); // 13 families + lm_head.weight
        for (final line in lines) {
          final [diff, family] = line.trim().split(RegExp(r'\s+'));
          final rel = double.parse(diff);
          if (family.contains('norm')) {
            expect(rel, lessThan(0.01), reason: family);
          } else if (family.contains('v_proj') || family == 'lm_head.weight') {
            expect(rel, lessThan(0.03), reason: family);
          } else {
            expect(rel, lessThan(0.15), reason: family);
          }
        }

        // Auto-detected Q4 bundle keeps Q4_K body as q4, preserves Q6_K body
        // tensors as q8, and stores both embed_tokens and lm_head as q8.
        expect(File('$bundle/qwen3-q4.cache').existsSync(), isTrue);
        final cache = Q8Cache.open(
          '$bundle/qwen3-q4.cache',
          Q8Cache.keyFor(bundle, weights: 'q4'),
        )!;
        addTearDown(cache.close);
        expect(
          cache.offsets('model.layers.0.self_attn.q_proj', 256, 256)?.format,
          'q4',
        );
        expect(
          cache.offsets('model.layers.0.self_attn.v_proj', 128, 256)?.format,
          'q8',
        );
        expect(
          cache.offsets('model.layers.0.feed_forward.w2', 256, 512)?.format,
          'q4',
        );
        expect(
          cache.offsets('model.layers.1.feed_forward.w2', 256, 512)?.format,
          'q8',
        );
        expect(
          cache.offsets('model.embed_tokens.weight', 272, 256)?.format,
          'q8',
        );
        expect(cache.offsets('lm_head.weight', 272, 256)?.format, 'q8');

        // Explicit weights=q8 converts the same Q4_K_M GGUF cleanly to qwen3-q8.cache.
        final q8Bundle = '${root.path}/q4km-as-q8';
        importGguf(ggufPath, hf, q8Bundle, weights: WeightFormat.q8);
        expect(File('$q8Bundle/qwen3-q8.cache').existsSync(), isTrue);
        final q8Cache = Q8Cache.open(
          '$q8Bundle/qwen3-q8.cache',
          Q8Cache.keyFor(q8Bundle, weights: 'q8'),
        )!;
        addTearDown(q8Cache.close);
        expect(
          q8Cache.offsets('model.layers.0.self_attn.q_proj', 256, 256)?.format,
          'q8',
        );

        // End-to-end CPU and GPU execution on the mixed Q4/Q8 untied bundle.
        // Compare GPU (float32 activations) against CPU with int8Inputs=false
        // for tight numerical parity, then restore default int8Inputs=true.
        NativeKernels.load(null, threads: 2, int8Inputs: false);
        addTearDown(() => NativeKernels.load(null, threads: 2));
        final cpuModel = await TextModel.load(
          bundle,
          maxSeq: 64,
          weights: WeightFormat.q4,
          q8CachePath: '$bundle/qwen3-q4.cache',
        );
        addTearDown(cpuModel.close);
        await cpuModel.forward([2, 3, 4], computeLogits: true);
        final cpuLogits = Float32List.fromList(cpuModel.logits);

        if (Platform.isMacOS || Platform.isIOS) {
          final gpuModel = await TextModel.load(
            bundle,
            maxSeq: 64,
            weights: WeightFormat.q4,
            q8CachePath: '$bundle/qwen3-q4.cache',
            gpu: true,
          );
          addTearDown(gpuModel.close);
          await gpuModel.forward([2, 3, 4], computeLogits: true);
          for (var i = 0; i < cpuLogits.length; i++) {
            expect(gpuModel.logits[i], closeTo(cpuLogits[i], 1e-3));
          }
        }

        NativeKernels.load(null, threads: 2);
        final local = await LocalModel.load(
          bundle,
          backend: InferenceBackend.cpu,
          contextLength: 64,
          threads: 2,
        );
        addTearDown(local.close);
        final turn = await local.chat(maxNewTokens: 2).send({
          'role': 'user',
          'content': 'hi',
        });
        expect(turn.generatedTokens, greaterThan(0));
      },
    );

    test('imports Q5_K_M Qwen3 GGUF with auto q8 and explicit q4 targets', () {
      final hf = '${root.path}/q5km-hf';
      writeSyntheticQwen3(hf, tieWordEmbeddings: true, hiddenSize: 256);
      final ggufPath = '${root.path}/q5km.gguf';
      writeSyntheticQwen3Gguf(
        hf,
        ggufPath,
        typeFor: (name, shape) {
          if (shape.length == 1) return GgufType.f32;
          return name == 'token_embd.weight' ? GgufType.q6K : GgufType.q5K;
        },
      );

      final autoBundle = '${root.path}/q5km-auto';
      final lines = importGguf(ggufPath, hf, autoBundle);
      expect(File('$autoBundle/qwen3-q8.cache').existsSync(), isTrue);
      for (final line in lines) {
        final [diff, family] = line.trim().split(RegExp(r'\s+'));
        expect(
          double.parse(diff),
          family.contains('norm') ? 0 : lessThan(0.05),
          reason: family,
        );
      }

      final q4Bundle = '${root.path}/q5km-q4';
      importGguf(ggufPath, hf, q4Bundle, weights: WeightFormat.q4);
      final cache = Q8Cache.open(
        '$q4Bundle/qwen3-q4.cache',
        Q8Cache.keyFor(q4Bundle, weights: 'q4'),
      )!;
      addTearDown(cache.close);
      expect(
        cache.offsets('model.layers.0.self_attn.q_proj', 256, 256)?.format,
        'q4',
      );
      expect(
        cache.offsets('model.embed_tokens.weight', 272, 256)?.format,
        'q8',
      );
    });

    test(
      'rejects tied/untied mismatches and unsupported ggml tensor types',
      () {
        // Untied GGUF with tied config.
        final untiedHf = '${root.path}/mismatch-untied-hf';
        writeSyntheticQwen3(untiedHf, tieWordEmbeddings: false);
        final untiedGguf = '${root.path}/mismatch-untied.gguf';
        writeSyntheticQwen3Gguf(untiedHf, untiedGguf);

        expect(
          () => importGguf(untiedGguf, '${root.path}/hf', '${root.path}/bad1'),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('untied output head'),
            ),
          ),
        );

        // Tied GGUF with untied config.
        expect(
          () => importGguf(
            '${root.path}/model.gguf',
            untiedHf,
            '${root.path}/bad2',
          ),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('GGUF lacks output.weight'),
            ),
          ),
        );

        // Unsupported ggml type (23 = IQ4_XS) reports the type id clearly.
        final unsupported = '${root.path}/unsupported.gguf';
        writeTestGguf(unsupported, {'general.architecture': 'qwen3'}, const []);
        // Patch a valid single-tensor GGUF with typeId = 23 manually.
        final bytes = BytesBuilder()..add(utf8.encode('GGUF'));
        void u32(int v) => bytes.add(
          (ByteData(4)..setUint32(0, v, Endian.little)).buffer.asUint8List(),
        );
        void u64(int v) => bytes.add(
          (ByteData(8)..setUint64(0, v, Endian.little)).buffer.asUint8List(),
        );
        void str(String s) {
          final b = utf8.encode(s);
          u64(b.length);
          bytes.add(b);
        }

        u32(3); // version
        u64(1); // tensorCount
        u64(0); // kvCount
        str('blk.0.attn_q.weight');
        u32(2);
        u64(256);
        u64(256);
        u32(23); // unsupported IQ4_XS
        u64(0);
        bytes.add(Uint8List((-bytes.length) % 32));
        File(unsupported).writeAsBytesSync(bytes.takeBytes());
        final gguf = GgufFile.open(unsupported);
        addTearDown(gguf.close);
        expect(
          () => gguf.tensorAny('blk.0.attn_q.weight', [256, 256]),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('unsupported ggml type 23'),
            ),
          ),
        );
      },
    );
  }, skip: NativeKernels.isAvailable ? false : 'requires native kernels');
}
