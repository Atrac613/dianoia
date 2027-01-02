import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/dianoia.dart';
import 'package:dianoia/lab.dart'
    show
        AudioLiveTokenPolicy,
        GgufType,
        GpuForward,
        Lfm3AudioQ4Source,
        NativeKernels;
import 'package:test/test.dart';

import 'support/gguf_fixture.dart';
import 'support/gpu_host.dart';
import 'support/synthetic_tokenizer.dart';
import 'support/vision_model_fixture.dart';

Future<String> _prepareSyntheticAudioBundle(
  Directory root, {
  String name = 'bundle',
}) async {
  final work = Directory('${root.path}/${name}_work')..createSync();
  await prepareVisionFixture(work);
  final bundle = Directory('${root.path}/$name')..createSync();
  final language = '${bundle.path}/language';
  Directory('${work.path}/backbone').renameSync(language);
  writeSyntheticTokenizer(
    language,
    additionalSpecials: AudioLiveTokenPolicy.names
        .where((n) => !['<|im_end|>', '<|im_start|>'].contains(n))
        .toList(),
  );

  final enc =
      jsonDecode(
            File('test/fixtures/audio/encoder_oracle.json').readAsStringSync(),
          )
          as Map;
  final gen =
      jsonDecode(
            File(
              'test/fixtures/audio/generation_oracle.json',
            ).readAsStringSync(),
          )
          as Map;

  final metadata = <String, Object>{
    ...((enc['metadata'] as Map).cast<String, Object>()),
    ...((gen['metadata'] as Map).cast<String, Object>()),
    ...lfm3AudioSamplingMetadata,
  };
  final tensors = <(String, List<int>, GgufType, Uint8List)>[
    for (final t in enc['tensors'] as List)
      (
        t['name'] as String,
        (t['shape'] as List).cast<int>(),
        GgufType.values.byName(t['type'] as String),
        base64Decode(t['bytes'] as String),
      ),
    for (final t in gen['tensors'] as List)
      (
        t['name'] as String,
        (t['shape'] as List).cast<int>(),
        GgufType.values.byName(t['type'] as String),
        base64Decode(t['bytes'] as String),
      ),
  ];

  writeTestGguf(
    '${bundle.path}/${Lfm3AudioQ4Source.audio.name}',
    metadata,
    tensors,
  );
  return bundle.path;
}

Float32List _sinePcm(int samples, {double freq = 440.0}) {
  final out = Float32List(samples);
  for (var i = 0; i < samples; i++) {
    out[i] = 0.25 * math.sin(2 * math.pi * freq * i / 16000);
  }
  return out;
}

void main() {
  final supported = NativeKernels.isAvailable;

  group('LocalAudioModel', () {
    late Directory temp;
    late String bundleDir;

    setUp(() async {
      temp = Directory.systemTemp.createTempSync('dianoia-local-audio-');
      bundleDir = await _prepareSyntheticAudioBundle(temp);
    });

    tearDown(() {
      temp.deleteSync(recursive: true);
    });

    test('load rejects invalid directories before allocating', () async {
      final empty = Directory('${temp.path}/empty')..createSync();
      await expectLater(
        LocalAudioModel.load(empty.path, backend: InferenceBackend.cpu),
        throwsA(anyOf(isA<ArgumentError>(), isA<FileSystemException>())),
      );

      final noMmproj = Directory('${temp.path}/no_mmproj')..createSync();
      await prepareVisionFixture(noMmproj);
      Directory(
        '${noMmproj.path}/backbone',
      ).renameSync('${noMmproj.path}/language');
      await expectLater(
        LocalAudioModel.load(noMmproj.path, backend: InferenceBackend.cpu),
        throwsArgumentError,
      );
    });

    test(
      'transcribe, synthesize, live transcription, and conversation share one CPU model',
      () async {
        final audio = await LocalAudioModel.load(
          bundleDir,
          backend: InferenceBackend.cpu,
          contextLength: 512,
          threads: 2,
        );
        try {
          expect(audio.backend, InferenceBackend.cpu);
          expect(audio.encoderOnGpu, isFalse);
          expect(audio.generatorOnGpu, isFalse);
          expect(audio.contextLength, 512);
          expect(audio.variant, Lfm3SpeechVariant.audio);
          expect(audio.isClosed, isFalse);

          // Input validation before mutating state.
          await expectLater(
            audio.transcribe(Float32List(0)),
            throwsArgumentError,
          );
          await expectLater(
            audio.transcribe(_sinePcm(1600), samplingRate: 24000),
            throwsArgumentError,
          );
          await expectLater(
            audio.transcribe(_sinePcm(1600), maxTokens: 0),
            throwsArgumentError,
          );
          await expectLater(
            audio.transcribe(_sinePcm(1600), language: 'bad<|lang'),
            throwsArgumentError,
          );
          await expectLater(
            audio.transcribe(Float32List.fromList([0.0, double.nan])),
            throwsArgumentError,
          );

          // Single-clip transcription with streaming callback & early stop.
          final pcm = _sinePcm(16000);
          final seen = <String>[];
          final partial = await audio.transcribe(
            pcm,
            language: 'English',
            maxTokens: 6,
            onText: (text) {
              seen.add(text);
              return seen.length < 2;
            },
          );
          expect(partial.audioTokens, greaterThan(0));
          expect(partial.generatedTokens, lessThanOrEqualTo(2));
          if (partial.stopReason != 'eos') {
            expect(partial.stopReason, 'stopped');
            expect(seen.length, 2);
            expect(partial.text, seen.last);
          }

          // Full length-capped transcription.
          final full = await audio.transcribe(pcm, maxTokens: 4);
          expect(full.audioTokens, partial.audioTokens);
          expect(['eos', 'length'], contains(full.stopReason));
          expect(full.generatedTokens, lessThanOrEqualTo(4));

          // Cancellation during transcribe throws AudioRequestCancelled.
          final cancelling = audio.transcribe(
            pcm,
            maxTokens: 16,
            onText: (_) {
              audio.cancel();
              return true;
            },
          );
          await expectLater(cancelling, throwsA(isA<AudioRequestCancelled>()));

          // Speech synthesis reuses the same loaded model.
          final speech = await audio.synthesize('Hello', maxFrames: 2);
          expect(speech.sampleRate, 24000);
          expect(speech.frames, greaterThanOrEqualTo(0));
          expect(speech.samples.every((s) => s.isFinite), isTrue);

          // Live transcription holds exclusive lock until closed/finished.
          final updates = <LiveTranscriptionUpdate>[];
          final live = await audio.startLiveTranscription(
            onUpdate: updates.add,
          );
          expect(live.isClosed, isFalse);
          expect(live.isFinished, isFalse);

          // Concurrent operations are rejected while live session is active.
          await expectLater(audio.transcribe(pcm), throwsStateError);
          await expectLater(audio.synthesize('Hi'), throwsStateError);
          await expectLater(audio.startLiveTranscription(), throwsStateError);

          // Validation errors do not close the live session.
          await expectLater(
            live.addPcm(_sinePcm(1600), samplingRate: 8000),
            throwsArgumentError,
          );
          await expectLater(
            live.addPcm(Float32List.fromList([double.infinity])),
            throwsArgumentError,
          );
          expect(live.isClosed, isFalse);

          final step = await live.addPcm(_sinePcm(16000));
          expect(step.isFinal, isFalse);
          expect(live.receivedSamples, 16000);

          // Closing releases the exclusive lock cleanly.
          live.close();
          live.close();
          expect(live.isClosed, isTrue);
          await expectLater(live.addPcm(_sinePcm(1600)), throwsStateError);
          await expectLater(live.finish(), throwsStateError);

          // Live transcription cancel via parent model releases the lock too.
          final live2 = await audio.startLiveTranscription();
          await live2.addPcm(_sinePcm(4000));
          audio.cancel();
          expect(live2.isClosed, isTrue);

          // Voice conversation validation, cancellation, and cleanup.
          final voice = audio.conversation();
          expect(voice.turns, 0);
          expect(voice.historyTokens, 0);
          expect(voice.isClosed, isFalse);
          await expectLater(voice.send(Float32List(0)), throwsArgumentError);
          await expectLater(
            voice.send(_sinePcm(1600), samplingRate: 8000),
            throwsArgumentError,
          );
          await expectLater(
            voice.send(_sinePcm(1600), maxNewSlots: 0),
            throwsArgumentError,
          );
          final pendingTurn = voice.send(_sinePcm(4000), maxNewSlots: 12);
          voice.cancel();
          await expectLater(pendingTurn, throwsA(isA<AudioRequestCancelled>()));
          expect(voice.turns, 0);
          voice.clear();
          voice.close();
          voice.close();
          expect(voice.isClosed, isTrue);
          await expectLater(voice.send(_sinePcm(4000)), throwsStateError);

          // Model stays usable after voice session closes.
          final after = await audio.transcribe(pcm, maxTokens: 2);
          expect(after.audioTokens, partial.audioTokens);
        } finally {
          await audio.close();
        }

        // Idempotent close and StateError on every operation after close.
        expect(audio.isClosed, isTrue);
        await audio.close();
        await expectLater(audio.transcribe(_sinePcm(1600)), throwsStateError);
        await expectLater(audio.synthesize('Hello'), throwsStateError);
        await expectLater(audio.startLiveTranscription(), throwsStateError);
        expect(audio.conversation, throwsStateError);
      },
    );

    test(
      'GPU backend accelerates language, encoder, and generator with zero buffer leaks',
      () async {
        final liveBefore = GpuForward.liveBuffers;
        final audio = await LocalAudioModel.load(
          bundleDir,
          backend: InferenceBackend.gpu,
          contextLength: 512,
          threads: 2,
        );
        try {
          expect(audio.backend, InferenceBackend.gpu);
          expect(audio.encoderOnGpu, isTrue);
          expect(audio.generatorOnGpu, isTrue);
          expect(GpuForward.liveBuffers, greaterThan(liveBefore));

          final pcm = _sinePcm(16000);
          final transcript = await audio.transcribe(pcm, maxTokens: 4);
          expect(transcript.audioTokens, greaterThan(0));
          expect(transcript.generatedTokens, lessThanOrEqualTo(4));

          final speech = await audio.synthesize('Hello', maxFrames: 2);
          expect(speech.samples.every((s) => s.isFinite), isTrue);

          final live = await audio.startLiveTranscription();
          await live.addPcm(_sinePcm(16000));
          live.close();
        } finally {
          await audio.close();
        }
        expect(GpuForward.liveBuffers, liveBefore);
      },
      skip: gpuStarts ? false : gpuDoesNotStartSkip,
    );
  }, skip: supported ? false : 'native kernels unavailable');

  final realDir = Platform.environment['DIANOIA_LOCAL_AUDIO_DIR'];
  final clipsDir = Platform.environment['DIANOIA_LOCAL_AUDIO_CLIPS_DIR'];
  test(
    'real audio bundle runs ASR, LiveASR, TTS, and 2-turn voice conversation on GPU',
    () async {
      Float32List readF32(String path) {
        final bytes = File(path).readAsBytesSync();
        final data = ByteData.sublistView(bytes);
        final out = Float32List(bytes.lengthInBytes ~/ 4);
        for (var i = 0; i < out.length; i++) {
          out[i] = data.getFloat32(i * 4, Endian.little);
        }
        return out;
      }

      final liveBefore = GpuForward.liveBuffers;
      final audio = await LocalAudioModel.load(
        realDir!,
        backend: InferenceBackend.gpu,
      );
      try {
        expect(audio.backend, InferenceBackend.gpu);
        expect(audio.encoderOnGpu, isTrue);
        expect(audio.generatorOnGpu, isTrue);

        final en = readF32('$clipsDir/english.f32');
        final ja = readF32('$clipsDir/japanese.f32');
        final q1 = readF32('$clipsDir/conversation-question.f32');
        final q2 = readF32('$clipsDir/conversation-followup.f32');

        final enRes = await audio.transcribe(en, language: 'English');
        expect(enRes.text.trim(), isNotEmpty);
        expect(enRes.stopReason, 'eos');
        // ignore: avoid_print
        print('  [${audio.variant.name}] ASR(en): ${enRes.text}');

        final jaRes = await audio.transcribe(ja, language: 'Japanese');
        expect(jaRes.text.trim(), isNotEmpty);
        expect(jaRes.stopReason, 'eos');
        // ignore: avoid_print
        print('  [${audio.variant.name}] ASR(ja): ${jaRes.text}');

        final live = await audio.startLiveTranscription();
        for (var at = 0; at < en.length; at += 8000) {
          final end = math.min(at + 8000, en.length);
          await live.addPcm(Float32List.sublistView(en, at, end));
        }
        final liveFinal = await live.finish();
        expect(liveFinal.isFinal, isTrue);
        expect(liveFinal.text.trim(), isNotEmpty);
        expect(live.isFinished, isTrue);
        expect(live.isClosed, isTrue);
        // ignore: avoid_print
        print('  [${audio.variant.name}] LiveASR: ${liveFinal.text}');

        final tts = await audio.synthesize(
          'Hello from dianoia.',
          language: 'en',
          voice: 'male',
          maxFrames: 60,
        );
        expect(tts.frames, greaterThan(0));
        expect(tts.samples.length, tts.frames * 1920);
        // ignore: avoid_print
        print(
          '  [${audio.variant.name}] TTS: ${tts.frames} frames '
          '(${tts.seconds.toStringAsFixed(2)}s, ${tts.stopReason})',
        );

        final voice = audio.conversation();
        final r1 = await voice.send(q1, maxFrames: 80);
        expect(voice.turns, 1);
        expect(r1.text.trim(), isNotEmpty);
        expect(r1.frames, greaterThan(0));
        // ignore: avoid_print
        print(
          '  [${audio.variant.name}] Voice #1: ${r1.text} '
          '(${r1.frames} frames)',
        );

        final r2 = await voice.send(q2, maxFrames: 80);
        expect(voice.turns, 2);
        expect(voice.reusedTokens, greaterThan(0));
        expect(r2.text.trim(), isNotEmpty);
        expect(r2.frames, greaterThan(0));
        // ignore: avoid_print
        print(
          '  [${audio.variant.name}] Voice #2 (reused=${voice.reusedTokens}): '
          '${r2.text} (${r2.frames} frames)',
        );
        voice.close();
      } finally {
        await audio.close();
      }
      expect(GpuForward.liveBuffers, liveBefore);
    },
    skip: supported && gpuStarts && realDir != null && clipsDir != null
        ? false
        : 'set DIANOIA_LOCAL_AUDIO_DIR and DIANOIA_LOCAL_AUDIO_CLIPS_DIR',
  );
}
