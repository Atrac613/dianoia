// Thinking budgets, loop guards and the presence penalty in a ChatSession.
// Runs on the synthetic backbone of the vision fixture, on the native CPU
// kernels.
import 'dart:io';
import 'dart:typed_data';

import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

import 'support/vision_model_fixture.dart';

void main() {
  group('long reasoning', () {
    late Directory root;
    late TextModel model;
    late BpeTokenizer tokenizer;

    setUpAll(() async {
      root = Directory.systemTemp.createTempSync('dianoia-reasoning-');
      await prepareVisionFixture(root);
      final backbone = '${root.path}/backbone';
      model = await TextModel.load(
        backbone,
        maxSeq: 256,
        maxChunk: 4,
        weights: WeightFormat.q8,
        q8CachePath: '$backbone/lfm3-q8.cache',
      );
      tokenizer = BpeTokenizer.load(backbone);
    });

    tearDownAll(() {
      model.close();
      root.deleteSync(recursive: true);
    });

    setUp(() => model.reset());

    const cutoff = '\n</think>\n';
    // Three of the same token in a row.
    const triple = RepetitionGuard(maxPeriod: 1, minRepeats: 3, minTokens: 3);
    final hi = {'role': 'user', 'content': 'hi'};
    // Every token but [token] suppressed: a reply that repeats [token]
    // until something stops it (end tokens are never suppressed).
    Set<int> onlyToken(int token) => {
      for (var i = 0; i < model.config.vocabSize; i++)
        if (i != token) i,
    };
    // 'A': with only it allowed, the synthetic model keeps choosing it over
    // its end token, with or without a cutoff before it. Many tokens do;
    // pick another if the fixture changes and this one stops.
    const repeated = 65;

    test('a thinking budget closes the reasoning with the cutoff', () async {
      final session = ChatSession(
        model,
        tokenizer,
        maxNew: 24,
        enableThinking: true,
        thinkingBudget: 5,
        thinkingCutoff: cutoff,
      );
      final turn = await session.send(hi);
      final ids = tokenizer.encode(turn.text);
      final cut = tokenizer.encode(cutoff);
      expect(turn.thinkingCut, isTrue);
      expect(turn.stoppedOnRepetition, isFalse);
      expect(ids.sublist(5, 5 + cut.length), cut);
      expect(turn.reply.reasoning, isNotNull);
      expect(turn.generatedTokens, 24);
    });

    test('a loop in the reasoning closes it like the budget', () async {
      final session = ChatSession(
        model,
        tokenizer,
        maxNew: 24,
        enableThinking: true,
        thinkingCutoff: cutoff,
        repetitionGuard: triple,
      );
      final turn = await session.send(
        hi,
        suppressedTokens: onlyToken(repeated),
      );
      final cut = tokenizer.encode(cutoff);
      expect(turn.thinkingCut, isTrue);
      // The answer repeats the same token, which ends the reply.
      expect(turn.stoppedOnRepetition, isTrue);
      expect(tokenizer.encode(turn.text), [
        ...List.filled(3, repeated),
        ...cut,
        ...List.filled(3, repeated),
      ]);
    });

    test('a loop in the answer ends the reply', () async {
      final session = ChatSession(
        model,
        tokenizer,
        maxNew: 120,
        repetitionGuard: const RepetitionGuard(),
      );
      final turn = await session.send(
        hi,
        suppressedTokens: onlyToken(repeated),
      );
      expect(turn.stoppedOnRepetition, isTrue);
      expect(turn.thinkingCut, isFalse);
      // The default guard waits for 32 repeated tokens.
      expect(tokenizer.encode(turn.text), List.filled(32, repeated));
    });

    test('a cut with no room left in the context is not reported', () async {
      final session = ChatSession(
        model,
        tokenizer,
        maxNew: 24,
        enableThinking: true,
        thinkingBudget: 1,
        thinkingCutoff: cutoff,
      );
      final empty = session.promptIds([
        {'role': 'user', 'content': ''},
      ]).length;
      // A prompt that leaves the cutoff no room after one reasoning token.
      final long = {
        'role': 'user',
        'content': 'a' * (model.maxSeq - 3 - empty),
      };
      expect(session.promptIds([long]).length, model.maxSeq - 3);
      expect(tokenizer.encode(cutoff).length, greaterThanOrEqualTo(2));
      final turn = await session.send(
        long,
        suppressedTokens: onlyToken(repeated),
      );
      expect(turn.thinkingCut, isFalse);
      expect(turn.generatedTokens, 1);
      expect(turn.text, isNot(contains('</think>')));
    });

    test('a budget must leave room below maxNew', () {
      for (final budget in [0, 24, 30]) {
        expect(
          () => ChatSession(
            model,
            tokenizer,
            maxNew: 24,
            enableThinking: true,
            thinkingBudget: budget,
          ),
          throwsArgumentError,
        );
      }
    });

    test('without a guard or budget the reply runs on', () async {
      final session = ChatSession(model, tokenizer, maxNew: 24);
      final turn = await session.send(hi);
      expect(turn.generatedTokens, 24);
      expect(turn.thinkingCut, isFalse);
      expect(turn.stoppedOnRepetition, isFalse);
    });

    test('a presence penalty keeps the reply from repeating tokens', () async {
      final session = ChatSession(
        model,
        tokenizer,
        maxNew: 40,
        sampling: const SamplingParams(presencePenalty: 1000),
        repetitionGuard: triple,
      );
      final turn = await session.send(hi);
      final ids = tokenizer.encode(turn.text);
      expect(turn.generatedTokens, 40);
      expect(turn.stoppedOnRepetition, isFalse);
      expect(ids.toSet(), hasLength(ids.length));
    });
    group('checkLine', () {
      // Only 'B' and newline allowed: greedy replies of several short lines.
      Set<int> lines() => {
        for (var i = 0; i < model.config.vocabSize; i++)
          if (i != 66 && i != 10) i,
      };

      test('rewinding a line restores the state at its start', () async {
        final logits = <Float32List>[];
        var calls = 0;
        int? lineStart;
        int? rewound;
        final session = ChatSession(model, tokenizer, maxNew: 30);
        final turn = await session.send(
          hi,
          suppressedTokens: lines(),
          onLogits: (l) => logits.add(Float32List.fromList(l)),
          // Accepts the first line and rejects the second once.
          checkLine: (reply) {
            calls++;
            if (calls == 1) lineStart = logits.length - 1;
            if (calls == 2) rewound = logits.length;
            return calls != 2;
          },
        );
        expect(turn.rejectedLines, 1);
        expect(turn.stoppedOnCheck, isFalse);
        // The logits right after the rewind are those the line began with.
        expect(logits[rewound!], orderedEquals(logits[lineStart!]));
        expect(model.history.length, turn.promptTokens + turn.generatedTokens);
      });

      test('a line that fails with no retries left ends the reply', () async {
        final session = ChatSession(model, tokenizer, maxNew: 30);
        final seen = <String>[];
        final turn = await session.send(
          hi,
          suppressedTokens: lines(),
          checkLine: (_) => false,
          lineRetries: 0,
          onText: (text) {
            seen.add(text);
            return true;
          },
        );
        expect(turn.stoppedOnCheck, isTrue);
        expect(turn.rejectedLines, 1);
        expect(turn.text, isEmpty);
        expect(seen.last, isEmpty);
        expect(model.history.length, turn.promptTokens);
      });

      test('sampled retries keep only lines that pass', () async {
        final session = ChatSession(
          model,
          tokenizer,
          maxNew: 40,
          sampling: const SamplingParams(temperature: 1, seed: 3),
        );
        bool short(String reply) =>
            reply.trimRight().split('\n').every((l) => l.length <= 1);
        final turn = await session.send(
          hi,
          suppressedTokens: lines(),
          checkLine: short,
          lineRetries: 20,
        );
        expect(turn.rejectedLines, greaterThan(0));
        final complete = turn.text.substring(
          0,
          turn.text.lastIndexOf('\n') + 1,
        );
        expect(short(complete), isTrue);
      });

      test('the last line is checked when the reply ends', () async {
        // Hot sampling of 'B' alone ends replies a few tokens in, at
        // end-of-reply and with no newline.
        ChatSession session() => ChatSession(
          model,
          tokenizer,
          maxNew: 60,
          sampling: const SamplingParams(temperature: 1.5, seed: 6),
        );
        final onlyB = {
          for (var i = 0; i < model.config.vocabSize; i++)
            if (i != 66) i,
        };
        final plain = await session().send(hi, suppressedTokens: onlyB);
        expect(plain.text, 'BBBB');

        model.reset();
        final checked = <String>[];
        final turn = await session().send(
          hi,
          suppressedTokens: onlyB,
          checkLine: (reply) {
            checked.add(reply);
            return reply.trimRight().length <= 1;
          },
          lineRetries: 20,
        );
        expect(checked.first, 'BBBB\n');
        expect(checked, everyElement(endsWith('\n')));
        expect(turn.rejectedLines, greaterThan(0));
        expect(turn.text.length, lessThanOrEqualTo(1));

        model.reset();
        final stopped = await session().send(
          hi,
          suppressedTokens: onlyB,
          checkLine: (_) => false,
          lineRetries: 0,
        );
        expect(stopped.stoppedOnCheck, isTrue);
        expect(stopped.text, isEmpty);
      });

      test('a restart samples as a session seeded for it', () async {
        final onlyB = {
          for (var i = 0; i < model.config.vocabSize; i++)
            if (i != 66) i,
        };
        ChatSession session(int seed) => ChatSession(
          model,
          tokenizer,
          maxNew: 60,
          sampling: SamplingParams(temperature: 1.5, seed: seed),
        );
        final fresh = await session(
          6 + 104729,
        ).send(hi, suppressedTokens: onlyB, checkLine: (_) => true);

        model.reset();
        var calls = 0;
        final turn = await session(6).send(
          hi,
          suppressedTokens: onlyB,
          // Rejects the first line once; with no retries the reply
          // starts over, and then every line passes.
          checkLine: (_) => ++calls > 1,
          lineRetries: 0,
          restarts: 1,
        );
        expect(turn.restarts, 1);
        expect(turn.stoppedOnCheck, isFalse);
        expect(turn.rejectedLines, 1);
        // The first try had only the rejected line, which is not kept.
        expect(turn.discardedTokens, 0);
        expect(turn.text, fresh.text);
        expect(model.history.length, turn.promptTokens + turn.generatedTokens);
      });

      test('a reply stops once its restarts run out', () async {
        // Seed 2 writes a line on every try, so every try is rejected
        // (others may end a try with an empty reply, which has no line).
        final session = ChatSession(
          model,
          tokenizer,
          maxNew: 30,
          sampling: const SamplingParams(temperature: 1, seed: 2),
        );
        final turn = await session.send(
          hi,
          suppressedTokens: lines(),
          checkLine: (_) => false,
          lineRetries: 1,
          restarts: 2,
        );
        expect(turn.stoppedOnCheck, isTrue);
        expect(turn.restarts, 2);
        expect(turn.rejectedLines, 6);
        expect(turn.text, isEmpty);
        expect(model.history.length, turn.promptTokens);
      });

      test('restarts need a line check and sampling', () async {
        final sampled = ChatSession(
          model,
          tokenizer,
          sampling: const SamplingParams(temperature: 1, seed: 1),
        );
        expect(() => sampled.send(hi, restarts: 1), throwsArgumentError);
        expect(
          () => sampled.send(hi, checkLine: (_) => true, restarts: -1),
          throwsArgumentError,
        );
        final greedy = ChatSession(model, tokenizer);
        expect(
          () => greedy.send(hi, checkLine: (_) => true, restarts: 1),
          throwsArgumentError,
        );
      });

      test('inserted text is fed as part of the reply', () async {
        final logits = <Float32List>[];
        final session = ChatSession(model, tokenizer, maxNew: 20);
        final turn = await session.send(
          hi,
          suppressedTokens: lines(),
          onLogits: (l) => logits.add(Float32List.fromList(l)),
          insert: (reply) => reply.endsWith('B') ? '=+' : null,
        );
        final plus = tokenizer.encode('=+').length;
        expect(turn.text, matches(RegExp(r'^(B=\+|\n)*(B|B=|B=\+)?$')));
        expect(turn.text, contains('B=+'));
        expect(turn.insertedTokens, '=+'.allMatches(turn.text).length * plus);
        // One onLogits per token fed, after the prompt's.
        expect(logits, hasLength(1 + turn.generatedTokens));
        expect(model.history.length, turn.promptTokens + turn.generatedTokens);
      });

      test('a line ended by inserted text is checked and rewound', () async {
        var calls = 0;
        final checked = <String>[];
        // Greedy, with a seed for the sampled retry.
        final session = ChatSession(
          model,
          tokenizer,
          maxNew: 30,
          sampling: const SamplingParams(seed: 1),
        );
        final turn = await session.send(
          hi,
          suppressedTokens: lines(),
          insert: (reply) => reply.endsWith('B') ? '=\n' : null,
          // Rejects the second line once.
          checkLine: (reply) {
            checked.add(reply);
            return ++calls != 2;
          },
        );
        expect(checked, everyElement(endsWith('\n')));
        expect(turn.rejectedLines, 1);
        // The reply keeps the lines that passed, in order. The retry
        // continues from the first line: one new line on it, not a third.
        expect(checked, hasLength(greaterThan(2)));
        expect(turn.text, startsWith('B=\n'));
        final passed = [...checked]..removeAt(1);
        expect(turn.text, startsWith(passed.last));
        expect(checked[2], startsWith(checked[0]));
        expect('\n'.allMatches(checked[2]).length, 2);
        expect(model.history.length, turn.promptTokens + turn.generatedTokens);
      });

      test('a stop on the end of a line waits for its check', () async {
        // The newline sampled, or inserted after each 'B'.
        for (final inserting in [false, true]) {
          final checked = <String>[];
          final session = ChatSession(
            model,
            tokenizer,
            maxNew: 30,
            sampling: const SamplingParams(seed: 1),
          );
          final turn = await session.send(
            hi,
            suppressedTokens: lines(),
            insert: inserting
                ? (reply) => reply.endsWith('B') ? '=\n' : null
                : null,
            // Rejects the first line once.
            checkLine: (reply) {
              checked.add(reply);
              return checked.length > 1;
            },
            // Stops once a line ends.
            onText: (text) => !text.endsWith('\n'),
          );
          expect(turn.rejectedLines, 1, reason: 'inserting: $inserting');
          expect(checked, hasLength(2));
          expect(turn.text, checked.last);
          expect(
            model.history.length,
            turn.promptTokens + turn.generatedTokens,
          );
        }
      });

      test('a negative retry count is refused', () {
        expect(
          () => ChatSession(model, tokenizer).send(hi, lineRetries: -1),
          throwsArgumentError,
        );
      });
    });
  }, skip: NativeKernels.isAvailable ? false : 'requires native kernels');
}
