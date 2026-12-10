import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

void main() {
  group('WordProblem', () {
    test('the same seed gives the same problem', () {
      final a = WordProblem(6, seed: 3);
      final b = WordProblem(6, seed: 3);
      expect(a.text, b.text);
      expect(a.answer, b.answer);
      expect(WordProblem(6, seed: 4).text, isNot(a.text));
    });

    test('has one sentence a step and a positive answer', () {
      for (var seed = 1; seed <= 50; seed++) {
        final p = WordProblem(8, seed: seed);
        expect(RegExp(r'Then ').allMatches(p.text), hasLength(8));
        expect(p.answer, greaterThan(0));
      }
    });

    test('grades answers and tells arithmetic from setup', () {
      final p = WordProblem(2, seed: 1);
      final right = p.grade('1 + 1 = 2\nAnswer: ${p.answer}');
      expect(right.correct, isTrue);
      expect(right.error, isNull);
      expect(right.calculations, 1);
      final slip = p.grade('1 + 1 = 3\nAnswer: ${p.answer + 1}');
      expect(slip.error, WordProblemError.arithmetic);
      expect(slip.wrongCalculations, 1);
      final setup = p.grade('1 + 1 = 2\n**Answer:** ${p.answer + 1}');
      expect(setup.error, WordProblemError.setup);
      expect(setup.given, p.answer + 1);
      expect(p.grade('I am not sure.').error, WordProblemError.noAnswer);
      expect(p.grade('It is ${p.answer}.').correct, isTrue);
      expect(
        p.grade('<think>Answer: 1</think>Answer: ${p.answer}').correct,
        isTrue,
      );
    });

    test('the prompt shows the worked example only when asked', () {
      final p = WordProblem(3, seed: 2);
      expect(p.prompt(), contains('Answer: 111'));
      expect(p.prompt(), endsWith(p.text));
      expect(p.prompt(example: false), isNot(contains('111')));
      expect(p.prompt(example: false), endsWith(p.text));
    });

    test('a numbered prompt has a line a sentence and no example', () {
      final p = WordProblem(3, seed: 2);
      final lines = p.numberedText.split('\n');
      expect(lines, hasLength(5));
      expect(lines.first, 'Start: ${p.sentences.first}');
      expect(lines[2], startsWith('2: Then '));
      expect(lines.last, 'Question: ${p.question}');
      expect(p.prompt(example: false, numbered: true), endsWith(lines.last));
      expect(p.prompt(example: false, numbered: true), isNot(contains('111')));
      expect(() => p.prompt(numbered: true), throwsArgumentError);
    });

    test('without shares no step splits the stock', () {
      for (var seed = 1; seed <= 50; seed++) {
        final p = WordProblem(16, seed: seed, shares: false);
        expect(p.text, isNot(contains('branches')));
        expect(RegExp(r'Then ').allMatches(p.text), hasLength(16));
      }
      // The default still splits now and then, as before.
      expect(
        [for (var seed = 1; seed <= 20; seed++) WordProblem(8, seed: seed).text]
            .any((t) => t.contains('keeps one share')),
        isTrue,
      );
    });

    test('a numbered line reads as its calculation', () {
      expect(Calculator.complete('1: 920 + 7 * 38 ='), ' 1186');
      expect(Calculator.complete('12: 1186 - 6 * 30 ='), ' 1006');
    });

    test('majority keeps the commonest answer, ties to the first', () {
      expect(WordProblem.majority([3, 5, 5, null, 3, 5]), 5);
      // 2 reaches two votes before 7 does.
      expect(WordProblem.majority([7, 2, 2, 7]), 2);
      expect(WordProblem.majority([4, null]), 4);
      expect(WordProblem.majority([null, null]), isNull);
      expect(WordProblem.majority([]), isNull);
    });
  });
}
