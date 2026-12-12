/// Generated word problems of a chosen number of steps, with known
/// answers, for seeing whether what helps the running-sum canary
/// (reasoning_canary.dart) helps when the model has to set up each
/// calculation itself (tool/word_problem_canary.dart).
///
/// A problem follows one stock of goods through [WordProblem.steps]
/// changes: deliveries, sales, boxes bought or sold, growth, and sharing
/// out. Each change takes one calculation, mostly with three-digit
/// numbers, so a long problem is a long chain of small setups and sums.
library;

import 'dart:math' as math;

import 'calculator.dart';

/// What went wrong in a reply, as far as can be told from its text.
enum WordProblemError {
  /// No `Answer:` line, and no number to take as the answer.
  noAnswer,

  /// A calculation `expression = result` whose result is wrong.
  arithmetic,

  /// Every calculation right, yet the answer is wrong: the setup was.
  setup,
}

final class WordProblem {
  /// With [shares] off, no step splits the stock among branches: models
  /// misread that step more than any other (docs/long_reasoning.md), so
  /// leaving it out shows what length alone does.
  WordProblem(this.steps, {required this.seed, this.shares = true})
    : assert(steps > 0) {
    final random = math.Random(seed * 7919 + steps);
    final place = _places[random.nextInt(_places.length)];
    final (plural, singular) = _goods[random.nextInt(_goods.length)];
    var stock = 200 + random.nextInt(800);
    final sentences = ['${place.$1} has $stock $plural.'];
    var made = 0;
    while (made < steps) {
      final kind = random.nextInt(6);
      final String sentence;
      switch (kind) {
        case 0:
          final b = 100 + random.nextInt(900);
          stock += b;
          sentence = 'Then ${place.$2} receives $b more.';
        case 1:
          if (stock < 150) continue;
          final b = 50 + random.nextInt(stock - 100);
          stock -= b;
          sentence = 'Then ${place.$2} sells $b of them.';
        case 2:
          final k = 2 + random.nextInt(8);
          final b = 11 + random.nextInt(89);
          stock += k * b;
          sentence =
              'Then ${place.$2} buys $k boxes with $b $plural in each box.';
        case 3:
          final k = 2 + random.nextInt(8);
          final most = (stock - 1) ~/ k;
          if (most < 11) continue;
          final b = 11 + random.nextInt(math.min(most, 99) - 10);
          stock -= k * b;
          sentence =
              'Then ${place.$2} ships out $k crates with $b $plural in '
              'each crate.';
        case 4:
          if (stock > 3000) continue;
          final k = 2 + random.nextInt(2);
          stock *= k;
          sentence =
              'Then the number of $plural ${k == 2 ? 'doubles' : 'triples'}.';
        default:
          if (!shares) continue;
          final divisors = [
            for (var k = 2; k <= 9; k++)
              if (stock % k == 0) k,
          ];
          if (divisors.isEmpty) continue;
          final k = divisors[random.nextInt(divisors.length)];
          stock ~/= k;
          sentence =
              'Then ${place.$2} splits the $plural equally among $k '
              'branches and keeps one share.';
      }
      sentences.add(sentence);
      made++;
    }
    question =
        'How many $plural does ${place.$2} have now? Count each '
        '$singular.';
    this.sentences = List.unmodifiable(sentences);
    text = '${sentences.join(' ')} $question';
    answer = stock;
  }

  final int steps;
  final int seed;
  final bool shares;

  /// The problem, one sentence a change.
  late final String text;

  /// The sentences of [text] before its question: the starting stock,
  /// then one a change.
  late final List<String> sentences;
  late final String question;

  /// [text] one sentence a line, the changes numbered from 1:
  /// `Start: …`, `1: Then …`, …, `Question: …`.
  String get numberedText => [
    'Start: ${sentences.first}',
    for (var i = 1; i < sentences.length; i++) '$i: ${sentences[i]}',
    'Question: $question',
  ].join('\n');
  late final int answer;

  static const _places = [
    ('A warehouse', 'the warehouse'),
    ('A library', 'the library'),
    ('A farm', 'the farm'),
    ('A bakery', 'the bakery'),
    ('A toy shop', 'the shop'),
  ];

  static const _goods = [
    ('crayons', 'crayon'),
    ('books', 'book'),
    ('eggs', 'egg'),
    ('cookies', 'cookie'),
    ('marbles', 'marble'),
  ];

  /// The user message: the problem and how to write the work. The form
  /// is asked for with or without a calculator, so that the calculator
  /// alone differs between runs. With [example], a worked example shows
  /// the form, which non-thinking small models need: they copy a bare
  /// example line such as `345 + 120 = 465` into their answer. Without
  /// it the form is only described, since reasoning cut short by a
  /// thinking budget tends to answer the example first.
  ///
  /// With [numbered], the problem comes one numbered sentence a line
  /// ([numberedText]) and the work is asked for one line a sentence,
  /// starting with its number, so that the model can see which sentence
  /// it is on, as numbering the inputs did for the running sum. The
  /// worked example is not numbered, so the two do not go together. The
  /// sample line is tied to a sentence of another problem: a bare sample
  /// line was copied into replies as if it were part of this problem, and
  /// describing the line without any sample broke the form instead.
  String prompt({bool example = true, bool numbered = false}) {
    if (numbered && example) {
      throw ArgumentError('a numbered prompt has no worked example');
    }
    if (numbered) {
      return 'Solve the problem one numbered sentence at a time. For each '
          'sentence write one line that starts with its number, then the '
          'calculation from the count before it, an equals sign and the '
          'new count. For example, if sentence 3 of another problem said '
          '"Then the shop ships out 6 crates with 30 pens in each crate." '
          'and the count before it was 1186, that line would be '
          '"3: 1186 - 6 * 30 = 1006". End with "Answer:" and the number.\n\n'
          'Problem:\n$numberedText';
    }
    return 'Solve the problem step by step. Write each calculation on its '
        'own line as an expression, an equals sign and its result, and end '
        'with "Answer:" and the number'
        '${example ? ', as in this example' : ''}.'
        '\n\n'
        '${example ? _example : ''}'
        'Problem: $text';
  }

  static const _example =
      'Example problem: A shop has 120 pens. Then the shop sells 45 of '
      'them. Then the shop buys 3 boxes with 12 pens in each box. How many '
      'pens does the shop have now?\n'
      '120 - 45 = 75\n'
      '3 * 12 = 36\n'
      '75 + 36 = 111\n'
      'Answer: 111\n\n';

  static final _answer = RegExp(r'Answer:\**\s*\$?\s*(-?[\d,]+(?:\.\d+)?)');
  static final _anyNumber = RegExp(r'-?\d[\d,]*(?:\.\d+)?');
  static final _result = RegExp(r'^\s*\$?\s*(-?[\d,]+(?:\.\d+)?)');

  /// The answer given most often among [answers], for self-consistency:
  /// solve a problem several times and keep the commonest answer. A tie
  /// goes to the answer that reached the count first; replies with no
  /// answer (null) do not vote. Null when no reply gave one.
  static num? majority(Iterable<num?> answers) {
    final counts = <num, int>{};
    num? best;
    for (final answer in answers) {
      if (answer == null) continue;
      final count = counts[answer] = (counts[answer] ?? 0) + 1;
      if (best == null || count > counts[best]!) best = answer;
    }
    return best;
  }

  static final _numberedLine = RegExp(r'^\s*\**(\d+)\**\s*:\s*(.*)$');
  static final _plainNumber = RegExp(r'\d[\d,]*(?:\.\d+)?');

  static num? _parse(String number) => num.tryParse(number.replaceAll(',', ''));

  /// The numbers a line for sentence [k] may use besides the count before
  /// it: those written in the sentence, 2 when it doubles the stock and 3
  /// when it triples it, and their products (`9 * 56` written as 504).
  Set<num> _sentenceNumbers(int k) {
    final sentence = sentences[k];
    final numbers = [
      for (final m in _plainNumber.allMatches(sentence)) _parse(m.group(0)!)!,
      if (sentence.contains('doubles')) 2,
      if (sentence.contains('triples')) 3,
    ];
    return {
      ...numbers,
      for (var i = 0; i < numbers.length; i++)
        for (var j = i + 1; j < numbers.length; j++) numbers[i] * numbers[j],
    };
  }

  /// The count a numbered line ends with: the number after its last `=`.
  static num? _lineResult(String body) {
    final at = body.lastIndexOf('=');
    if (at < 0) return null;
    final m = _plainNumber.firstMatch(body.substring(at + 1));
    return m == null ? null : _parse(m.group(0)!);
  }

  /// Checks the line [answer] ends with, for [ChatSession.send]'s
  /// `checkLine` on a [numbered] prompt. [answer] is the answer part of
  /// the reply so far (after `</think>` with thinking), up to and
  /// including the newline of the line to check.
  ///
  /// It needs only the problem, not its answer. A line `k: …` passes when
  /// k follows the numbered line before it (1 for the first), its
  /// calculation starts from the count that line ended with (the starting
  /// stock for 1), every other number in it comes from sentence k (2 for
  /// doubles, 3 for triples, or a product of two of them), there is at
  /// least one, and an `=` gives the new count; of calculations joined by
  /// `;` the last counts. An `Answer:` after numbered lines passes when the last of
  /// them was the last sentence and the answer is its count. Other lines
  /// pass. This rejects a skipped or repeated sentence, a sentence left
  /// out of the calculation (`922 = 922`) and a number from nowhere
  /// (`2022 - 1`), but not every misreading.
  bool checkNumberedLine(String answer) {
    final lines = answer.split('\n');
    if (lines.length < 2) return true;
    final line = lines[lines.length - 2];
    // The numbered line before this one, and the count it ended with.
    int? lastK;
    num? lastCount;
    for (final earlier in lines.take(lines.length - 2)) {
      final m = _numberedLine.firstMatch(earlier);
      if (m == null) continue;
      lastK = int.parse(m.group(1)!);
      lastCount = _lineResult(m.group(2)!);
    }
    final answerMatch = _answer.firstMatch(line);
    if (answerMatch != null && !_numberedLine.hasMatch(line)) {
      if (lastK == null) return true;
      return lastK == sentences.length - 1 &&
          _parse(answerMatch.group(1)!) == lastCount;
    }
    final m = _numberedLine.firstMatch(line);
    if (m == null) return true;
    final k = int.parse(m.group(1)!);
    if (k < 1 || k >= sentences.length || k != (lastK ?? 0) + 1) return false;
    final before = lastK == null
        ? _parse(_plainNumber.firstMatch(sentences.first)!.group(0)!)
        : lastCount;
    // Of `5 * 56 = 280; 2369 + 280 = 2649`, the last calculation counts.
    final body = m.group(2)!.split(';').last;
    final equals = body.indexOf('=');
    if (equals < 0 || _lineResult(body) == null) return false;
    final used = [
      for (final n in _plainNumber.allMatches(body.substring(0, equals)))
        _parse(n.group(0)!),
    ];
    if (used.length < 2 || used.first != before) return false;
    final allowed = _sentenceNumbers(k);
    return used.skip(1).every(allowed.contains);
  }

  /// Grades a whole reply.
  WordProblemGrade grade(String reply) {
    final text = reply.contains('</think>')
        ? reply.substring(reply.lastIndexOf('</think>') + 8)
        : reply;
    num? given;
    final answers = _answer.allMatches(text).toList();
    final source = answers.isNotEmpty
        ? answers.last.group(1)
        : _anyNumber.allMatches(text).lastOrNull?.group(0);
    if (source != null) given = num.tryParse(source.replaceAll(',', ''));
    var calculations = 0;
    var wrong = 0;
    for (final line in text.split('\n')) {
      for (
        var at = line.indexOf('=');
        at >= 0;
        at = line.indexOf('=', at + 1)
      ) {
        final value = Calculator.evaluateTail(line.substring(0, at));
        final result = _result.firstMatch(line.substring(at + 1));
        if (value == null || result == null) continue;
        calculations++;
        final written = double.parse(result.group(1)!.replaceAll(',', ''));
        if ((written - value).abs() > 0.01 * math.max(1, value.abs() / 1000)) {
          wrong++;
        }
      }
    }
    final correct = given != null && given == answer;
    return WordProblemGrade(
      correct: correct,
      given: given,
      calculations: calculations,
      wrongCalculations: wrong,
      error: correct
          ? null
          : given == null
          ? WordProblemError.noAnswer
          : wrong > 0
          ? WordProblemError.arithmetic
          : WordProblemError.setup,
    );
  }
}

final class WordProblemGrade {
  const WordProblemGrade({
    required this.correct,
    required this.given,
    required this.calculations,
    required this.wrongCalculations,
    required this.error,
  });

  final bool correct;

  /// The reply's answer: its last `Answer:`, or else its last number.
  final num? given;

  /// Calculations written as `expression = result`, and those wrong.
  final int calculations;
  final int wrongCalculations;

  /// Why the answer is wrong; null when it is right. A wrong calculation
  /// counts first, even when the answer was wrong for another reason too.
  final WordProblemError? error;

  Map<String, Object?> toJson() => {
    'correct': correct,
    'given': given,
    'calculations': calculations,
    'wrong_calculations': wrongCalculations,
    'error': error?.name,
  };
}
