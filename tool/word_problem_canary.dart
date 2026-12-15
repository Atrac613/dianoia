/// Word problems of growing length (lib/src/word_problem.dart), solved
/// with or without a calculator writing each result
/// (lib/src/calculator.dart), to see whether taking the arithmetic off a
/// small model helps when it sets up every calculation itself.
///
/// Usage: `dart run tool/word_problem_canary.dart <bundle>`
///        `[--backend=auto|cpu|gpu] [--context=4096]`
///        `[--steps=2,4,6,8] [--problems=20] [--seed=1]`
///        `[--temperature=0.7] [--top-k=20] [--top-p=0.8]`
///        `[--thinking=off|on] [--budget=N] [--guard=off|on]`
///        `[--calculator=off|on] [--example=on|off] [--votes=1]`
///        `[--numbered=off|on] [--shares=on|off] [--check=off|on]`
///        `[--retries=4] [--attempts=1]`
///        `[--out=words.jsonl] [--keep-text=off|on]`
///
/// For each length in --steps it solves --problems problems, seeds from
/// --seed up, so that runs with and without --calculator see the same
/// problems. --budget and --guard bound the reasoning as
/// ChatSession.thinkingBudget and repetitionGuard do. --example=off
/// describes the form of the work without a worked example
/// (WordProblem.prompt). --numbered=on gives the problem one numbered
/// sentence a line and asks for one numbered line a sentence (no worked
/// example then); --shares=off leaves out the step that splits the
/// stock among branches. --check=on (with --numbered=on) checks each
/// numbered line of the answer as it ends (WordProblem.checkNumberedLine)
/// and has a rejected one sampled again, up to --retries times
/// (ChatSession.send's checkLine). --attempts=N (with --check=on) solves
/// a problem again from the start, with the seed the next vote would
/// have, when its reply stopped on a line it could not get past, up to N
/// replies in all; the last reply is graded, with the tokens and time of
/// all of them. --votes=N solves each problem N times with
/// different seeds and also grades the commonest answer
/// (WordProblem.majority); the first vote samples as a run without
/// --votes does, and a problem whose replies were cut short by Ctrl-C
/// is left out of the majority. Each reply prints a line and, with --out, appends a
/// JSON record; Ctrl-C ends after the reply in progress and prints a
/// summary per length.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:dianoia/lab.dart';

const _usage =
    'usage: dart run tool/word_problem_canary.dart <bundle> '
    '[--backend=auto|cpu|gpu] [--context=N] [--steps=2,4,6,8] '
    '[--problems=20] [--seed=1] [--temperature=0.7] [--top-k=20] '
    '[--top-p=0.8] [--thinking=off|on] [--budget=N] [--guard=off|on] '
    '[--calculator=off|on] [--example=on|off] [--votes=1] '
    '[--numbered=off|on] [--shares=on|off] [--check=off|on] [--retries=4] '
    '[--attempts=1] '
    '[--out=words.jsonl] [--keep-text=off|on]';

Never _fail(String message) {
  stderr
    ..writeln(message)
    ..writeln(_usage);
  exit(64);
}

Future<void> main(List<String> args) async {
  final positional = <String>[];
  final options = <String, String>{};
  for (final arg in args) {
    if (arg.startsWith('--') && arg.contains('=')) {
      final at = arg.indexOf('=');
      options[arg.substring(2, at)] = arg.substring(at + 1);
    } else {
      positional.add(arg);
    }
  }
  const known = {
    'backend',
    'context',
    'steps',
    'problems',
    'seed',
    'temperature',
    'top-k',
    'top-p',
    'thinking',
    'budget',
    'guard',
    'calculator',
    'example',
    'votes',
    'numbered',
    'shares',
    'check',
    'retries',
    'attempts',
    'out',
    'keep-text',
  };
  if (positional.length != 1) _fail('expected one bundle directory');
  final unknown = options.keys.toSet().difference(known);
  if (unknown.isNotEmpty) _fail('unknown options: ${unknown.join(', ')}');

  T parse<T>(String name, String fallback, T? Function(String) parser) =>
      parser(options[name] ?? fallback) ?? _fail('bad --$name');
  bool flag(String name) => switch (options[name] ?? 'off') {
    'on' => true,
    'off' => false,
    _ => _fail('--$name takes on or off'),
  };

  final backend = InferenceBackend.values
      .where((b) => b.name == (options['backend'] ?? 'auto'))
      .firstOrNull;
  if (backend == null) _fail('bad --backend');
  final context = options['context'] == null
      ? null
      : parse('context', '', int.tryParse);
  final ladder = parse('steps', '2,4,6,8', (s) {
    final steps = s.split(',').map(int.tryParse).toList();
    // Lengths stay under 1000, so that seed * 1000 + steps (the sampling
    // seed) is distinct for every problem.
    return steps.any((n) => n == null || n < 1 || n >= 1000)
        ? null
        : steps.cast<int>();
  });
  final problems = parse('problems', '20', int.tryParse);
  final firstSeed = parse('seed', '1', int.tryParse);
  final temperature = parse('temperature', '0.7', double.tryParse);
  final topK = parse('top-k', '20', int.tryParse);
  final topP = parse('top-p', '0.8', double.tryParse);
  final thinking = flag('thinking');
  final budget = options['budget'] == null
      ? null
      : parse('budget', '', int.tryParse);
  final guard = flag('guard') ? const RepetitionGuard() : null;
  final calculator = flag('calculator');
  final numbered = flag('numbered');
  final shares = options['shares'] == null || flag('shares');
  final example = options['example'] == null ? !numbered : flag('example');
  if (numbered && example) _fail('--numbered=on takes no worked example');
  final check = flag('check');
  if (check && !numbered) _fail('--check=on needs --numbered=on');
  final retries = parse('retries', '4', (s) {
    final n = int.tryParse(s);
    return n == null || n < 0 ? null : n;
  });
  final votes = parse('votes', '1', (s) {
    final n = int.tryParse(s);
    return n == null || n < 1 ? null : n;
  });
  final attempts = parse('attempts', '1', (s) {
    final n = int.tryParse(s);
    return n == null || n < 1 ? null : n;
  });
  if (attempts > 1 && !check) _fail('--attempts needs --check=on');
  if (attempts > 1 && votes > 1) _fail('--attempts and --votes do not mix');
  final out = options['out'] == null ? null : File(options['out']!);
  final keepText = flag('keep-text');

  stdout.writeln('loading ${positional.single} ...');
  final model = await LocalModel.load(
    positional.single,
    backend: backend,
    contextLength: context,
  );
  final settings = {
    'model': () {
      final parts = positional.single.split('/').where((p) => p.isNotEmpty);
      return parts.last == 'bundle' && parts.length > 1
          ? parts.elementAt(parts.length - 2)
          : parts.last;
    }(),
    'backend': model.backend.name,
    'context': model.contextLength,
    'temperature': temperature,
    'top_k': topK,
    'top_p': topP,
    'thinking': thinking,
    'budget': budget,
    'guard': guard != null,
    'calculator': calculator,
    'example': example,
    'votes': votes,
    'numbered': numbered,
    'shares': shares,
    'check': check,
    if (check) 'retries': retries,
    if (check) 'attempts': attempts,
  };
  stdout.writeln(
    'settings: ${settings.entries.map((e) => '${e.key}=${e.value}').join(' ')}',
  );

  var stopping = false;
  final sigint = ProcessSignal.sigint.watch().listen((_) {
    if (stopping) exit(130);
    stopping = true;
    stdout.writeln('\nstopping after this problem ...');
  });

  final records = <Map<String, Object?>>[];
  for (final steps in ladder) {
    for (var seed = firstSeed; seed < firstSeed + problems; seed++) {
      if (stopping) break;
      final problem = WordProblem(steps, seed: seed, shares: shares);
      final given = <num?>[];
      var interrupted = false;
      for (var vote = 0; vote < votes && !stopping; vote++) {
        final sw = Stopwatch()..start();
        late ChatTurn turn;
        var attempt = 0;
        var generated = 0;
        var inserted = 0;
        var rejectedLines = 0;
        // A reply that stops on a line it cannot get past starts over.
        for (; attempt < attempts; attempt++) {
          final session = model.chat(
            maxNewTokens: model.contextLength,
            sampling: SamplingParams(
              temperature: temperature,
              topK: topK,
              topP: topP,
              // A stride apart from ChatSession's retry seeds (7919).
              seed: seed * 1000 + steps + 104729 * (vote + attempt),
            ),
            enableThinking: thinking,
            thinkingBudget: budget,
            repetitionGuard: guard,
          );
          turn = await session.send(
            {
              'role': 'user',
              'content': problem.prompt(example: example, numbered: numbered),
            },
            insert: calculator ? Calculator.complete : null,
            // Lines in the reasoning pass; the answer's are checked.
            checkLine: check
                ? (reply) {
                    final end = reply.lastIndexOf('</think>');
                    if (thinking && end < 0) return true;
                    return problem.checkNumberedLine(
                      end < 0 ? reply : reply.substring(end + 8),
                    );
                  }
                : null,
            lineRetries: retries,
            onText: (text) async {
              // Let Ctrl-C through once a line (see reasoning_canary.dart).
              if (text.endsWith('\n')) {
                await Future<void>.delayed(Duration.zero);
              }
              return !stopping;
            },
          );
          generated += turn.generatedTokens;
          inserted += turn.insertedTokens;
          rejectedLines += turn.rejectedLines;
          if (!turn.stoppedOnCheck || stopping) break;
        }
        attempt = math.min(attempt + 1, attempts);
        final seconds = sw.elapsedMicroseconds / 1e6;
        final grade = problem.grade(turn.text);
        given.add(grade.given);
        interrupted = interrupted || stopping;
        stdout.writeln(
          '[N=$steps seed=$seed${votes > 1 ? ' vote=$vote' : ''}] '
          '${grade.correct ? '✓' : '✗'} '
          '${grade.given} (${problem.answer})  '
          '${grade.calculations - grade.wrongCalculations}/'
          '${grade.calculations} calculations right  '
          '$generated tok  ${seconds.toStringAsFixed(1)} s'
          '${check ? '  ↺$rejectedLines' : ''}'
          '${attempts > 1 ? '  ×$attempt' : ''}'
          '${turn.stoppedOnCheck ? '  stopped on check' : ''}'
          '${grade.error == null ? '' : '  ${grade.error!.name}'}',
        );
        final record = {
          'time': DateTime.now().toUtc().toIso8601String(),
          ...settings,
          'steps': steps,
          'seed': seed,
          'vote': vote,
          'answer': problem.answer,
          ...grade.toJson(),
          'interrupted': stopping,
          'prompt_tokens': turn.promptTokens,
          'generated_tokens': generated,
          'inserted_tokens': inserted,
          'thinking_cut': turn.thinkingCut,
          'rejected_lines': rejectedLines,
          'attempts': attempt,
          'stopped_on_check': turn.stoppedOnCheck,
          'seconds': seconds,
          if (keepText) 'problem': problem.text,
          if (keepText) 'text': turn.text,
        };
        records.add(record);
        out?.writeAsStringSync(
          '${jsonEncode(record)}\n',
          mode: FileMode.append,
        );
      }
      // A reply cut short by Ctrl-C does not vote.
      if (votes > 1 && given.length == votes && !interrupted) {
        final majority = WordProblem.majority(given);
        stdout.writeln(
          '[N=$steps seed=$seed majority] '
          '${majority == problem.answer ? '✓' : '✗'} $majority '
          '(${problem.answer})',
        );
      }
    }
  }
  await sigint.cancel();
  _summary(records, votes);
  await model.close();
}

/// How each length fared: replies, right answers, and wrong answers by
/// cause; with [votes] over one, also problems whose commonest answer
/// was right.
void _summary(List<Map<String, Object?>> records, int votes) {
  if (records.isEmpty) return;
  stdout.writeln(
    '\nsteps  replies  right  arithmetic  setup  no answer'
    '${votes > 1 ? '  problems  majority right' : ''}',
  );
  final lengths = {for (final r in records) r['steps']! as int}.toList()
    ..sort();
  for (final steps in lengths) {
    final rs = [
      for (final r in records)
        if (r['steps'] == steps) r,
    ];
    int count(String? error) => rs.where((r) => r['error'] == error).length;
    var line =
        '${'$steps'.padLeft(5)}  ${'${rs.length}'.padLeft(7)}  '
        '${'${count(null)}'.padLeft(5)}  '
        '${'${count('arithmetic')}'.padLeft(10)}  '
        '${'${count('setup')}'.padLeft(5)}  '
        '${'${count('noAnswer')}'.padLeft(9)}';
    if (votes > 1) {
      final bySeed = <int, List<Map<String, Object?>>>{};
      for (final r in rs) {
        (bySeed[r['seed']! as int] ??= []).add(r);
      }
      final complete = [
        for (final replies in bySeed.values)
          if (replies.length == votes &&
              replies.every((r) => r['interrupted'] != true))
            replies,
      ];
      final right = complete.where(
        (replies) =>
            WordProblem.majority([
              for (final r in replies) r['given'] as num?,
            ]) ==
            replies.first['answer'],
      );
      line +=
          '  ${'${complete.length}'.padLeft(8)}  '
          '${'${right.length}'.padLeft(14)}';
    }
    stdout.writeln(line);
  }
}
