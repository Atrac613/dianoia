/// A live canary for long reasoning: rounds of the running-sum task of
/// lib/src/reasoning_canary.dart, each longer than the last, graded line by
/// line as the reply streams in.
///
/// Usage: `dart run tool/reasoning_canary.dart <bundle>`
///        `[--backend=auto|cpu|gpu] [--context=4096]`
///        `[--steps=25,50,100,200,400] [--rounds=0] [--seed=1]`
///        `[--temperature=0.7] [--top-k=20] [--top-p=0.8]`
///        `[--presence-penalty=0] [--guard=off|on]`
///        `[--thinking=off|on] [--budget=N] [--stop-on-error=off|on]`
///        `[--verify=off|on] [--retries=4] [--restarts=0]`
///        `[--indexed=off|on] [--segment=0]`
///        `[--calculator=off|on]`
///        `[--out=canary.jsonl] [--keep-text=off|on]`
///
/// Rounds walk the --steps ladder, skipping lengths whose prompt and
/// answer do not fit the context, and start over at the bottom with the
/// next seed; --rounds=0 runs until Ctrl-C. A status line shows the round
/// as it goes: steps written, steps right since the first, and when and
/// how the first mistake came. With --verify=on each line is checked as it
/// is written and a wrong one is rewound and sampled again, up to
/// --retries times (ChatSession.send's checkLine); the round then ends at
/// the last right line, or with --restarts=N starts over from the prompt,
/// up to N times (ChatSession.send's restarts). Lengths in --steps must
/// differ by other than a multiple of 1000, since a round samples with
/// seed * 1000 + steps. --indexed=on labels each number in the prompt
/// with its step (RunningSumTask.indexed). --calculator=on writes each
/// sum for the model once it has written `a + b =`
/// (RunningSumTask.completeSum), leaving it the rest of the task.
/// --segment=N works a round N steps at a time, each segment in a fresh
/// conversation that lists only its own numbers and starts from the
/// total the reply reached (RunningSumTask.segmentPrompt); a length fits
/// the context when its longest segment does. Each finished round prints
/// a line and, with --out, appends a JSON record (with the reply's text
/// under --keep-text=on); Ctrl-C ends the round in progress and prints a
/// summary per length.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:dianoia/lab.dart';

const _usage =
    'usage: dart run tool/reasoning_canary.dart <bundle> '
    '[--backend=auto|cpu|gpu] [--context=N] [--steps=25,50,...] '
    '[--rounds=0] [--seed=1] [--temperature=0.7] [--top-k=20] [--top-p=0.8] '
    '[--presence-penalty=0] [--guard=off|on] [--thinking=off|on] '
    '[--budget=N] [--stop-on-error=off|on] [--verify=off|on] [--retries=4] '
    '[--restarts=0] [--segment=0] '
    '[--indexed=off|on] [--calculator=off|on] '
    '[--out=canary.jsonl] [--keep-text=off|on]';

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
    'rounds',
    'seed',
    'temperature',
    'top-k',
    'top-p',
    'presence-penalty',
    'guard',
    'thinking',
    'budget',
    'stop-on-error',
    'verify',
    'retries',
    'restarts',
    'segment',
    'indexed',
    'calculator',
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
  final ladder = parse('steps', '25,50,100,200,400', (s) {
    final steps = s.split(',').map(int.tryParse).toList();
    if (steps.any((n) => n == null || n < 1)) return null;
    // A round samples with seed * 1000 + steps: lengths a multiple of
    // 1000 apart would share seeds across rounds.
    final residues = {for (final n in steps) n! % 1000};
    return residues.length < steps.length ? null : steps.cast<int>();
  });
  final rounds = parse('rounds', '0', int.tryParse);
  var seed = parse('seed', '1', int.tryParse);
  final sampling = SamplingParams(
    temperature: parse('temperature', '0.7', double.tryParse),
    topK: parse('top-k', '20', int.tryParse),
    topP: parse('top-p', '0.8', double.tryParse),
    presencePenalty: parse('presence-penalty', '0', double.tryParse),
    seed: seed,
  );
  final guard = flag('guard') ? const RepetitionGuard() : null;
  final thinking = flag('thinking');
  final budget = options['budget'] == null
      ? null
      : parse('budget', '', int.tryParse);
  final stopOnError = flag('stop-on-error');
  final verify = flag('verify');
  final indexed = flag('indexed');
  final calculator = flag('calculator');
  final retries = parse('retries', '4', int.tryParse);
  if (retries < 0) _fail('--retries must not be negative');
  final restarts = parse('restarts', '0', int.tryParse);
  if (restarts < 0) _fail('--restarts must not be negative');
  if (restarts > 0 && !verify) _fail('--restarts needs --verify=on');
  if (restarts > 0 && sampling.temperature <= 0) {
    _fail('--restarts needs a temperature above 0');
  }
  final segment = parse('segment', '0', int.tryParse);
  if (segment < 0) _fail('--segment must not be negative');
  final out = options['out'] == null ? null : File(options['out']!);
  final keepText = flag('keep-text');

  stdout.writeln('loading ${positional.single} ...');
  final model = await LocalModel.load(
    positional.single,
    backend: backend,
    contextLength: context,
  );
  final settings = {
    // ModelStore keeps bundles in <model>/bundle.
    'model': () {
      final parts = positional.single.split('/').where((p) => p.isNotEmpty);
      return parts.last == 'bundle' && parts.length > 1
          ? parts.elementAt(parts.length - 2)
          : parts.last;
    }(),
    'backend': model.backend.name,
    'context': model.contextLength,
    'temperature': sampling.temperature,
    'top_k': sampling.topK,
    'top_p': sampling.topP,
    'presence_penalty': sampling.presencePenalty,
    'guard': guard != null,
    'thinking': thinking,
    'budget': budget,
    'verify': verify,
    'indexed': indexed,
    'calculator': calculator,
    if (verify) 'retries': retries,
    if (verify) 'restarts': restarts,
    if (segment > 0) 'segment': segment,
  };
  stdout.writeln(
    'settings: ${settings.entries.map((e) => '${e.key}=${e.value}').join(' ')}',
  );

  var stopping = false;
  final sigint = ProcessSignal.sigint.watch().listen((_) {
    if (stopping) exit(130); // a second Ctrl-C does not wait
    stopping = true;
    stdout.writeln('\nstopping after this round ...');
  });

  final records = <Map<String, Object?>>[];
  var round = 0;
  while (!stopping && (rounds == 0 || round < rounds)) {
    var ran = false;
    for (final steps in ladder) {
      if (stopping || (rounds > 0 && round >= rounds)) break;
      final task = RunningSumTask(steps, seed: seed, indexed: indexed);
      final roundSeed = seed;
      final size = segment == 0 ? steps : math.min(segment, steps);
      ChatSession sessionFor(int part) => model.chat(
        maxNewTokens: model.contextLength,
        sampling: SamplingParams(
          temperature: sampling.temperature,
          topK: sampling.topK,
          topP: sampling.topP,
          presencePenalty: sampling.presencePenalty,
          seed: roundSeed * 1000 + steps + _segmentSeedStride * part,
        ),
        enableThinking: thinking,
        thinkingBudget: budget,
        repetitionGuard: guard,
      );
      // Each segment's answer with a tenth to spare, and the budget when
      // thinking: later segments have longer totals and step numbers.
      final probe = sessionFor(0);
      final answer = task.answer.split('\n');
      var needed = 0;
      for (var from = 0; from < steps; from += size) {
        final to = math.min(from + size, steps);
        final start = from == 0 ? 0 : task.totals[from - 1];
        final message = {
          'role': 'user',
          'content': task.segmentPrompt(from, to, start: start),
        };
        final lines = answer.sublist(from, to).join('\n');
        needed = math.max(
          needed,
          probe.promptIds([message]).length +
              (probe.tokenizer.encode(lines).length * 1.1).ceil() +
              (thinking ? (budget ?? 0) : 0),
        );
      }
      if (needed > model.contextLength) continue;
      ran = true;
      round++;
      final record = await _round(
        sessionFor,
        task,
        segment: size,
        label: 'r$round N=$steps seed=$seed',
        stopOnError: stopOnError,
        verify: verify,
        retries: retries,
        restarts: restarts,
        calculator: calculator,
        keepText: keepText,
        stopping: () => stopping,
      );
      final full = {
        'time': DateTime.now().toUtc().toIso8601String(),
        ...settings,
        'round': round,
        ...record,
      };
      records.add(full);
      out?.writeAsStringSync('${jsonEncode(full)}\n', mode: FileMode.append);
    }
    if (!ran) {
      stdout.writeln(
        'no --steps length fits a ${model.contextLength}-token context',
      );
      break;
    }
    seed++;
  }
  await sigint.cancel();
  _summary(records);
  await model.close();
}

/// Runs one round, keeping a status line current, and returns its record.
/// The steps are worked [segment] at a time, each segment in a fresh
/// session from [sessionFor] that is asked for its own steps only
/// (RunningSumTask.segmentPrompt), from the total the reply so far
/// reached; the segments' replies are joined and graded as one. A round
/// ends early once a segment does not write all its steps.
Future<Map<String, Object?>> _round(
  ChatSession Function(int part) sessionFor,
  RunningSumTask task, {
  required int segment,
  required String label,
  required bool stopOnError,
  required bool verify,
  required int retries,
  required int restarts,
  required bool calculator,
  required bool keepText,
  required bool Function() stopping,
}) async {
  final sw = Stopwatch()..start();
  final parts = (task.steps + segment - 1) ~/ segment;
  var part = 0;
  var done = ''; // the answers of the segments worked so far, joined
  var tokens = 0;
  var grade = task.grade('');
  var thinkingTokens = 0; // tokens before each answer, when thinking
  int? errorTokens;
  double? errorSeconds;
  var correctTokens = 0;
  var correctSeconds = 0.0;
  var status = '';
  final shown = Stopwatch()..start();
  var rejected = 0;
  var segments = 0;
  var promptTokens = 0;
  var generatedTokens = 0;
  var rejectedLines = 0;
  var restartsUsed = 0;
  var discardedTokens = 0;
  var insertedTokens = 0;
  var thinkingCut = false;
  final texts = <String>[];
  late ChatSession session;
  late ChatTurn turn;

  void show({bool force = false}) {
    if (!force && shown.elapsedMilliseconds < 200) return;
    shown.reset();
    final seconds = sw.elapsedMicroseconds / 1e6;
    final rate = seconds > 0 ? tokens / seconds : 0;
    // With --verify a wrong line shows until it is rewound, with no time:
    // only one that stays counts.
    final error = switch ((grade.firstError, errorSeconds)) {
      (null, _) => '',
      (final kind?, null) => '  ✗ step ${grade.firstErrorStep} (${kind.name})',
      (final kind?, final at?) =>
        '  ✗ step ${grade.firstErrorStep} (${kind.name}) '
            'at $errorTokens tok, ${at.toStringAsFixed(1)} s',
    };
    status =
        '[$label${parts > 1 ? ' §${part + 1}/$parts' : ''}] '
        '${grade.lines}/${task.steps} lines  ✓${grade.correct}  '
        '~${grade.consistent}  $tokens tok  ${seconds.toStringAsFixed(1)} s  '
        '${rate.toStringAsFixed(1)} tok/s'
        '${verify ? '  ↺$rejected' : ''}$error';
    stdout.write('\r\x1b[2K$status');
  }

  String answerOf(String text) {
    final end = text.lastIndexOf('</think>');
    return end < 0
        ? (session.enableThinking ? '' : text)
        : text.substring(end + '</think>'.length);
  }

  for (; part < parts; part++) {
    final from = part * segment;
    final to = math.min(from + segment, task.steps);
    final start = from == 0 ? 0 : _lastTotal(done);
    if (start == null) break; // no total to carry
    session = sessionFor(part);
    final partFrom = tokens;
    var answering = false;
    // The text's length when last seen: a rejected line or a restart takes
    // it back, and the grade with it.
    var seen = 0;
    turn = await session.send(
      {'role': 'user', 'content': task.segmentPrompt(from, to, start: start)},
      // Every graded line so far right; lines before the first step pass.
      checkLine: verify
          ? (reply) {
              final g = task.grade(done + _steps(answerOf(reply)));
              if (g.correct == g.lines) return true;
              rejected++;
              return false;
            }
          : null,
      lineRetries: retries,
      restarts: restarts,
      insert: calculator ? RunningSumTask.completeSum : null,
      onText: (text) async {
        tokens++;
        if (session.enableThinking && !answering && text.contains('</think>')) {
          answering = true;
          thinkingTokens += tokens - partFrom;
        }
        final rewound = text.length < seen;
        seen = text.length;
        if (text.endsWith('\n') || rewound) {
          final before = grade;
          grade = task.grade(done + _steps(answerOf(text)));
          if (grade.correct > before.correct) {
            correctTokens = tokens;
            correctSeconds = sw.elapsedMicroseconds / 1e6;
          }
          if (!verify &&
              before.firstError == null &&
              grade.firstError != null) {
            errorTokens = tokens;
            errorSeconds = sw.elapsedMicroseconds / 1e6;
            show(force: true);
          }
        }
        show();
        // Decoding completes its futures without returning to the event
        // loop, which delivers Ctrl-C: let it run once a line.
        if (text.endsWith('\n')) await Future<void>.delayed(Duration.zero);
        if (stopping()) return false;
        if (grade.lines >= to) return false;
        return !(stopOnError && grade.firstError != null);
      },
    );
    segments++;
    texts.add(turn.text);
    promptTokens += turn.promptTokens;
    generatedTokens += turn.generatedTokens;
    rejectedLines += turn.rejectedLines;
    restartsUsed += turn.restarts;
    discardedTokens += turn.discardedTokens;
    insertedTokens += turn.insertedTokens;
    thinkingCut |= turn.thinkingCut;
    final answer = _steps(answerOf(turn.text), finished: true);
    done += answer.endsWith('\n') ? answer : '$answer\n';
    final before = grade;
    grade = task.grade(done);
    final now = sw.elapsedMicroseconds / 1e6;
    if (before.firstError == null && grade.firstError != null) {
      errorTokens = tokens;
      errorSeconds = now;
    } else if (grade.correct > before.correct) {
      correctTokens = tokens;
      correctSeconds = now;
    }
    if (grade.lines < to ||
        stopping() ||
        (stopOnError && grade.firstError != null)) {
      break;
    }
  }
  final seconds = sw.elapsedMicroseconds / 1e6;
  final end = turn.promptTokens + turn.generatedTokens;
  final stop = switch (null) {
    _ when grade.lines >= task.steps => 'done',
    _ when turn.stoppedOnCheck => 'check',
    _ when turn.stoppedOnRepetition => 'loop',
    _ when stopOnError && grade.firstError != null => 'error',
    _ when stopping() => 'interrupted',
    _ when end >= session.model.maxSeq => 'context',
    _ when turn.generatedTokens >= session.maxNew => 'max_new',
    _ => 'end',
  };
  part = math.min(part, parts - 1);
  show(force: true);
  stdout.writeln(
    '  → $stop${thinkingCut ? ' (thinking cut)' : ''}'
    '${restartsUsed > 0 ? ' after $restartsUsed restarts' : ''}',
  );
  return {
    'steps': task.steps,
    'seed': task.seed,
    ...grade.toJson(),
    'stop': stop,
    'segments': segments,
    'prompt_tokens': promptTokens,
    'generated_tokens': generatedTokens,
    'thinking_tokens': thinkingTokens,
    'thinking_cut': thinkingCut,
    'rejected_lines': rejectedLines,
    'restarts': restartsUsed,
    'discarded_tokens': discardedTokens,
    'inserted_tokens': insertedTokens,
    // With --verify, every token fed, rejected lines included.
    'work_tokens': tokens,
    'seconds': seconds,
    'tokens_per_second': seconds > 0 ? generatedTokens / seconds : 0,
    'correct_tokens': correctTokens,
    'correct_seconds': correctSeconds,
    'first_error_tokens': errorTokens,
    'first_error_seconds': errorSeconds,
    if (keepText) 'text': texts.join('\n'),
  };
}

/// [answer], one segment's, from its first step line: what comes before,
/// such as `Here is the output:`, is skipped in each segment as
/// RunningSumTask.grade skips it at the start of the whole reply. Empty
/// before any step line is complete, or [finished] and written.
String _steps(String answer, {bool finished = false}) {
  final lines = answer.split('\n');
  final complete = finished ? lines.length : lines.length - 1;
  for (var i = 0; i < complete; i++) {
    if (_stepTotal.hasMatch(lines[i])) return lines.skip(i).join('\n');
  }
  return '';
}

/// The total of [text]'s last line, when it is a step line: what the next
/// segment adds from.
int? _lastTotal(String text) {
  final last = text.trimRight().split('\n').last;
  final match = _stepTotal.firstMatch(last);
  return match == null ? null : int.parse(match.group(1)!);
}

final _stepTotal = RegExp(r'^\s*\d+\s*:\s*\d+\s*\+\s*\d+\s*=\s*(\d+)');

/// Segment j of a round samples with the round's seed plus j times this;
/// ChatSession's retries and restarts add their own strides.
const _segmentSeedStride = 15485863;

/// How each length fared: rounds, fully right, and steps held on average.
void _summary(List<Map<String, Object?>> records) {
  if (records.isEmpty) return;
  stdout.writeln('\nsteps  rounds  all right  mean ✓  mean ~  longest ✓ (s)');
  final lengths = {for (final r in records) r['steps']! as int}.toList()
    ..sort();
  for (final steps in lengths) {
    final rs = [
      for (final r in records)
        if (r['steps'] == steps) r,
    ];
    double mean(String key) =>
        rs.map((r) => r[key]! as int).reduce((a, b) => a + b) / rs.length;
    final allRight = rs.where((r) => r['correct'] == steps).length;
    final longest = rs
        .map((r) => r['correct_seconds']! as double)
        .reduce((a, b) => a > b ? a : b);
    stdout.writeln(
      '${'$steps'.padLeft(5)}  ${'${rs.length}'.padLeft(6)}  '
      '${'$allRight'.padLeft(9)}  ${mean('correct').toStringAsFixed(1).padLeft(6)}  '
      '${mean('consistent').toStringAsFixed(1).padLeft(6)}  '
      '${longest.toStringAsFixed(1).padLeft(13)}',
    );
  }
}
