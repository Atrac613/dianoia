/// A calculator a model can lean on while it writes, through
/// ChatSession.send's `insert`: whenever a line ends in an arithmetic
/// expression and `=`, it writes the result.
///
/// Small models set up a calculation right far more often than they carry
/// it out right, and a wrong sum they are sure of comes back on every
/// retry (docs/long_reasoning.md). Taking the arithmetic off them leaves
/// them the part they do well.
library;

/// Evaluates the arithmetic expression that ends a line, and writes
/// results for [ChatSession.send]'s `insert`.
///
/// Expressions hold numbers (`1,250`, `3.5`, `$12`), `+`, `-` or `−`,
/// `*` or `×`, `/` or `÷`, and parentheses, with the usual precedence.
/// Anything else, a word or a colon, ends the expression, so `Step 2: 345
/// + 120 =` is read as `345 + 120`. An expression needs an operator: a
/// lone number before `=` is a statement (`x = 4`), not a calculation.
/// A `-`, `*` or `•` that starts the line before a space is a list
/// bullet, not an operator.
abstract final class Calculator {
  /// The result to write after [reply], when its last line ends in an
  /// expression and `=` (and spaces): a space unless the line already
  /// ends in one, then the result. Null otherwise. The model writes the
  /// rest of the line.
  static String? complete(String reply) {
    final line = reply.substring(reply.lastIndexOf('\n') + 1);
    final match = _trailingEquals.firstMatch(line);
    if (match == null) return null;
    final value = evaluateTail(line.substring(0, match.start));
    if (value == null) return null;
    return '${match.group(1)!.isEmpty ? ' ' : ''}${format(value)}';
  }

  static final _trailingEquals = RegExp(r'=(\s*)$');

  /// The value of the longest expression that ends [text] (spaces
  /// trimmed); null when none ends it, it has no operator, or it divides
  /// by zero.
  static double? evaluateTail(String text) {
    // A list bullet is not a minus sign: `- 345 + 120` is 465.
    final trimmed = text.replaceFirst(_bullet, '').trimRight();
    var start = trimmed.length;
    while (start > 0 && _allowed.contains(trimmed[start - 1])) {
      start--;
    }
    // From the longest candidate down: the run may begin with something
    // that is not part of the expression, such as `1.` of a numbered line.
    for (var from = start; from < trimmed.length; from++) {
      if (from > start && !_startsToken(trimmed, from)) continue;
      final value = evaluate(trimmed.substring(from));
      if (value != null) return value;
    }
    return null;
  }

  static final _bullet = RegExp(r'^\s*[-−•*]\s+');

  static const _allowed = '0123456789.,\$+-−*×/÷() ';

  static bool _startsToken(String s, int i) =>
      s[i - 1] == ' ' || s[i] == '(' || s[i] == '\$';

  /// The value of [expression], or null when it is not one this
  /// calculator reads, has no operator, or divides by zero.
  static double? evaluate(String expression) {
    final tokens = _tokenize(expression);
    if (tokens == null ||
        !tokens.any((t) => t is String && t != '(' && t != ')')) {
      return null;
    }
    final parser = _Parser(tokens);
    final value = parser.sum();
    if (value == null || !parser.done || !value.isFinite) return null;
    return value;
  }

  /// [value] as a model would write it: whole numbers without a point,
  /// others to at most four decimals.
  static String format(double value) {
    final rounded = value.roundToDouble();
    if ((value - rounded).abs() < 1e-9) return rounded.toInt().toString();
    var text = value.toStringAsFixed(4);
    while (text.endsWith('0')) {
      text = text.substring(0, text.length - 1);
    }
    return text;
  }

  static final _number = RegExp(r'\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?');

  /// Numbers as doubles and operators as `+ - * / ( )`; null when
  /// [text] holds anything else.
  static List<Object>? _tokenize(String text) {
    final tokens = <Object>[];
    var i = 0;
    while (i < text.length) {
      final c = text[i];
      if (c == ' ') {
        i++;
        continue;
      }
      final op = switch (c) {
        '+' => '+',
        '-' || '−' => '-',
        '*' || '×' => '*',
        '/' || '÷' => '/',
        '(' => '(',
        ')' => ')',
        _ => null,
      };
      if (op != null) {
        tokens.add(op);
        i++;
        continue;
      }
      final match = _number.matchAsPrefix(text, i);
      if (match == null) return null;
      tokens.add(
        double.parse(
          match.group(1)!.replaceAll(',', '') + (match.group(2) ?? ''),
        ),
      );
      i = match.end;
    }
    return tokens.isEmpty ? null : tokens;
  }
}

/// Recursive descent over `sum := product (('+'|'-') product)*`,
/// `product := factor (('*'|'/') factor)*` and
/// `factor := '-' factor | number | '(' sum ')'`; null on a mistake.
final class _Parser {
  _Parser(this.tokens);

  final List<Object> tokens;
  var _at = 0;

  bool get done => _at == tokens.length;
  Object? get _next => _at < tokens.length ? tokens[_at] : null;

  double? sum() {
    var value = product();
    while (value != null && (_next == '+' || _next == '-')) {
      final op = tokens[_at++];
      final right = product();
      if (right == null) return null;
      value = op == '+' ? value + right : value - right;
    }
    return value;
  }

  double? product() {
    var value = factor();
    while (value != null && (_next == '*' || _next == '/')) {
      final op = tokens[_at++];
      final right = factor();
      if (right == null || (op == '/' && right == 0)) return null;
      value = op == '*' ? value * right : value / right;
    }
    return value;
  }

  double? factor() {
    final next = _next;
    if (next is double) {
      _at++;
      return next;
    }
    if (next == '-') {
      _at++;
      final value = factor();
      return value == null ? null : -value;
    }
    if (next == '(') {
      _at++;
      final value = sum();
      if (value == null || _next != ')') return null;
      _at++;
      return value;
    }
    return null;
  }
}
