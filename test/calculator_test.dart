import 'package:dianoia/lab.dart';
import 'package:test/test.dart';

void main() {
  group('Calculator.evaluate', () {
    test('follows precedence and parentheses', () {
      expect(Calculator.evaluate('2 + 3 * 4'), 14);
      expect(Calculator.evaluate('(2 + 3) * 4'), 20);
      expect(Calculator.evaluate('10 - 4 - 3'), 3);
      expect(Calculator.evaluate('-5 + 2'), -3);
    });

    test('reads the signs models write', () {
      expect(Calculator.evaluate(r'$1,250 × 3'), 3750);
      expect(Calculator.evaluate('84 ÷ 4 − 1'), 20);
      expect(Calculator.evaluate('3.5 * 2'), 7);
    });

    test('refuses lone numbers, words and division by zero', () {
      expect(Calculator.evaluate('42'), isNull);
      expect(Calculator.evaluate('3 boxes * 4'), isNull);
      expect(Calculator.evaluate('5 / 0'), isNull);
      expect(Calculator.evaluate('2 +'), isNull);
      expect(Calculator.evaluate('(2 + 3'), isNull);
    });
  });

  group('Calculator.evaluateTail', () {
    test('takes the expression that ends the text', () {
      expect(Calculator.evaluateTail('Step 2: 345 + 120 '), 465);
      expect(Calculator.evaluateTail('1. 345 + 120'), 465);
      expect(Calculator.evaluateTail('- 345 + 120'), 465);
      expect(Calculator.evaluateTail('* 3 * 4'), 12);
      expect(Calculator.evaluateTail('-345 + 120'), -225);
      expect(Calculator.evaluateTail('465 = 500 - 35'), 465);
      expect(Calculator.evaluateTail('Total books: 12'), isNull);
      expect(Calculator.evaluateTail('3 boxes × 45'), isNull);
    });
  });

  group('Calculator.complete', () {
    test('writes the result after a trailing equals sign', () {
      expect(Calculator.complete('Start: 200\n345 + 120 ='), ' 465');
      expect(Calculator.complete('345 + 120 = '), '465');
      expect(Calculator.complete('7 / 2 ='), ' 3.5');
      expect(Calculator.complete('10 / 3 ='), ' 3.3333');
    });

    test('stays out of everything else', () {
      expect(Calculator.complete('345 + 120 = 4'), isNull);
      expect(Calculator.complete('345 + 120 =\n'), isNull);
      expect(Calculator.complete('x ='), isNull);
      expect(Calculator.complete('x = 4 ='), isNull);
    });
  });
}
