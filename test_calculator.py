"""Tests for calculator.py."""

import io
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout

from calculator import CalculatorError, evaluate, format_result, main


class TestArithmetic(unittest.TestCase):
    def test_basic_operators(self):
        cases = {
            '2 + 3': 5,
            '10 - 4': 6,
            '6 * 7': 42,
            '7 / 2': 3.5,
            '7 // 2': 3,
            '7 % 4': 3,
            '2 ** 10': 1024,
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(evaluate(expression), expected)

    def test_precedence_and_parentheses(self):
        self.assertEqual(evaluate('2 + 3 * 4'), 14)
        self.assertEqual(evaluate('(2 + 3) * 4'), 20)
        self.assertEqual(evaluate('2 ** 3 ** 2'), 512)  # right-associative

    def test_unary_operators(self):
        self.assertEqual(evaluate('-5'), -5)
        self.assertEqual(evaluate('+5'), 5)
        self.assertEqual(evaluate('--5'), 5)
        self.assertEqual(evaluate('3 - -2'), 5)

    def test_floats_and_whitespace(self):
        self.assertAlmostEqual(evaluate('0.1 + 0.2'), 0.3)
        self.assertEqual(evaluate('   4   *   2   '), 8)


class TestNamesAndFunctions(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(evaluate('pi'), math.pi)
        self.assertEqual(evaluate('e'), math.e)

    def test_functions(self):
        self.assertEqual(evaluate('sqrt(16)'), 4)
        self.assertEqual(evaluate('abs(-3)'), 3)
        self.assertEqual(evaluate('round(pi, 2)'), 3.14)
        self.assertEqual(evaluate('max(1, 9, 5)'), 9)
        self.assertEqual(evaluate('factorial(5)'), 120)

    def test_nested_calls(self):
        self.assertEqual(evaluate('sqrt(abs(-2) ** 4)'), 4)

    def test_user_variables(self):
        self.assertEqual(evaluate('ans + 1', {'ans': 41}), 42)

    def test_unknown_name(self):
        with self.assertRaises(CalculatorError):
            evaluate('foo + 1')

    def test_unknown_function(self):
        with self.assertRaises(CalculatorError):
            evaluate('nope(1)')

    def test_keyword_arguments_rejected(self):
        with self.assertRaises(CalculatorError):
            evaluate('round(pi, ndigits=2)')


class TestErrors(unittest.TestCase):
    def test_division_by_zero(self):
        for expression in ('1 / 0', '1 // 0', '1 % 0'):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(CalculatorError, 'division by zero'):
                    evaluate(expression)

    def test_empty_expression(self):
        for expression in ('', '   '):
            with self.subTest(expression=expression):
                with self.assertRaises(CalculatorError):
                    evaluate(expression)

    def test_syntax_error(self):
        for expression in ('2 +', '(1 + 2', '* 3'):
            with self.subTest(expression=expression):
                with self.assertRaises(CalculatorError):
                    evaluate(expression)

    def test_domain_error(self):
        with self.assertRaises(CalculatorError):
            evaluate('sqrt(-1)')
        with self.assertRaises(CalculatorError):
            evaluate('log(0)')
        with self.assertRaises(CalculatorError):
            evaluate('factorial(-1)')

    def test_oversized_computations_are_refused(self):
        with self.assertRaises(CalculatorError):
            evaluate('2 ** 100000')
        with self.assertRaises(CalculatorError):
            evaluate('factorial(1000000)')


class TestUnsafeInput(unittest.TestCase):
    def test_code_execution_is_blocked(self):
        expressions = [
            '__import__("os").system("echo hi")',
            'open("secret.txt").read()',
            'globals()',
            '"string"',
            '[1, 2, 3]',
            '{"a": 1}',
            '1 if 2 else 3',
            '1 < 2',
            'True',
            'lambda: 1',
        ]
        for expression in expressions:
            with self.subTest(expression=expression):
                with self.assertRaises(CalculatorError):
                    evaluate(expression)


class TestFormatResult(unittest.TestCase):
    def test_whole_floats_lose_trailing_zero(self):
        self.assertEqual(format_result(3.0), '3')
        self.assertEqual(format_result(-3.0), '-3')

    def test_other_values_are_unchanged(self):
        self.assertEqual(format_result(2.5), '2.5')
        self.assertEqual(format_result(7), '7')


class TestMain(unittest.TestCase):
    def test_expression_from_arguments(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main(['2', '+', '3', '*', '4'])
        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue().strip(), '14')

    def test_error_reports_nonzero_exit_code(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            exit_code = main(['1', '/', '0'])
        self.assertEqual(exit_code, 1)
        self.assertIn('division by zero', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
