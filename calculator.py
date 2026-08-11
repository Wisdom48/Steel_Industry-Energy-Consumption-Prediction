"""A small command-line calculator.

Expressions are parsed with Python's `ast` module and evaluated by walking a
whitelist of node types, so arbitrary code (imports, attribute access, function
definitions) is rejected rather than executed.
"""

import ast
import math
import operator
import sys

__all__ = ['CalculatorError', 'evaluate', 'format_result', 'main']


class CalculatorError(Exception):
    """Raised when an expression cannot be parsed or evaluated."""


_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CONSTANTS = {
    'pi': math.pi,
    'e': math.e,
    'tau': math.tau,
    'inf': math.inf,
}

# Guards against expressions that are cheap to type but expensive to compute,
# such as 9 ** 9 ** 9 or factorial(1000000).
_MAX_EXPONENT = 1000
_MAX_FACTORIAL = 1000


def _factorial(n):
    if n > _MAX_FACTORIAL:
        raise CalculatorError(f'factorial argument must be <= {_MAX_FACTORIAL}')
    return math.factorial(n)


_FUNCTIONS = {
    'abs': abs,
    'round': round,
    'min': min,
    'max': max,
    'sum': lambda *args: sum(args),
    'sqrt': math.sqrt,
    'exp': math.exp,
    'log': math.log,
    'log2': math.log2,
    'log10': math.log10,
    'sin': math.sin,
    'cos': math.cos,
    'tan': math.tan,
    'asin': math.asin,
    'acos': math.acos,
    'atan': math.atan,
    'atan2': math.atan2,
    'hypot': math.hypot,
    'degrees': math.degrees,
    'radians': math.radians,
    'floor': math.floor,
    'ceil': math.ceil,
    'trunc': math.trunc,
    'factorial': _factorial,
}


def evaluate(expression: str, variables: dict = None):
    """Evaluate an arithmetic expression and return the numeric result.

    `variables` supplies extra names (in addition to the built-in constants)
    that the expression may reference. Raises CalculatorError on anything the
    calculator will not or cannot evaluate.
    """
    # ast.parse treats leading whitespace as an indent, so strip it first.
    expression = expression.strip() if expression else ''
    if not expression:
        raise CalculatorError('empty expression')

    try:
        tree = ast.parse(expression, mode='eval')
    except SyntaxError as exc:
        raise CalculatorError(f'invalid syntax: {exc.msg}') from exc


    return _eval_node(tree.body, variables or {})


def _eval_node(node, variables):
    if isinstance(node, ast.Constant):
        return _eval_constant(node)
    if isinstance(node, ast.BinOp):
        return _eval_binop(node, variables)
    if isinstance(node, ast.UnaryOp):
        return _eval_unaryop(node, variables)
    if isinstance(node, ast.Name):
        return _eval_name(node, variables)
    if isinstance(node, ast.Call):
        return _eval_call(node, variables)
    raise CalculatorError(f'unsupported expression: {type(node).__name__}')


def _eval_constant(node):
    # bool is a subclass of int, so it has to be rejected explicitly.
    if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
        raise CalculatorError(f'unsupported value: {node.value!r}')
    return node.value


def _eval_binop(node, variables):
    op = _BINARY_OPS.get(type(node.op))
    if op is None:
        raise CalculatorError(f'unsupported operator: {type(node.op).__name__}')

    left = _eval_node(node.left, variables)
    right = _eval_node(node.right, variables)

    if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
        raise CalculatorError(f'exponent must be between -{_MAX_EXPONENT} and {_MAX_EXPONENT}')

    return _apply(op, left, right)


def _eval_unaryop(node, variables):
    op = _UNARY_OPS.get(type(node.op))
    if op is None:
        raise CalculatorError(f'unsupported operator: {type(node.op).__name__}')
    return _apply(op, _eval_node(node.operand, variables))


def _eval_name(node, variables):
    if node.id in variables:
        return variables[node.id]
    if node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    raise CalculatorError(f'unknown name: {node.id}')


def _eval_call(node, variables):
    if not isinstance(node.func, ast.Name):
        raise CalculatorError('unsupported function call')

    function = _FUNCTIONS.get(node.func.id)
    if function is None:
        raise CalculatorError(f'unknown function: {node.func.id}')
    if node.keywords:
        raise CalculatorError(f'{node.func.id}() does not take keyword arguments')

    args = [_eval_node(arg, variables) for arg in node.args]
    return _apply(function, *args)


def _apply(function, *args):
    """Run `function`, translating the usual numeric failures into CalculatorError."""
    try:
        return function(*args)
    except CalculatorError:
        raise
    except ZeroDivisionError as exc:
        raise CalculatorError('division by zero') from exc
    except OverflowError as exc:
        raise CalculatorError('result is too large') from exc
    except (TypeError, ValueError) as exc:
        raise CalculatorError(str(exc)) from exc


def format_result(value) -> str:
    """Render a result without the trailing '.0' on whole numbers."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return str(value)


_HELP = """
Enter an arithmetic expression, for example:

    2 + 3 * 4
    (1 + 2) ** 10
    sqrt(2) / 2
    round(pi, 4)

Operators: + - * / // % **
Constants: {constants}
Functions: {functions}

'ans' holds the previous result. Type 'help' for this message, 'quit' to exit.
""".strip()


def _help_text() -> str:
    return _HELP.format(
        constants=', '.join(sorted(_CONSTANTS)),
        functions=', '.join(sorted(_FUNCTIONS)),
    )


def main(argv=None) -> int:
    """Evaluate expressions given as arguments, or start an interactive session."""
    argv = sys.argv[1:] if argv is None else argv

    if argv:
        expression = ' '.join(argv)
        try:
            print(format_result(evaluate(expression)))
        except CalculatorError as exc:
            print(f'Error: {exc}', file=sys.stderr)
            return 1
        return 0

    print("Python calculator. Type 'help' for usage, 'quit' to exit.")
    variables = {'ans': 0}

    while True:
        try:
            line = input('> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not line:
            continue
        if line.lower() in {'quit', 'exit', 'q'}:
            return 0
        if line.lower() in {'help', '?'}:
            print(_help_text())
            continue

        try:
            result = evaluate(line, variables)
        except CalculatorError as exc:
            print(f'Error: {exc}')
            continue

        variables['ans'] = result
        print(format_result(result))


if __name__ == '__main__':
    sys.exit(main())
