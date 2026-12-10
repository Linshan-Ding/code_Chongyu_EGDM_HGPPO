"""Bounded numeric expressions of the scheduling-program language.

Grammar: variable names of the given scope, numeric constants with absolute
value at most 100, the operators + - * /, unary + and -, and the functions
min(a, b), max(a, b), abs(a) and log1p(a). A division by a value closer to
zero than 1e-6 divides by 1e-6 with the sign of the divisor, and log1p clips
its argument at zero. Generated text is compiled to closures and is never
executed as Python.
"""

import ast
import math
import operator

MAX_CHARACTERS = 300
MAX_NODES = 85
MAX_DEPTH = 12

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / (b if abs(b) >= 1e-6 else math.copysign(1e-6, b)),
}
FUNCTIONS = {
    "min": (2, min),
    "max": (2, max),
    "abs": (1, abs),
    "log1p": (1, lambda x: math.log1p(max(0.0, x))),
}


class Expression:
    def __init__(self, source, names):
        if not isinstance(source, str) or len(source) > MAX_CHARACTERS:
            raise ValueError(
                f"expression must be a string of at most {MAX_CHARACTERS} characters"
            )
        try:
            root = ast.parse(source.strip(), mode="eval").body
        except (SyntaxError, RecursionError) as exc:
            raise ValueError("invalid expression syntax") from exc
        self.nodes = sum(1 for _ in ast.walk(root))
        if self.nodes > MAX_NODES:
            raise ValueError("expression exceeds node budget")
        used = set()

        def build(node, depth):
            if depth > MAX_DEPTH:
                raise ValueError("expression exceeds nesting budget")
            if isinstance(node, ast.Name) and node.id in names:
                index = names.index(node.id)
                used.add(node.id)
                return lambda v: v[index]
            if (
                isinstance(node, ast.Constant)
                and type(node.value) in (float, int)
                and abs(node.value) <= 100
            ):
                value = float(node.value)
                return lambda v: value
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                operand = build(node.operand, depth + 1)
                return operand if isinstance(node.op, ast.UAdd) else lambda v: -operand(v)
            if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
                op = BINARY[type(node.op)]
                left, right = build(node.left, depth + 1), build(node.right, depth + 1)
                return lambda v: op(left(v), right(v))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in FUNCTIONS
            ):
                arity, fun = FUNCTIONS[node.func.id]
                if not node.keywords and len(node.args) == arity:
                    a = build(node.args[0], depth + 1)
                    if arity == 1:
                        return lambda v: fun(a(v))
                    b = build(node.args[1], depth + 1)
                    return lambda v: fun(a(v), b(v))
            raise ValueError(
                f"unknown numeric expression or variable: {ast.unparse(node)[:50]}"
            )

        self.fn = build(root, 0)
        self.source = ast.unparse(root)
        self.variables = tuple(n for n in names if n in used)

    def __call__(self, *values):
        result = self.fn(values)
        if not math.isfinite(result):
            raise ValueError("nonfinite program score")
        return result
