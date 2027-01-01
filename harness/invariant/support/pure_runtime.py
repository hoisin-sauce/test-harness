"""Shared runtime types, resource bounds, and safe operations for pure code.

This module holds the pure evaluator's data types, sentinels, and generic
bounded-operation helpers so the evaluator itself stays small and every
arithmetic/sequence/regular-expression path fails closed on excessive work.
"""
from __future__ import annotations

import ast


class _Unknown:
    __slots__ = ()

    def __repr__(self) -> str:
        return "UNKNOWN"


UNKNOWN = _Unknown()


class PureEvalLimit(Exception):
    """Raised when a bounded evaluation budget is exhausted."""


class PureEvalError(Exception):
    """A definite runtime error while evaluating pure test-local code."""

    def __init__(self, exc: BaseException) -> None:
        super().__init__(str(exc))
        self.exc = exc


class _UnknownPath(Exception):
    """An unsupported/dynamic construct was reached; skip safely."""


class UnsupportedOperator(Exception):
    """An operator or call shape is outside the safe pure subset."""


class UnsafeOperation(Exception):
    """A potentially unbounded or unsafe native operation was rejected."""


class PureFunction:
    __slots__ = ("node", "closure", "is_lambda", "defaults", "kw_defaults")

    def __init__(self, node: ast.AST, closure: dict,
                 defaults: list[ast.AST] | None = None,
                 kw_defaults: list[ast.AST | None] | None = None) -> None:
        self.node = node
        self.closure = closure
        self.is_lambda = isinstance(node, ast.Lambda)
        self.defaults = list(defaults or [])
        self.kw_defaults = list(kw_defaults or [])


class PureClass:
    __slots__ = ("node", "methods", "closure")

    def __init__(self, node: ast.ClassDef, closure: dict) -> None:
        self.node = node
        self.closure = closure
        self.methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
            n.name: n for n in node.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }


class PureInstance:
    __slots__ = ("cls", "attrs")

    def __init__(self, cls: PureClass) -> None:
        self.cls = cls
        self.attrs: dict[str, object] = {}


class PureBoundMethod:
    __slots__ = ("func", "env")

    def __init__(self, func: PureFunction, env: dict) -> None:
        self.func = func
        self.env = env


class _Fallthrough(Exception):
    pass


_NO_RETURN = object()


class _BreakLoop(Exception):
    pass


class _ContinueLoop(Exception):
    pass


MAX_ITEMS = 256
MAX_SEQ_LEN = 4096
MAX_INT_BITS = 4096
MAX_EXPONENT = 12
MAX_SHIFT = 64
MAX_REGEX_PATTERN = 256
MAX_REGEX_INPUT = 256
MAX_REGEX_QUANTIFIERS = 3
MAX_REGEX_QUANT_BOUND = 256


def contains_instance(value: object, depth: int = 0) -> bool:
    """True when a special pure instance is present in a value tree."""
    if isinstance(value, PureInstance):
        return True
    if depth > 32:
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(contains_instance(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return any(contains_instance(key, depth + 1)
                   or contains_instance(item, depth + 1)
                   for key, item in value.items())
    return False


def check_result_size(value: object) -> None:
    """Enforce output caps on sequences, containers, and integers."""
    if isinstance(value, (list, tuple, str, bytes, bytearray,
                          set, frozenset, dict)):
        if len(value) > MAX_SEQ_LEN:
            raise PureEvalLimit("sequence result too large")
    if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        raise PureEvalLimit("integer result too large")


def bounded_list(value: object, limit: int = MAX_ITEMS) -> list:
    """Materialize a bounded iterable without trusting its length."""
    out: list = []
    for item in iter(value):
        out.append(item)
        if len(out) > limit:
            raise PureEvalLimit("iterable too large")
    return out


def _bounded_multiply(left: object, right: object) -> object:
    if isinstance(left, (str, bytes, bytearray, list, tuple)) \
            and isinstance(right, int):
        seq, count = left, right
    elif isinstance(right, (str, bytes, bytearray, list, tuple)) \
            and isinstance(left, int):
        seq, count = right, left
    else:
        seq = None
        count = 0
    if seq is not None:
        if count > 0 and len(seq) * count > MAX_SEQ_LEN:
            raise PureEvalLimit("sequence repetition too large")
        return seq * count
    if isinstance(left, int) and isinstance(right, int):
        if left.bit_length() + right.bit_length() > MAX_INT_BITS + 2:
            raise PureEvalLimit("integer result too large")
    return left * right


def _bounded_pow(left: object, right: object) -> object:
    if isinstance(right, (int, float)) and abs(right) > MAX_EXPONENT:
        raise PureEvalLimit("exponent too large")
    if isinstance(left, int) and isinstance(right, int) and right > 0:
        if left.bit_length() * right > MAX_INT_BITS:
            raise PureEvalLimit("pow result too large")
    return left ** right


def _bounded_lshift(left: object, right: object) -> object:
    if isinstance(right, int) and right > MAX_SHIFT:
        raise PureEvalLimit("shift too large")
    if isinstance(left, int) and isinstance(right, int) and right > 0:
        if left.bit_length() + right > MAX_INT_BITS:
            raise PureEvalLimit("shift result too large")
    return left << right


def _bounded_rshift(left: object, right: object) -> object:
    if isinstance(right, int) and abs(right) > MAX_INT_BITS:
        raise PureEvalLimit("shift too large")
    return left >> right


def _bounded_str_mod(pattern: str, value: object) -> str:
    if len(pattern) > MAX_SEQ_LEN:
        raise PureEvalLimit("format pattern too large")
    i = 0
    size = len(pattern)
    while i < size:
        if pattern[i] != "%":
            i += 1
            continue
        if i + 1 < size and pattern[i + 1] == "%":
            i += 2
            continue
        j = i + 1
        if j < size and pattern[j] == "(":
            end = pattern.find(")", j)
            if end < 0:
                raise PureEvalLimit("format pattern too complex")
            j = end + 1
        while j < size and pattern[j] in "-+ #0":
            j += 1
        if j < size and pattern[j] == "*":
            raise PureEvalLimit("dynamic format width")
        start = j
        while j < size and pattern[j].isdigit():
            j += 1
        if j > start and int(pattern[start:j]) > MAX_SEQ_LEN:
            raise PureEvalLimit("format width too large")
        if j < size and pattern[j] == ".":
            j += 1
            if j < size and pattern[j] == "*":
                raise PureEvalLimit("dynamic format precision")
            start = j
            while j < size and pattern[j].isdigit():
                j += 1
            if j > start and int(pattern[start:j]) > MAX_SEQ_LEN:
                raise PureEvalLimit("format precision too large")
        i = max(j, i + 1)
    out = pattern % value
    check_result_size(out)
    return out


def apply_binary(op: ast.operator, left: object, right: object) -> object:
    """Apply one bounded binary operator, rejecting unsafe operators."""
    check_result_size(left)
    check_result_size(right)
    if isinstance(op, ast.Add):
        if isinstance(left, (str, bytes, bytearray, list, tuple)) \
                and isinstance(right, type(left)) \
                and len(left) + len(right) > MAX_SEQ_LEN:
            raise PureEvalLimit("sequence result too large")
        out = left + right
    elif isinstance(op, ast.Sub):
        out = left - right
    elif isinstance(op, ast.Mult):
        out = _bounded_multiply(left, right)
    elif isinstance(op, ast.Div):
        out = left / right
    elif isinstance(op, ast.FloorDiv):
        out = left // right
    elif isinstance(op, ast.Mod):
        if isinstance(left, str):
            out = _bounded_str_mod(left, right)
        else:
            out = left % right
    elif isinstance(op, ast.Pow):
        out = _bounded_pow(left, right)
    elif isinstance(op, ast.BitAnd):
        out = left & right
    elif isinstance(op, ast.BitOr):
        out = left | right
    elif isinstance(op, ast.BitXor):
        out = left ^ right
    elif isinstance(op, ast.LShift):
        out = _bounded_lshift(left, right)
    elif isinstance(op, ast.RShift):
        out = _bounded_rshift(left, right)
    else:
        raise UnsupportedOperator(type(op).__name__)
    check_result_size(out)
    return out


def _regex_pattern_safe(pattern: str) -> bool:
    """Conservatively reject patterns prone to catastrophic backtracking."""
    stack: list[list[bool]] = [[False, False]]
    last_atom: str | None = None
    last_closed: tuple[bool, bool] | None = None
    last_was_quant = False
    quantifiers = 0
    in_class = False
    i = 0
    size = len(pattern)
    while i < size:
        ch = pattern[i]
        if in_class:
            if ch == "\\":
                i += 2
                continue
            if ch == "]":
                in_class = False
                last_atom = "atom"
                last_closed = None
                last_was_quant = False
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= size:
                return False
            nxt = pattern[i + 1]
            if nxt.isdigit() or nxt == "g":
                return False
            i += 2
            last_atom = "atom"
            last_closed = None
            last_was_quant = False
            continue
        if ch == "[":
            in_class = True
            i += 1
            continue
        if ch == "(":
            if pattern.startswith("(?P<", i):
                end = pattern.find(">", i + 4)
                if end < 0:
                    return False
                i = end + 1
            elif pattern.startswith("(?:", i):
                i += 3
            elif pattern.startswith("(?", i):
                return False
            else:
                i += 1
            stack.append([False, False])
            last_atom = None
            last_closed = None
            last_was_quant = False
            continue
        if ch == ")":
            if len(stack) <= 1:
                return False
            frame = stack.pop()
            parent = stack[-1]
            parent[0] = parent[0] or frame[0]
            parent[1] = parent[1] or frame[1]
            last_atom = "group"
            last_closed = (frame[0], frame[1])
            last_was_quant = False
            i += 1
            continue
        if ch == "|":
            stack[-1][1] = True
            last_atom = None
            last_closed = None
            last_was_quant = False
            i += 1
            continue
        quant_width = 0
        if ch in "*+?":
            if ch == "?" and last_was_quant:
                i += 1
                continue
            if last_was_quant:
                return False
            quant_width = 1
        elif ch == "{":
            close = pattern.find("}", i + 1)
            if close > i + 1:
                body = pattern[i + 1:close]
                if all(c.isdigit() or c == "," for c in body) \
                        and body.count(",") <= 1:
                    parts = [part for part in body.split(",") if part]
                    if any(len(part) > 4
                           or int(part) > MAX_REGEX_QUANT_BOUND
                           for part in parts):
                        return False
                    quant_width = close + 1 - i
        if quant_width:
            if last_atom is None:
                return False
            if last_atom == "group" and last_closed is not None:
                inner_quant, inner_alt = last_closed
                if inner_quant or inner_alt:
                    return False
            quantifiers += 1
            if quantifiers > MAX_REGEX_QUANTIFIERS:
                return False
            stack[-1][0] = True
            last_atom = None
            last_closed = None
            last_was_quant = True
            i += quant_width
            continue
        last_atom = "atom"
        last_closed = None
        last_was_quant = False
        i += 1
    return len(stack) == 1 and not in_class


def check_regex_call(func: object, args: list, kwargs: dict) -> None:
    """Validate a native regex call before executing it."""
    if getattr(func, "__module__", None) != "re":
        return
    name = getattr(func, "__name__", "")
    if name not in {"sub", "match", "fullmatch", "search", "findall",
                    "finditer", "escape"}:
        raise UnsafeOperation(name)
    for value in list(args) + list(kwargs.values()):
        if isinstance(value, (str, bytes)) and len(value) > MAX_REGEX_INPUT:
            raise PureEvalLimit("regex input too large")
    if name == "escape":
        return
    pattern = args[0] if args else kwargs.get("pattern")
    if not isinstance(pattern, str):
        raise UnsafeOperation("regex pattern type")
    if len(pattern) > MAX_REGEX_PATTERN:
        raise PureEvalLimit("regex pattern too large")
    if not _regex_pattern_safe(pattern):
        raise UnsafeOperation("regex pattern unsafe")
