"""Bounded literal/arithmetic evaluator for deterministic coverage checks.

Expressions are evaluated only when every sub-expression stays within fixed
size/depth limits; partial or oversized values fail closed as non-concrete.
"""
from __future__ import annotations

import ast
import re

MAX_ITEMS = 256
MAX_LEN = 16384
MAX_BITS = 4096
MAX_FMTS = 64
_EVAL_ERRORS = (TypeError, ValueError, LookupError, ZeroDivisionError,
                OverflowError, MemoryError, RecursionError)


def _bounded(value: object) -> bool:
    if value is None or isinstance(value, (bool, float)):
        return True
    if isinstance(value, int):
        return value.bit_length() <= MAX_BITS
    if isinstance(value, (str, bytes)):
        return len(value) <= MAX_LEN
    if isinstance(value, (list, tuple)):
        return len(value) <= MAX_ITEMS and all(_bounded(x) for x in value)
    if isinstance(value, dict):
        return len(value) <= MAX_ITEMS and all(
            _bounded(k) and _bounded(v) for k, v in value.items())
    return False


def _format_bounded(fmt: str) -> bool:
    if len(fmt) > MAX_LEN or fmt.count("%") > MAX_FMTS or "*" in fmt:
        return False
    return all(int(m.group(0)) <= MAX_LEN
               for m in re.finditer(r"\d+", fmt))


def safe_eval(node: ast.AST, _depth: int = 0):
    """Return (value, True) only for bounded, fully concrete literals."""
    if _depth > 32:
        return None, False
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool, bytes,
                                   type(None))):
            return (node.value, True) if _bounded(node.value) \
                else (None, False)
        return None, False
    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) > MAX_ITEMS:
            return None, False
        vals = []
        for elt in node.elts:
            val, ok = safe_eval(elt, _depth + 1)
            if not ok:
                return None, False
            vals.append(val)
        return (tuple(vals) if isinstance(node, ast.Tuple) else vals), True
    if isinstance(node, ast.Dict):
        if len(node.keys) > MAX_ITEMS:
            return None, False
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                return None, False
            kv, ok1 = safe_eval(k, _depth + 1)
            vv, ok2 = safe_eval(v, _depth + 1)
            if not ok1 or not ok2:
                return None, False
            try:
                out[kv] = vv
            except TypeError:
                return None, False
        return out, True
    if isinstance(node, ast.UnaryOp):
        val, ok = safe_eval(node.operand, _depth + 1)
        if not ok:
            return None, False
        try:
            if isinstance(node.op, ast.USub):
                out = -val
            elif isinstance(node.op, ast.UAdd):
                out = +val
            elif isinstance(node.op, ast.Not):
                out = not val
            else:
                return None, False
        except _EVAL_ERRORS:
            return None, False
        return (out, True) if _bounded(out) else (None, False)
    if isinstance(node, ast.BinOp):
        a, ok1 = safe_eval(node.left, _depth + 1)
        b, ok2 = safe_eval(node.right, _depth + 1)
        if not ok1 or not ok2:
            return None, False
        try:
            if isinstance(node.op, ast.Mult):
                for seq, count in ((a, b), (b, a)):
                    if isinstance(seq, (str, bytes, list, tuple)) \
                            and isinstance(count, int) \
                            and len(seq) * max(0, count) > MAX_LEN:
                        return None, False
            if isinstance(node.op, ast.Mod) and isinstance(a, (str, bytes)):
                fmt = a.decode("latin-1") if isinstance(a, bytes) else a
                if not _format_bounded(fmt):
                    return None, False
            if isinstance(node.op, ast.Add) \
                    and isinstance(a, (str, bytes, list, tuple)) \
                    and isinstance(b, type(a)) \
                    and len(a) + len(b) > MAX_LEN:
                return None, False
            if isinstance(node.op, ast.Add):
                out = a + b
            elif isinstance(node.op, ast.Sub):
                out = a - b
            elif isinstance(node.op, ast.Mult):
                out = a * b
            elif isinstance(node.op, ast.FloorDiv):
                out = a // b
            elif isinstance(node.op, ast.Mod):
                out = a % b
            else:
                return None, False
        except _EVAL_ERRORS:
            return None, False
        return (out, True) if _bounded(out) else (None, False)
    return None, False
