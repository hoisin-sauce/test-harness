"""Generic AST mutation operators and shared span helpers.

Every generated mutant carries a ``mutation_class`` bucket tag and stable
``operator`` metadata beside the legacy ``operation`` description.  Edits
replace one or two non-overlapping AST source spans in the original text and
are compile-verified before being emitted.
"""
from __future__ import annotations

import ast
import copy

FLIP = {
    ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.GtE: ast.Lt, ast.Lt: ast.GtE,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn,
    ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is,
}
BOUNDARY_SHIFT = {
    ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Lt: ast.LtE, ast.LtE: ast.Lt,
}

MUTATION_CLASS_ORDER = (
    "default", "boundary", "branch", "boolop", "constant", "call",
    "normalization", "return", "error", "state", "order", "alias",
    "validation",
)

_COPY_BUILTINS = ("list", "dict", "tuple", "set", "frozenset")
_NORMALIZATION_ATTRS = ("strip", "lower", "upper", "lstrip", "rstrip")
_GUARD_CALLS = ("isinstance", "issubclass")
_TYPE_CALLS = ("type",)
_AUG_ASSIGN_FLIP = {ast.Add: ast.Sub, ast.Sub: ast.Add}
_SIMPLE_TARGETS = (ast.Name, ast.Attribute, ast.Subscript)
_UNPARSE_ERRORS = (ValueError, TypeError, SyntaxError, AttributeError,
                   RecursionError, OSError)


def alternative_literal(node: ast.AST) -> str | None:
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    if isinstance(value, bool):
        return "False" if value else "True"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return repr(value + 1)
    if isinstance(value, str):
        return repr(value + "x") if len(value) < 80 else None
    return None


def span_offsets(src: str, node: ast.AST) -> tuple[int, int] | None:
    """Convert AST line/UTF-8 byte columns to Python string indices."""
    try:
        raw = src.encode("utf-8")
        raw_lines = src.splitlines(keepends=True)
        byte_lines = [line.encode("utf-8") for line in raw_lines]
        start_line = int(node.lineno)
        end_line = int(getattr(node, "end_lineno", None) or node.lineno)
        if start_line < 1 or end_line < start_line:
            return None
        start_byte = sum(len(x) for x in byte_lines[:start_line - 1]) \
            + int(node.col_offset)
        end_byte = sum(len(x) for x in byte_lines[:end_line - 1]) \
            + int(node.end_col_offset or node.col_offset)
        start = len(raw[:start_byte].decode("utf-8"))
        end = len(raw[:end_byte].decode("utf-8"))
        return start, end
    except (ValueError, TypeError, SyntaxError, AttributeError,
            UnicodeDecodeError, RecursionError, OSError):
        return None


def _result(src: str, node: ast.AST, replacement_new: str, desc: str, *,
            mutation_class: str, operator: str, line: int | None = None) -> dict | None:
    try:
        compile(replacement_new, "<mutant>", "exec")
    except SyntaxError:
        return None
    if replacement_new == src:
        return None
    lineno = getattr(node, "lineno", 0) if line is None else line
    return {
        "description": f"{desc} at line {lineno}",
        "operation": desc,
        "mutation_class": mutation_class or "other",
        "operator": operator or desc,
        "source": replacement_new,
    }


def mutate_span(src: str, node: ast.AST, replacement: str, desc: str,
                *, mutation_class: str = "", operator: str = "") -> dict | None:
    offs = span_offsets(src, node)
    if offs is None:
        return None
    s, e = offs
    if s < 0 or e < s or e > len(src):
        return None
    new = src[:s] + replacement + src[e:]
    return _result(src, node, new, desc, mutation_class=mutation_class,
                   operator=operator)


def mutate_two_spans(src: str, node_a: ast.AST, rep_a: str,
                     node_b: ast.AST, rep_b: str, desc: str, *,
                     mutation_class: str = "", operator: str = "") -> dict | None:
    offs_a = span_offsets(src, node_a)
    offs_b = span_offsets(src, node_b)
    if offs_a is None or offs_b is None:
        return None
    s_a, e_a = offs_a
    s_b, e_b = offs_b
    if s_a > s_b:
        s_a, e_a, s_b, e_b = s_b, e_b, s_a, e_a
        rep_a, rep_b = rep_b, rep_a
        node_a, node_b = node_b, node_a
    if s_a < 0 or e_a < s_a or s_b < e_a or e_b < s_b or e_b > len(src):
        return None
    new = src[:s_a] + rep_a + src[e_a:s_b] + rep_b + src[e_b:]
    line = min(int(getattr(node_a, "lineno", 0) or 0),
               int(getattr(node_b, "lineno", 0) or 0))
    return _result(src, node_a, new, desc, mutation_class=mutation_class,
                   operator=operator, line=line)


def target_scope_names(target_symbols: object) -> set[str]:
    out: set[str] = set()
    if isinstance(target_symbols, (set, list, tuple)):
        for raw in target_symbols:
            text = str(raw or "").strip()
            if not text:
                continue
            for part in text.replace(":", ".").split("."):
                if part and part not in ("self", "cls"):
                    out.add(part)
    return out


def scope_excluded_nodes(tree: ast.AST, target_symbols: object) -> set[int]:
    """Nodes outside public target functions/classes and in annotations."""
    allowed = target_scope_names(target_symbols)
    excluded: set[int] = set()
    if allowed:
        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        for node in ast.walk(tree):
            scopes: set[str] = set()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                scopes.add(node.name)
            cur: ast.AST = node
            while cur in parents:
                cur = parents[cur]
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef,
                                    ast.ClassDef)):
                    scopes.add(cur.name)
            if not (scopes & allowed):
                excluded.add(id(node))
    # Exclude type annotations and docstrings from mutation.
    ann_roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.annotation is not None:
            ann_roots.append(node.annotation)
        elif isinstance(node, (ast.AnnAssign, ast.FunctionDef,
                               ast.AsyncFunctionDef)):
            ann = getattr(node, "annotation", None)
            if ann is not None:
                ann_roots.append(ann)
            ret = getattr(node, "returns", None)
            if ret is not None:
                ann_roots.append(ret)
    for root in ann_roots:
        for sub in ast.walk(root):
            excluded.add(id(sub))
    for node in ast.walk(tree):
        for dec in getattr(node, "decorator_list", []) or []:
            for sub in ast.walk(dec):
                excluded.add(id(sub))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                excluded.add(id(body[0].value))
    return excluded


def infer_mutation_class(mutant: object) -> str:
    """Infer a class tag for legacy/custom mutant dictionaries."""
    if not isinstance(mutant, dict):
        return "other"
    explicit = str(mutant.get("mutation_class") or "").strip()
    if explicit:
        return explicit
    text = str(mutant.get("operation") or mutant.get("description") or "").lower()
    if "default parameter" in text:
        return "default"
    if "flip comparison" in text or "boundary" in text:
        return "boundary"
    if "if condition" in text:
        return "branch"
    if "and/or" in text or "remove not" in text:
        return "boolop"
    if "numeric constant" in text or "boolean constant" in text:
        return "constant"
    if "copy wrapper" in text or ".copy()" in text:
        return "alias"
    if "drop ." in text:
        return "normalization"
    if "max->min" in text or "min->max" in text:
        return "call"
    if "return" in text:
        return "return"
    if "raise" in text:
        return "error"
    if "assignment" in text or "augmented" in text:
        return "state"
    if "sort" in text or "reverse" in text:
        return "order"
    if "type guard" in text or "type comparison" in text or "isinstance" in text:
        return "validation"
    return "other"


def _compact(text: object, limit: int = 120) -> str:
    one = " ".join(str(text or "").split())
    if len(one) <= limit:
        return one
    return one[:limit - 3] + "..."


def _safe_unparse(node: ast.AST) -> str | None:
    try:
        return ast.unparse(node)
    except _UNPARSE_ERRORS:
        return None


def _expr_names(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}


def _inside_function_ids(tree: ast.AST) -> set[int]:
    inside: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    inside.add(id(sub))
    return inside


def _is_builtin_call(node: ast.AST, names: tuple[str, ...]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name) and func.id in names:
        return True
    if isinstance(func, ast.Attribute) and func.attr in names:
        if isinstance(func.value, ast.Name) \
                and func.value.id in ("builtins", "builtin"):
            return True
    return False


def _is_type_compare(node: ast.AST) -> bool:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return False
    if _is_builtin_call(node.left, _TYPE_CALLS):
        return True
    return any(_is_builtin_call(part, _TYPE_CALLS)
               for part in node.comparators)


def _is_type_guard_expr(node: ast.AST) -> bool:
    return _is_builtin_call(node, _GUARD_CALLS) or _is_type_compare(node)


def _contains_type_guard(expr: ast.AST) -> bool:
    for sub in ast.walk(expr):
        if _is_type_guard_expr(sub):
            return True
    return False


def _add_mutant(buckets: dict[str, list[dict]], seen: set[str],
                path: str, m: dict | None) -> None:
    if not m:
        return
    source = str(m.get("source") or "")
    if not source or source in seen:
        return
    seen.add(source)
    if path:
        m.setdefault("path", path)
    cls = str(m.get("mutation_class") or "other")
    buckets.setdefault(cls, []).append(m)


def _collect_defaults(tree: ast.AST, src: str, add, skip) -> None:
    """Default argument literal mutations."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if skip(node):
            continue
        args = node.args
        pos = list(getattr(args, "posonlyargs", [])) + list(args.args)
        defaults = list(args.defaults)
        paired = list(zip(pos[len(pos) - len(defaults):], defaults)) \
            if defaults else []
        paired += list(zip(args.kwonlyargs, args.kw_defaults))
        for arg, default in paired:
            if default is None:
                continue
            alt = alternative_literal(default)
            if alt is None:
                continue
            old = ast.get_source_segment(src, default) or "?"
            add(mutate_span(
                src, default, alt,
                f"mutate default parameter {arg.arg} ({old} -> {alt})",
                mutation_class="default", operator="default_literal"))


def _collect_returns(tree: ast.AST, src: str, inside: set[int],
                     add, skip) -> None:
    """Return value mutations: None, negation, literal shifts."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        if skip(node) or id(node) not in inside or skip(node.value):
            continue
        old = ast.get_source_segment(src, node.value)
        if not old:
            continue
        old_short = _compact(old)
        add(mutate_span(
            src, node.value, "None",
            f"replace return value with None ({old_short})",
            mutation_class="return", operator="return_none"))
        add(mutate_span(
            src, node.value, f"not ({old})",
            f"negate return value ({old_short})",
            mutation_class="return", operator="return_negate"))
        alt = alternative_literal(node.value)
        if alt is not None and alt != old:
            add(mutate_span(
                src, node.value, alt,
                f"mutate return literal ({old_short} -> {alt})",
                mutation_class="return", operator="return_literal"))


def _collect_errors(tree: ast.AST, src: str, inside: set[int],
                    add, skip) -> None:
    """Raise statement mutations: remove or retarget exception class."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise):
            continue
        if skip(node) or id(node) not in inside:
            continue
        old = _compact(ast.get_source_segment(src, node) or "raise")
        add(mutate_span(
            src, node, "pass",
            f"remove raise statement ({old})",
            mutation_class="error", operator="raise_remove"))
        add(mutate_span(
            src, node, 'raise RuntimeError("mutated")',
            f"replace raise with RuntimeError ({old})",
            mutation_class="error", operator="raise_type"))


def _collect_assignments(tree: ast.AST, src: str, inside: set[int],
                         add, skip) -> None:
    """Assignment mutations: drop, negate assigned value, self-swap."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if skip(node) or id(node) not in inside:
            continue
        target_src = " = ".join(
            _compact(ast.get_source_segment(src, t) or "?")
            for t in node.targets)
        add(mutate_span(
            src, node, "pass", f"drop assignment to {target_src}",
            mutation_class="state", operator="assign_drop"))
        if len(node.targets) != 1:
            continue
        target = node.targets[0]
        value_src = ast.get_source_segment(src, node.value)
        if value_src and not skip(node.value):
            add(mutate_span(
                src, node.value, f"not ({value_src})",
                f"negate assigned value for {target_src}",
                mutation_class="state", operator="assign_negate"))
        if isinstance(target, (ast.Tuple, ast.List)) \
                and isinstance(node.value, (ast.Tuple, ast.List)) \
                and len(target.elts) == len(node.value.elts) \
                and all(isinstance(e, _SIMPLE_TARGETS)
                        for e in target.elts):
            target_lhs = ast.get_source_segment(src, target)
            if target_lhs:
                add(mutate_span(
                    src, node.value, target_lhs,
                    f"replace swap assignment with self-assignment ({_compact(target_lhs)})",
                    mutation_class="state", operator="assign_self_swap"))


def _collect_assignment_swaps(tree: ast.AST, src: str, inside: set[int],
                              add, skip) -> None:
    """Swap RHS values of adjacent simple assignment statements."""
    for parent in ast.walk(tree):
        for _field, value in ast.iter_fields(parent):
            if not isinstance(value, list) or len(value) < 2:
                continue
            if not all(isinstance(item, ast.stmt) for item in value):
                continue
            for idx in range(len(value) - 1):
                first, second = value[idx], value[idx + 1]
                if not isinstance(first, ast.Assign) \
                        or not isinstance(second, ast.Assign):
                    continue
                if skip(first) or skip(second):
                    continue
                if id(first) not in inside or id(second) not in inside:
                    continue
                if len(first.targets) != 1 or len(second.targets) != 1:
                    continue
                t_first, t_second = first.targets[0], second.targets[0]
                if not isinstance(t_first, _SIMPLE_TARGETS) \
                        or not isinstance(t_second, _SIMPLE_TARGETS):
                    continue
                bindings: set[str] = set()
                for target in (t_first, t_second):
                    if isinstance(target, ast.Name):
                        bindings.add(target.id)
                if _expr_names(first.value) & bindings \
                        or _expr_names(second.value) & bindings:
                    continue
                val_a = ast.get_source_segment(src, first.value)
                val_b = ast.get_source_segment(src, second.value)
                if not val_a or not val_b or val_a == val_b:
                    continue
                desc = (f"swap assigned values of "
                        f"{_compact(ast.get_source_segment(src, t_first))} "
                        f"and {_compact(ast.get_source_segment(src, t_second))}")
                add(mutate_two_spans(
                    src, first.value, val_b, second.value, val_a, desc,
                    mutation_class="state", operator="assign_swap"))


def _collect_augassigns(tree: ast.AST, src: str, inside: set[int],
                        add, skip) -> None:
    """Augmented assignment drop and arithmetic operator swap."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.AugAssign):
            continue
        if skip(node) or id(node) not in inside:
            continue
        target_src = _compact(ast.get_source_segment(src, node.target) or "?")
        add(mutate_span(
            src, node, "pass",
            f"drop augmented assignment to {target_src}",
            mutation_class="state", operator="augassign_drop"))
        flip_op = _AUG_ASSIGN_FLIP.get(type(node.op))
        if flip_op is not None:
            repl_node = copy.deepcopy(node)
            repl_node.op = flip_op()
            repl = _safe_unparse(repl_node)
            if repl:
                add(mutate_span(
                    src, node, repl,
                    f"swap augmented assignment operator for {target_src}",
                    mutation_class="state", operator="augassign_op"))


def _collect_order(tree: ast.AST, src: str, add, skip) -> None:
    """Ordering operators: toggle/insert reverse on sorted() and .sort()."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or skip(node):
            continue
        func = node.func
        is_sorted = isinstance(func, ast.Name) and func.id == "sorted"
        is_sort = isinstance(func, ast.Attribute) and func.attr == "sort"
        if not (is_sorted or is_sort):
            continue
        if any(kw.arg is None for kw in node.keywords):
            continue
        label = func.id if is_sorted else func.attr
        old = _compact(ast.get_source_segment(src, node))
        repl_node = copy.deepcopy(node)
        existing = next(
            (i for i, kw in enumerate(repl_node.keywords)
             if kw.arg == "reverse"), None)
        if existing is None:
            repl_node.keywords.append(
                ast.keyword(arg="reverse", value=ast.Constant(value=True)))
            desc = f"add reverse=True to {label} call ({old})"
            operator = "order_reverse_add"
        else:
            kw = repl_node.keywords[existing]
            if isinstance(kw.value, ast.Constant) \
                    and isinstance(kw.value.value, bool):
                kw.value = ast.Constant(value=not kw.value.value)
                desc = f"toggle reverse keyword of {label} call ({old})"
            else:
                kw.value = ast.UnaryOp(op=ast.Not(), operand=kw.value)
                desc = f"negate reverse keyword of {label} call ({old})"
            operator = "order_reverse_toggle"
        repl = _safe_unparse(repl_node)
        if repl:
            add(mutate_span(
                src, node, repl, desc,
                mutation_class="order", operator=operator))


def _collect_alias(tree: ast.AST, src: str, add, skip) -> None:
    """Alias/copy wrappers: drop safe single-argument wrappers and copy()."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or skip(node):
            continue
        func = node.func
        old = _compact(ast.get_source_segment(src, node))
        if isinstance(func, ast.Name) and func.id in _COPY_BUILTINS:
            if len(node.args) == 1 and not node.keywords \
                    and not isinstance(node.args[0], ast.Starred):
                arg_src = ast.get_source_segment(src, node.args[0])
                if arg_src:
                    add(mutate_span(
                        src, node, arg_src,
                        f"drop {func.id} copy wrapper ({old})",
                        mutation_class="alias",
                        operator=f"alias_drop_{func.id}"))
        elif isinstance(func, ast.Attribute) and func.attr == "copy":
            if not node.args and not node.keywords:
                recv = ast.get_source_segment(src, func.value)
                if recv:
                    add(mutate_span(
                        src, node, recv,
                        f"drop .copy() call ({old})",
                        mutation_class="alias",
                        operator="alias_drop_copy"))


def _collect_guard_conditions(tree: ast.AST, src: str, add, skip) -> None:
    """Force or un-negate whole type-guard conditions on if/while."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.While)) and not skip(node):
            if not _contains_type_guard(node.test):
                continue
            old = _compact(ast.get_source_segment(src, node.test))
            add(mutate_span(
                src, node.test, "True",
                f"force type guard condition True ({old})",
                mutation_class="validation", operator="guard_condition_true"))
            add(mutate_span(
                src, node.test, "False",
                f"force type guard condition False ({old})",
                mutation_class="validation", operator="guard_condition_false"))
            if isinstance(node.test, ast.UnaryOp) \
                    and isinstance(node.test.op, ast.Not):
                operand = ast.get_source_segment(src, node.test.operand)
                if operand:
                    add(mutate_span(
                        src, node.test, operand,
                        f"remove negation from type guard condition ({old})",
                        mutation_class="validation",
                        operator="guard_condition_unnegate"))


def _collect_guard_expressions(tree: ast.AST, src: str, add, skip) -> None:
    """Force type guard calls/comparisons and remove guard negation."""
    for node in ast.walk(tree):
        if skip(node):
            continue
        old = _compact(ast.get_source_segment(src, node))
        if isinstance(node, ast.Call) and _is_builtin_call(node, _GUARD_CALLS):
            add(mutate_span(
                src, node, "True", f"force type guard True ({old})",
                mutation_class="validation", operator="guard_call_true"))
            add(mutate_span(
                src, node, "False", f"force type guard False ({old})",
                mutation_class="validation", operator="guard_call_false"))
        elif isinstance(node, ast.Compare) and _is_type_compare(node):
            add(mutate_span(
                src, node, "True",
                f"force type comparison True ({old})",
                mutation_class="validation",
                operator="type_compare_true"))
            add(mutate_span(
                src, node, "False",
                f"force type comparison False ({old})",
                mutation_class="validation",
                operator="type_compare_false"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) \
                and _is_type_guard_expr(node.operand):
            operand = ast.get_source_segment(src, node.operand)
            if operand:
                add(mutate_span(
                    src, node, operand,
                    f"remove negation from type guard ({old})",
                    mutation_class="validation",
                    operator="guard_not_remove"))


def _collect_core(tree: ast.AST, src: str, add, skip) -> None:
    """Existing core operators: comparisons, branches, booleans, calls."""
    for node in ast.walk(tree):
        if skip(node):
            continue
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            old = ast.get_source_segment(src, node)
            try:
                flip = FLIP.get(type(node.ops[0]))
                if flip is not None:
                    repl = ast.unparse(ast.Compare(
                        left=node.left, ops=[flip()],
                        comparators=node.comparators))
                    add(mutate_span(
                        src, node, repl,
                        f"flip comparison ({old} -> {repl})",
                        mutation_class="boundary",
                        operator="comparison_flip"))
                shift = BOUNDARY_SHIFT.get(type(node.ops[0]))
                if shift is not None:
                    repl = ast.unparse(ast.Compare(
                        left=node.left, ops=[shift()],
                        comparators=node.comparators))
                    add(mutate_span(
                        src, node, repl,
                        f"shift comparison boundary ({old} -> {repl})",
                        mutation_class="boundary",
                        operator="comparison_shift"))
            except _UNPARSE_ERRORS:
                pass
        elif isinstance(node, ast.If):
            old = ast.get_source_segment(src, node.test)
            if old:
                add(mutate_span(
                    src, node.test, f"not ({old})",
                    f"negate if condition ({old})",
                    mutation_class="branch", operator="branch_negate"))
                add(mutate_span(
                    src, node.test, "True",
                    f"force if condition True ({old})",
                    mutation_class="branch", operator="branch_true"))
                add(mutate_span(
                    src, node.test, "False",
                    f"force if condition False ({old})",
                    mutation_class="branch", operator="branch_false"))
        elif isinstance(node, ast.BoolOp):
            old = ast.get_source_segment(src, node)
            if old:
                repl = (" or " if isinstance(node.op, ast.And) else " and ").join(
                    ast.unparse(v) for v in node.values)
                add(mutate_span(
                    src, node, repl, f"swap and/or ({old})",
                    mutation_class="boolop", operator="boolop_swap"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            old = ast.get_source_segment(src, node)
            operand = ast.get_source_segment(src, node.operand)
            if old and operand:
                add(mutate_span(
                    src, node, operand, f"remove not ({old})",
                    mutation_class="boolop", operator="boolop_not_remove"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            add(mutate_span(
                src, node, "False" if node.value else "True",
                f"flip boolean constant {node.value}",
                mutation_class="constant", operator="constant_bool"))
        elif isinstance(node, ast.Constant) \
                and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            add(mutate_span(
                src, node, repr(node.value + 1),
                f"bump numeric constant {node.value}",
                mutation_class="constant", operator="constant_numeric"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("max", "min"):
            other = "min" if node.func.id == "max" else "max"
            try:
                repl_node = copy.deepcopy(node)
                repl_node.func.id = other
                repl = ast.unparse(repl_node)
                add(mutate_span(
                    src, node, repl,
                    f"swap {node.func.id}->{other} call",
                    mutation_class="call", operator="call_minmax_swap"))
            except _UNPARSE_ERRORS:
                pass


def _collect_normalization(tree: ast.AST, src: str, add, skip) -> None:
    """Normalization method drops (strip/lower/upper variants)."""
    for node in ast.walk(tree):
        if skip(node) or not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        if func.attr not in _NORMALIZATION_ATTRS:
            continue
        replacement = ast.get_source_segment(src, func.value)
        if not replacement:
            continue
        add(mutate_span(
            src, node, replacement, f"drop .{func.attr}() call",
            mutation_class="normalization", operator="normalization_drop"))


def generate_mutants(src: str, *, max_mutants: int = 24,
                     target_symbols: object = None,
                     path: str = "") -> list[dict]:
    """Generate compile-verified mutants, round-robin across classes."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    excluded = scope_excluded_nodes(tree, target_symbols)
    inside = _inside_function_ids(tree)
    buckets: dict[str, list[dict]] = {key: [] for key in MUTATION_CLASS_ORDER}
    seen: set[str] = set()

    def add(m: dict | None) -> None:
        _add_mutant(buckets, seen, path, m)

    def skip(node: ast.AST) -> bool:
        return id(node) in excluded

    _collect_defaults(tree, src, add, skip)
    _collect_returns(tree, src, inside, add, skip)
    _collect_errors(tree, src, inside, add, skip)
    _collect_assignments(tree, src, inside, add, skip)
    _collect_assignment_swaps(tree, src, inside, add, skip)
    _collect_augassigns(tree, src, inside, add, skip)
    _collect_order(tree, src, add, skip)
    _collect_alias(tree, src, add, skip)
    _collect_guard_conditions(tree, src, add, skip)
    _collect_guard_expressions(tree, src, add, skip)
    _collect_core(tree, src, add, skip)
    _collect_normalization(tree, src, add, skip)

    # Round-robin across operation classes so no family is truncated away.
    limit = max(1, int(max_mutants))
    ordered = [key for key in MUTATION_CLASS_ORDER if key in buckets]
    ordered += sorted(key for key in buckets if key not in MUTATION_CLASS_ORDER)
    out: list[dict] = []
    index = {key: 0 for key in ordered}
    while len(out) < limit:
        progressed = False
        for key in ordered:
            bucket = buckets[key]
            if index[key] < len(bucket):
                out.append(bucket[index[key]])
                index[key] += 1
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
    return out
