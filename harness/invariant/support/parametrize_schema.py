"""Generic pytest parametrize schema validation and safe normalization.

Public-code-only helpers shared by static pytest schema checks and safe test
preprocessing.  All checks derive their behavior purely from AST shape and
literal metadata; nothing here is specific to a task, symbol, or domain.
"""
from __future__ import annotations

import ast
import re

from . import pure_eval as pe

_CONTAINER_WORD_RE = re.compile(
    r"\b(?:tuples?|pairs?|rows?|records?|two-element|2-element)\b", re.I)


def issue(test: str, rule: str, message: str, *,
          line: int | None = None, excerpt: str = "") -> dict:
    out = {"test": test, "rule": rule, "message": message}
    if line:
        out["line"] = int(line)
    if excerpt:
        out["excerpt"] = excerpt[:160]
    return out


def line_excerpt(code: str, lineno: int | None) -> str:
    if not lineno or lineno < 1:
        return ""
    lines = code.splitlines()
    if lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def literal_str_list(node: ast.AST | None,
                     constants: dict[str, ast.AST] | None = None,
                     seen: set[str] | None = None) -> list[str]:
    if node is None:
        return []
    if isinstance(node, ast.Name) and constants and node.id in constants:
        seen = set(seen or ())
        if node.id in seen:
            return []
        seen.add(node.id)
        return literal_str_list(constants[node.id], constants, seen)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [x.strip() for x in node.value.split(",") if x.strip()]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.append(elt.value.strip())
            elif isinstance(elt, ast.Name) and constants \
                    and elt.id in constants:
                out.extend(literal_str_list(elt, constants, seen))
        return [x for x in out if x]
    return []


def module_constants(tree: ast.Module) -> dict[str, ast.AST]:
    constants: dict[str, ast.AST] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            constants[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) \
                and isinstance(stmt.target, ast.Name) \
                and stmt.value is not None:
            constants[stmt.target.id] = stmt.value
    return constants


def resolve_const_node(node: ast.AST | None,
                       constants: dict[str, ast.AST] | None,
                       seen: set[str] | None = None) -> ast.AST | None:
    if isinstance(node, ast.Name) and constants and node.id in constants:
        seen = set(seen or ())
        if node.id in seen:
            return node
        seen.add(node.id)
        return resolve_const_node(constants[node.id], constants, seen)
    return node


def const_values(constants: dict[str, ast.AST] | None) -> dict[str, object]:
    out: dict[str, object] = {}
    for name, node in (constants or {}).items():
        try:
            out[name] = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError,
                RecursionError):
            continue
    return out


def expand_generator_values(values_node: ast.AST,
                            constants: dict[str, ast.AST] | None
                            ) -> list[object] | None:
    """Evaluate a simple deterministic generator/constant expression."""
    values_node = resolve_const_node(values_node, constants)
    if not isinstance(values_node, (ast.GeneratorExp, ast.ListComp,
                                    ast.Tuple, ast.List,
                                    ast.SetComp)):
        return None
    if isinstance(values_node, (ast.Tuple, ast.List)):
        return None
    try:
        ev = pe.PureEvaluator(const_values(constants))
        val = ev.eval_expr(values_node, dict(const_values(constants)))
    except (pe.PureEvalError, pe.PureEvalLimit, pe._UnknownPath):
        return None
    if isinstance(val, (list, tuple, set)):
        return list(val)
    return None


def is_pytest_param_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (isinstance(func, ast.Attribute) and func.attr == "param"
            and isinstance(func.value, ast.Name)
            and func.value.id == "pytest")


def label_tuple_row(row: ast.AST | None) -> tuple[ast.AST, str] | None:
    """Return ``(value_node, literal_label)`` for a label-shaped row.

    Matches only a direct two-element tuple/list whose second element is a
    literal string.  This shape is merely candidate evidence; callers decide
    whether ids or contract metadata make it unambiguous.
    """
    if not isinstance(row, (ast.Tuple, ast.List)) or len(row.elts) != 2:
        return None
    second = row.elts[1]
    if isinstance(second, ast.Constant) and isinstance(second.value, str):
        return row.elts[0], second.value
    return None


def literal_ids_for_decorator(dec: ast.Call,
                              constants: dict[str, ast.AST] | None = None
                              ) -> list[str] | None:
    ids_nodes = [kw for kw in dec.keywords if kw.arg == "ids"]
    if len(ids_nodes) != 1:
        return None
    node = resolve_const_node(ids_nodes[0].value, constants)
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    out: list[str] = []
    for elt in node.elts:
        elt = resolve_const_node(elt, constants)
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            out.append(elt.value)
        else:
            return None
    return out


def ids_match_labels(ids: list[str] | None, labels: list[str]) -> bool:
    if ids is None or len(ids) != len(labels):
        return False
    return all(a == b for a, b in zip(ids, labels))


def function_signature_argnames(fn: ast.AST) -> set[str]:
    args = getattr(fn, "args", None)
    if args is None:
        return set()
    names: set[str] = set()
    for arg in list(getattr(args, "posonlyargs", ())) \
            + list(args.args) + list(args.kwonlyargs):
        names.add(arg.arg)
    return names


def missing_signature_argnames(fn: ast.AST, names: object) -> list[str]:
    args = getattr(fn, "args", None)
    if args is None:
        return []
    if getattr(args, "vararg", None) is not None \
            or getattr(args, "kwarg", None) is not None:
        return []
    present = function_signature_argnames(fn)
    return [str(name) for name in names if str(name) not in present]


def parametrize_call_parts(dec: ast.Call,
                           constants: dict[str, ast.AST] | None = None
                           ) -> tuple[list[str], ast.AST | None]:
    args = list(dec.args)
    names_node = args[0] if args else None
    values_node = args[1] if len(args) > 1 else None
    for kw in dec.keywords:
        if kw.arg in ("argnames", "parameter_names"):
            names_node = kw.value
        elif kw.arg in ("argvalues", "values"):
            values_node = kw.value
    return literal_str_list(names_node, constants), values_node


def parametrize_problems(fn, test_name: str, code: str,
                         constants: dict[str, ast.AST] | None = None
                         ) -> tuple[list[dict], set[str], list[dict]]:
    issues: list[dict] = []
    warnings: list[dict] = []
    declared: set[str] = set()
    seen_param_decorators: dict[str, ast.AST] = {}
    for dec in fn.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        func = dec.func
        name = func.attr if isinstance(func, ast.Attribute) else (
            func.id if isinstance(func, ast.Name) else "")
        if name != "parametrize":
            continue
        names, values_node = parametrize_call_parts(dec, constants)
        if not names:
            continue
        dec_line = getattr(dec, "lineno", None)
        if len(set(names)) != len(names):
            issues.append(issue(
                test_name, "parametrize_duplicate_params",
                f"parametrize declares duplicate parameter names: {names}",
                line=dec_line, excerpt=line_excerpt(code, dec_line)))
        overlap = sorted(
            n for n in names
            if n in seen_param_decorators or n in declared)
        if overlap:
            issues.append(issue(
                test_name, "parametrize_stacked_overlap",
                "stacked parametrize decorators bind overlapping "
                f"parameters: {overlap}",
                line=dec_line, excerpt=line_excerpt(code, dec_line)))
        for n in names:
            seen_param_decorators[n] = dec
        declared.update(names)
        if values_node is None:
            issues.append(issue(
                test_name, "parametrize_missing_values",
                "parametrize decorator has no literal/argvalues expression",
                line=dec_line, excerpt=line_excerpt(code, dec_line)))
            continue
        resolved_values = resolve_const_node(values_node, constants)
        row_count: int | None = None
        literal_ids = literal_ids_for_decorator(dec, constants)
        if isinstance(resolved_values, (ast.List, ast.Tuple)):
            rows_seq = list(resolved_values.elts)
            row_count = len(rows_seq)
            label_labels: list[str] = []
            all_label_rows = bool(rows_seq)
            for row in rows_seq:
                if isinstance(row, ast.Starred):
                    all_label_rows = False
                    break
                info = label_tuple_row(resolve_const_node(row, constants))
                if info is None:
                    all_label_rows = False
                    break
                label_labels.append(info[1])
            label_ids_match = (
                all_label_rows and ids_match_labels(literal_ids,
                                                    label_labels))
            for ridx, row in enumerate(rows_seq, 1):
                row_line = getattr(row, "lineno", dec_line)
                if isinstance(row, ast.Starred):
                    continue
                row = resolve_const_node(row, constants)
                if isinstance(row, ast.Call):
                    if is_pytest_param_call(row):
                        if any(isinstance(a, ast.Starred) for a in row.args):
                            continue
                        if len(row.args) != len(names):
                            issues.append(issue(
                                test_name, "pytest_param_arity",
                                f"pytest.param row {ridx} supplies "
                                f"{len(row.args)} value(s) for {len(names)} "
                                f"parametrize argument(s)",
                                line=row_line,
                                excerpt=line_excerpt(code, row_line)))
                        for kw in row.keywords:
                            if kw.arg == "id" and not (
                                    isinstance(kw.value, ast.Constant)
                                    and isinstance(
                                        kw.value.value,
                                        (str, type(None)))):
                                issues.append(issue(
                                    test_name, "pytest_param_id_shape",
                                    f"pytest.param row {ridx} id must be a "
                                    f"literal string or None",
                                    line=row_line,
                                    excerpt=line_excerpt(code, row_line)))
                    # Arbitrary helpers (including custom param()) are valid
                    # runtime row factories; do not guess their shape.
                    continue
                if len(names) > 1:
                    if isinstance(row, (ast.Tuple, ast.List)):
                        if any(isinstance(x, ast.Starred) for x in row.elts):
                            continue
                        if len(row.elts) != len(names):
                            issues.append(issue(
                                test_name, "parametrize_row_shape",
                                f"parametrize row {ridx} declares {len(names)} "
                                f"parameter(s) but supplies {len(row.elts)} "
                                f"value(s)",
                                line=row_line,
                                excerpt=line_excerpt(code, row_line)))
                    elif isinstance(row, (ast.Dict, ast.Set, ast.Constant,
                                          ast.GeneratorExp, ast.Lambda)):
                        issues.append(issue(
                            test_name, "parametrize_row_shape",
                            f"parametrize row {ridx} declares {len(names)} "
                            f"parameter(s) but supplies a non-tuple/list row",
                            line=row_line,
                            excerpt=line_excerpt(code, row_line)))
                    # Name/Attribute/Subscript/IfExp row expressions are
                    # valid runtime values; do not guess their shape.
                else:
                    label_info = label_tuple_row(row)
                    if label_info is None:
                        continue
                    label_text = label_info[1]
                    ids_nodes = [
                        kw.value for kw in dec.keywords if kw.arg == "ids"]
                    if ids_nodes:
                        if label_ids_match:
                            issues.append(issue(
                                test_name, "parametrize_row_label_tuple",
                                f"single-parameter parametrize row {ridx} is "
                                f"a (value, label) tuple/list with literal "
                                f"label {label_text!r} while ids= already "
                                f"supplies matching labels",
                                line=row_line,
                                excerpt=line_excerpt(code, row_line)))
                        else:
                            # Advisory only here: without matching literal ids
                            # a legitimate single-parameter value can itself be
                            # a two-element pair whose second element is a
                            # string.
                            warnings.append(issue(
                                test_name, "parametrize_row_id_warning",
                                f"single-parameter parametrize row {ridx} "
                                f"looks like a (value, id) pair while ids= is "
                                f"also supplied",
                                line=row_line,
                                excerpt=line_excerpt(code, row_line)))
                    elif not ids_nodes:
                        # No literal ids and no contract evidence reach this
                        # static path: do not guess-unwrap, and surface an
                        # explicit diagnostic for model/static repair.
                        warnings.append(issue(
                            test_name, "parametrize_row_label_tuple",
                            f"single-parameter parametrize row {ridx} looks "
                            f"like a (value, label) tuple/list with literal "
                            f"label {label_text!r} but no literal ids= are "
                            f"supplied; add matching ids or use non-label "
                            f"values if it is not a real tuple value",
                            line=row_line,
                            excerpt=line_excerpt(code, row_line)))
        else:
            # Deterministic generator/list-comprehension argvalues: expand
            # and validate row shape when fully static.
            expanded = expand_generator_values(values_node, constants)
            if expanded is not None:
                row_count = len(expanded)
                if len(names) > 1:
                    for ridx, row in enumerate(expanded, 1):
                        if isinstance(row, (tuple, list)):
                            if len(row) != len(names):
                                issues.append(issue(
                                    test_name, "parametrize_row_shape",
                                    f"parametrize row {ridx} declares "
                                    f"{len(names)} parameter(s) but supplies "
                                    f"{len(row)} value(s)",
                                    line=dec_line,
                                    excerpt=line_excerpt(code, dec_line)))
                        else:
                            issues.append(issue(
                                test_name, "parametrize_row_shape",
                                f"parametrize row {ridx} declares "
                                f"{len(names)} parameter(s) but supplies a "
                                f"non-tuple/list row",
                                line=dec_line,
                                excerpt=line_excerpt(code, dec_line)))
        for kw in dec.keywords:
            if kw.arg == "ids" and isinstance(kw.value, ast.Constant):
                val = kw.value.value
                if not isinstance(val, (str, type(None))):
                    issues.append(issue(
                        test_name, "parametrize_ids_shape",
                        "parametrize ids literal must be a string/None or "
                        "sequence/callable",
                        line=dec_line, excerpt=line_excerpt(code, dec_line)))
            elif kw.arg == "ids" and isinstance(
                    kw.value, (ast.List, ast.Tuple)):
                if row_count is not None:
                    if len(kw.value.elts) != row_count:
                        issues.append(issue(
                            test_name, "parametrize_ids_mismatch",
                            f"parametrize has {row_count} "
                            f"value(s) but {len(kw.value.elts)} id(s)",
                            line=getattr(kw.value, "lineno", dec_line),
                            excerpt=line_excerpt(code, dec_line)))
                    literal_id_strings: list[str] = []
                    for id_elt in kw.value.elts:
                        if isinstance(id_elt, ast.Constant) \
                                and isinstance(id_elt.value, str):
                            literal_id_strings.append(id_elt.value)
                    if len(literal_id_strings) != len(set(literal_id_strings)):
                        issues.append(issue(
                            test_name, "parametrize_duplicate_ids",
                            "parametrize ids literal contains duplicates",
                            line=getattr(kw.value, "lineno", dec_line),
                            excerpt=line_excerpt(code, dec_line)))
        # Duplicate literal ids across pytest.param rows in this decorator.
        if isinstance(resolved_values, (ast.List, ast.Tuple)):
            row_ids: list[str] = []
            for row in resolved_values.elts:
                row = resolve_const_node(row, constants)
                if isinstance(row, ast.Call):
                    f = row.func
                    fname = f.attr if isinstance(f, ast.Attribute) else (
                        f.id if isinstance(f, ast.Name) else "")
                    if fname == "param":
                        for kw in row.keywords:
                            if kw.arg == "id" and isinstance(
                                    kw.value, ast.Constant) \
                                    and isinstance(kw.value.value, str):
                                row_ids.append(kw.value.value)
            if len(row_ids) != len(set(row_ids)):
                issues.append(issue(
                    test_name, "parametrize_duplicate_ids",
                    "pytest.param id values contain duplicates",
                    line=dec_line, excerpt=line_excerpt(code, dec_line)))
    for missing in missing_signature_argnames(fn, sorted(declared)):
        dec = seen_param_decorators.get(missing)
        line = getattr(dec, "lineno", getattr(fn, "lineno", None))
        issues.append(issue(
            test_name, "parametrize_missing_argname",
            f"parametrize declares argument {missing!r} which is not present "
            f"in the test function signature",
            line=line, excerpt=line_excerpt(code, line)))
    return issues, declared, warnings


def parametrize_schema_problems(tests: list[dict]) -> dict:
    """Validate raw parametrize schema without preprocessing normalizations."""
    issues: list[dict] = []
    warnings: list[dict] = []
    checked = 0
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "test")
        code = str(entry.get("code") or "")
        checked += 1
        try:
            tree = ast.parse(code)
        except SyntaxError:
            issues.append(issue(name, "syntax_error",
                                "test code is not parseable Python"))
            continue
        constants = module_constants(tree)
        for fn in tree.body:
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and fn.name.startswith("test_"):
                p_issues, _declared, p_warnings = parametrize_problems(
                    fn, name, code, constants)
                issues.extend(p_issues)
                warnings.extend(p_warnings)
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) \
                    or not cls.name.startswith("Test"):
                continue
            for m in cls.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and m.name.startswith("test_"):
                    p_issues, _declared, p_warnings = parametrize_problems(
                        m, name, code, constants)
                    issues.extend(p_issues)
                    warnings.extend(p_warnings)
    return {"ok": not issues, "blocking": issues,
            "warnings": warnings, "checked_tests": checked}


raw_parametrize_schema_problems = parametrize_schema_problems


def _contract_param_container_evidence(contract: object,
                                       argname: str) -> str | None:
    """Return ``container``/``scalar``/None for contract parameter evidence."""
    if not isinstance(contract, dict):
        return None
    seen = False
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        params = entry.get("parameters")
        if not isinstance(params, dict) or argname not in params:
            continue
        desc = str(params.get(argname) or "")
        if not desc:
            continue
        seen = True
        if _CONTAINER_WORD_RE.search(desc):
            return "container"
        try:
            from . import constraint_model as cm
            schema = cm.container_schema(desc)
        except (ValueError, TypeError, AttributeError):
            continue
        if schema.get("pair") or schema.get("rows") \
                or schema.get("accept_tuple") \
                or schema.get("outer") == "tuple":
            return "container"
    return "scalar" if seen else None


def _contract_param_type_conflict(contract: object, argname: str) -> bool:
    return _contract_param_container_evidence(
        contract, argname) == "container"


def unwrap_label_tuple_rows(tests: list[dict], contract: object = None) -> dict:
    """Safely unwrap single-arg ``(value, label)`` rows with evidence.

    Only literal argvalue sequences where every row is a direct two-element
    tuple/list with a literal string second element are considered.  Rows are
    unwrapped when literal ``ids`` exactly match the labels, or when no ids
    are supplied and explicit contract metadata describes a parameter that is
    not tuple-shaped with unique labels.  Without ids/contract evidence rows
    are left untouched instead of guessing.
    """
    out_tests: list[dict] = []
    changed: list[str] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        out = dict(entry)
        name = str(out.get("name") or "test")
        code = str(out.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            out_tests.append(out)
            continue
        constants = module_constants(tree)
        modified = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            fname = func.attr if isinstance(func, ast.Attribute) else (
                func.id if isinstance(func, ast.Name) else "")
            if fname != "parametrize":
                continue
            names, values_node = parametrize_call_parts(node, constants)
            if len(names) != 1:
                continue
            # Only rewrite direct literal sequences; mutating a shared module
            # constant would change unrelated uses of that constant.
            if not isinstance(values_node, (ast.List, ast.Tuple)):
                continue
            rows = list(values_node.elts)
            if not rows:
                continue
            unwrapped: list[ast.AST] = []
            labels: list[str] = []
            for row in rows:
                if isinstance(row, ast.Starred):
                    break
                info = label_tuple_row(row)
                if info is None:
                    break
                value_node, label = info
                unwrapped.append(value_node)
                labels.append(label)
            if len(unwrapped) != len(rows):
                continue
            ids_nodes = [kw for kw in node.keywords if kw.arg == "ids"]
            if len(ids_nodes) > 1:
                continue
            if ids_nodes:
                literal_ids = literal_ids_for_decorator(node, constants)
                if not ids_match_labels(literal_ids, labels):
                    continue
            else:
                if len(set(labels)) != len(labels):
                    continue
                evidence = _contract_param_container_evidence(
                    contract, names[0])
                if evidence != "scalar":
                    continue
            for idx, value_node in enumerate(unwrapped):
                values_node.elts[idx] = value_node
            modified = True
        if not modified:
            out_tests.append(out)
            continue
        try:
            out["code"] = ast.unparse(tree)
        except (ValueError, TypeError, SyntaxError):
            out_tests.append(dict(entry))
            continue
        changed.append(name)
        out_tests.append(out)
    return {"tests": out_tests, "changed": changed}
