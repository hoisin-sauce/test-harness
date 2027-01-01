"""Deterministic public-only test preprocessing.

Renders optional structured parametrize tables into valid pytest decorator code
and performs only safe contract-derived import module remapping.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys

from . import parametrize_schema

_ALLOWED_STDLIB = set(getattr(sys, "stdlib_module_names", ())) | {
    "pytest", "unittest",
}


def _py_literal(value: object) -> str | None:
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, list):
        parts = [_py_literal(v) for v in value]
        if any(p is None for p in parts):
            return None
        return "[" + ", ".join(parts) + "]"
    if isinstance(value, tuple):
        parts = [_py_literal(v) for v in value]
        if any(p is None for p in parts):
            return None
        suffix = "," if len(parts) == 1 else ""
        return "(" + ", ".join(parts) + suffix + ")"
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            if not isinstance(k, str):
                return None
            kp = repr(k)
            vp = _py_literal(v)
            if vp is None:
                return None
            parts.append(f"{kp}: {vp}")
        return "{" + ", ".join(parts) + "}"
    return None


def _is_parametrize_decorator(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr == "parametrize"
    if isinstance(node, ast.Name):
        return node.id == "parametrize"
    return False


def _target_test_function(tree: ast.Module, name: str):
    candidates = [n for n in tree.body
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name.startswith("test_")]
    for fn in candidates:
        if fn.name == name:
            return fn
    return None


def _has_module_pytest_binding(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pytest" and alias.asname in (None, "pytest"):
                    return True
    return False


def _insert_import_pytest(code: str, tree: ast.Module) -> str:
    leading = 0
    body = list(tree.body)
    idx = 0
    if body and idx < len(body):
        first = body[idx]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                and isinstance(first.value.value, str):
            leading = first.end_lineno or first.lineno
            idx += 1
    while idx < len(body):
        node = body[idx]
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            leading = node.end_lineno or node.lineno
            idx += 1
        else:
            break
    lines = code.splitlines()
    lines.insert(leading, "import pytest")
    out = "\n".join(lines)
    return out + "\n" if code.endswith("\n") else out


def _insert_decorator(code: str, tree: ast.Module, fn, decorator_text: str) -> str:
    lines = code.splitlines()
    def_line = fn.lineno - 1
    def_text = lines[def_line] if 0 <= def_line < len(lines) else ""
    indentation = def_text[:len(def_text) - len(def_text.lstrip())]
    first_line = min([d.lineno for d in fn.decorator_list] + [fn.lineno])
    insert_idx = max(0, first_line - 1)
    lines.insert(insert_idx, f"{indentation}{decorator_text}")
    out = "\n".join(lines)
    return out + "\n" if code.endswith("\n") else out


def render_structured_parametrize(tests: list[dict]) -> dict:
    """Render tests carrying structured ``parametrize`` metadata into code."""
    processed: list[dict] = []
    issues: list[dict] = []
    changed: list[str] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        out = dict(entry)
        spec = out.get("parametrize")
        name = str(out.get("name") or "test")
        if not isinstance(spec, dict):
            processed.append(out)
            continue
        params = spec.get("params")
        rows = spec.get("rows")
        if not isinstance(params, list) or not params \
                or not all(isinstance(p, str) and p.strip() for p in params):
            issues.append({"test": name, "rule": "structured_parametrize_invalid",
                           "message": "structured parametrize requires non-empty "
                                      "params list of strings"})
            processed.append(out)
            continue
        if not isinstance(rows, list) or not rows:
            issues.append({"test": name, "rule": "structured_parametrize_invalid",
                           "message": "structured parametrize requires non-empty "
                                      "rows list"})
            processed.append(out)
            continue
        rendered_rows: list[str] = []
        ids: list[str] = []
        all_ids_present = True
        row_valid = True
        for ridx, row in enumerate(rows, 1):
            row_id = None
            if isinstance(row, dict):
                if "args" in row:
                    values = row.get("args")
                    row_id = row.get("id")
                else:
                    issues.append({
                        "test": name, "rule": "structured_parametrize_invalid",
                        "message": f"structured parametrize row {ridx} object "
                                   f"needs an 'args' list"})
                    row_valid = False
                    break
            else:
                values = row
                if len(params) == 1:
                    values = [row] if not isinstance(row, (list, tuple)) else list(row)
            if not isinstance(values, (list, tuple)):
                issues.append({
                    "test": name, "rule": "structured_parametrize_invalid",
                    "message": f"structured parametrize row {ridx} args must "
                               f"be a list/tuple"})
                row_valid = False
                break
            if len(values) != len(params):
                issues.append({
                    "test": name, "rule": "structured_parametrize_invalid",
                    "message": f"structured parametrize row {ridx} has "
                               f"{len(values)} value(s) for {len(params)} "
                               f"parameter(s)"})
                row_valid = False
                break
            items = [_py_literal(v) for v in values]
            if any(item is None for item in items):
                issues.append({
                    "test": name, "rule": "structured_parametrize_invalid",
                    "message": f"structured parametrize row {ridx} contains "
                               f"a non-literal value that cannot be rendered "
                               f"safely"})
                row_valid = False
                break
            rendered_rows.append("(" + ", ".join(items) + ")")
            if isinstance(row_id, str) and row_id:
                ids.append(row_id)
            else:
                all_ids_present = False
        if not row_valid:
            processed.append(out)
            continue
        code = str(out.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            tree = None
        target_fn = _target_test_function(tree, name) if tree is not None else None
        if tree is None:
            # Fall back to regex only for code that cannot be parsed: detect
            # decorator conflict from source lines outside strings/comments.
            if re.search(r"(?m)^\s*@\s*(?:pytest\.)?mark\.parametrize\b",
                         code):
                issues.append({
                    "test": name, "rule": "structured_parametrize_conflict",
                    "message": "structured parametrize metadata conflicts with an "
                               "existing @pytest.mark.parametrize decorator in code"})
                processed.append(out)
                continue
            match = re.search(r"^(\s*)def\s+test_[A-Za-z0-9_]*\s*\(",
                              code, re.M)
            if not match:
                issues.append({
                    "test": name, "rule": "structured_parametrize_missing_test",
                    "message": "structured parametrize metadata requires a def test_ "
                               "function in code"})
                processed.append(out)
                continue
            indentation = match.group(1)
            if not re.search(r"(?m)^\s*import\s+pytest(?:\s|$)", code):
                code = "import pytest\n" + code
                match = re.search(r"^(\s*)def\s+test_[A-Za-z0-9_]*\s*\(",
                                  code, re.M)
                indentation = match.group(1)
            params_text = json.dumps(", ".join(params))
            rows_text = "[" + ", ".join(rendered_rows) + "]"
            decorator = (f"{indentation}@pytest.mark.parametrize({params_text}, "
                         f"{rows_text}")
            if all_ids_present and len(ids) == len(rows):
                decorator += f", ids={json.dumps(ids)}"
            decorator += ")"
            insert_at = match.start()
            code = code[:insert_at] + decorator + "\n" + code[insert_at:]
            out["code"] = code
            out.pop("parametrize", None)
            changed.append(name)
            processed.append(out)
            continue
        if target_fn is None:
            issues.append({
                "test": name, "rule": "structured_parametrize_missing_test",
                "message": "structured parametrize metadata requires a def test_ "
                           "function in code"})
            processed.append(out)
            continue
        if any(_is_parametrize_decorator(d)
               for d in target_fn.decorator_list):
            issues.append({
                "test": name, "rule": "structured_parametrize_conflict",
                "message": "structured parametrize metadata conflicts with an "
                           "existing @pytest.mark.parametrize decorator in code"})
            processed.append(out)
            continue
        if not _has_module_pytest_binding(tree):
            code = _insert_import_pytest(code, tree)
            try:
                tree = ast.parse(code)
                target_fn = _target_test_function(tree, name)
            except SyntaxError:
                target_fn = None
        if target_fn is None:
            issues.append({
                "test": name, "rule": "structured_parametrize_missing_test",
                "message": "structured parametrize metadata requires a def test_ "
                           "function in code"})
            processed.append(out)
            continue
        params_text = json.dumps(", ".join(params))
        rows_text = "[" + ", ".join(rendered_rows) + "]"
        decorator = (f"@pytest.mark.parametrize({params_text}, "
                     f"{rows_text}")
        if all_ids_present and len(ids) == len(rows):
            decorator += f", ids={json.dumps(ids)}"
        decorator += ")"
        code = _insert_decorator(code, tree, target_fn, decorator)
        out["code"] = code
        out.pop("parametrize", None)
        changed.append(name)
        processed.append(out)
    return {"tests": processed, "issues": issues, "changed": changed}


def _contract_module_symbol_map(contract: object) -> tuple[dict[str, str], set[str]]:
    symbol_modules: dict[str, set[str]] = {}
    modules: set[str] = set()
    if not isinstance(contract, dict):
        return {}, modules
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        module = str(entry.get("module") or "").strip()
        symbol = str(entry.get("symbol") or "").strip()
        if module:
            modules.add(module)
        if module and symbol and "." not in symbol:
            symbol_modules.setdefault(symbol, set()).add(module)
    unique = {sym: next(iter(mods)) for sym, mods in symbol_modules.items()
              if len(mods) == 1}
    return unique, modules


def normalize_contract_imports(tests: list[dict], contract: object) -> dict:
    """Safely remap unambiguous unknown from-import modules to public modules."""
    symbol_to_module, contract_modules = _contract_module_symbol_map(contract)
    if not symbol_to_module:
        return {"tests": list(tests or []), "normalizations": []}
    processed: list[dict] = []
    normalizations: list[dict] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        out = dict(entry)
        code = str(out.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            processed.append(out)
            continue
        changed_nodes: list[tuple[int, str, str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            module = node.module
            root = module.split(".", 1)[0]
            if root in _ALLOWED_STDLIB or module in contract_modules or any(
                    m.startswith(module + ".") or module.startswith(m + ".")
                    for m in contract_modules):
                continue
            # Do not rewrite imports from an existing unrelated top-level
            # package (e.g. numpy) merely because a symbol name collides.
            # Check only the top-level root so dotted find_spec never imports
            # a parent package as a side effect.
            try:
                if root and importlib.util.find_spec(root) is not None:
                    continue
            except (ImportError, ModuleNotFoundError, ValueError):
                pass
            names = [a.name for a in node.names]
            if not names or any(n == "*" or n.startswith("_") for n in names):
                continue
            targets = {symbol_to_module.get(n) for n in names}
            if len(targets) != 1 or None in targets:
                continue
            target = next(iter(targets))
            if not target:
                continue
            changed_nodes.append((getattr(node, "lineno", 0), module, target))
            node.module = target
        if changed_nodes:
            try:
                new_code = ast.unparse(tree)
            except (ValueError, TypeError, AttributeError):
                processed.append(out)
                continue
            out["code"] = new_code
            name = str(out.get("name") or "test")
            normalizations.append({
                "test": name,
                "changes": [{"from_module": old, "to_module": new}
                            for _line, old, new in changed_nodes],
            })
        processed.append(out)
    return {"tests": processed, "normalizations": normalizations}


def split_multifunction_tests(tests: list[dict]) -> dict:
    """Split entries whose code contains multiple top-level test_ functions.

    Audit/static-recovery patches target exactly one named test function.
    One-function-per-entry prevents an isolated repair patch from dropping
    sibling tests bundled into the same code string.
    """
    out: list[dict] = []
    changed: list[str] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        code = str(entry.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            out.append(dict(entry))
            continue
        lines = code.splitlines(keepends=True)
        nodes = [n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name.startswith("test_")]
        class_nodes = []
        class_test_methods: list[tuple[int, int, ast.AST, int, int]] = []
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) \
                    or not cls.name.startswith("Test"):
                continue
            methods = [m for m in cls.body
                       if isinstance(m, (ast.FunctionDef,
                                         ast.AsyncFunctionDef))
                       and m.name.startswith("test_")]
            if len(methods) < 2:
                continue
            class_nodes.append(cls)
            for m in methods:
                start = m.lineno
                for dec in m.decorator_list:
                    ln = getattr(dec, "lineno", None)
                    if ln:
                        start = min(start, ln)
                end = getattr(m, "end_lineno", None) or m.lineno
                class_test_methods.append((start, end, m, cls.lineno,
                                           cls.end_lineno or cls.lineno))
        if len(nodes) <= 1 and not class_test_methods:
            out.append(dict(entry))
            continue
        covered: set[int] = set()
        ranges: list[tuple] = []
        for fn in nodes:
            start = fn.lineno
            for dec in fn.decorator_list:
                ln = getattr(dec, "lineno", None)
                if ln:
                    start = min(start, ln)
            end = getattr(fn, "end_lineno", None) or fn.lineno
            ranges.append((start, end, fn))
            covered.update(range(start, end + 1))
        class_ranges = [(c.lineno, c.end_lineno or c.lineno)
                        for c in class_nodes]
        for start, end in class_ranges:
            covered.update(range(start, end + 1))
        prelude = "".join(
            line for idx, line in enumerate(lines, 1)
            if idx not in covered).strip("\n")
        original_name = str(entry.get("name") or "")

        def _emit(chunk_text: str, target_name: str) -> None:
            parts = ([prelude, "", "", chunk_text]
                     if prelude.strip() else [chunk_text])
            new_entry = dict(entry)
            new_entry["name"] = target_name
            new_entry["code"] = "\n".join(parts).rstrip() + "\n"
            if target_name != original_name:
                new_entry.pop("parametrize", None)
            out.append(new_entry)

        for start, end, fn in sorted(ranges, key=lambda item: item[0]):
            _emit("".join(lines[start - 1:end]).strip("\n"), fn.name)
        for start, end, m, cls_start, cls_end in class_test_methods:
            drop: set[int] = set()
            for os_, oe, _om, cs, ce in class_test_methods:
                if cs == cls_start and not (os_ == start and oe == end):
                    drop.update(range(os_, oe + 1))
            class_lines = [
                line for idx in range(cls_start, cls_end + 1)
                if idx not in drop
                for line in [lines[idx - 1]]
            ]
            _emit("".join(class_lines).strip("\n"), m.name)
        changed.append(str(entry.get("name") or "test"))
    return {"tests": out, "changed": changed}


def unwrap_label_tuple_rows(tests: list[dict], contract: object = None) -> dict:
    """Safely unwrap unambiguous single-arg ``(value, label)`` rows."""
    return parametrize_schema.unwrap_label_tuple_rows(tests, contract)


def repair_parametrize_ids(tests: list[dict]) -> dict:
    """Mechanically drop malformed literal ``ids=`` lists.

    A mismatch against literal ``argvalues`` or duplicate literal ids causes
    pytest collection errors even when the tests themselves are valid.  When
    both sides are literal, remove only the malformed ``ids=`` keyword so
    pytest generates valid ids; non-literal/dynamic decorators are untouched.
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
        modified = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            fname = func.attr if isinstance(func, ast.Attribute) else (
                func.id if isinstance(func, ast.Name) else "")
            if fname != "parametrize":
                continue
            ids_kw = next((kw for kw in node.keywords
                           if kw.arg == "ids"), None)
            if ids_kw is None or not isinstance(
                    ids_kw.value, (ast.List, ast.Tuple)):
                continue
            values_node = node.args[1] if len(node.args) > 1 else None
            for kw in node.keywords:
                if kw.arg in ("argvalues", "values"):
                    values_node = kw.value
            if not isinstance(values_node, (ast.List, ast.Tuple)):
                continue
            ids = ids_kw.value.elts
            mismatch = len(ids) != len(values_node.elts)
            literal_strs = [
                x.value for x in ids
                if isinstance(x, ast.Constant)
                and isinstance(x.value, str)]
            duplicate = len(literal_strs) != len(set(literal_strs))
            if mismatch or duplicate:
                node.keywords = [kw for kw in node.keywords
                                 if kw.arg != "ids"]
                modified = True
        if modified:
            try:
                out["code"] = ast.unparse(tree)
            except (ValueError, TypeError, SyntaxError):
                out_tests.append(dict(entry))
                continue
            changed.append(name)
        out_tests.append(out)
    return {"tests": out_tests, "changed": changed}


def _param_contract_descriptions(contract: object) -> dict[str, str]:
    from . import constraint_model as cm
    out: dict[str, str] = {}
    ambiguous: set[str] = set()
    if not isinstance(contract, dict):
        return out
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        params = entry.get("parameters")
        if not isinstance(params, dict):
            continue
        for name, desc in params.items():
            text = str(desc or "")
            if name in out and out[name] != text:
                ambiguous.add(str(name))
            else:
                out[str(name)] = text
    return {k: v for k, v in out.items()
            if k not in ambiguous and v and cm.container_schema(v)}


def repair_pair_container_rows(tests: list[dict], contract: object) -> dict:
    """Unwrap accidental singleton wrappers around literal pair collections.

    When a public parameter schema describes a list/tuple of 2-element pairs,
    generated rows sometimes over-nest the literal once (for example
    ``[[["a", 1], ["b", 2]]]`` instead of ``[["a", 1], ["b", 2]]``).  Only
    unambiguous single-wrapper rows whose inner value validates as a pair
    collection are normalized; all other values are left untouched.
    """
    from . import constraint_model as cm
    descs = _param_contract_descriptions(contract)
    if not descs:
        return {"tests": list(tests or []), "changed": []}
    out_tests: list[dict] = []
    changed: list[str] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        out = dict(entry)
        code = str(out.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            out_tests.append(out)
            continue
        modified = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            fname = func.attr if isinstance(func, ast.Attribute) else (
                func.id if isinstance(func, ast.Name) else "")
            if fname != "parametrize":
                continue
            first = node.args[0] if node.args else None
            values_node = node.args[1] if len(node.args) > 1 else None
            for kw in node.keywords:
                if kw.arg in ("argnames", "parameter_names"):
                    first = kw.value
                elif kw.arg in ("argvalues", "values"):
                    values_node = kw.value
            names: list[str] = []
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                names = [x.strip() for x in first.value.split(",") if x.strip()]
            elif isinstance(first, (ast.Tuple, ast.List)):
                names = [x.value.strip() for x in first.elts
                         if isinstance(x, ast.Constant)
                         and isinstance(x.value, str) and x.value.strip()]
            if not names or not isinstance(values_node, (ast.List, ast.Tuple)):
                continue
            for row in values_node.elts:
                if not isinstance(row, (ast.Tuple, ast.List)) \
                        or len(row.elts) != len(names):
                    continue
                for idx, pname in enumerate(names):
                    desc = descs.get(pname)
                    if not desc:
                        continue
                    schema = cm.container_schema(desc)
                    if not schema.get("pair") or schema.get("outer") not in (
                            "list", "tuple"):
                        continue
                    try:
                        val = ast.literal_eval(row.elts[idx])
                    except (ValueError, TypeError, SyntaxError, MemoryError):
                        continue
                    if not isinstance(val, (list, tuple)) or len(val) != 1:
                        continue
                    inner = val[0]
                    if not isinstance(inner, (list, tuple)):
                        continue
                    valid_inner = len(inner) == 0 or all(
                        isinstance(pair, (list, tuple)) and len(pair) == 2
                        for pair in inner)
                    if not valid_inner:
                        continue
                    replacement = [] if len(inner) == 0 else list(inner)
                    try:
                        row.elts[idx] = ast.parse(
                            repr(replacement), mode="eval").body
                    except SyntaxError:
                        continue
                    modified = True
        if modified:
            try:
                out["code"] = ast.unparse(tree)
                changed.append(str(out.get("name") or "test"))
            except (ValueError, TypeError, SyntaxError):
                out = dict(entry)
        out_tests.append(out)
    return {"tests": out_tests, "changed": changed}


def rename_unused_loop_variables(tests: list[dict]) -> dict:
    """Rename loop targets never referenced anywhere in the test to ``_``."""
    out_tests: list[dict] = []
    changed: list[str] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        out = dict(entry)
        code = str(out.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            out_tests.append(out)
            continue
        touched = False
        for fn in tree.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            loaded = {
                node.id for node in ast.walk(fn)
                if isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
            }
            targets: list[ast.Name] = []
            for node in ast.walk(fn):
                if isinstance(node, (ast.For, ast.AsyncFor)) \
                        and isinstance(node.target, ast.Name):
                    name = node.target.id
                    if name != "_" and not name.startswith("_") \
                            and name not in loaded:
                        targets.append(node.target)
            for target in targets:
                target.id = "_"
                touched = True
        if touched:
            out["code"] = ast.unparse(tree)
            changed.append(str(out.get("name") or "test"))
        out_tests.append(out)
    return {"tests": out_tests, "changed": changed}


def preprocess_public_tests(tests: list[dict], contract: object = None) -> dict:
    """Apply safe public-only normalizations and return issues + metadata."""
    rendered = render_structured_parametrize(tests)
    split = split_multifunction_tests(rendered["tests"])
    unwrapped = unwrap_label_tuple_rows(split["tests"], contract)
    repaired = repair_parametrize_ids(unwrapped["tests"])
    shaped = repair_pair_container_rows(repaired["tests"], contract)
    normalized = normalize_contract_imports(shaped["tests"], contract)
    loops = rename_unused_loop_variables(normalized["tests"])
    changed = sorted(set(rendered["changed"]) | set(split["changed"]) |
                     set(unwrapped["changed"]) |
                     set(repaired["changed"]) | set(shaped["changed"]) |
                     set(loops["changed"]) | {
        n["test"] for n in normalized["normalizations"]})
    issues = list(rendered["issues"])
    return {
        "tests": loops["tests"],
        "issues": issues,
        "changed": changed,
        "import_normalizations": normalized["normalizations"],
    }
