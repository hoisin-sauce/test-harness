"""Derivation, coverage, and safe-subpatch helpers for audit revisions.
Generic helpers split from ``revision_guard_checks`` to keep both modules
within the module-size cap. They only inspect public test/contract text and
delegate pure row evaluation to ``revision_guard_checks``.
"""
from __future__ import annotations
import ast
import hashlib
import json
import math
import re
from collections import Counter
from harness.invariant.support import deterministic_semantics as ds
from harness.invariant.support import pure_eval as pe
from harness.invariant.support import pure_imports as pi
from .revision_guard_checks import (
    _analyze_row,
    _contains_target_call,
    _entry_key,
    _eval_expr_bounded,
    _local_helpers,
    _parametrize_entries,
    _row_evaluator,
    _test_functions,
    finding_requests_new_test,
    parse_value_text,
    structured_equal,
    target_assertion_conflict,
    verify_added_rows,
)

def added_imports_and_helpers(original_code: object,
                              patched_code: object) -> dict:
    """Classify additive import/helper definitions vs original code."""
    out = {"added_imports": [], "added_helpers": []}
    try:
        new_tree = ast.parse(str(patched_code or ""))
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return out
    try:
        old_tree = ast.parse(str(original_code or ""))
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        old_tree = ast.Module(body=[], type_ignores=[])
    def _import_keys(tree: ast.Module) -> list[str]:
        keys = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                keys.append(ast.dump(stmt, include_attributes=False))
        return keys
    def _helper_keys(tree: ast.Module) -> dict[str, str]:
        keys = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) \
                    and not stmt.name.startswith("test_"):
                keys[stmt.name] = ast.dump(stmt, include_attributes=False)
        return keys
    old_imports = _import_keys(old_tree)
    new_imports = _import_keys(new_tree)
    remaining = list(old_imports)
    for key in new_imports:
        if key in remaining:
            remaining.remove(key)
        else:
            out["added_imports"].append(key[:200])
    old_helpers = _helper_keys(old_tree)
    new_helpers = _helper_keys(new_tree)
    for name, key in new_helpers.items():
        if old_helpers.get(name) != key:
            out["added_helpers"].append(name)
    return out
def _normalized_ast_hash(code: object) -> str | None:
    import hashlib
    if not isinstance(code, str) or not code.strip():
        return None
    try:
        dumped = ast.dump(ast.parse(code), include_attributes=False)
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return None
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
def patch_has_semantic_change(candidate: dict) -> bool:
    if not isinstance(candidate, dict):
        return False
    if candidate.get("guard_review_path") == "trivial_accept":
        return False
    if candidate.get("is_new_test"):
        return bool(str(candidate.get("code") or "").strip())
    original = candidate.get("original_code")
    patched = candidate.get("code")
    if not isinstance(original, str) or not isinstance(patched, str):
        return False
    if not patched.strip():
        return False
    orig_hash = _normalized_ast_hash(original)
    new_hash = _normalized_ast_hash(patched)
    if orig_hash is None or new_hash is None:
        return True
    return orig_hash != new_hash
def finding_coverage(findings: list[dict],
                     candidates: list[dict]) -> list[dict]:
    live = [c for c in candidates
            if isinstance(c, dict) and patch_has_semantic_change(c)]
    targets = {str(c.get("name") or "") for c in live}
    new_tests = [str(c.get("name") or "") for c in live
                 if c.get("is_new_test") and str(c.get("name") or "")]
    rows: list[dict] = []
    for f in findings:
        if not isinstance(f, dict):
            continue
        names = [str(n) for n in (f.get("test_names") or []) if str(n)]
        lens = str(f.get("lens") or "")
        patched = [n for n in names if n in targets]
        linked_new = [n for n in new_tests if finding_requests_new_test(f)]
        covered = list(dict.fromkeys(patched + linked_new))
        if lens == "spec_true_breaks_tests" and names:
            addressed = all(n in targets for n in names)
        else:
            addressed = bool(covered)
        rows.append({
            "id": f.get("id"),
            "lens": lens,
            "test_names": names,
            "patched_tests": covered,
            "covered_by_tests": covered,
            "addressed_by_revision": addressed,
            "addressed_by_guard": False,
        })
    return rows
def mark_guard_coverage(coverage: list[dict], applied_names: set[str],
                        full_guard_names: set[str] | None = None) -> None:
    full = (set(applied_names) if full_guard_names is None
            else set(full_guard_names))
    for row in coverage:
        names = [str(n) for n in row.get("test_names") or []]
        lens = str(row.get("lens") or "")
        covered = [str(n) for n in (row.get("covered_by_tests")
                                    or row.get("patched_tests")
                                    or names) if str(n)]
        applied = [n for n in covered if n in full]
        if not row.get("addressed_by_revision"):
            row["addressed_by_guard"] = False
        elif lens == "spec_true_breaks_tests" and names:
            row["addressed_by_guard"] = all(n in full for n in names)
        else:
            row["addressed_by_guard"] = bool(applied)
def _original_units(tree: ast.Module) -> dict:
    asserts: dict[tuple[str, str], int] = {}
    rows: dict[tuple[str, str], int] = {}
    defs: list[str] = []
    for fn in _test_functions(tree):
        defs.append(fn.name)
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assert):
                key = (fn.name, ast.dump(sub, include_attributes=False))
                asserts[key] = asserts.get(key, 0) + 1
    for entry in _parametrize_entries(tree):
        key = _entry_key(entry)
        rows[key] = rows.get(key, 0) + 1
    return {"asserts": asserts, "rows": rows, "defs": defs}
def _contains_all_original(original_code: str,
                           new_code: str) -> bool:
    try:
        orig_tree = ast.parse(original_code)
        new_tree = ast.parse(new_code)
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return False
    orig = _original_units(orig_tree)
    new = _original_units(new_tree)
    if any(name not in new["defs"] for name in orig["defs"]):
        return False
    for key, count in orig["rows"].items():
        if new["rows"].get(key, 0) < count:
            return False
    for key, count in orig["asserts"].items():
        if new["asserts"].get(key, 0) < count:
            return False
    return True
def _remove_marked_nodes(tree: ast.Module,
                         drop_ids: set[int],
                         drop_row_ids: set[int]) -> None:
    def filter_stmts(stmts: list[ast.stmt]) -> list[ast.stmt]:
        kept: list[ast.stmt] = []
        for stmt in stmts:
            if id(stmt) in drop_ids:
                continue
            if isinstance(stmt, ast.If):
                stmt.body = filter_stmts(stmt.body)
                stmt.orelse = filter_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                stmt.body = filter_stmts(stmt.body)
                stmt.orelse = filter_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                stmt.body = filter_stmts(stmt.body)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                stmt.body = filter_stmts(stmt.body)
                stmt.orelse = filter_stmts(stmt.orelse)
                stmt.finalbody = filter_stmts(stmt.finalbody)
                for handler in stmt.handlers:
                    handler.body = filter_stmts(handler.body)
            elif isinstance(stmt, ast.While):
                stmt.body = filter_stmts(stmt.body)
                stmt.orelse = filter_stmts(stmt.orelse)
            kept.append(stmt)
        return kept
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            if hasattr(node, "body"):
                node.body = filter_stmts(node.body)
    for fn in _test_functions(tree):
        for dec in fn.decorator_list:
            if not _is_parametrize_call(dec):
                continue
            values = dec.args[1] if len(dec.args) >= 2 else None
            for kw in dec.keywords:
                if kw.arg in ("argvalues", "values"):
                    values = kw.value
            if isinstance(values, (ast.List, ast.Tuple)):
                values.elts = [elt for elt in values.elts
                               if id(elt) not in drop_row_ids]
        # nested helper lists unaffected
def safe_subpatch(candidate: dict, findings: list[dict],
                  spec_corpus: str = "",
                  contract_formula: bool = False) -> dict | None:
    """Extract a deterministic safe subpatch when one added hunk is invalid.
    Only applies when all original rows/assertions/test functions are kept,
    at least one valid addition/correction remains, and offending added rows
    or definitely-false added assertions can be removed unambiguously.
    """
    original = candidate.get("original_code") or ""
    patched = candidate.get("code") or ""
    if not str(original).strip() or not str(patched).strip():
        return None
    try:
        patched_tree = ast.parse(str(patched))
        orig_tree = ast.parse(str(original))
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return None
    try:
        patched_dump_before = ast.dump(patched_tree, include_attributes=False)
    except (ValueError, TypeError, RecursionError, MemoryError):
        return None
    patched_entries = _parametrize_entries(patched_tree)
    orig_assert_counts: dict[tuple[str, str], int] = {}
    for fn in _test_functions(orig_tree):
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assert):
                key = (fn.name, ast.dump(sub, include_attributes=False))
                orig_assert_counts[key] = (
                    orig_assert_counts.get(key, 0) + 1)
    false_assertions: list[str] = []
    drop_assert_ids: set[int] = set()
    for fn in _test_functions(patched_tree):
        entries = [e for e in patched_entries if e["fn"] is fn] or [{
            "fn": fn, "env": {}, "literal": True, "text": "()",
            "constants": ds._module_literal_constants(patched_tree)}]
        helpers = _local_helpers(patched_tree, fn)
        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Assert):
                continue
            key = (fn.name, ast.dump(sub, include_attributes=False))
            if orig_assert_counts.get(key, 0) > 0:
                orig_assert_counts[key] -= 1
                continue
            bad = False
            if _contains_target_call(sub.test, set(helpers)):
                for entry in entries:
                    if target_assertion_conflict(
                            patched_tree, fn, sub, entry, helpers):
                        bad = True
                        break
            else:
                for entry in entries:
                    env = entry.get("env")
                    if not isinstance(env, dict):
                        continue
                    constants = entry.get("constants") or \
                        ds._module_literal_constants(patched_tree)
                    base_env = {**pe.SAFE_MODULES, **constants, **env}
                    evaluator, eval_env = _row_evaluator(
                        patched_tree, fn, base_env)
                    ok, val = _eval_expr_bounded(
                        sub.test, evaluator, eval_env, helpers,
                        pi.HelperEvalBudget())
                    if ok and isinstance(val, bool) and not val:
                        bad = True
                        break
            if bad:
                drop_assert_ids.add(id(sub))
                try:
                    false_assertions.append(ast.unparse(sub)[:160])
                except (ValueError, TypeError):
                    false_assertions.append("assertion")
    if drop_assert_ids:
        _remove_marked_nodes(patched_tree, drop_assert_ids, set())
        ast.fix_missing_locations(patched_tree)
        try:
            patched_tree = ast.parse(ast.unparse(patched_tree))
        except (SyntaxError, ValueError, TypeError, RecursionError,
                MemoryError):
            return None
        patched_entries = _parametrize_entries(patched_tree)
    temp_candidate = {
        "name": candidate.get("name"),
        "original_code": original,
        "code": ast.unparse(patched_tree),
    }
    verdicts = verify_added_rows(
        temp_candidate, findings, spec_corpus,
        contract_formula=contract_formula)
    bad_rows = [v for v in verdicts
                if v.get("status") in ("conflict", "unverified")]
    bad_counts: dict[tuple[str, str], int] = {}
    for item in bad_rows:
        key = (str(item.get("fn_name") or ""),
               str(item.get("key") or ""))
        bad_counts[key] = bad_counts.get(key, 0) + 1
    drop_row_ids: set[int] = set()
    for entry in patched_entries:
        key = _entry_key(entry)
        if bad_counts.get(key, 0) > 0:
            drop_row_ids.add(id(entry["node"]))
            bad_counts[key] -= 1
    if not drop_row_ids and not drop_assert_ids:
        return None
    if drop_row_ids:
        _remove_marked_nodes(patched_tree, set(), drop_row_ids)
        ast.fix_missing_locations(patched_tree)
    try:
        if ast.dump(patched_tree, include_attributes=False) == \
                patched_dump_before:
            return None
        new_code = ast.unparse(patched_tree)
    except (ValueError, TypeError, RecursionError, MemoryError):
        return None
    if not _contains_all_original(original, new_code):
        return None
    # Ensure the subpatch still changes semantics vs the original.
    try:
        before = ast.dump(orig_tree, include_attributes=False)
        after = ast.dump(ast.parse(new_code), include_attributes=False)
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return None
    if before == after:
        return None
    # Require at least one valid addition/correction remains beyond original.
    remaining_added_rows = [
        e for e in _parametrize_entries(ast.parse(new_code))
        if _entry_key(e) not in {
            _entry_key(x) for x in _parametrize_entries(orig_tree)}]
    orig_defs = _original_units(orig_tree)["defs"]
    new_tree = ast.parse(new_code)
    new_defs = _original_units(new_tree)["defs"]
    added_defs = [d for d in new_defs if d not in orig_defs]
    if not remaining_added_rows and not added_defs \
            and not _contains_added_assertion(orig_tree, new_tree):
        return None
    return {
        "code": new_code,
        "dropped_rows": [str(v.get("text") or "")
                         for v in bad_rows],
        "dropped_assertions": false_assertions,
        "reason": (
            "dropped invalid added row/assertion while preserving "
            "original rows/assertions and valid additions"),
    }
def _contains_added_assertion(orig_tree: ast.Module,
                              new_tree: ast.Module) -> bool:
    orig = _original_units(orig_tree)["asserts"]
    new = _original_units(new_tree)["asserts"]
    for key, count in new.items():
        if count > orig.get(key, 0):
            return True
    return False
def _safe_arithmetic(expr_text: str) -> tuple[bool, object]:
    text = str(expr_text or "").strip()
    if not text or not re.search(r"\d", text):
        return False, None
    if not re.fullmatch(r"[0-9eE\.\+\-\*/%\(\)\s]+", text):
        return False, None
    try:
        node = ast.parse(text, mode="eval")
    except SyntaxError:
        return False, None
    def eval_node(n: ast.AST) -> object:
        if isinstance(n, ast.Expression):
            return eval_node(n.body)
        if isinstance(n, ast.Constant) and isinstance(
                n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(
                n.op, (ast.UAdd, ast.USub)):
            v = eval_node(n.operand)
            return -v if isinstance(n.op, ast.USub) else +v
        if isinstance(n, ast.BinOp):
            a = eval_node(n.left)
            b = eval_node(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                if b == 0:
                    raise ZeroDivisionError()
                return a / b
            if isinstance(n.op, ast.FloorDiv):
                if b == 0:
                    raise ZeroDivisionError()
                return a // b
            if isinstance(n.op, ast.Mod):
                if b == 0:
                    raise ZeroDivisionError()
                return a % b
            if isinstance(n.op, ast.Pow):
                if abs(b) > 1000:
                    raise OverflowError()
                return a ** b
        raise ValueError("unsupported")
    try:
        val = eval_node(node)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return False, None
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False, None
    return True, val
_ARITH_RELATION_RE = re.compile(
    r"(?<![\w.])([0-9eE\.\+\-\*/%\(\)\s]{3,80}?)\s*"
    r"(?:=|->|=>|\u2192|equals?|gives?)\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?![\w.])", re.I)
def derivation_arithmetic_consistent(item: dict) -> bool:
    blob = " ; ".join(
        [str(item.get("claim") or "")]
        + [str(s) for s in (item.get("steps") or [])])
    relations: list[tuple[float, object]] = []
    for match in _ARITH_RELATION_RE.finditer(blob):
        lhs = match.group(1).strip()
        if not re.search(r"[+\-*/%]", lhs):
            continue
        ok, actual = _safe_arithmetic(lhs)
        if not ok:
            continue
        try:
            stated = float(match.group(2))
        except (ValueError, OverflowError):
            return False
        if not math.isclose(float(actual), stated,
                            rel_tol=1e-9, abs_tol=1e-9):
            return False
        relations.append((float(actual), actual))
    computed_ok, computed_val = parse_value_text(
        item.get("computed"))
    if relations:
        if computed_ok and isinstance(computed_val, (int, float)) \
                and not isinstance(computed_val, bool):
            final = float(relations[-1][0])
            if not math.isclose(float(computed_val), final,
                                rel_tol=1e-9, abs_tol=1e-9):
                return False
        return True
    # Fallback: bare binary arithmetic claims without an explicit result.
    bare_re = re.compile(
        r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*"
        r"(-?\d+(?:\.\d+)?)")
    enconters = list(bare_re.finditer(blob))
    for match in enconters:
        if not computed_ok or not isinstance(computed_val, (int, float)) \
                or isinstance(computed_val, bool):
            continue
        ok, actual = _safe_arithmetic(
            f"{match.group(1)} {match.group(2)} {match.group(3)}")
        if ok and not math.isclose(float(actual), float(computed_val),
                                   rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True
def _row_literal_values(row: dict) -> list[object]:
    text = str((row or {}).get("text") or "").strip()
    if not text:
        return []
    try:
        val = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError,
            RecursionError):
        val = None
    values: list[object] = []
    def add(v: object) -> None:
        if isinstance(v, (tuple, list)):
            for item in v:
                add(item)
            return
        if isinstance(v, dict):
            for k in v:
                add(k)
                add(v[k])
            return
        if isinstance(v, (str, int, float, bool)) or v is None:
            if v not in values:
                values.append(v)
    if val is not None or text in ("None",):
        add(val)
    return values
def _value_in_blob(value: object, blob: str) -> bool:
    if isinstance(value, bool):
        reps = {str(value).lower()}
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        reps = {str(value)}
        try:
            if float(value).is_integer():
                reps.add(str(int(value)))
        except (ValueError, OverflowError):
            pass
    elif isinstance(value, str):
        reps = {value.lower(), repr(value).lower(),
                json.dumps(value, ensure_ascii=False).lower()}
    else:
        try:
            reps = {json.dumps(value, sort_keys=True,
                               ensure_ascii=False).lower()}
        except (TypeError, ValueError):
            reps = {str(value).lower()}
    for rep in reps:
        rep = rep.strip()
        if not rep:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if re.search(rf"(?<![0-9.]){re.escape(rep)}(?![0-9.])", blob):
                return True
        elif rep in blob:
            return True
    return False
def _expected_values_for_candidate(candidate: dict) -> list[dict]:
    if not isinstance(candidate, dict):
        return []
    code = candidate.get("code") or ""
    original = candidate.get("original_code") or ""
    if not str(code).strip():
        return []
    try:
        tree = ast.parse(str(code))
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return []
    try:
        orig_tree = ast.parse(str(original))
        orig_keys = {_entry_key(e) for e in _parametrize_entries(orig_tree)}
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        orig_keys = set()
    out = []
    for entry in _parametrize_entries(tree):
        if _entry_key(entry) in orig_keys:
            continue
        try:
            analysis = _analyze_row(tree, entry)
        except (ValueError, TypeError, KeyError, AttributeError,
                RecursionError, MemoryError, OverflowError, StopIteration):
            continue
        item = {"text": entry.get("text") or "",
                "values": _row_literal_values({"text": entry.get("text")}),
                "has_expected": bool(analysis.get("has_expected")),
                "expected": analysis.get("expected_value")}
        out.append(item)
    return out
def derivations_valid(cleaned: list[dict], needed: int,
                      candidate: dict | None = None) -> bool:
    if len(cleaned) < needed:
        return False
    for item in cleaned:
        steps_text = " ".join(item.get("steps") or [])
        if len(item.get("claim") or "") < 3:
            return False
        if len(steps_text) < 12:
            return False
        if not (item.get("computed") or ""):
            return False
        if item.get("matches_patch") is not True:
            return False
        if not derivation_arithmetic_consistent(item):
            return False
    if candidate:
        changes = candidate.get("semantic_changes") or {}
        added = changes.get("added_parametrize") or []
        row_info = {item["text"]: item
                    for item in _expected_values_for_candidate(candidate)}
        deriv_entries = []
        for item in cleaned:
            blob = " ".join(
                [str(item.get("claim") or "")]
                + [str(s) for s in (item.get("steps") or [])]
                + [str(item.get("computed") or "")])
            deriv_entries.append((item, blob.lower()))
        overall_blob = " ; ".join(b for _, b in deriv_entries)
        for row in added:
            if not isinstance(row, dict):
                continue
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            info = row_info.get(text)
            values = info["values"] if info else \
                _row_literal_values(row)
            matched_any = False
            for _item, blob in deriv_entries:
                if not values:
                    if text.lower() in blob:
                        matched_any = True
                        break
                    continue
                if all(_value_in_blob(v, blob) for v in values):
                    matched_any = True
                    break
            if not matched_any:
                # Require at least one distinctive literal value if the
                # structured representation is not directly present.
                tokens = [t for t in re.findall(
                    r"[A-Za-z0-9_]+", text) if len(t) >= 2]
                if not any(t.lower() in overall_blob for t in tokens):
                    return False
            if info and info.get("has_expected") \
                    and info.get("expected") is not None:
                expected = info["expected"]
                consistent = False
                for item, _blob in deriv_entries:
                    ok, parsed = parse_value_text(item.get("computed"))
                    if ok:
                        if structured_equal(parsed, expected):
                            consistent = True
                            break
                    elif _value_in_blob(expected, _blob):
                        consistent = True
                        break
                if not consistent:
                    # Derivation does not mention the row's derived value.
                    return False
    return True
_RAISES_NAMES = {
    "raises", "assertRaises", "assertRaisesRegex", "warns", "assertWarns",
    "assertWarnsRegex",
}
def _test_defs(code: str) -> list[str]:
    tree = ast.parse(code)
    out = [node.name for node in tree.body
           if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
           and node.name.startswith("test_")]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            out.extend(m.name for m in node.body
                       if isinstance(m, (ast.FunctionDef,
                                         ast.AsyncFunctionDef))
                       and m.name.startswith("test_"))
    return out
def _is_raises_expr(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in _RAISES_NAMES
    if isinstance(func, ast.Attribute):
        return func.attr in _RAISES_NAMES
    return False
def _raises_check_snippets(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    out: set[str] = set()
    inner_with_calls: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            if _is_raises_expr(item.context_expr):
                out.add(ast.dump(node, include_attributes=False))
                for sub in ast.walk(item.context_expr):
                    if isinstance(sub, ast.Call):
                        inner_with_calls.add(id(sub))
                break
    for node in ast.walk(tree):
        if _is_raises_expr(node) and id(node) not in inner_with_calls:
            out.add(ast.dump(node, include_attributes=False))
        elif isinstance(node, ast.Try) and node.handlers and any(
                handler.type is not None for handler in node.handlers):
            # try/except SpecificError is an equivalent rejection check.
            out.add(ast.dump(node, include_attributes=False))
    return out
def _numeric_values(node: ast.AST) -> list[float]:
    out: list[float] = []
    def walk(n: ast.AST) -> None:
        if (isinstance(n, ast.UnaryOp)
                and isinstance(n.op, (ast.USub, ast.UAdd))
                and isinstance(n.operand, ast.Constant)
                and isinstance(n.operand.value, (int, float))
                and not isinstance(n.operand.value, bool)):
            value = float(n.operand.value)
            out.append(-value if isinstance(n.op, ast.USub) else value)
            return
        if (isinstance(n, ast.Constant)
                and isinstance(n.value, (int, float))
                and not isinstance(n.value, bool)):
            out.append(float(n.value))
            return
        for child in ast.iter_child_nodes(n):
            walk(child)
    walk(node)
    return out
def _is_parametrize_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr == "parametrize"
    if isinstance(func, ast.Name):
        return func.id == "parametrize"
    return False
def _parametrize_rows(code: str) -> list[dict]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    constants: dict[str, ast.AST] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            constants[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) \
                and isinstance(stmt.target, ast.Name) \
                and stmt.value is not None:
            constants[stmt.target.id] = stmt.value
    def resolve(node: ast.AST | None, depth: int = 0) -> ast.AST | None:
        if node is None or depth > 4:
            return node
        if isinstance(node, ast.Name) and node.id in constants:
            return resolve(constants[node.id], depth + 1)
        return node
    rows: list[dict] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not _is_parametrize_call(dec):
                continue
            values = dec.args[1] if len(dec.args) >= 2 else None
            for kw in dec.keywords:
                if kw.arg in ("argvalues", "values"):
                    values = kw.value
            values = resolve(values)
            if not isinstance(values, (ast.List, ast.Tuple, ast.Set)):
                continue
            for elt in values.elts:
                primary = elt
                if isinstance(elt, ast.Call):
                    func = elt.func
                    fname = (func.attr if isinstance(func, ast.Attribute)
                             else func.id if isinstance(func, ast.Name) else "")
                    if fname == "param" and elt.args:
                        primary = elt.args[0]
                if isinstance(primary, (ast.Tuple, ast.List)) \
                        and len(primary.elts) > 1:
                    primary = primary.elts[0]
                rows.append({
                    "key": ast.dump(elt, include_attributes=False),
                    "text": ast.unparse(elt)[:200],
                    "nums": _numeric_values(elt),
                    "primary_nums": _numeric_values(primary),
                })
    return rows
def _assert_snippets(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    return {
        ast.dump(node, include_attributes=False)
        for node in ast.walk(tree) if isinstance(node, ast.Assert)
    }
def _assert_text_map(code: str) -> dict[str, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            try:
                text = ast.unparse(node)
            except (ValueError, TypeError):
                text = ""
            out[ast.dump(node, include_attributes=False)] = text[:300]
    return out
def _assert_dump_list(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    return [ast.dump(node, include_attributes=False)
            for node in ast.walk(tree) if isinstance(node, ast.Assert)]
def _counter_removed(orig: list, new: list) -> list:
    counts = Counter(orig)
    for item in new:
        counts[item] -= 1
    out = []
    for item, count in counts.items():
        if count > 0:
            out.extend([item] * count)
    return sorted(out)
def _weakening_deltas(original_code: str, patched_code: str) -> dict:
    removed_assert = _counter_removed(
        _assert_dump_list(original_code), _assert_dump_list(patched_code))
    assert_texts = _assert_text_map(original_code)
    removed_assert_texts = [assert_texts.get(d, "") for d in removed_assert]
    removed_raises = _counter_removed(
        list(_raises_check_snippets(original_code)),
        list(_raises_check_snippets(patched_code)))
    orig_rows = _parametrize_rows(original_code)
    new_rows = _parametrize_rows(patched_code)
    orig_by_key = {r["key"]: r for r in orig_rows}
    removed_keys = _counter_removed(
        [r["key"] for r in orig_rows], [r["key"] for r in new_rows])
    removed_rows = [orig_by_key[k] for k in removed_keys
                    if k in orig_by_key]
    try:
        orig_defs = _test_defs(original_code)
    except SyntaxError:
        orig_defs = []
    try:
        new_defs = _test_defs(patched_code)
    except SyntaxError:
        new_defs = []
    remaining_defs = list(new_defs)
    removed_defs = []
    for name in orig_defs:
        if name in remaining_defs:
            remaining_defs.remove(name)
        else:
            removed_defs.append(name)
    return {
        "removed_assertions": [d[:300] for d in removed_assert[:5]],
        "removed_assertion_texts": [
            t for t in removed_assert_texts if t][:10],
        "removed_assertion_count": len(removed_assert),
        "removed_raises": [d[:300] for d in removed_raises[:5]],
        "removed_raises_count": len(removed_raises),
        "removed_parametrize": [
            {"text": r["text"], "nums": r["primary_nums"]}
            for r in removed_rows[:10]
        ],
        "removed_parametrize_count": len(removed_rows),
        "removed_test_functions": removed_defs[:10],
        "removed_test_function_count": len(removed_defs),
        "removed_count": (len(removed_assert) + len(removed_raises)
                          + len(removed_rows) + len(removed_defs)),
    }
def _semantic_changes(original_code: str, patched_code: str) -> dict:
    added_assert = _counter_removed(
        _assert_dump_list(patched_code), _assert_dump_list(original_code))
    orig_rows = _parametrize_rows(original_code)
    new_rows = _parametrize_rows(patched_code)
    new_by_key = {r["key"]: r for r in new_rows}
    added_keys = _counter_removed(
        [r["key"] for r in new_rows], [r["key"] for r in orig_rows])
    added_rows = [new_by_key[k] for k in added_keys if k in new_by_key]
    added_raises = _counter_removed(
        list(_raises_check_snippets(patched_code)),
        list(_raises_check_snippets(original_code)))
    try:
        orig_defs = _test_defs(original_code)
    except SyntaxError:
        orig_defs = []
    try:
        new_defs = _test_defs(patched_code)
    except SyntaxError:
        new_defs = []
    remaining_old = list(orig_defs)
    added_defs = []
    for name in new_defs:
        if name in remaining_old:
            remaining_old.remove(name)
        else:
            added_defs.append(name)
    removed_defs = [n for n in orig_defs if n not in new_defs]
    imports = added_imports_and_helpers(original_code, patched_code)
    total = len(added_assert) + len(added_rows) + len(added_raises)
    removed_any = bool(
        _counter_removed(_assert_dump_list(original_code),
                         _assert_dump_list(patched_code))
        or _counter_removed([r["key"] for r in orig_rows],
                            [r["key"] for r in new_rows])
        or _counter_removed(list(_raises_check_snippets(original_code)),
                            list(_raises_check_snippets(patched_code)))
        or removed_defs)
    additive = (not removed_any) and bool(
        total or added_defs or imports["added_imports"]
        or imports["added_helpers"])
    if removed_any:
        change_kind = ("modification"
                       if (added_assert or added_rows or added_raises)
                       else "removal")
    elif additive:
        change_kind = "additive"
    else:
        change_kind = "no_op"
    return {
        "added_assertions": [d[:300] for d in added_assert[:8]],
        "added_assertion_count": len(added_assert),
        "added_parametrize": [
            {"text": r["text"], "nums": r["nums"]} for r in added_rows[:10]
        ],
        "added_parametrize_count": len(added_rows),
        "added_raises": [d[:300] for d in added_raises[:5]],
        "added_raises_count": len(added_raises),
        "added_test_functions": added_defs[:10],
        "added_imports": imports["added_imports"][:5],
        "added_helpers": imports["added_helpers"][:5],
        "additive_only": additive,
        "change_kind": change_kind,
        "total_additions": total,
        "requires_derivation": total > 0,
    }


def deterministic_assertion_conflicts(candidate: dict) -> list[str]:
    """Definite conflicts in added assertions from pure local evaluation."""
    original = candidate.get("original_code") or ""
    patched = candidate.get("code") or ""
    try:
        tree = ast.parse(str(patched))
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return []
    try:
        orig_tree = ast.parse(str(original))
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        orig_tree = None
    orig_counts: dict[tuple[str, str], int] = {}
    if orig_tree is not None:
        for fn in _test_functions(orig_tree):
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Assert):
                    key = (fn.name, ast.dump(sub, include_attributes=False))
                    orig_counts[key] = orig_counts.get(key, 0) + 1
    reasons: list[str] = []
    for fn in _test_functions(tree):
        entries = [e for e in _parametrize_entries(tree)
                   if e["fn"] is fn]
        row_envs = entries or [{"fn": fn, "env": {}, "literal": True,
                                "text": "()",
                                "constants": ds._module_literal_constants(
                                    tree)}]
        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Assert):
                continue
            key = (fn.name, ast.dump(sub, include_attributes=False))
            if orig_counts.get(key, 0) > 0:
                orig_counts[key] -= 1
                continue
            helpers = _local_helpers(tree, fn)
            for entry in row_envs:
                env = entry.get("env")
                if not isinstance(env, dict):
                    continue
                constants = entry.get("constants") or \
                    ds._module_literal_constants(tree)
                base_env = {**pe.SAFE_MODULES, **constants, **env}
                evaluator, eval_env = _row_evaluator(tree, fn, base_env)
                if _contains_target_call(sub.test, set(helpers)):
                    conflict = target_assertion_conflict(
                        tree, fn, sub, entry, helpers)
                    if conflict and conflict not in reasons:
                        reasons.append(conflict)
                    continue
                budget = pi.HelperEvalBudget()
                ok, val = _eval_expr_bounded(
                    sub.test, evaluator, eval_env, helpers, budget)
                if ok and isinstance(val, bool) and not val:
                    try:
                        text = ast.unparse(sub)[:160]
                    except (ValueError, TypeError):
                        text = "assertion"
                    reason = (
                        f"added assertion `{text}` evaluates false for "
                        f"row {entry.get('text')}")
                    if reason not in reasons:
                        reasons.append(reason)
    return reasons
