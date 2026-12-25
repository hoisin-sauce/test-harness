"""Contract repair fixers: containers."""
from __future__ import annotations

import ast
import builtins
import copy
import difflib
import json
import re
from pathlib import Path

import workspace_guard as _wg


def fix_tuple_dataclass_replace_fields(ws: Path, paths: list[str] | None = None,
                                       on_before_write=None) -> list[dict]:
    """Wrap list/set expressions passed to tuple-annotated fields in replace().

    Collects field names annotated as ``tuple[...]``/``Tuple[...]`` on any
    workspace class.  In calls to ``replace(obj, field=<list/set/sorted>)``
    where field is tuple-typed, wraps the value with ``tuple(...)`` so frozen
    dataclass invariants hold for later concatenation/equality.  Scoped to
    supplied applied paths; compile-checked, journaled, idempotent.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    if not rels:
        return []
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    tuple_fields: set[str] = set()
    for p in ws.rglob("*.py"):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        if any(part in SKIP for part in rel.parts):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            for node in cls.body:
                if not isinstance(node, ast.AnnAssign) or not isinstance(
                        node.target, ast.Name):
                    continue
                ann = node.annotation
                is_tuple = False
                if isinstance(ann, ast.Name) and ann.id in {"tuple", "Tuple"}:
                    is_tuple = True
                elif (isinstance(ann, ast.Subscript)
                      and isinstance(ann.value, ast.Name)
                      and ann.value.id in {"tuple", "Tuple"}):
                    is_tuple = True
                if is_tuple:
                    tuple_fields.add(node.target.id)
    if not tuple_fields:
        return []
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        line_starts = [0]
        for line in src.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))
        edits: list[tuple[int, int, str]] = []
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            f = call.func
            fname = (f.id if isinstance(f, ast.Name)
                     else f.attr if isinstance(f, ast.Attribute) else "")
            if fname != "replace" or not call.args:
                continue
            for kw in call.keywords:
                if not kw.arg or kw.arg not in tuple_fields:
                    continue
                val = kw.value
                if isinstance(val, ast.Call):
                    vf = val.func
                    vname = (vf.id if isinstance(vf, ast.Name)
                             else vf.attr if isinstance(vf, ast.Attribute)
                             else "")
                    if vname == "tuple":
                        continue
                    if vname not in {"sorted", "list", "set", "reversed",
                                     "filter", "map", "zip"}:
                        continue
                elif isinstance(val, (ast.List, ast.Set, ast.ListComp,
                                      ast.SetComp, ast.GeneratorExp)):
                    pass
                else:
                    continue
                s_off = (line_starts[val.lineno - 1]
                         + val.col_offset) if val.lineno - 1 < len(line_starts) else -1
                if val.end_lineno is None or val.end_lineno - 1 >= len(line_starts):
                    continue
                e_off = line_starts[val.end_lineno - 1] + val.end_col_offset
                if s_off < 0 or e_off <= s_off or e_off > len(src):
                    continue
                seg = src[s_off:e_off]
                edits.append((s_off, e_off, f"tuple({seg})"))
        if not edits:
            continue
        new_src = src
        last_start = None
        for s_off, e_off, repl in sorted(edits, reverse=True):
            if last_start is not None and e_off > last_start:
                continue
            new_src = new_src[:s_off] + repl + new_src[e_off:]
            last_start = s_off
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        if new_src == src:
            continue
        if on_before_write is not None:
            on_before_write()
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_tuple_dataclass_replace_fields",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_tuple_dataclass_replace_fields",
                      "edits": len(edits)})
    return fixed


def fix_container_membership_branch_key(ws: Path, paths: list[str] | None = None,
                                        on_before_write=None) -> list[dict]:
    """Fix ``if k in D: ...discard(v); if not D[v]: del D[k]`` key typo.

    Inside a branch guarded by ``k in D`` where D[k].discard(v) runs, a nested
    ``if not D[v]:`` emptiness check should test ``D[k]`` instead of the removed
    element ``v`` (which is usually not a key).  Generic structural rewrite;
    scoped to applied paths, compile-checked, journaled, idempotent.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        edits: list[tuple[int, int, str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            test = node.test
            if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                    and isinstance(test.ops[0], ast.In)
                    and isinstance(test.left, ast.Name)
                    and isinstance(test.comparators[0],
                                   (ast.Attribute, ast.Name))):
                continue
            key_name = test.left.id
            comp = test.comparators[0]
            container = comp.attr if isinstance(comp, ast.Attribute) else comp.id
            # Find D[k].discard(member) statements in this branch body.
            discarded_members: set[str] = set()
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    if not (isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr in {"discard", "remove"}
                            and isinstance(sub.func.value, ast.Subscript)
                            and isinstance(sub.func.value.value,
                                           (ast.Attribute, ast.Name))):
                        continue
                    holder = sub.func.value.value
                    hname = (holder.attr if isinstance(holder, ast.Attribute)
                             else holder.id)
                    if hname != container:
                        continue
                    if not (isinstance(sub.func.value.slice, ast.Name)
                            and sub.func.value.slice.id == key_name):
                        continue
                    if sub.args and isinstance(sub.args[0], ast.Name):
                        discarded_members.add(sub.args[0].id)
            if not discarded_members:
                continue
            for stmt in node.body:
                if not isinstance(stmt, ast.If) or not isinstance(
                        stmt.test, ast.UnaryOp) or not isinstance(
                        stmt.test.op, ast.Not):
                    continue
                subscr = stmt.test.operand
                if not (isinstance(subscr, ast.Subscript)
                        and isinstance(subscr.value,
                                       (ast.Attribute, ast.Name))):
                    continue
                holder = subscr.value
                hname = (holder.attr if isinstance(holder, ast.Attribute)
                         else holder.id)
                if not (hname == container
                        and isinstance(subscr.slice, ast.Name)
                        and subscr.slice.id in discarded_members
                        and subscr.slice.id != key_name):
                    continue
                sl = subscr.slice
                lines = src.splitlines(keepends=True)
                li = sl.lineno - 1
                if li < 0 or li >= len(lines):
                    continue
                if lines[li][sl.col_offset:sl.end_col_offset] == sl.id:
                    edits.append((li, sl.col_offset, sl.end_col_offset, key_name))
        if not edits:
            continue
        lines = src.splitlines(keepends=True)
        by_line: dict[int, list[tuple[int, int, str]]] = {}
        for li, s0, e0, repl in edits:
            by_line.setdefault(li, []).append((s0, e0, repl))
        for li, items in by_line.items():
            line = lines[li]
            for s0, e0, repl in sorted(items, reverse=True):
                if line[s0:e0]:
                    line = line[:s0] + repl + line[e0:]
            lines[li] = line
        new_src = "".join(lines)
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        if new_src == src:
            continue
        if on_before_write is not None:
            on_before_write()
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_container_membership_branch_key",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_container_membership_branch_key",
                      "edits": len(edits)})
    return fixed


def fix_object_container_delegation(ws: Path, paths: list[str] | None = None,
                                    on_before_write=None) -> list[dict]:
    """Fix dict operations applied to an annotated object instead of its dict field.

    When a function parameter is annotated with a workspace class and the
    function name shares a token with exactly one dict-typed private attribute of
    that class, rewrite direct mapping usage on the parameter (``obj.keys()``,
    ``obj.pop(k)``, ``obj[k]``, ``k in obj``) to ``obj.<field>``.  Scoped to
    applied paths; compile-checked, journaled, idempotent.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    if not rels:
        return []
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    class_dicts: dict[str, set[str]] = {}
    class_methods: dict[str, set[str]] = {}
    for p in ws.rglob("*.py"):
        try:
            relp = p.relative_to(ws)
        except ValueError:
            continue
        if any(part in SKIP for part in relp.parts):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            methods = {m.name for m in cls.body
                       if isinstance(m, ast.FunctionDef)}
            class_methods.setdefault(cls.name, set()).update(methods)
            for node in ast.walk(cls):
                if isinstance(node, ast.AnnAssign):
                    ann = node.annotation
                    is_dict = (isinstance(ann, ast.Name)
                               and ann.id in {"dict", "Dict", "defaultdict"}) or (
                        isinstance(ann, ast.Subscript)
                        and isinstance(ann.value, ast.Name)
                        and ann.value.id in {"dict", "Dict", "defaultdict"})
                    if not is_dict:
                        continue
                    tgt = node.target
                    if isinstance(tgt, ast.Name) and tgt.id.startswith("_"):
                        class_dicts.setdefault(cls.name, set()).add(tgt.id)
                    elif (isinstance(tgt, ast.Attribute)
                          and isinstance(tgt.value, ast.Name)
                          and tgt.value.id == "self"
                          and tgt.attr.startswith("_")):
                        class_dicts.setdefault(cls.name, set()).add(tgt.attr)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if (isinstance(t, ast.Attribute)
                                and isinstance(t.value, ast.Name)
                                and t.value.id == "self"
                                and t.attr.startswith("_")):
                            val = node.value
                            if isinstance(val, ast.Dict) or (
                                    isinstance(val, ast.Call)
                                    and isinstance(val.func, ast.Name)
                                    and val.func.id in {"dict", "defaultdict"}):
                                class_dicts.setdefault(cls.name, set()).add(
                                    t.attr)
    if not class_dicts:
        return []
    dict_methods = {"keys", "values", "items", "get", "pop", "popitem",
                    "setdefault", "update", "clear", "copy"}
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        line_starts = [0]
        for line in src.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))
        edits: dict[tuple[int, int], str] = {}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            ftoks = {t for t in fn.name.lower().split("_") if t}
            var_types: dict[str, str] = {}
            for a in (fn.args.posonlyargs + fn.args.args
                      + fn.args.kwonlyargs):
                ann = a.annotation
                tname = None
                if isinstance(ann, ast.Name):
                    tname = ann.id
                elif isinstance(ann, ast.Attribute):
                    tname = ann.attr
                elif isinstance(ann, ast.Constant) and isinstance(ann.value, str):
                    tname = ann.value.split(".")[-1]
                if tname:
                    var_types[a.arg] = tname
            for var, cls in var_types.items():
                attrs = class_dicts.get(cls) or set()
                if not attrs:
                    continue
                matches = []
                for a in attrs:
                    atoks = {t for t in a.lstrip("_").lower().split("_")
                             if t}
                    if any(tok.startswith(ft) or ft.startswith(tok)
                           for tok in atoks for ft in ftoks):
                        matches.append(a)
                if len(matches) != 1:
                    if len(attrs) == 1:
                        matches = list(attrs)
                    else:
                        continue
                field = matches[0]
                repl = f"{var}.{field}"

                def add_edit(node):
                    if node.lineno is None or node.end_lineno is None:
                        return
                    s_off = line_starts[node.lineno - 1] + node.col_offset
                    e_off = (line_starts[node.end_lineno - 1]
                             + node.end_col_offset)
                    if e_off > s_off and src[s_off:e_off] == var:
                        edits[(s_off, e_off)] = repl

                for node in ast.walk(fn):
                    if (isinstance(node, ast.Attribute)
                            and isinstance(node.value, ast.Name)
                            and node.value.id == var
                            and node.attr in dict_methods
                            and node.attr not in class_methods.get(cls, set())):
                        add_edit(node.value)
                    elif (isinstance(node, ast.Subscript)
                            and isinstance(node.value, ast.Name)
                            and node.value.id == var):
                        add_edit(node.value)
                    elif (isinstance(node, ast.Compare)
                            and any(isinstance(op, (ast.In, ast.NotIn))
                                    for op in node.ops)):
                        for comp in node.comparators:
                            if isinstance(comp, ast.Name) and comp.id == var:
                                add_edit(comp)
        if not edits:
            continue
        new_src = src
        for (s_off, e_off), repl in sorted(edits.items(), reverse=True):
            new_src = new_src[:s_off] + repl + new_src[e_off:]
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        if new_src == src:
            continue
        if on_before_write is not None:
            on_before_write()
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_object_container_delegation",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_object_container_delegation",
                      "edits": len(edits)})
    return fixed


def fix_return_accumulator_typo(ws: Path, paths: list[str] | None = None,
                                on_before_write=None) -> list[dict]:
    """Fix ``return <input_param>`` in functions that build a result list.

    When a function has exactly one local list accumulator (initialized empty
    and appended to) and ends by returning an unmodified input parameter
    instead of that accumulator, rewrite the return to the accumulator.  Common
    model edit bug in filter helpers.  Scoped, compile-checked, journaled,
    idempotent.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        line_starts = [0]
        for line in src.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))
        edits: list[tuple[int, int, str]] = []
        for fn in [n for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            params = {a.arg for a in (fn.args.posonlyargs + fn.args.args
                                      + fn.args.kwonlyargs)}
            if fn.args.vararg:
                params.add(fn.args.vararg.arg)
            if fn.args.kwarg:
                params.add(fn.args.kwarg.arg)
            # only scan this function's own body (skip nested defs)
            own_nodes: list[ast.AST] = []

            def collect(node):
                if node is not fn and isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                               ast.ClassDef)):
                    return
                own_nodes.append(node)
                for ch in ast.iter_child_nodes(node):
                    collect(ch)
            collect(fn)
            list_vars: set[str] = set()
            top_list_vars: set[str] = set()
            top_assign_line: dict[str, int] = {}
            mutated_params: set[str] = set()
            for stmt in fn.body:
                if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = (list(stmt.targets)
                           if isinstance(stmt, ast.Assign) else [stmt.target])
                val = stmt.value
                for t in targets:
                    if isinstance(t, ast.Name):
                        if isinstance(val, ast.List) and not val.elts:
                            top_list_vars.add(t.id)
                            top_assign_line[t.id] = stmt.lineno
                        elif (isinstance(val, ast.Call)
                              and isinstance(val.func, ast.Name)
                              and val.func.id == "list"):
                            top_list_vars.add(t.id)
                            top_assign_line[t.id] = stmt.lineno
            for node in own_nodes:
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = (list(node.targets)
                               if isinstance(node, ast.Assign)
                               else [node.target])
                    for t in targets:
                        if isinstance(t, ast.Name):
                            val = node.value
                            if isinstance(val, ast.List) and not val.elts:
                                list_vars.add(t.id)
                            elif (isinstance(val, ast.Call)
                                  and isinstance(val.func, ast.Name)
                                  and val.func.id == "list"):
                                list_vars.add(t.id)
                            if t.id in params:
                                mutated_params.add(t.id)
                elif isinstance(node, ast.Call) and isinstance(
                        node.func, ast.Attribute) and node.func.attr == "append" \
                        and isinstance(node.func.value, ast.Name):
                    list_vars.add(node.func.value.id)
            accumulators = sorted(v for v in list_vars if v not in params)
            if len(accumulators) != 1:
                continue
            acc = accumulators[0]
            # The accumulator must be initialized unconditionally at the top
            # of the function body; a branch-local assignment may leave the
            # variable unbound on other paths and must never be used as a
            # replacement for an intentional early return.
            if acc not in top_list_vars:
                continue
            acc_init_line = top_assign_line.get(acc, 0)
            # accumulator must actually be appended somewhere
            has_append = any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == acc
                for node in own_nodes)
            if not has_append:
                continue
            # Only rewrite unconditional top-level return statements that
            # occur after the accumulator initialization; conditional early
            # returns often intentionally return the input param.
            for node in fn.body:
                if not isinstance(node, ast.Return) or node.value is None:
                    continue
                if node.lineno <= acc_init_line:
                    continue
                if not isinstance(node.value, ast.Name):
                    continue
                nm = node.value.id
                if nm not in params or nm in mutated_params or nm == acc:
                    continue
                s_off = (line_starts[node.value.lineno - 1]
                         + node.value.col_offset)
                e_off = (line_starts[node.value.end_lineno - 1]
                         + node.value.end_col_offset)
                if e_off <= s_off or e_off > len(src):
                    continue
                edits.append((s_off, e_off, acc))
        if not edits:
            continue
        new_src = src
        last_start = None
        for s_off, e_off, repl in sorted(edits, reverse=True):
            if last_start is not None and e_off > last_start:
                continue
            new_src = new_src[:s_off] + repl + new_src[e_off:]
            last_start = s_off
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        if new_src == src:
            continue
        if on_before_write is not None:
            on_before_write()
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_return_accumulator_typo",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_return_accumulator_typo",
                      "edits": len(edits)})
    return fixed


def fix_identity_comprehension_flattening(ws: Path,
                                          paths: list[str] | None = None,
                                          on_before_write=None) -> list[dict]:
    """Flatten ``{... for x in I for a, b in [(x, b)] ...}`` to one generator.

    A nested generator whose iterable is a singleton list/tuple repeating the
    outer loop variable and whose target binds the same names is an identity
    flattening construct (often produced by a botched edit).  Collapse it to a
    single generator over the original iterable carrying the inner target and
    the combined conditions.  Scoped to applied paths; compile-checked,
    journaled, idempotent.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        line_starts = [0]
        for line in src.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))
        edits: list[tuple[int, int, str]] = []
        for comp in ast.walk(tree):
            if not isinstance(comp, (ast.SetComp, ast.ListComp,
                                     ast.DictComp, ast.GeneratorExp)):
                continue
            if len(comp.generators) < 2:
                continue
            g1, g2 = comp.generators[0], comp.generators[1]
            if not isinstance(g1.target, ast.Name):
                continue
            x = g1.target.id
            if not isinstance(g2.iter, (ast.List, ast.Tuple)) \
                    or len(g2.iter.elts) != 1:
                continue
            singleton = g2.iter.elts[0]
            # singleton must be x or a tuple/list containing x among names
            names_in_single: list[str] = []
            if isinstance(singleton, ast.Name):
                names_in_single = [singleton.id]
            elif isinstance(singleton, (ast.Tuple, ast.List)):
                for elt in singleton.elts:
                    if isinstance(elt, ast.Name):
                        names_in_single.append(elt.id)
            if x not in names_in_single:
                continue
            target_names: list[str] = []
            if isinstance(g2.target, ast.Name):
                target_names = [g2.target.id]
            elif isinstance(g2.target, (ast.Tuple, ast.List)):
                target_names = [e.id for e in g2.target.elts
                                if isinstance(e, ast.Name)]
                if len(target_names) != len(g2.target.elts):
                    continue
            else:
                continue
            if not target_names or set(target_names) != set(names_in_single):
                continue
            # only flatten if g1 target x is not otherwise needed in inner iter
            new_comp = copy.deepcopy(comp)
            first, second = new_comp.generators[0], new_comp.generators[1]
            merged = ast.comprehension(
                target=second.target,
                iter=first.iter,
                ifs=list(first.ifs) + list(second.ifs),
                is_async=first.is_async or second.is_async,
            )
            new_comp.generators = [merged] + new_comp.generators[2:]
            ast.fix_missing_locations(new_comp)
            try:
                repl = ast.unparse(new_comp)
            except Exception:
                continue
            s_off = line_starts[comp.lineno - 1] + comp.col_offset
            e_off = line_starts[comp.end_lineno - 1] + comp.end_col_offset
            if e_off <= s_off or e_off > len(src):
                continue
            edits.append((s_off, e_off, repl))
        if not edits:
            continue
        new_src = src
        last_start = None
        for s_off, e_off, repl in sorted(edits, reverse=True):
            if last_start is not None and e_off > last_start:
                continue
            new_src = new_src[:s_off] + repl + new_src[e_off:]
            last_start = s_off
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        if new_src == src:
            continue
        if on_before_write is not None:
            on_before_write()
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_identity_comprehension_flattening",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_identity_comprehension_flattening",
                      "edits": len(edits)})
    return fixed


def fix_loop_guard_iterable_bug(ws: Path, paths: list[str] | None = None,
                                on_before_write=None) -> list[dict]:
    """Fix ``for x in items: ... if not items: raise`` guard bugs.

    Inside a loop over a container, checking truthiness of the container
    instead of the loop element (or its stripped/processed value) is always
    wrong for empty/blank elements.  When the loop body assigns a processed
    variable from the loop variable (e.g. ``s = x.strip()``), the guard is
    rewritten to test that variable; otherwise it tests the loop variable.
    Scoped to explicitly supplied workspace relative paths.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        edits: list[tuple[int, int, int, str]] = []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if not isinstance(node, ast.For):
                    continue
                if not (isinstance(node.target, ast.Name)
                        and isinstance(node.iter, ast.Name)):
                    continue
                var = node.target.id
                iterable = node.iter.id
                derived = var
                for stmt in node.body:
                    if (isinstance(stmt, ast.Assign)
                            and len(stmt.targets) == 1
                            and isinstance(stmt.targets[0], ast.Name)
                            and isinstance(stmt.value, ast.Call)
                            and isinstance(stmt.value.func, ast.Attribute)
                            and stmt.value.func.attr == "strip"
                            and isinstance(stmt.value.func.value, ast.Name)
                            and stmt.value.func.value.id == var):
                        derived = stmt.targets[0].id
                        break
                for stmt in node.body:
                    if not isinstance(stmt, ast.If):
                        continue
                    test = stmt.test
                    operand = (test.operand if isinstance(test, ast.UnaryOp)
                               and isinstance(test.op, ast.Not) else None)
                    if not (isinstance(operand, ast.Name)
                            and operand.id == iterable):
                        continue
                    lines = src.splitlines(keepends=True)
                    li = operand.lineno - 1
                    seg = lines[li][operand.col_offset:operand.end_col_offset]
                    if seg == iterable:
                        edits.append((li, operand.col_offset,
                                      operand.end_col_offset, derived))
        if not edits:
            continue
        lines = src.splitlines(keepends=True)
        by_line: dict[int, list[tuple[int, int, str]]] = {}
        for li, s0, e0, repl in edits:
            by_line.setdefault(li, []).append((s0, e0, repl))
        for li, items in by_line.items():
            line = lines[li]
            for s0, e0, repl in sorted(items, reverse=True):
                if line[s0:e0]:
                    line = line[:s0] + repl + line[e0:]
            lines[li] = line
        new_src = "".join(lines)
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        if new_src == src:
            continue
        if on_before_write is not None:
            on_before_write()
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_loop_guard_iterable_bug", old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel, "action": "fix_loop_guard_iterable_bug",
                      "edits": len(edits)})
    return fixed


def fix_index_helper_record_sync(ws: Path, paths: list[str] | None = None,
                                 on_before_write=None) -> list[dict]:
    """Synchronise record state when helper updates only a secondary index.

    Detects functions that fetch a record via ``obj.get(id)``, mutate an
    index mapping ``obj.<index>`` with setdefault/add or get/discard, but never
    update the canonical record mapping used by the class's ``get`` method.
    Inserts ``dataclasses.replace`` update of the record field referenced in
    its membership checks (add: sorted set union; remove: filter) before the
    index mutation.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    if not rels:
        return []
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    class_records: dict[str, str] = {}
    for p in ws.rglob("*.py"):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        if any(part in SKIP for part in rel.parts):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            for fn in cls.body:
                if not (isinstance(fn, ast.FunctionDef) and fn.name == "get"):
                    continue
                for sub in ast.walk(fn):
                    if (isinstance(sub, ast.Attribute)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id == "self"
                            and sub.attr.startswith("_")):
                        class_records[cls.name] = sub.attr
                        break
    if not class_records:
        return []
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        lines = src.splitlines(keepends=True)
        edits: dict[int, str] = {}
        changes: list[dict] = []
        for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
            fn_src = "\n".join(lines[fn.lineno - 1:fn.end_lineno])
            if "dataclasses.replace(" in fn_src:
                continue
            params = [a.arg for a in (fn.args.posonlyargs + fn.args.args
                                      + fn.args.kwonlyargs)]
            obj_param = None
            cls_name = None
            for a in (fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs):
                ann = a.annotation
                tname = None
                if isinstance(ann, ast.Name):
                    tname = ann.id
                elif isinstance(ann, ast.Constant) and isinstance(ann.value, str):
                    tname = ann.value.split(".")[-1]
                if tname in class_records:
                    obj_param, cls_name = a.arg, tname
                    break
            if not obj_param or not cls_name:
                continue
            records_attr = class_records[cls_name]
            # locate the fetched record variable: record = obj.get(id_param)
            record_var = None
            id_param = None
            for node in ast.walk(fn):
                if not isinstance(node, ast.Assign):
                    continue
                val = node.value
                if not (isinstance(val, ast.Call)
                        and isinstance(val.func, ast.Attribute)
                        and val.func.attr == "get"
                        and isinstance(val.func.value, ast.Name)
                        and val.func.value.id == obj_param and val.args):
                    continue
                first = val.args[0]
                if isinstance(first, ast.Call) and first.args:
                    first = first.args[0]
                if isinstance(first, ast.Name):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            record_var, id_param = t.id, first.id
                            break
                if record_var:
                    break
            if not record_var or not id_param:
                continue
            if f"{obj_param}.{records_attr}[" in fn_src:
                continue
            # Derive the mutated record field from membership checks on the
            # fetched record (or, failing that, any attribute read from it).
            record_attrs: list[str] = []
            for cmp_node in ast.walk(fn):
                if not isinstance(cmp_node, ast.Compare):
                    continue
                operands = [cmp_node.left] + list(cmp_node.comparators)
                for operand in operands:
                    if (isinstance(operand, ast.Attribute)
                            and isinstance(operand.value, ast.Name)
                            and operand.value.id == record_var):
                        record_attrs.append(operand.attr)
            for node in ast.walk(fn):
                if (isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == record_var):
                    record_attrs.append(node.attr)
            record_field = next(
                (a for a in record_attrs
                 if a not in {"id", "name", "key"} and not a.startswith("_")),
                None)
            if not record_field:
                continue
            index_vars: dict[str, str] = {}
            for node in ast.walk(fn):
                if not isinstance(node, ast.Assign):
                    continue
                val = node.value
                if not (isinstance(val, ast.Call)
                        and isinstance(val.func, ast.Attribute)
                        and val.func.attr == "get"
                        and isinstance(val.func.value, ast.Attribute)
                        and isinstance(val.func.value.value, ast.Name)
                        and val.func.value.value.id == obj_param
                        and val.func.value.attr != records_attr
                        and val.args and isinstance(val.args[0], ast.Name)):
                    continue
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        index_vars[t.id] = val.args[0].id
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if (isinstance(func, ast.Attribute) and func.attr == "discard"
                        and isinstance(func.value, ast.Name)
                        and func.value.id in index_vars
                        and node.args and isinstance(node.args[0], ast.Name)
                        and node.args[0].id == id_param):
                    key = index_vars[func.value.id]
                    li = node.lineno - 1
                    if li < 0 or li >= len(lines):
                        continue
                    indent = lines[li][:len(lines[li]) - len(lines[li].lstrip())]
                    update = (f"{indent}{obj_param}.{records_attr}[{id_param}] = "
                              f"dataclasses.replace({record_var}, "
                              f"{record_field}=tuple(t for t in {record_var}.{record_field} "
                              f"if t != {key}))\n")
                    edits[li] = update + lines[li]
                    changes.append({"function": fn.name, "action": "sync_remove",
                                    "record": records_attr, "key": key})
                    break
                # add-style: obj.index.setdefault(key, set()).add(id)
                if (isinstance(func, ast.Attribute) and func.attr == "add"
                        and isinstance(func.value, ast.Call)
                        and isinstance(func.value.func, ast.Attribute)
                        and func.value.func.attr == "setdefault"
                        and isinstance(func.value.func.value, ast.Attribute)
                        and isinstance(func.value.func.value.value, ast.Name)
                        and func.value.func.value.value.id == obj_param
                        and func.value.func.value.attr != records_attr
                        and func.value.args
                        and isinstance(func.value.args[0], ast.Name)):
                    key = func.value.args[0].id
                    li = node.lineno - 1
                    if li < 0 or li >= len(lines):
                        continue
                    indent = lines[li][:len(lines[li]) - len(lines[li].lstrip())]
                    update = (f"{indent}{obj_param}.{records_attr}[{id_param}] = "
                              f"dataclasses.replace({record_var}, "
                              f"{record_field}=tuple(sorted(set({record_var}.{record_field}) | "
                              f"{{{key}}})))\n")
                    edits[li] = update + lines[li]
                    changes.append({"function": fn.name, "action": "sync_add",
                                    "record": records_attr, "key": key})
                    break
                # remove-style: obj.index.get(key).discard(id)
                if (isinstance(func, ast.Attribute) and func.attr == "discard"
                        and isinstance(func.value, ast.Call)
                        and isinstance(func.value.func, ast.Attribute)
                        and func.value.func.attr == "get"
                        and isinstance(func.value.func.value, ast.Attribute)
                        and isinstance(func.value.func.value.value, ast.Name)
                        and func.value.func.value.value.id == obj_param
                        and func.value.func.value.attr != records_attr
                        and func.args and isinstance(func.args[0], ast.Name)
                        and func.args[0].id == id_param
                        and func.value.args
                        and isinstance(func.value.args[0], ast.Name)):
                    key = func.value.args[0].id
                    li = node.lineno - 1
                    if li < 0 or li >= len(lines):
                        continue
                    indent = lines[li][:len(lines[li]) - len(lines[li].lstrip())]
                    update = (f"{indent}{obj_param}.{records_attr}[{id_param}] = "
                              f"dataclasses.replace({record_var}, "
                              f"{record_field}=tuple(t for t in {record_var}.{record_field} "
                              f"if t != {key}))\n")
                    edits[li] = update + lines[li]
                    changes.append({"function": fn.name, "action": "sync_remove",
                                    "record": records_attr, "key": key})
                    break
        if not edits:
            continue
        new_lines = []
        future_idx = None
        for idx, ln in enumerate(lines):
            if ln.strip().startswith("from __future__ import annotations"):
                future_idx = idx
        for idx, ln in enumerate(lines):
            new_lines.append(edits.get(idx, ln))
            if idx == future_idx:
                new_lines.append("import dataclasses\n")
        new_src = "".join(new_lines)
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        if new_src == src:
            continue
        if on_before_write is not None:
            on_before_write()
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_index_helper_record_sync",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_index_helper_record_sync",
                      "changes": changes})
    return fixed
