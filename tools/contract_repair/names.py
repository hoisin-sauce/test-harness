"""Contract repair fixers: names."""
from __future__ import annotations

import ast
import builtins
import copy
import difflib
import json
import re
from pathlib import Path

import workspace_guard as _wg


def _collect_function_local_bindings(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names = {a.arg for a in (fn.args.posonlyargs + fn.args.args
                             + fn.args.kwonlyargs)}
    if fn.args.vararg:
        names.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        names.add(fn.args.kwarg.arg)

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)
                return
            names.add(node.name)

        def visit_AsyncFunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)
                return
            names.add(node.name)

        def visit_Lambda(self, node):
            return

        def visit_ClassDef(self, node):
            names.add(node.name)

        def _visit_target(self, target):
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    self._visit_target(elt)
            elif isinstance(target, ast.Starred):
                self._visit_target(target.value)

        def visit_Assign(self, node):
            for t in node.targets:
                self._visit_target(t)
            self.generic_visit(node)

        def visit_AnnAssign(self, node):
            self._visit_target(node.target)
            self.generic_visit(node)

        def visit_AugAssign(self, node):
            self._visit_target(node.target)
            self.generic_visit(node)

        def visit_For(self, node):
            self._visit_target(node.target)
            self.generic_visit(node)

        def visit_AsyncFor(self, node):
            self._visit_target(node.target)
            self.generic_visit(node)

        def visit_With(self, node):
            for item in node.items:
                if item.optional_vars is not None:
                    self._visit_target(item.optional_vars)
            self.generic_visit(node)

        def visit_AsyncWith(self, node):
            for item in node.items:
                if item.optional_vars is not None:
                    self._visit_target(item.optional_vars)
            self.generic_visit(node)

        def visit_NamedExpr(self, node):
            self._visit_target(node.target)
            self.generic_visit(node)

        def visit_ExceptHandler(self, node):
            if node.name:
                names.add(node.name)
            self.generic_visit(node)

        def visit_Import(self, node):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])

        def visit_ImportFrom(self, node):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)

    _Visitor().visit(fn)
    return names


def _function_loaded_names(fn: ast.FunctionDef | ast.AsyncFunctionDef):
    out: list[ast.Name] = []

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)
            return

        def visit_AsyncFunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)
            return

        def visit_Lambda(self, node):
            return

        def visit_ClassDef(self, node):
            return

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load):
                out.append(node)

    _Visitor().visit(fn)
    return out


def _assignment_sources(fn: ast.FunctionDef | ast.AsyncFunctionDef):
    """Map local variable name -> list of (lineno, value_node)."""
    sources: dict[str, list[tuple[int, ast.AST]]] = {}

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)
            return

        def visit_AsyncFunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)
            return

        def visit_Lambda(self, node):
            return

        def visit_ClassDef(self, node):
            return

        def visit_Assign(self, node):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    sources.setdefault(t.id, []).append((node.lineno,
                                                          node.value))
            # nested targets such as a, b = ...
            if (len(node.targets) == 1
                    and isinstance(node.targets[0], (ast.Tuple, ast.List))
                    and isinstance(node.value, (ast.Tuple, ast.List))
                    and len(node.targets[0].elts) == len(node.value.elts)):
                for t, v in zip(node.targets[0].elts, node.value.elts):
                    if isinstance(t, ast.Name):
                        sources.setdefault(t.id, []).append(
                            (node.lineno, v))
            self.generic_visit(node)

        def visit_AnnAssign(self, node):
            if isinstance(node.target, ast.Name) and node.value is not None:
                sources.setdefault(node.target.id, []).append(
                    (node.lineno, node.value))
            self.generic_visit(node)

    _Visitor().visit(fn)
    return sources


def fix_function_local_undefined_references(
        ws: Path, evidence_text: str = "",
        on_before_write=None) -> list[dict]:
    """Repair undefined names used inside a function when a local is obvious.

    Evidence is preflight ``undefined name(s) X, Y referenced at runtime``
    messages.  For each function scope, undefined names are mapped to local
    parameters/variables using three conservative signals:

    * exception-message token overlap (e.g. a variable interpolated in an
      "Unknown note id" error maps to the function's ``note_id`` parameter),
    * membership-test context (the nearest preceding local assigned from a
      non-builtin call is the intended element),
    * close lexical match to an in-scope local.

    Only files named in evidence and names reported by preflight are touched;
    edits are compile-checked, journaled and idempotent.
    """
    if not evidence_text:
        return []
    per_file: dict[str, list[str]] = {}
    for m in re.finditer(
            r"([A-Za-z0-9_./\\-]+\.py):\d*:?[^\n]*?undefined name\(s\)\s+"
            r"([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)", str(evidence_text)):
        rel = m.group(1).replace("\\", "/")
        if rel.startswith("tests/"):
            continue
        for nm in [x.strip() for x in m.group(2).split(",") if x.strip()]:
            if re.fullmatch(r"[A-Za-z_]\w*", nm):
                bucket = per_file.setdefault(rel, [])
                if nm not in bucket:
                    bucket.append(nm)
    if not per_file:
        return []
    builtins_set = set(dir(builtins))
    builtin_conv = {"int", "str", "bool", "float", "list", "dict", "set",
                    "tuple", "sorted", "len", "repr", "range", "enumerate",
                    "zip", "min", "max", "sum", "abs", "round"}
    fixed: list[dict] = []
    for rel, bad_names in per_file.items():
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False,
                                       must_exist=True)
        if p is None and "/" not in rel:
            cands = [c for c in ws.rglob(rel)
                     if c.is_file() and not any(
                         part in (".venv", "__pycache__", ".git", "tests")
                         for part in c.relative_to(ws).parts)]
            if len(cands) == 1:
                p = cands[0]
        elif p is None and (ws / rel).is_file():
            p = ws / rel
        if p is None or not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        module_names: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                module_names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name != "*":
                        module_names.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Name):
                            module_names.add(sub.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target,
                                                                 ast.Name):
                module_names.add(node.target.id)
        edits: list[tuple[int, int, int, str]] = []
        changes: list[dict] = []
        parents: dict[int, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[id(child)] = node
        # Known attribute names defined on any workspace class (dataclass
        # fields, class annotations, self.<attr> assignments) support flattened
        # references such as ``obj_field`` meaning ``obj.field``.
        known_attrs: set[str] = set()
        for other in ws.rglob("*.py"):
            try:
                orel = other.relative_to(ws)
            except ValueError:
                continue
            if any(part in (".venv", "__pycache__", ".git", "tests")
                   for part in orel.parts):
                continue
            try:
                otree = ast.parse(other.read_text(encoding="utf-8",
                                                 errors="replace"))
            except (OSError, SyntaxError):
                continue
            for cls in ast.walk(otree):
                if not isinstance(cls, ast.ClassDef):
                    continue
                for node in ast.walk(cls):
                    if isinstance(node, ast.AnnAssign) \
                            and isinstance(node.target, ast.Name):
                        known_attrs.add(node.target.id)
                    elif isinstance(node, ast.Assign):
                        for t in node.targets:
                            if (isinstance(t, ast.Attribute)
                                    and isinstance(t.value, ast.Name)
                                    and t.value.id == "self"):
                                known_attrs.add(t.attr)
        known_attrs -= {"self", "cls", "__class__"}
        for fn in [n for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            local_names = _collect_function_local_bindings(fn)
            candidates = sorted(
                n for n in local_names
                if n not in {"self", "cls"} and n not in builtins_set)
            if not candidates:
                continue
            loaded = _function_loaded_names(fn)
            bad_occ: dict[str, list[ast.Name]] = {}
            for nm_node in loaded:
                if nm_node.id not in bad_names:
                    continue
                if nm_node.id in local_names:
                    continue
                if nm_node.id in module_names or nm_node.id in builtins_set:
                    continue
                bad_occ.setdefault(nm_node.id, []).append(nm_node)
            if not bad_occ:
                continue
            sources = _assignment_sources(fn)
            for bad, occs in bad_occ.items():
                # Class/constant-style names (CamelCase/UPPER) are module-level
                # symbols; leave them to import/undefined-name repairers.
                if bad[:1].isupper():
                    continue
                choice = None
                # 1) Exception-message token overlap.
                msg_score: dict[str, int] = {}
                for occ in occs:
                    cur = parents.get(id(occ))
                    raise_node = None
                    while cur is not None and cur is not fn:
                        if isinstance(cur, ast.Raise):
                            raise_node = cur
                            break
                        cur = parents.get(id(cur))
                    if raise_node is None:
                        continue
                    text_parts = [n.value for n in ast.walk(raise_node)
                                  if isinstance(n, ast.Constant)
                                  and isinstance(n.value, str)]
                    words = set()
                    for part in text_parts:
                        words.update(w.lower() for w in
                                     re.findall(r"[A-Za-z0-9_]+", part))
                    for cand in candidates:
                        ctoks = {t for t in re.split(r"[^a-z0-9]+",
                                                     cand.lower()) if t}
                        if not ctoks:
                            continue
                        sc = len(ctoks & words)
                        if sc > msg_score.get(cand, 0):
                            msg_score[cand] = sc
                if msg_score:
                    ranked = sorted(msg_score.items(), key=lambda kv: (-kv[1],
                                                                       kv[0]))
                    if ranked[0][1] >= 2 and (
                            len(ranked) == 1
                            or ranked[0][1] - ranked[1][1] >= 1):
                        choice = ranked[0][0]
                # 2) Membership-test context: nearest preceding local from a
                #    non-builtin call.
                if choice is None:
                    membership_occ = []
                    for occ in occs:
                        par = parents.get(id(occ))
                        if (isinstance(par, ast.Compare)
                                and par.left is occ
                                and any(isinstance(op, (ast.In, ast.NotIn))
                                        for op in par.ops)):
                            membership_occ.append(occ)
                    if membership_occ:
                        occ_line = min(o.lineno for o in membership_occ)
                        ranked_src = []
                        for cand, assigns in sources.items():
                            if cand == bad or cand not in local_names:
                                continue
                            for aline, val in assigns:
                                if aline >= occ_line:
                                    continue
                                if not isinstance(val, ast.Call):
                                    continue
                                f = val.func
                                fname = (f.id if isinstance(f, ast.Name)
                                         else f.attr
                                         if isinstance(f, ast.Attribute)
                                         else "")
                                if fname in builtin_conv:
                                    continue
                                ranked_src.append((aline, cand))
                        if ranked_src:
                            ranked_src.sort(reverse=True)
                            top_line = ranked_src[0][0]
                            top_cands = {c for ln, c in ranked_src
                                         if ln == top_line}
                            if len(top_cands) == 1:
                                choice = next(iter(top_cands))
                # 3) Flattened attribute reference: ``obj_attr`` -> ``obj.attr``
                #    when obj is an in-scope local and attr is a known class
                #    attribute somewhere in the workspace.
                if choice is None and "_" in bad:
                    parts = bad.split("_")
                    # only flatten if the function already accesses prefix.attr
                    existing_attr_refs: dict[str, set[str]] = {}
                    for node in ast.walk(fn):
                        if (isinstance(node, ast.Attribute)
                                and isinstance(node.value, ast.Name)):
                            existing_attr_refs.setdefault(
                                node.value.id, set()).add(node.attr)
                    for i in range(len(parts) - 1, 0, -1):
                        pref = "_".join(parts[:i])
                        attr = "_".join(parts[i:])
                        if (pref in candidates and attr in known_attrs
                                and attr in existing_attr_refs.get(pref, set())):
                            choice = f"{pref}.{attr}"
                            break
                # 4) Very close lexical match against locals.
                if choice is None:
                    scored = sorted(
                        ((difflib.SequenceMatcher(
                            None, bad.lstrip("_").lower(),
                            c.lstrip("_").lower()).ratio(), c)
                         for c in candidates), reverse=True)
                    if scored and scored[0][0] >= 0.86 and (
                            len(scored) == 1
                            or scored[0][0] - scored[1][0] >= 0.10):
                        choice = scored[0][1]
                if not choice or choice == bad:
                    continue
                for occ in occs:
                    li = occ.lineno - 1
                    start = occ.col_offset
                    end = occ.end_col_offset
                    lines = src.splitlines(keepends=True)
                    if li < 0 or li >= len(lines):
                        continue
                    if lines[li][start:end] == bad:
                        edits.append((li, start, end, choice))
                changes.append({"name": bad, "to": choice})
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
        # verify each mapped bad name no longer appears as an undefined global
        try:
            import symtable
            st = symtable.symtable(new_src, "<file>", "exec")
            remaining: set[str] = set()

            def _walk(tbl):
                for sym in tbl.get_symbols():
                    if (sym.is_referenced() and sym.is_global()
                            and not sym.is_assigned()):
                        remaining.add(sym.get_name())
                for ch in tbl.get_children():
                    _walk(ch)
            _walk(st)
            if any(c["name"] in remaining for c in changes):
                continue
        except (SyntaxError, ValueError):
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
                            reason="fix_function_local_undefined_references",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_function_local_undefined_references",
                      "changes": changes})
    return fixed


def fix_self_attribute_and_row_key_typos(ws: Path, text: str = "",
                                         on_before_write=None) -> list[dict]:
    """Repair drifted ``self.<attr>`` names, ignored ctor params, row keys.

    Generic evidence from the class/SQL itself:
    * ``self.<typo>`` referencing an attribute never assigned/defined on the
      class is mapped to the uniquely closest assigned attribute/method;
    * in ``__init__``, ``self._name = other_symbol`` is corrected to ``name``
      when ``name`` is an explicit constructor parameter and the RHS is a
      different identifier;
    * string subscript keys not in the file's CREATE TABLE column sets are
      mapped to a uniquely matching column (prefix/similar spelling).
    """
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    cand_rels = {m.group(1).replace("\\", "/").lstrip("/")
                 for m in re.finditer(
                     r"([A-Za-z0-9_./\\-]+\.py):\d*", str(text or ""))
                 if not m.group(1).replace("\\", "/").startswith("tests/")}
    if not cand_rels:
        return []
    fixed: list[dict] = []
    for p in sorted(ws.rglob("*.py")):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        if any(part in SKIP for part in rel.parts):
            continue
        if rel.as_posix() not in cand_rels:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        sql_cols: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for m in re.finditer(
                        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
                        r"[A-Za-z_][A-Za-z0-9_]*\s*\((.*?)\)\s*;",
                        node.value, re.I | re.S):
                    for part in m.group(1).split(","):
                        toks = part.strip().split()
                        if toks:
                            sql_cols.add(toks[0].strip('"`[]'))
        edits: list[tuple[int, int, int, str]] = []
        used_attrs: set[str] = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"):
                used_attrs.add(node.attr)
        for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            known = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
            # dataclass/class-level fields are known attributes too
            for field_node in cls.body:
                if isinstance(field_node, ast.AnnAssign) \
                        and isinstance(field_node.target, ast.Name):
                    known.add(field_node.target.id)
                elif isinstance(field_node, ast.Assign):
                    for ft in field_node.targets:
                        if isinstance(ft, ast.Name):
                            known.add(ft.id)
            for fn in cls.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                for sub in ast.walk(fn):
                    targets = []
                    if isinstance(sub, ast.Assign):
                        targets = list(sub.targets)
                    elif isinstance(sub, ast.AnnAssign):
                        targets = [sub.target]
                    for t in targets:
                        if (isinstance(t, ast.Attribute)
                                and isinstance(t.value, ast.Name)
                                and t.value.id == "self"):
                            known.add(t.attr)
            for fn in cls.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                # attr typo references inside this method
                for sub in ast.walk(fn):
                    if not (isinstance(sub, ast.Attribute)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id == "self"):
                        continue
                    attr = sub.attr
                    if attr in known:
                        continue
                    cand = attr.lstrip("_")
                    if cand in known and (
                            attr.startswith("_") == cand.startswith("_")):
                        repl = cand
                    else:
                        scored = sorted(
                            ((difflib.SequenceMatcher(
                                None, cand.lower(), k.lstrip("_").lower()).ratio(), k)
                             for k in known if not k.startswith("__")),
                            reverse=True)
                        repl = None
                        if scored and scored[0][0] >= 0.50 and (
                                len(scored) == 1
                                or scored[0][0] - scored[1][0] >= 0.12):
                            repl = scored[0][1]
                    if not repl:
                        continue
                    lines = src.splitlines(keepends=True)
                    li = sub.end_lineno - 1
                    text_line = lines[li]
                    end = sub.end_col_offset
                    start = end - len(attr)
                    if text_line[start:end] == attr:
                        edits.append((li, start, end, repl))
                # __init__ ignored parameter under underscore attribute
                if fn.name == "__init__":
                    params = {a.arg for a in (fn.args.posonlyargs
                                             + fn.args.args
                                             + fn.args.kwonlyargs)}
                    for sub in ast.walk(fn):
                        if not isinstance(sub, ast.Assign):
                            continue
                        for t in sub.targets:
                            if not (isinstance(t, ast.Attribute)
                                    and isinstance(t.value, ast.Name)
                                    and t.value.id == "self"):
                                continue
                            pname = t.attr.lstrip("_")
                            val = sub.value
                            if (pname in params
                                    and isinstance(val, ast.Name)
                                    and val.id != pname
                                    and val.id not in known):
                                lines = src.splitlines(keepends=True)
                                li = val.lineno - 1
                                seg = lines[li][val.col_offset:val.end_col_offset]
                                if seg == val.id:
                                    edits.append((li, val.col_offset,
                                                  val.end_col_offset, pname))
        # row-key subscripts against SQL columns
        if sql_cols:
            for sub in ast.walk(tree):
                if not isinstance(sub, ast.Subscript):
                    continue
                sl = sub.slice
                if not (isinstance(sl, ast.Constant)
                        and isinstance(sl.value, str)):
                    continue
                key = sl.value
                if key in sql_cols:
                    continue
                cands = [c for c in sql_cols if c.startswith(key)
                         or c.lower().startswith(key.lower())]
                if len(cands) != 1:
                    ratio = sorted(
                        ((difflib.SequenceMatcher(None, key.lower(),
                                                  c.lower()).ratio(), c)
                         for c in sql_cols), reverse=True)
                    if not ratio or ratio[0][0] < 0.78:
                        continue
                    if len(ratio) > 1 and ratio[0][0] - ratio[1][0] < 0.08:
                        continue
                    cand = ratio[0][1]
                else:
                    cand = cands[0]
                lines = src.splitlines(keepends=True)
                li = sl.lineno - 1
                seg = lines[li][sl.col_offset:sl.end_col_offset]
                if seg.startswith("'"):
                    repl = f"'{cand}'"
                elif seg.startswith('"'):
                    repl = f'"{cand}"'
                else:
                    continue
                edits.append((li, sl.col_offset, sl.end_col_offset, repl))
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
            _journal_change(ws, rel.as_posix(), actor="deterministic",
                            reason="fix_self_attribute_and_row_key_typos",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel.as_posix(),
                      "action": "fix_self_attr_row_typos",
                      "edits": len(edits)})
    return fixed


def fix_method_keyword_argument_names(ws: Path, paths: list[str] | None = None,
                                      on_before_write=None) -> list[dict]:
    """Repair calls passing wrong keyword names for known sibling class methods.

    Resolves parameter annotations in the enclosing function (e.g.
    ``service: Thing`` -> class ``Thing`` defined in the package), looks
    up the called method's accepted parameter names, and rewrites a keyword
    argument name when it is not accepted but uniquely matches a positional
    parameter by the value variable's name or close spelling.  Scoped to
    applied phase paths; compile-checked, journaled.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    if not rels:
        return []
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    class_methods: dict[str, dict[str, list[str]]] = {}
    class_var_kwargs: dict[str, dict[str, bool]] = {}
    for p in sorted(ws.rglob("*.py")):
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
            mnames: dict[str, list[str]] = {}
            for fn in cls.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                params = [a.arg for a in (fn.args.posonlyargs
                                          + fn.args.args)
                          if a.arg not in ("self", "cls")]
                mnames[fn.name] = params
                class_var_kwargs.setdefault(cls.name, {})[fn.name] = bool(
                    fn.args.kwarg is not None)
            class_methods.setdefault(cls.name, {}).update(mnames)
    if not class_methods:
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
        edits: list[tuple[int, int, int, str]] = []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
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
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call):
                    continue
                if not (isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)):
                    continue
                cls_name = var_types.get(call.func.value.id)
                if cls_name not in class_methods:
                    continue
                method = call.func.attr
                params = class_methods[cls_name].get(method)
                if params is None:
                    continue
                has_var_kw = class_var_kwargs.get(cls_name, {}).get(method, False)
                if has_var_kw:
                    continue
                for kw in call.keywords:
                    if not kw.arg or kw.arg in params:
                        continue
                    target = None
                    if isinstance(kw.value, ast.Name) and kw.value.id in params:
                        target = kw.value.id
                    else:
                        scored = sorted(
                            ((difflib.SequenceMatcher(
                                None, kw.arg.lower(), pm.lower()).ratio(), pm)
                             for pm in params if pm), reverse=True)
                        if scored and scored[0][0] >= 0.78 and (
                                len(scored) == 1
                                or scored[0][0] - scored[1][0] >= 0.1):
                            target = scored[0][1]
                    if not target:
                        continue
                    # Keyword nodes carry lineno/col_offset in Python 3.9+
                    ln = getattr(kw, "lineno", None)
                    col = getattr(kw, "col_offset", None)
                    if ln is None or col is None:
                        continue
                    lines = src.splitlines(keepends=True)
                    li = ln - 1
                    text_line = lines[li]
                    if text_line[col:col + len(kw.arg)] == kw.arg:
                        edits.append((li, col, col + len(kw.arg), target))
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
                            reason="fix_method_keyword_argument_names",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_method_keyword_argument_names",
                      "edits": len(edits)})
    return fixed


def fix_missing_method_call_names(ws: Path, paths: list[str] | None = None,
                                  on_before_write=None) -> list[dict]:
    """Repair calls to missing class methods when the intended method is clear.

    Uses parameter annotations to resolve which package class a variable holds,
    then renames method attributes that do not exist on that class to the
    uniquely closest existing method (prefix/similar spelling).  Scoped to
    applied phase files; compile-checked, journaled.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    class_methods: dict[str, set[str]] = {}
    for p in sorted(ws.rglob("*.py")):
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
            names = set()
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef):
                    names.add(fn.name)
            class_methods.setdefault(cls.name, set()).update(names)
    if not class_methods:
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
        edits: list[tuple[int, int, int, str]] = []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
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
            for call in ast.walk(fn):
                if not (isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)):
                    continue
                cls_name = var_types.get(call.func.value.id)
                methods = class_methods.get(cls_name or "")
                if not methods:
                    continue
                attr = call.func.attr
                if attr in methods or attr.startswith("__"):
                    continue
                scored = sorted(
                    ((difflib.SequenceMatcher(None, attr.lower(),
                                              m.lower()).ratio(), m)
                     for m in methods if not m.startswith("__")),
                    reverse=True)
                if not scored or scored[0][0] < 0.50:
                    continue
                if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.08:
                    continue
                target = scored[0][1]
                node = call.func
                li = node.end_lineno - 1
                end = node.end_col_offset
                start = end - len(attr)
                lines = src.splitlines(keepends=True)
                if li < 0 or li >= len(lines):
                    continue
                if lines[li][start:end] == attr:
                    edits.append((li, start, end, target))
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
                            reason="fix_missing_method_call_names",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_missing_method_call_names",
                      "edits": len(edits)})
    return fixed


def fix_unknown_self_mapping_attribute(ws: Path, evidence_text: str = "",
                                        paths: list[str] | None = None,
                                        on_before_write=None) -> list[dict]:
    """Repair a self attribute typo using AttributeError evidence.

    When evidence reports ``'Class' object has no attribute '_bad'`` in a file
    and that class defines private attributes, map the unknown attribute to
    the most referenced defined private attribute of the class.
    """
    if not evidence_text:
        return []
    attrs = re.findall(r"object has no attribute ['\"]([A-Za-z_]\w*)['\"]",
                       str(evidence_text))
    if not attrs:
        return []
    bad_attr = attrs[0]
    rels = [str(x).replace("\\", "/").lstrip("/") for x in (paths or [])
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    if not rels:
        return []
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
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
        for cls in [n for n in ast.walk(tree)
                    if isinstance(n, ast.ClassDef)]:
            defined: set[str] = set()
            usage: dict[str, int] = {}
            for sub in ast.walk(cls):
                if (isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == "self"):
                    if isinstance(sub.ctx, ast.Store):
                        defined.add(sub.attr)
                    else:
                        usage[sub.attr] = usage.get(sub.attr, 0) + 1
            for node in cls.body:
                if isinstance(node, ast.AnnAssign) and isinstance(
                        node.target, ast.Name):
                    defined.add(node.target.id)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            defined.add(t.id)
            if bad_attr in defined or not defined:
                continue
            cands = [a for a in defined
                     if a.startswith("_") and not a.startswith("__")]
            if not cands:
                continue
            cands.sort(key=lambda a: (-usage.get(a, 0), a))
            target = cands[0]
            for sub in ast.walk(cls):
                if not (isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == "self"
                        and sub.attr == bad_attr):
                    continue
                lines = src.splitlines(keepends=True)
                li = sub.end_lineno - 1
                end = sub.end_col_offset
                start = end - len(bad_attr)
                if 0 <= li < len(lines) and lines[li][start:end] == bad_attr:
                    edits.append((li, start, end, target))
        if not edits:
            continue
        lines = src.splitlines(keepends=True)
        by_line: dict[int, list[tuple[int, int, str]]] = {}
        for li, s0, e0, repl in edits:
            by_line.setdefault(li, []).append((s0, e0, repl))
        for li, items in by_line.items():
            line = lines[li]
            for s0, e0, repl in sorted(items, reverse=True):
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
                            reason="fix_unknown_self_mapping_attribute",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_unknown_self_mapping_attribute",
                      "from": bad_attr, "to": target,
                      "edits": len(edits)})
    return fixed


def fix_annotated_object_attribute_typos(ws: Path, paths: list[str] | None = None,
                                         on_before_write=None) -> list[dict]:
    """Repair ``var.attr`` typos where var has a known sibling class annotation."""
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    class_members: dict[str, set[str]] = {}
    for p in sorted(ws.rglob("*.py")):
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
            names: set[str] = set()
            for fn in cls.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                names.add(fn.name)
                for sub in ast.walk(fn):
                    targets = []
                    if isinstance(sub, ast.Assign):
                        targets = list(sub.targets)
                    elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                        targets = [sub.target]
                    for t in targets:
                        if (isinstance(t, ast.Attribute)
                                and isinstance(t.value, ast.Name)
                                and t.value.id == "self"):
                            names.add(t.attr)
            class_members.setdefault(cls.name, set()).update(names)
    if not class_members:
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
        edits: list[tuple[int, int, int, str]] = []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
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
            for sub in ast.walk(fn):
                if not (isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)):
                    continue
                cls_name = var_types.get(sub.value.id)
                if not cls_name or cls_name not in class_members:
                    continue
                attr = sub.attr
                members = class_members[cls_name]
                if attr in members or attr.startswith("__"):
                    continue
                scored = sorted(
                    ((difflib.SequenceMatcher(None, attr.lower(),
                                              m.lower()).ratio(), m)
                     for m in members if m != attr and not m.startswith("__")
                     and m.startswith("_") == attr.startswith("_")),
                    reverse=True)
                if not scored or scored[0][0] < 0.88:
                    continue
                if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.08:
                    continue
                target = scored[0][1]
                li = sub.end_lineno - 1
                end = sub.end_col_offset
                start = end - len(attr)
                lines = src.splitlines(keepends=True)
                if li < 0 or li >= len(lines):
                    continue
                if lines[li][start:end] == attr:
                    edits.append((li, start, end, target))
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
                            reason="fix_annotated_object_attribute_typos",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_annotated_object_attribute_typos",
                      "edits": len(edits)})
    return fixed
