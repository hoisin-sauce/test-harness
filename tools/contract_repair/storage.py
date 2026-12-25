"""Contract repair fixers: storage."""
from __future__ import annotations

import ast
import builtins
import copy
import difflib
import json
import re
from pathlib import Path

import workspace_guard as _wg


def _sqlite_cache_class_info(cls: ast.ClassDef, src: str):
    """Return metadata for a sqlite-backed key/value storage class."""
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    if not {"__init__", "get", "put"} <= set(methods):
        return None
    conn_attr = None
    for sub in ast.walk(methods["__init__"]):
        if not isinstance(sub, ast.Assign):
            continue
        val = sub.value
        if not (isinstance(val, ast.Call)
                and ((isinstance(val.func, ast.Attribute)
                      and val.func.attr == "connect")
                     or (isinstance(val.func, ast.Name)
                         and val.func.id == "connect"))):
            continue
        for t in sub.targets:
            if (isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"):
                conn_attr = t.attr
    if not conn_attr:
        return None
    tables: dict[str, int] = {}
    ddl_tables: set[str] = set()
    sql_keywords = {"SET", "VALUES", "WHERE", "ON", "DO", "NOT", "NULL",
                    "DEFAULT", "TABLE", "INTO", "FROM", "UPDATE"}
    for fn in methods.values():
        for node in ast.walk(fn):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for dm in re.finditer(
                        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
                        r"([A-Za-z_][A-Za-z0-9_]*)", node.value, re.I):
                    ddl_tables.add(dm.group(1))
                for m in re.finditer(
                        r"\b(?:FROM|INTO|UPDATE)\s+([A-Za-z_][A-Za-z0-9_]*)",
                        node.value, re.I):
                    t = m.group(1)
                    if t.upper() in sql_keywords:
                        continue
                    tables[t] = tables.get(t, 0) + 1
    tables.pop("sqlite_master", None)
    if ddl_tables:
        tables = {t: n for t, n in tables.items() if t in ddl_tables}
    if not tables:
        return None
    table = max(sorted(tables), key=lambda k: tables[k])
    cols: list[str] = []
    primary_keys: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        sql_text = node.value
        m = re.search(
            rf"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?{re.escape(table)}"
            r"\s*\(", sql_text, re.I)
        if not m:
            continue
        start = m.end()
        depth = 1
        body = ""
        for i in range(start, len(sql_text)):
            ch = sql_text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    body = sql_text[start:i]
                    break
        if not body:
            continue
        parts: list[str] = []
        depth = 0
        start = 0
        for i, ch in enumerate(body):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                parts.append(body[start:i])
                start = i + 1
        parts.append(body[start:])
        for part in parts:
            tokens = part.strip().split()
            if not tokens or tokens[0].upper() in {"PRIMARY", "FOREIGN",
                                                    "UNIQUE", "CHECK",
                                                    "CONSTRAINT"}:
                if tokens:
                    tpk = re.search(r"PRIMARY\s+KEY\s*\(([^)]*)\)", part,
                                    re.I)
                    if tpk:
                        for k in tpk.group(1).split(","):
                            primary_keys.add(k.strip().strip('"`[]'))
                continue
            col = tokens[0].strip('"`[]')
            cols.append(col)
            if re.search(r"\bPRIMARY\s+KEY\b", part, re.I):
                primary_keys.add(col)
        break
    if cols:
        non_pk = [c for c in cols
                  if c not in primary_keys and c.lower() not in {"id"}]
        if not non_pk:
            non_pk = [c for c in cols if c not in primary_keys] or cols
        prefix_col = non_pk[0]
    else:
        prefix_col = "key"
    return {"methods": methods, "conn_attr": conn_attr,
            "table": table, "prefix_col": prefix_col}


def fix_reused_cursor_fetch(ws: Path, text: str = "",
                            on_before_write=None) -> list[dict]:
    """Cache cursor.fetchall() when the same cursor is fetched multiple times.

    A common sqlite migration bug consumes a cursor in a set comprehension and
    then calls fetchall() again on the same exhausted cursor.  When a function
    assigns a cursor from an execute() call and calls fetchall() on it two or
    more times before reassignment, materialise the rows once and reuse them.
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
        lines = src.splitlines(keepends=True)
        edits: list[tuple[int, int, str]] = []
        used = set(re.findall(r"[A-Za-z_]\w*", src))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            assigns = []
            for node in ast.walk(fn):
                if not isinstance(node, ast.Assign):
                    continue
                val = node.value
                if not (isinstance(val, ast.Call)
                        and isinstance(val.func, ast.Attribute)
                        and val.func.attr in {"execute", "executemany"}):
                    continue
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        assigns.append((t.id, node.lineno,
                                        getattr(node, "end_lineno", node.lineno)))
            assigns.sort(key=lambda x: x[1])
            for idx, (var, aline, aend) in enumerate(assigns):
                next_line = (assigns[idx + 1][1]
                             if idx + 1 < len(assigns)
                             and assigns[idx + 1][0] == var else
                             getattr(fn, "end_lineno", len(lines)) + 1)
                span_start = aend  # 1-based index of next line
                span_end = min(next_line - 1, getattr(fn, "end_lineno", len(lines)))
                if span_end < span_start:
                    continue
                pat = re.compile(rf"\b{re.escape(var)}\.fetchall\(\)")
                occurrences = []
                for ln in range(span_start, span_end + 1):
                    if ln - 1 < len(lines) and pat.search(lines[ln - 1]):
                        occurrences.append(ln)
                if len(occurrences) < 2:
                    continue
                tmp = f"_{var}_rows"
                while tmp in used:
                    tmp += "_m"
                used.add(tmp)
                assignment_line = lines[aline - 1]
                indent = assignment_line[:len(assignment_line)
                                          - len(assignment_line.lstrip())]
                insert_idx = span_start  # 0-based index after assignment end
                edits.append((insert_idx, insert_idx,
                              f"{indent}{tmp} = {var}.fetchall()\n"))
                for ln in occurrences:
                    li = ln - 1
                    old = lines[li]
                    new = pat.sub(tmp, old)
                    if new != old:
                        edits.append((li, li + 1, new))
        if not edits:
            continue
        # apply edits from bottom to top; avoid duplicate overlapping edits
        edits.sort(key=lambda e: (e[0], e[1]), reverse=True)
        new_lines = list(lines)
        last_start = None
        for s0, e0, repl in edits:
            if last_start is not None and e0 > last_start:
                continue
            if not repl.endswith("\n"):
                repl += "\n"
            new_lines[s0:e0] = [repl] if e0 > s0 else [repl]
            last_start = s0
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
            _journal_change(ws, rel.as_posix(), actor="deterministic",
                            reason="fix_reused_cursor_fetch", old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel.as_posix(),
                      "action": "cache_reused_cursor_fetch",
                      "edits": len(edits)})
    return fixed


def fix_sqlite_cache_contract(ws: Path, task: dict | None = None,
                              preflight_info: dict | None = None,
                              on_before_write=None) -> list[dict]:
    """Generate missing constructor kwargs/methods on sqlite-backed stores.

    Evidence-driven from preflight missing symbols/kwargs (never hard-coded
    class/member names): adds required constructor kwargs and stores them on
    self, namespaces get/put key parameters by that attribute when present,
    and synthesises missing prefix-delete methods against the table/column
    discovered from the class's own SQL.  Validates each modified file compiles.
    """
    info = preflight_info or {}
    missing = list(info.get("missing_symbols") or [])
    missing_kwargs = list(info.get("missing_kwargs") or [])
    if not missing and not missing_kwargs:
        return []
    by_class: dict[str, dict] = {}
    for e in missing:
        if e.get("kind") != "method" or not e.get("class"):
            continue
        by_class.setdefault(e["class"], {"methods": [], "kwargs": []})[
            "methods"].append(e)
    for e in missing_kwargs:
        if not e.get("class") or not e.get("kwarg"):
            continue
        by_class.setdefault(e["class"], {"methods": [], "kwargs": []})[
            "kwargs"].append(e)
    if not by_class:
        return []
    # collect string literals passed for missing kwargs in visible tests
    kw_literals: dict[tuple[str, str], list[str]] = {}
    task = task or {}
    test_rels = [str(x).replace("\\", "/").lstrip("/")
                 for x in (list(task.get("phase_tests") or [])
                           + list(task.get("visible_test_paths") or []))
                 if str(x).strip().endswith(".py")]
    for rel in test_rels:
        tp = ws / rel
        if not tp.is_file():
            continue
        try:
            ttree = ast.parse(tp.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for call in ast.walk(ttree):
            if not isinstance(call, ast.Call):
                continue
            cls_name = None
            f = call.func
            if isinstance(f, ast.Name):
                cls_name = f.id
            elif isinstance(f, ast.Attribute):
                cls_name = f.attr
            if cls_name not in by_class:
                continue
            for kw in call.keywords:
                if kw.arg and isinstance(kw.value, ast.Constant) \
                        and isinstance(kw.value.value, str):
                    kw_literals.setdefault((cls_name, kw.arg), []).append(
                        kw.value.value)
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    fixed: list[dict] = []
    for p in sorted(ws.rglob("*.py")):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        if any(part in SKIP for part in rel.parts):
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        targets = [c for c in by_class if c in classes]
        if not targets:
            continue
        new_src = src
        changes: list[dict] = []
        for cls_name in targets:
            spec = by_class[cls_name]
            cls = classes[cls_name]
            # refresh class from current new_src each class
            try:
                cur_tree = ast.parse(new_src)
                cur_cls = next((n for n in cur_tree.body
                                if isinstance(n, ast.ClassDef)
                                and n.name == cls_name), None)
            except SyntaxError:
                cur_cls = None
            if cur_cls is None:
                continue
            cinfo = _sqlite_cache_class_info(cur_cls, new_src)
            if cinfo is None:
                continue
            methods = cinfo["methods"]
            init_fn = methods["__init__"]
            init_params = {a.arg for a in (init_fn.args.posonlyargs
                                           + init_fn.args.args
                                           + init_fn.args.kwonlyargs)}
            added_kwargs = []
            added_methods = []
            # --- add missing constructor kwargs + self.<kwarg> assignment
            for ke in spec["kwargs"]:
                kw = str(ke.get("kwarg") or "")
                if not kw or kw in init_params:
                    continue
                lits = sorted(set(kw_literals.get((cls_name, kw), [])))
                default = lits[0] if lits else ""
                param_line = f'{kw}: str = "{default}",\n'
                lines = new_src.splitlines(keepends=True)
                # find closing line of __init__ signature before body
                body_start = getattr(init_fn.body[0], "lineno", init_fn.lineno)
                close_idx = None
                for ln in range(body_start - 2, init_fn.lineno - 1, -1):
                    if ln < len(lines) and lines[ln].lstrip().startswith(")"):
                        close_idx = ln
                        break
                if close_idx is None:
                    # single-line signature: inject before the closing paren
                    di = init_fn.lineno - 1
                    if di < 0 or di >= len(lines):
                        continue
                    ln_txt = lines[di]
                    pidx = ln_txt.rfind("):")
                    if pidx < 0:
                        continue
                    inline_param = param_line.rstrip().rstrip(",")
                    lines[di] = (ln_txt[:pidx] + f", {inline_param}"
                                 + ln_txt[pidx:])
                    new_src = "".join(lines)
                else:
                    closing = lines[close_idx]
                    indent = " " * (len(closing) - len(closing.lstrip()) + 4)
                    lines.insert(close_idx, indent + param_line)
                    new_src = "".join(lines)
                # insert self.<kw> = <kw> after docstring/at top of __init__
                cur_tree = ast.parse(new_src)
                cur_cls = next(n for n in cur_tree.body
                               if isinstance(n, ast.ClassDef)
                               and n.name == cls_name)
                init_fn = next(n for n in cur_cls.body
                               if isinstance(n, ast.FunctionDef)
                               and n.name == "__init__")
                doc = (init_fn.body and isinstance(init_fn.body[0], ast.Expr)
                       and isinstance(getattr(init_fn.body[0], "value", None),
                                      ast.Constant)
                       and isinstance(init_fn.body[0].value.value, str))
                ins_at = (getattr(init_fn.body[0], "end_lineno",
                                  init_fn.body[0].lineno) if doc
                          else init_fn.body[0].lineno - 1)
                first_stmt = init_fn.body[1] if doc and len(init_fn.body) > 1 \
                    else init_fn.body[0]
                ind = " " * int(getattr(first_stmt, "col_offset", 8) or 8)
                lines = new_src.splitlines(keepends=True)
                lines.insert(ins_at, f"{ind}self.{kw} = {kw}\n")
                new_src = "".join(lines)
                added_kwargs.append({"kwarg": kw, "default": default})
            # --- namespace get/put key params with each added kwarg
            if added_kwargs:
                kw = added_kwargs[0]["kwarg"]
                for mname in ("get", "put"):
                    cur_tree = ast.parse(new_src)
                    cur_cls = next(n for n in cur_tree.body
                                   if isinstance(n, ast.ClassDef)
                                   and n.name == cls_name)
                    fn = next((n for n in cur_cls.body
                               if isinstance(n, ast.FunctionDef)
                               and n.name == mname), None)
                    if fn is None:
                        continue
                    args = [a.arg for a in fn.args.args]
                    if "key" not in args:
                        continue
                    # skip if already namespaced
                    seg = ast.get_source_segment(new_src, fn) or ""
                    if f"self.{kw}" in seg:
                        continue
                    doc = (fn.body and isinstance(fn.body[0], ast.Expr)
                           and isinstance(getattr(fn.body[0], "value", None),
                                          ast.Constant)
                           and isinstance(fn.body[0].value.value, str))
                    lines = new_src.splitlines(keepends=True)
                    if doc and len(fn.body) > 1:
                        body_stmt = fn.body[1]
                        ins = getattr(fn.body[0], "end_lineno",
                                      fn.body[0].lineno)
                    else:
                        body_stmt = fn.body[0]
                        ins = fn.body[0].lineno - 1
                    ind = " " * int(getattr(body_stmt, "col_offset", 4) or 4)
                    lines.insert(ins,
                                 f'{ind}key = f"{{self.{kw}}}:{{key}}"\n')
                    new_src = "".join(lines)
            # --- add missing methods
            for me in spec["methods"]:
                member = str(me.get("member") or me.get("symbol") or "").split(".")[-1]
                if not member:
                    continue
                try:
                    cur_tree = ast.parse(new_src)
                    cur_cls = next(n for n in cur_tree.body
                                   if isinstance(n, ast.ClassDef)
                                   and n.name == cls_name)
                except SyntaxError:
                    continue
                if any(isinstance(n, ast.FunctionDef) and n.name == member
                       for n in cur_cls.body):
                    continue
                ev_text = " ".join(str(x) for x in me.get("evidence") or [])
                sig_m = re.search(
                    rf"{re.escape(member)}\s*\(([^)]*)\)", ev_text)
                params_txt = sig_m.group(1).strip() if sig_m else ""
                if params_txt:
                    first_param = params_txt.split(",")[0].strip()
                    pname = re.split(r"[:\s=]", first_param)[0] or "prefix"
                else:
                    pname = "prefix"
                pname = re.sub(r"[^A-Za-z0-9_]", "", pname) or "prefix"
                cinfo2 = _sqlite_cache_class_info(cur_cls, new_src)
                if cinfo2 is None:
                    continue
                conn = f"self.{cinfo2['conn_attr']}"
                table = cinfo2["table"]
                col = cinfo2["prefix_col"]
                body = (
                    f"    def {member}(self, {pname}=None):\n"
                    f'        """Delete rows whose {col} matches the prefix (all if omitted)."""\n'
                    f"        if {pname} is None:\n"
                    f'            cursor = {conn}.execute("DELETE FROM {table}")\n'
                    f"        else:\n"
                    f"            cursor = {conn}.execute(\n"
                    f'                "DELETE FROM {table} WHERE {col} LIKE ?",\n'
                    f'                (str({pname}) + "%",),\n'
                    f"            )\n"
                    f"        {conn}.commit()\n"
                    f"        return int(cursor.rowcount or 0)\n"
                )
                lines = new_src.splitlines(keepends=True)
                insert_idx = getattr(cur_cls, "end_lineno", len(lines))
                lines[insert_idx:insert_idx] = ["\n", body]
                new_src = "".join(lines)
                added_methods.append(member)
            if added_kwargs or added_methods:
                try:
                    compile(new_src, str(p), "exec")
                except SyntaxError:
                    continue
                changes.append({"kwargs": added_kwargs,
                                "methods": added_methods})
        if not changes or new_src == src:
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
                            reason="fix_sqlite_cache_contract", old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel.as_posix(),
                      "action": "sqlite_cache_contract",
                      "changes": changes})
    return fixed
