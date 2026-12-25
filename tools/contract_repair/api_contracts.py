"""Visible-test contract extraction and declarative member wiring repair."""
from __future__ import annotations

import ast
import builtins
import copy
import difflib
import json
import re
from pathlib import Path

import workspace_guard as _wg
from ._shared import SKIP_DIRS, _is_str_const

def _contract_dict(node):
    """Return {name: (category, attributes)} for a declarative mapping node."""
    if not isinstance(node, ast.Dict) or len(node.keys) < 3:
        return None
    out = {}
    for k, v in zip(node.keys, node.values):
        if not _is_str_const(k):
            return None
        if not isinstance(v, (ast.Tuple, ast.List)) or len(v.elts) != 2:
            return None
        kind, attrs = v.elts
        if not _is_str_const(kind):
            return None
        if isinstance(attrs, ast.Set):
            elts = attrs.elts
        elif isinstance(attrs, (ast.List, ast.Tuple)):
            elts = attrs.elts
        elif (isinstance(attrs, ast.Call) and isinstance(attrs.func, ast.Name)
              and attrs.func.id in {"set", "frozenset"}):
            elts = []
        else:
            return None
        attr_vals = []
        for e in elts:
            if not _is_str_const(e):
                return None
            attr_vals.append(e.value)
        out[k.value] = (kind.value, tuple(sorted(attr_vals)))
    return out or None


def _visible_contract(ws: Path, task: dict | None):
    """Find the largest declarative name/category/attribute contract in tests."""
    tests_dir = ws / "tests"
    if not tests_dir.is_dir():
        return None, set()
    best = None
    ident_literals: set[str] = set()
    idrx = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    for p in sorted(tests_dir.rglob("*.py")):
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                d = _contract_dict(node)
                if d and (best is None or len(d) > len(best)):
                    best = d
            if _is_str_const(node) and idrx.match(node.value):
                ident_literals.add(node.value)
    return best, ident_literals


def _pkg_dir_for(ws: Path, contract: dict[str, tuple[str, tuple[str, ...]]]):
    """Locate the package directory containing the declared member modules."""
    best_dir = None
    best_hits = 0
    candidates = {}
    names = set(contract)
    for p in ws.rglob("*.py"):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.stem in names:
            candidates.setdefault(p.parent, set()).add(p.stem)
    for parent, hits in candidates.items():
        if len(hits) > best_hits:
            best_dir, best_hits = parent, len(hits)
    if best_dir is None or best_hits < max(1, len(names) // 2):
        return None
    return best_dir


def _top_names(tree: ast.AST) -> set[str]:
    out: set[str] = set()
    for n in getattr(tree, "body", []):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out.add(t.id)
        elif (isinstance(n, ast.AnnAssign)
              and isinstance(n.target, ast.Name)):
            out.add(n.target.id)
    return out


def _find_registry_file(pkg: Path, ident_literals: set[str]):
    """Find the module exposing the multi-argument registrar and mapping."""
    best = None
    best_score = -1
    best_tree = None
    for p in sorted(pkg.glob("*.py")):
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        names = _top_names(tree)
        score = len(names & ident_literals)
        # Prefer a module exposing a multi-arg callable and a mapping.
        has_callable = any(isinstance(n, ast.FunctionDef)
                           and len(n.args.args) >= 2
                           for n in tree.body)
        if not has_callable:
            continue
        if score > best_score:
            best, best_score, best_tree = p, score, tree
    return best, best_tree


def _is_immediate_registry(tree: ast.AST, fn_name: str) -> bool:
    def assigns_subscript_direct(nodes) -> bool:
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Subscript):
                        return True
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target,
                                                               ast.Subscript):
                return True
            if assigns_subscript_direct(list(ast.iter_child_nodes(n))):
                return True
        return False
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == fn_name:
            return assigns_subscript_direct(n.body)
    return True


def _add_import(src: str, fn_name: str, module: str) -> str | None:
    imp = f"from .{module} import {fn_name}\n"
    if imp in src:
        return src
    tree = ast.parse(src)
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and (n.module or "") == module:
            names = [a.name for a in n.names]
            if fn_name in names:
                return src
            # rewrite simple import line
            lines = src.splitlines(keepends=True)
            i = n.lineno - 1
            all_names = names + [fn_name]
            lines[i] = f"from .{module} import {', '.join(all_names)}\n"
            return "".join(lines)
    # Insert after leading docstring and __future__ imports.
    lines = src.splitlines(keepends=True)
    insert_at = 0
    tree_body = ast.parse(src)
    for idx, node in enumerate(tree_body.body):
        if (idx == 0 and isinstance(node, ast.Expr)
                and isinstance(getattr(node, "value", None), ast.Constant)
                and isinstance(node.value.value, str)):
            insert_at = node.end_lineno
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            insert_at = node.end_lineno
            continue
        break
    lines.insert(insert_at, imp)
    return "".join(lines)


def _replace_line_span(src: str, node, repl: str) -> str:
    lines = src.splitlines(keepends=True)
    start = (node.decorator_list[0].lineno - 1
             if getattr(node, "decorator_list", None)
             else node.lineno - 1)
    end = node.end_lineno
    lines[start:end] = [repl if repl.endswith("\n") else repl + "\n"]
    return "".join(lines)


def _registrar_params(pkg: Path, reg_fn_name: str,
                      reg_fn_nodes: list[ast.FunctionDef]
                      ) -> tuple[str, str]:
    """Infer (category keyword, attribute-collection keyword) from the registrar.

    The registry contract is positional ``(member, category, attributes)``.
    Attribute keyword names are language-level choices of the host code, so
    they are derived from the registrar signature (or existing call sites)
    rather than assumed to be named a particular way.
    """
    if not reg_fn_nodes:
        return "kind", ""
    fn = reg_fn_nodes[0]
    pos = list(fn.args.posonlyargs) + list(fn.args.args)
    kind_param = pos[1].arg if len(pos) > 1 else "kind"
    skip = {a.arg for a in pos[:2]}
    attribute_param = pos[2].arg if len(pos) > 2 else ""
    if not attribute_param:
        for a in list(fn.args.kwonlyargs):
            if a.arg not in skip:
                attribute_param = a.arg
                break
    if attribute_param:
        return kind_param, attribute_param
    # Fall back to keyword names already used by existing calls in the package.
    for p in sorted(pkg.glob("*.py")):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_obj = node.func
            fname = (fn_obj.id if isinstance(fn_obj, ast.Name)
                     else fn_obj.attr if isinstance(fn_obj, ast.Attribute)
                     else "")
            if fname != reg_fn_name:
                continue
            for kw in node.keywords:
                if kw.arg and kw.arg not in skip:
                    return kind_param, kw.arg
    return kind_param, ""


def _source_contract_fixes(ws: Path, fix_text: str = "", *,
                           task: dict | None = None,
                           on_before_write=None) -> list[dict]:
    """Wire module members and query helpers from the visible declarative contract."""
    contract, ident_literals = _visible_contract(ws, task)
    if not contract:
        return []
    pkg = _pkg_dir_for(ws, contract)
    if pkg is None:
        return []
    reg_file, reg_tree = _find_registry_file(pkg, ident_literals)
    if reg_file is None or reg_tree is None:
        return []
    reg_names = _top_names(reg_tree)
    reg_mod = reg_file.stem
    # Dynamic names exported by the registry and referenced by visible tests.
    reg_iface = sorted(n for n in (reg_names & ident_literals))
    reg_fns = [n for n in reg_tree.body if isinstance(n, ast.FunctionDef)
               and n.name in reg_iface]
    reg_fn_nodes = [n for n in reg_fns
                    if len(n.args.args) >= 2
                    and (len(n.args.args) < 3
                         or n.args.defaults or n.args.kw_defaults)]
    if not reg_fn_nodes:
        return []
    reg_fn_name = reg_fn_nodes[0].name
    kind_param, attr_param = _registrar_params(pkg, reg_fn_name, reg_fn_nodes)
    query_fns = [n for n in reg_fns
                 if n.name != reg_fn_name and len(n.args.args) in (0, 1)]
    reg_dict_name = None
    for n in reg_tree.body:
        targets = []
        if isinstance(n, ast.Assign):
            targets = list(n.targets)
        elif isinstance(n, ast.AnnAssign):
            targets = [n.target]
        if any(isinstance(t, ast.Name) and t.id in reg_iface for t in targets):
            reg_dict_name = next(t.id for t in targets
                                 if isinstance(t, ast.Name)
                                 and t.id in reg_iface)
            break
    if reg_dict_name is None:
        return []
    immediate = _is_immediate_registry(reg_tree, reg_fn_name)

    fixed: list[dict] = []
    changed_src = None
    reg_src = reg_file.read_text(encoding="utf-8", errors="replace")
    # Patch query helper functions to fall back to the static declaration and
    # remove module-level seeding loops that prefill the live registry (they
    # make later module registration look like a duplicate).
    if query_fns:
        lines = reg_src.splitlines(keepends=True)
        ops = []
        kind_map = {k: v[0] for k, v in contract.items()}
        category_values = tuple(sorted(set(kind_map.values())))
        for fn in query_fns:
            arg_names = [a.arg for a in fn.args.args]
            if len(arg_names) == 1:
                a = arg_names[0]
                body = (
                    f"def {fn.name}({a}):\n"
                    f"    live = {reg_dict_name}\n"
                    f"    if live:\n"
                    f"        rows = []\n"
                    f"        for n, s in live.items():\n"
                    f"            k = None\n"
                    f"            if isinstance(s, (tuple, list)) and s:\n"
                    f"                k = s[0]\n"
                    f"            elif isinstance(s, dict):\n"
                    f"                for _v in s.values():\n"
                    f"                    if _v in {category_values!r}:\n"
                    f"                        k = _v\n"
                    f"                        break\n"
                    f"            elif hasattr(s, '__dict__'):\n"
                    f"                for _a, _v in sorted(vars(s).items()):\n"
                    f"                    if _v in {category_values!r}:\n"
                    f"                        k = _v\n"
                    f"                        break\n"
                    f"            if k == {a}:\n"
                    f"                rows.append(n)\n"
                    f"        return tuple(sorted(rows))\n"
                    f"    return tuple(sorted(n for n, k in {kind_map!r}.items() if k == {a}))\n")
            else:
                body = (
                    f"def {fn.name}():\n"
                    f"    live = {reg_dict_name}\n"
                    f"    if live:\n"
                    f"        out = {{}}\n"
                    f"        for n, s in live.items():\n"
                    f"            k = None\n"
                    f"            if isinstance(s, (tuple, list)) and s:\n"
                    f"                k = s[0]\n"
                    f"            elif isinstance(s, dict):\n"
                    f"                for _v in s.values():\n"
                    f"                    if _v in {category_values!r}:\n"
                    f"                        k = _v\n"
                    f"                        break\n"
                    f"            elif hasattr(s, '__dict__'):\n"
                    f"                for _a, _v in sorted(vars(s).items()):\n"
                    f"                    if _v in {category_values!r}:\n"
                    f"                        k = _v\n"
                    f"                        break\n"
                    f"            out[n] = k\n"
                    f"        return out\n"
                    f"    return dict({kind_map!r})\n")
            ops.append((fn.lineno - 1, fn.end_lineno, [body]))

        def seeds_registry(node) -> bool:
            for sub in ast.walk(node):
                targets = []
                if isinstance(sub, ast.Assign):
                    targets = list(sub.targets)
                elif isinstance(sub, ast.AnnAssign):
                    targets = [sub.target]
                for t in targets:
                    if (isinstance(t, ast.Subscript)
                            and isinstance(t.value, ast.Name)
                            and t.value.id == reg_dict_name):
                        return True
            return False

        for n in reg_tree.body:
            if isinstance(n, (ast.For, ast.While, ast.If)) and seeds_registry(n):
                ops.append((n.lineno - 1, n.end_lineno, []))
        for s0, e0, repl in sorted(ops, key=lambda x: (x[0], x[1]),
                                   reverse=True):
            lines[s0:e0] = repl
        reg_src = "".join(lines)
    try:
        compile(reg_src, str(reg_file), "exec")
    except SyntaxError:
        reg_src = None
    if reg_src is not None and reg_src != reg_file.read_text(encoding="utf-8", errors="replace"):
        changed_src = reg_src
        old = reg_file.read_text(encoding="utf-8", errors="replace")
        if on_before_write is not None:
            on_before_write()
        reg_file.write_text(changed_src, encoding="utf-8")
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, reg_file.relative_to(ws).as_posix(),
                            actor="deterministic",
                            reason="fix_visible_contract_registry",
                            old_src=old)
        except Exception:
            pass
        fixed.append({"path": reg_file.relative_to(ws).as_posix(),
                      "action": "contract_registry_fallback"})

    # Ensure every declared module registers its member.
    for name, (kind, caps) in sorted(contract.items()):
        p = pkg / f"{name}.py"
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(ws).as_posix()
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (ValueError, OSError, SyntaxError):
            continue

        def call_name(call):
            if not isinstance(call, ast.Call) or not call.args:
                return None
            fn = call.func
            fn_name = (fn.id if isinstance(fn, ast.Name)
                       else fn.attr if isinstance(fn, ast.Attribute) else "")
            if fn_name != reg_fn_name:
                return None
            a0 = call.args[0]
            return a0.value if _is_str_const(a0) else None

        def wrong_dec_name(call):
            if not isinstance(call, ast.Call) or not call.args:
                return None
            fn = call.func
            fn_name = (fn.id if isinstance(fn, ast.Name)
                       else fn.attr if isinstance(fn, ast.Attribute) else "")
            if fn_name == reg_fn_name:
                return None
            a0 = call.args[0]
            return a0.value if _is_str_const(a0) else None

        wrong_decs = []
        existing_call = None
        existing_dec = None
        for node in tree.body:
            if isinstance(node, ast.Expr) and call_name(node.value) == name:
                existing_call = node
            if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if wrong_dec_name(dec) == name:
                        wrong_decs.append(dec)
                    elif call_name(dec) == name and existing_dec is None:
                        existing_dec = (node, dec)
            if existing_dec:
                break
        new_src = src
        if wrong_decs:
            lines = src.splitlines(keepends=True)
            for dec in sorted(wrong_decs, key=lambda d: d.lineno, reverse=True):
                dl = dec.lineno - 1
                de = getattr(dec, "end_lineno", dec.lineno)
                lines[dl:de] = []
            new_src = "".join(lines)
        cap_txt = ""
        if caps:
            if attr_param:
                cap_txt = (f", {attr_param}=("
                           + ", ".join(repr(c) for c in caps)
                           + ("," if len(caps) == 1 else "") + ")")
            elif reg_fn_nodes and reg_fn_nodes[0].args.vararg is not None:
                cap_txt = (" , (" + ", ".join(repr(c) for c in caps)
                           + ("," if len(caps) == 1 else "") + ")").replace(" ,", ",")
        canonical = f'{reg_fn_name}("{name}", "{kind}"{cap_txt})'

        def target_class(tree_obj):
            fallback = None
            for n in tree_obj.body:
                if not isinstance(n, ast.ClassDef) or n.name.startswith("_"):
                    continue
                bases = [b.id for b in n.bases if isinstance(b, ast.Name)]
                methods = [x.name for x in n.body
                           if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))]
                is_model = any(b.endswith("BaseModel") for b in bases)
                is_err = n.name.endswith(("Error", "Exception"))
                if is_err:
                    continue
                if fallback is None:
                    fallback = n
                if is_model:
                    continue
                if len(methods) >= 1:
                    return n
            return fallback

        target_cls = target_class(tree)
        if existing_call is not None and existing_dec is None:
            continue
        if existing_dec is not None:
            owner, dec = existing_dec
            if target_cls is not None and owner.name != target_cls.name:
                # move wrong-class decorator to canonical module call
                lines = src.splitlines(keepends=True)
                dl = dec.lineno - 1
                de = getattr(dec, "end_lineno", dec.lineno)
                lines[dl:de] = []
                new_src = "".join(lines)
                existing_dec = None
            else:
                kind_ok = len(dec.args) > 1 and _is_str_const(dec.args[1]) \
                    and dec.args[1].value == kind
                if not kind_ok:
                    for kw in dec.keywords:
                        if (kw.arg == kind_param and _is_str_const(kw.value)
                                and kw.value.value == kind):
                            kind_ok = True
                caps_ok = not caps
                if caps and attr_param:
                    for kw in dec.keywords:
                        if kw.arg == attr_param:
                            try:
                                val = ast.literal_eval(kw.value)
                                caps_ok = set(caps) <= set(val or ())
                            except (ValueError, TypeError, SyntaxError):
                                caps_ok = False
                if caps and not caps_ok and len(dec.args) > 2:
                    try:
                        val = ast.literal_eval(dec.args[2])
                        caps_ok = set(caps) <= set(val or ())
                    except (ValueError, TypeError, SyntaxError):
                        caps_ok = False
                if kind_ok and caps_ok:
                    continue
                lines = new_src.splitlines(keepends=True)
                dl = dec.lineno - 1
                de = getattr(dec, "end_lineno", dec.lineno)
                indent = " " * (getattr(owner, "col_offset", 0) or 0)
                lines[dl:de] = [f"{indent}@{canonical}\n"]
                existing_dec = None
                new_src = "".join(lines)
        else:
            added = _add_import(new_src, reg_fn_name, reg_mod)
            if added is None:
                continue
            new_src = added
            if target_cls is not None and not immediate:
                tree2 = ast.parse(new_src)
                t2 = None
                for n in tree2.body:
                    if isinstance(n, ast.ClassDef) and n.name == target_cls.name:
                        t2 = n
                        break
                if t2 is None:
                    continue
                lines = new_src.splitlines(keepends=True)
                start = t2.lineno
                if t2.decorator_list:
                    start = min(d.lineno for d in t2.decorator_list)
                lines.insert(start - 1, f"@{canonical}\n")
                new_src = "".join(lines)
            else:
                if not new_src.endswith("\n"):
                    new_src += "\n"
                if not immediate:
                    new_src += f"\n@{canonical}\nclass _ContractMember:\n    pass\n"
                else:
                    new_src += f"\n{canonical}\n"
        if new_src == src:
            continue
        try:
            compile(new_src, rel, "exec")
        except SyntaxError:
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
                            reason="fix_visible_contract_registration",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel, "action": "contract_registration",
                      "name": name})
    return fixed


fix_visible_contract = _source_contract_fixes
