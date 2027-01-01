"""Static exercised public export/clause coverage gate.
Builds the required public export/clause index from contract/invariants, resolves
calls in test ASTs (imports, aliases, classes, instances, attribute/getattr,
helper wrappers), and counts an export/clause only when a call is linked to an
assertion, raises check, or state observation.  Metadata covers/intent is a
claim, never proof; no implementation or runtime data is required.
"""
from __future__ import annotations
import ast
import re
from harness.design import contract_eval as ce
from . import exercised_raises as er
from . import invariant_contract as ic
MAX_EVIDENCE = 64
MAX_BLOCKING = 80
MAX_WARNINGS = 80
MAX_HELPER_DEPTH = 5
MAX_HELPER_SCANS = 96
_NON_CALLABLE_KINDS = frozenset({ "constant", "attribute", "property", "exception", "module", "data",
    "field", "value", "enum", "literal", "variable", "setting"})
_CLASS_KINDS = frozenset({"class", "protocol", "dataclass"})
_NEGATIVE_HELPER_RE = re.compile( r"(?:^|_)(?:raises?|raises_regex|assert_raises|assertRaises|"
    r"assertRaisesRegex|assertRaisesRegexp|expect_raises|expect_error|" r"expect_exception|should_raise|rejects?|must_fail|fails?)(?:_|$)|"
    r"\b(?:raises|assertRaises|assert_raises|expect_raises|expect_error|" r"expect_exception|should_raise)\b", re.I)
_RAISES_TEXT_RE = re.compile( r"\b(?:raises?|throwing|throws?|rejects?|rejected|invalid|otherwise\s+"
    r"(?:raises?|fails?|rejects?)|exception)\b", re.I)
_EXC_TOKEN_RE = re.compile( r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Exit|Interrupt))\b")
_SAFE_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError, KeyError, IndexError, AttributeError)
def _text(value: object) -> str: return str(value or "").strip()
def _as_list(value: object) -> list:
    if isinstance(value, list): return value
    if isinstance(value, tuple): return list(value)
    if isinstance(value, str): return [value] if value.strip() else []
    return []
def _clip(value: object, limit: int) -> str:
    text = " ".join(_text(value).split())
    return text if len(text) <= limit else text[:max(1, limit - 3)] + "..."
def _kind(entry: dict) -> str: return _text(entry.get("kind")).split(":", 1)[0].strip().lower() or "function"
def _is_public_symbol(symbol: str) -> bool:
    parts = [p for p in symbol.split(".") if p]
    return bool(parts) and all(not p.startswith("_") for p in parts)
def _is_callable_entry(entry: dict) -> bool:
    kind = _kind(entry)
    if kind in _NON_CALLABLE_KINDS: return False
    if kind in ("function", "method", "class", "protocol", "callable", "constructor", "coroutine", "staticmethod", "classmethod"): return True
    if _text(entry.get("signature")): return True
    return not ("value" in entry and not entry.get("behavior") and not entry.get("raises"))
def _is_class_record(record: dict) -> bool: return _text(record.get("kind")).lower() in _CLASS_KINDS
def _export_key(module: str, symbol: str) -> str: return f"{module}:{symbol}" if module else symbol
def _target_names(target: ast.AST | None) -> list[str]:
    if isinstance(target, ast.Name): return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts: out.extend(_target_names(elt))
        return out
    if isinstance(target, ast.Starred): return _target_names(target.value)
    return []
def _leaf_name(func: ast.AST | None) -> str:
    if isinstance(func, ast.Name): return func.id
    return func.attr if isinstance(func, ast.Attribute) else ""
def _pos(node: ast.AST) -> tuple[int, int]: return (int(getattr(node, "lineno", 0) or 0), int(getattr(node, "col_offset", 0) or 0))
def _unparse(node: ast.AST | None) -> str:
    if node is None: return ""
    try: return ast.unparse(node)
    except _SAFE_ERRORS: return ""
def _collect_invariants(invariants: object, invariant: object) -> list[dict]:
    invs: list[dict] = []
    if isinstance(invariants, (list, tuple)): invs.extend(x for x in invariants if isinstance(x, dict))
    if isinstance(invariants, dict) and invariants not in invs: invs.append(invariants)
    if isinstance(invariant, dict) and invariant not in invs: invs.append(invariant)
    return invs
def _clause_item_text(item: object) -> tuple[str, str]:
    if isinstance(item, dict):
        cid = _text(item.get("id") or item.get("clause_id") or item.get("chunk_id") or item.get("ref"))
        text = _text(item.get("text") or item.get("clause") or item.get("behavior") or item.get("description")
                     or item.get("requirement") or item.get("entry"))
        return cid, text
    return "", _text(item)
def _extract_exception_tokens(text: object) -> set[str]: return set(_EXC_TOKEN_RE.findall(_text(text)))
def _entry_raises_names(entry: dict) -> set[str]:
    try: return set(ce.declared_raises_names(entry.get("raises") or []))
    except (TypeError, ValueError, KeyError): return set()
def _clause_exceptions(text: str, kind: str, entry: dict | None) -> list[str]:
    names = _extract_exception_tokens(text)
    if entry is not None and not names and ( kind == "raises" or _RAISES_TEXT_RE.search(text)): names.update(_entry_raises_names(entry))
    return sorted(n for n in names if n)
def _mentioned_exports(text: str, exports: list[dict]) -> list[str]:
    low = _text(text)
    if not low: return []
    hits: list[str] = []
    for rec in exports:
        symbol = rec.get("symbol") or ""
        leaf = rec.get("leaf") or ""
        matched = bool(symbol and re.search( rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])", low))
        if not matched and leaf: matched = bool(re.search( rf"(?<![A-Za-z0-9_]){re.escape(leaf)}(?![A-Za-z0-9_])", low))
        if matched and rec["id"] not in hits: hits.append(rec["id"])
    return hits
def _cover_candidates(inv: dict) -> list[str]:
    out: list[str] = []
    for raw in _as_list(inv.get("covers")):
        value = _text(raw).split("(", 1)[0].strip()
        if value: out.append(value)
    target = _text(inv.get("target"))
    if target:
        out.append(target)
        if ":" in target:
            mod, sym = target.split(":", 1)
            if mod: out.append(mod)
            if sym: out.append(sym)
        elif target.endswith(".py"): out.append(target[:-3].replace("/", ".").replace("\\", "."))
    return out
def _map_invariant_owners(text: str, inv: dict, exports: list[dict]) -> list[str]:
    owners: list[str] = []
    by_id = {rec["id"]: rec for rec in exports}
    for raw in _cover_candidates(inv):
        token = raw.strip()
        if not token: continue
        for rec in exports:
            symbol = rec.get("symbol") or ""
            module = rec.get("module") or ""
            key = rec["id"]
            leaf = rec.get("leaf") or ""
            if (token == key or token == symbol or token == leaf or token == f"{module}:{symbol}"
                    or (":" in token and token.split(":", 1)[1] == symbol)):
                if key not in owners: owners.append(key)
        if ":" not in token:
            for rec in exports:
                if (rec.get("module") or "") == token and rec["id"] not in owners: owners.append(rec["id"])
    for key in _mentioned_exports(text, exports):
        if key in by_id and key not in owners: owners.append(key)
    if not owners and len(exports) == 1: owners = [exports[0]["id"]]
    return sorted(owners)
def _invariant_clauses(inv: dict) -> list[tuple[str, str]]:
    inv_id = _text(inv.get("id")) or "I1"
    out: list[tuple[str, str]] = []
    for idx, ob in enumerate(ic.statement_obligations(inv)):
        if _text(ob.get("kind")) != "clause": continue
        cid = _text(ob.get("id")) or f"{inv_id}:clause:{idx + 1}"
        text = _text(ob.get("text"))
        if text: out.append((cid, text))
    if out: return out
    explicit = inv.get("clauses")
    if isinstance(explicit, list):
        for idx, item in enumerate(explicit, 1):
            cid, text = _clause_item_text(item)
            if text: out.append((cid or f"{inv_id}:clause:{idx}", text))
    if out: return out
    statement = _text(inv.get("statement"))
    return [(f"{inv_id}:clause:1", statement)] if statement else []
def build_export_index(contract: object, invariants: object = None, invariant: object = None) -> dict:
    """Build the required public callable export and clause index."""
    contract = contract if isinstance(contract, dict) else {}
    raw_exports = [e for e in (contract.get("exports") or []) if isinstance(e, dict)]
    exports: list[dict] = []
    by_key: dict[str, dict] = {}
    def _add_export(entry: dict, *, module: str, symbol: str, kind: str, owner_class: str = "") -> None:
        if not module or not symbol or not _is_public_symbol(symbol): return
        if not _is_callable_entry(entry) and kind not in _CLASS_KINDS: return
        key = _export_key(module, symbol)
        if key in by_key: return
        rec = { "id": key, "module": module, "symbol": symbol, "leaf": symbol.rsplit(".", 1)[-1], "kind": kind, "class_owner": owner_class,
            "signature": _text(entry.get("signature")), "required": True, "public": True, "clauses": []}
        by_key[key] = rec
        exports.append(rec)
    for entry in raw_exports:
        module = _text(entry.get("module"))
        symbol = _text(entry.get("symbol") or entry.get("name"))
        kind = _kind(entry)
        if kind == "protocol" or not _is_callable_entry(entry): continue
        owner = symbol.rsplit(".", 1)[0] if "." in symbol else ""
        _add_export(entry, module=module, symbol=symbol, kind=kind, owner_class=owner)
        raw_methods = entry.get("methods")
        if kind in _CLASS_KINDS and isinstance(raw_methods, (list, tuple, dict)):
            items = (list(raw_methods.items()) if isinstance(raw_methods, dict) else [(None, m) for m in raw_methods])
            for name, spec in items:
                if isinstance(name, str):
                    mname = _text(name)
                    meta = spec if isinstance(spec, dict) else {}
                elif isinstance(spec, dict):
                    mname = _text(spec.get("name") or spec.get("symbol"))
                    meta = spec
                else:
                    mname = _text(spec)
                    meta = {}
                if not mname or not _is_public_symbol(mname): continue
                msymbol = (mname if mname.startswith(symbol + ".") else f"{symbol}.{mname}")
                method_entry = dict(meta)
                method_entry.setdefault("kind", "method")
                _add_export(method_entry, module=module, symbol=msymbol, kind="method", owner_class=symbol)
    exports.sort(key=lambda r: r["id"])
    clauses: list[dict] = []
    seen_clause_ids: dict[str, dict] = {}
    def _add_clause(cid: str, kind: str, text: str, owners: list[str], exceptions: list[str], *, source: str,
                    invariant_id: str = "") -> None:
        if not text: return
        base_id = cid or f"{source}:{owners[0] if owners else 'contract'}:{kind}:{len(clauses) + 1}"
        unique_id, suffix = base_id, 2
        while unique_id in seen_clause_ids:
            existing = seen_clause_ids[unique_id]
            if existing["text"] == text and existing["owners"] == owners: return
            unique_id = f"{base_id}__{suffix}"
            suffix += 1
        requires_raises = kind == "raises"
        rec = { "id": unique_id, "kind": kind, "rule": ("unexercised_raises" if kind == "raises" else "unexercised_clause"),
            "text": text, "owners": sorted(set(owners)), "export": owners[0] if len(owners) == 1 else "",
            "exceptions": sorted(set(exceptions)), "requires_raises": requires_raises, "source": source,
            "invariant": invariant_id, "required": True}
        seen_clause_ids[unique_id] = rec
        clauses.append(rec)
        for owner in rec["owners"]:
            if owner in by_key and unique_id not in by_key[owner]["clauses"]: by_key[owner]["clauses"].append(unique_id)
    for rec in exports:
        entry = next((e for e in raw_exports if _export_key( _text(e.get("module")), _text(e.get("symbol") or e.get("name")))
            == rec["id"]), None)
        if entry is None: continue
        for field in ("behavior", "raises"):
            kind = "raises" if field == "raises" else "behavior"
            for idx, raw in enumerate(_as_list(entry.get(field)), 1):
                cid, text = _clause_item_text(raw)
                if not text: continue
                owners = [rec["id"]]
                for other in _mentioned_exports(text, exports):
                    if other not in owners: owners.append(other)
                exceptions = _clause_exceptions(text, kind, entry)
                _add_clause(cid or f"contract:{rec['id']}:{field}:{idx}", kind, text, owners, exceptions, source="contract")
    for inv in _collect_invariants(invariants, invariant):
        inv_id = _text(inv.get("id")) or "I1"
        statement = _text(inv.get("statement"))
        for cid, text in _invariant_clauses(inv):
            owners = _map_invariant_owners(text, inv, exports)
            if not owners and statement and statement != text: owners = _map_invariant_owners( f"{text} {statement}", inv, exports)
            exceptions: set[str] = set(_extract_exception_tokens(text))
            for owner in owners:
                entry = next((e for e in raw_exports if _export_key( _text(e.get("module")),
                    _text(e.get("symbol") or e.get("name"))) == owner), None)
                if entry is not None:
                    exceptions.update(_entry_raises_names(entry))
            _add_clause(cid, "clause", text, owners, sorted(exceptions), source="invariant", invariant_id=inv_id)
    clauses.sort(key=lambda c: c["id"])
    for rec in exports: rec["clauses"] = sorted(set(rec["clauses"]))
    return { "exports": exports, "clauses": clauses, "stats": { "exports": len(exports), "clauses": len(clauses),
            "raises_clauses": sum(1 for c in clauses if c["kind"] == "raises"), "invariant_clauses": sum(1 for c in clauses
                                     if c["source"] == "invariant")}}
def _index_maps(index: dict) -> dict:
    exports = index.get("exports") or []
    return { "by_key": {rec["id"]: rec for rec in exports}, "by_mod_sym": {(rec["module"], rec["symbol"]): rec["id"] for rec in exports},
        "modules": {rec["module"] for rec in exports if rec.get("module")}}
def _new_env() -> dict:
    return { "names": {}, "modules": {}, "instances": {}, "call_aliases": {}, "params": {}, "ambiguous": {}, "dynamic_aliases": {},
        "unresolved_imports": {}, "star_modules": set(), "imported_modules": set()}
def _clone_env(env: dict) -> dict:
    return { "names": dict(env["names"]), "modules": dict(env["modules"]), "instances": dict(env["instances"]),
        "call_aliases": {k: dict(v) for k, v in env["call_aliases"].items()}, "params": dict(env["params"]),
        "ambiguous": dict(env["ambiguous"]), "dynamic_aliases": dict(env["dynamic_aliases"]),
        "unresolved_imports": dict(env["unresolved_imports"]), "star_modules": set(env["star_modules"]),
        "imported_modules": set(env["imported_modules"])}
def _is_contract_module(mod: str, maps: dict) -> bool: return mod in maps["modules"] or any( m.startswith(mod + ".") for m in maps["modules"])
def _apply_imports(nodes: list[ast.AST], env: dict, maps: dict) -> None:
    by_mod_sym = maps["by_mod_sym"]
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = _text(alias.name)
                if not mod: continue
                if _is_contract_module(mod, maps):
                    env["imported_modules"].add(mod)
                    local = alias.asname or mod
                    if alias.asname: env["modules"][local] = mod
                    elif "." in mod: env["imported_modules"].add(mod.split(".", 1)[0])
                    else: env["modules"][local] = mod
                elif any(m.startswith(mod + ".") for m in env["imported_modules"]): env["imported_modules"].add(mod)
        elif isinstance(node, ast.ImportFrom):
            mod = _text(node.module)
            if not mod: continue
            for alias in node.names:
                if alias.name == "*":
                    if _is_contract_module(mod, maps): env["star_modules"].add(mod)
                    continue
                local = alias.asname or alias.name
                hit = by_mod_sym.get((mod, alias.name))
                if hit is None:
                    candidates = [ key for (m, sym), key in by_mod_sym.items() if sym == alias.name and m.startswith(mod + ".")]
                    if len(candidates) == 1: hit = candidates[0]
                    elif len(candidates) > 1: env["ambiguous"][local] = sorted(candidates)
                if hit is not None:
                    env["names"][local] = hit
                    continue
                submod = f"{mod}.{alias.name}"
                if _is_contract_module(submod, maps):
                    env["modules"][local] = submod
                    continue
                if _is_contract_module(mod, maps): env["unresolved_imports"][local] = (mod, alias.name)
def _dotted(expr: ast.AST | None) -> str:
    if isinstance(expr, ast.Name): return expr.id
    if isinstance(expr, ast.Attribute):
        base = _dotted(expr.value)
        return f"{base}.{expr.attr}" if base else ""
    return ""
def _module_known(mod: str, maps: dict) -> bool: return mod in maps["modules"] or any( m.startswith(mod + ".") for m in maps["modules"])
def _resolve_module_expr(expr: ast.AST | None, env: dict, maps: dict) -> str | None:
    if isinstance(expr, ast.Name):
        if expr.id in env["modules"]:
            mod = env["modules"][expr.id]
            if _module_known(mod, maps): return mod
        if expr.id in env["imported_modules"] and _module_known( expr.id, maps): return expr.id
        return None
    if isinstance(expr, ast.Attribute):
        dotted = _dotted(expr)
        if not dotted: return None
        first, _, rest = dotted.partition(".")
        if first in env["modules"]:
            candidate = env["modules"][first] + (f".{rest}" if rest else "")
            if _module_known(candidate, maps): return candidate
        if _module_known(dotted, maps):
            for imp in set(env["imported_modules"]) | set( env["modules"].values()):
                if dotted == imp or dotted.startswith(imp + ".") \
                        or imp.startswith(dotted + "."):
                    return dotted
            if dotted.split(".", 1)[0] in env["imported_modules"]: return dotted
    return None
def _is_exception_name(token: str) -> bool:
    if not token: return False
    return token in ce.BUILTIN_EXCEPTIONS or bool( re.search(r"(?:Error|Exception|Warning|Exit|Interrupt)$", token))
def _looks_like_exception_token(token: str) -> bool: return _is_exception_name(token) or bool(token and token[0].isupper())
def _method_key(maps: dict, class_key: str, attr: str) -> str | None:
    rec = maps["by_key"].get(class_key)
    if not rec: return None
    return maps["by_mod_sym"].get( (rec.get("module"), f"{rec.get('symbol')}.{attr}"))
def _describe_object(expr: ast.AST | None, env: dict, maps: dict) -> dict:
    if expr is None: return {}
    mod = _resolve_module_expr(expr, env, maps)
    if mod: return {"kind": "module", "module": mod}
    if isinstance(expr, ast.Name):
        if expr.id in env["instances"]: return {"kind": "instance", "name": expr.id, "class_key": env["instances"][expr.id]}
        key = env["names"].get(expr.id) or env["params"].get(expr.id)
        if key and _is_class_record(maps["by_key"].get(key, {})): return {"kind": "class", "class_key": key}
        if key: return {"kind": "export", "key": key}
    if isinstance(expr, ast.Attribute):
        res = _resolve_export_expr(expr, env, maps)
        if res and res.get("key") and _is_class_record( maps["by_key"].get(res["key"], {})): return {"kind": "class", "class_key": res["key"]}
    if isinstance(expr, ast.Call):
        res = _resolve_callee_expr(expr.func, env, maps)
        if res and res.get("key") and _is_class_record( maps["by_key"].get(res["key"], {})): return {"kind": "class", "class_key": res["key"]}
    return {}
def _resolve_export_expr(expr: ast.AST | None, env: dict, maps: dict) -> dict | None:
    if expr is None: return None
    if isinstance(expr, ast.Name):
        if expr.id in env["params"]: return {"key": env["params"][expr.id]}
        if expr.id in env["call_aliases"]: return dict(env["call_aliases"][expr.id])
        if expr.id in env["names"]: return {"key": env["names"][expr.id]}
        if expr.id in env["ambiguous"]: return {"unresolved": { "reason": "ambiguous_import", "candidates": env["ambiguous"][expr.id]}}
        if expr.id in env["dynamic_aliases"]: return {"unresolved": dict(env["dynamic_aliases"][expr.id])}
        if expr.id in env["unresolved_imports"]:
            mod, name = env["unresolved_imports"][expr.id]
            return {"unresolved": { "reason": "unknown_import", "detail": f"{mod}:{name}"}}
        if env["star_modules"]:
            candidates = [maps["by_mod_sym"].get((mod, expr.id)) for mod in sorted(env["star_modules"])
                          if maps["by_mod_sym"].get((mod, expr.id))]
            if len(candidates) == 1: return {"key": candidates[0]}
            if len(candidates) > 1: return {"unresolved": { "reason": "ambiguous_star_import", "candidates": sorted(candidates)}}
        return None
    if isinstance(expr, ast.Attribute):
        dotted = _dotted(expr)
        if dotted and "." in dotted:
            parts = dotted.split(".")
            candidates: list[str] = []
            if parts[0] in env["modules"]: candidates.append(env["modules"][parts[0]] + "." + ".".join(parts[1:]))
            candidates.append(dotted)
            mods = sorted(maps["modules"], key=len, reverse=True)
            for full in candidates:
                for mod in mods:
                    if not full.startswith(mod + "."): continue
                    key = maps["by_mod_sym"].get( (mod, full[len(mod) + 1:]))
                    if key: return {"key": key}
        if isinstance(expr.value, ast.Name):
            base_name = expr.value.id
            if base_name in env["instances"]:
                key = _method_key(maps, env["instances"][base_name], expr.attr)
                if key: return {"key": key, "instance": base_name}
                if not expr.attr.startswith("_"): return {"unresolved": { "reason": "unknown_method", "detail": f"{base_name}.{expr.attr}"}}
            base_key = (env["names"].get(base_name) or env["params"].get(base_name))
            if base_key and _is_class_record( maps["by_key"].get(base_key, {})):
                key = _method_key(maps, base_key, expr.attr)
                if key: return {"key": key}
                if not expr.attr.startswith("_"): return {"unresolved": { "reason": "unknown_method", "detail": f"{base_name}.{expr.attr}"}}
        if isinstance(expr.value, ast.Call):
            obj = _describe_object(expr.value, env, maps)
            if obj.get("kind") == "class":
                key = _method_key(maps, obj["class_key"], expr.attr)
                if key: return {"key": key}
        return None
    return None
def _extract_exc_node(node: ast.AST | None) -> tuple[set[str], bool]: return er.extract_exception_names(node)
def _looks_like_exception_node(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Name): return _looks_like_exception_token(node.id)
    if isinstance(node, ast.Attribute): return _looks_like_exception_token(node.attr)
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts: return all(_looks_like_exception_node(e) for e in node.elts)
    return False
def _is_negative_helper_call(call: ast.Call | None) -> bool:
    if not isinstance(call, ast.Call): return False
    leaf = _leaf_name(call.func)
    return bool(leaf and _NEGATIVE_HELPER_RE.search(leaf))
def _extract_expected_exceptions(call: ast.Call) -> dict:
    names: set[str] = set()
    dynamic = False
    leaf = _leaf_name(call.func)
    kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
    explicit: list[ast.AST] = []
    for key in ("expected_exception", "expected", "exc", "exception", "exception_type", "error"):
        if key in kw_map: explicit.append(kw_map[key])
    strict_first = leaf in ( "raises", "raises_regex", "assertRaises", "assertRaisesRegex",
        "assertRaisesRegexp", "assert_raises", "assertRaisesRegex")
    if strict_first and call.args: explicit.append(call.args[0])
    if strict_first and not explicit: dynamic = True
    if not explicit and not strict_first: explicit.extend(a for a in call.args if _looks_like_exception_node(a))
    for node in explicit:
        sub_names, sub_dyn = _extract_exc_node(node)
        names.update(sub_names)
        dynamic = dynamic or sub_dyn
    if explicit and not strict_first and not names: dynamic = True
    return {"names": names, "dynamic": dynamic}
def _resolve_getattr(call: ast.Call, env: dict, maps: dict) -> dict | None:
    if _leaf_name(call.func) != "getattr" or len(call.args) < 2: return None
    base = _describe_object(call.args[0], env, maps)
    if not base: return None
    attr_node = call.args[1]
    attr = (attr_node.value if isinstance(attr_node, ast.Constant) and isinstance(attr_node.value, str) else None)
    if attr is None: return {"unresolved": {"reason": "dynamic_getattr", "detail": _unparse(call)[:160]}}
    if attr.startswith("_"): return None
    if base.get("kind") == "module":
        key = maps["by_mod_sym"].get((base["module"], attr))
        if key: return {"key": key}
        if _is_contract_module(base["module"], maps): return {"unresolved": { "reason": "unknown_export", "detail": f"{base['module']}:{attr}"}}
        return None
    if base.get("kind") == "instance":
        key = _method_key(maps, base["class_key"], attr)
        if key: return {"key": key, "instance": base["name"]}
        return {"unresolved": { "reason": "unknown_method", "detail": f"{base['name']}.{attr}"}}
    if base.get("kind") == "class":
        key = _method_key(maps, base["class_key"], attr)
        if key: return {"key": key}
        return {"unresolved": {"reason": "unknown_method", "detail": f"class.{attr}"}}
    if base.get("kind") == "export": return {"unresolved": {"reason": "dynamic_getattr", "detail": _unparse(call)[:160]}}
    return None
def _resolve_callee_expr(expr: ast.AST | None, env: dict, maps: dict) -> dict | None:
    if expr is None: return None
    if isinstance(expr, (ast.Name, ast.Attribute)): return _resolve_export_expr(expr, env, maps)
    if isinstance(expr, ast.Call) and _leaf_name(expr.func) == "getattr": return _resolve_getattr(expr, env, maps)
    return None
def _clear_binding(env: dict, name: str) -> None:
    for key in ("names", "modules", "instances", "call_aliases", "params", "ambiguous", "dynamic_aliases", "unresolved_imports"): env[key].pop(name, None)
def _resolve_alias_value(value: ast.AST | None, env: dict, maps: dict) -> tuple[str, object]:
    if value is None: return "", None
    if isinstance(value, ast.Name):
        if value.id in env["instances"]: return "instance", env["instances"][value.id]
        res = _resolve_export_expr(value, env, maps)
    elif isinstance(value, ast.Attribute): res = _resolve_export_expr(value, env, maps)
    elif isinstance(value, ast.Call):
        if _leaf_name(value.func) == "getattr": res = _resolve_getattr(value, env, maps)
        else:
            res = _resolve_callee_expr(value.func, env, maps)
            if res and res.get("key") and _is_class_record( maps["by_key"].get(res["key"], {})): return "instance", res["key"]
            if res and res.get("unresolved"): return "dynamic", dict(res["unresolved"])
            return "", None
    else: return "", None
    if res and res.get("key"):
        if res.get("instance"): return "bound", dict(res)
        rec = maps["by_key"].get(res["key"], {})
        if _is_class_record(rec): return "class", res["key"]
        return "name", res["key"]
    if res and res.get("unresolved"): return "dynamic", dict(res["unresolved"])
    return "", None
def _apply_assignments(env: dict, nodes: list[ast.AST], maps: dict) -> None:
    ordered = sorted((n for n in nodes if isinstance(n, (ast.Assign, ast.AnnAssign))), key=_pos)
    for node in ordered:
        if isinstance(node, ast.Assign):
            targets = [t for t in node.targets if isinstance(t, ast.Name)]
            value = node.value
        else:
            targets = ([node.target] if isinstance(node.target, ast.Name) else [])
            value = node.value
        if not targets or value is None: continue
        mod = _resolve_module_expr(value, env, maps)
        kind_alias, payload = _resolve_alias_value(value, env, maps)
        for target in targets:
            name = target.id
            _clear_binding(env, name)
            if mod: env["modules"][name] = mod
            elif kind_alias in ("name", "class"): env["names"][name] = payload  # type: ignore[assignment]
            elif kind_alias == "instance": env["instances"][name] = payload  # type: ignore[assignment]
            elif kind_alias == "bound": env["call_aliases"][name] = dict(payload)  # type: ignore[arg-type]
            elif kind_alias == "dynamic": env["dynamic_aliases"][name] = dict(payload)  # type: ignore[arg-type]
def _iter_own_nodes(fn: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack = list(getattr(fn, "body", []) or [])
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): continue
        stack.extend(ast.iter_child_nodes(node))
    out.sort(key=lambda n: (_pos(n), type(n).__name__))
    return out
def _collect_scope(fn: ast.AST, base_env: dict, maps: dict) -> dict:
    env = _clone_env(base_env)
    own = _iter_own_nodes(fn)
    imports = [n for n in own if isinstance(n, (ast.Import, ast.ImportFrom))]
    _apply_imports(imports, env, maps)
    _apply_assignments(env, own, maps)
    return env
def _parents(tree: ast.AST) -> dict:
    out: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent): out[child] = parent
    return out
def _references_name(node: ast.AST | None, name: str) -> bool:
    if node is None or not name: return False
    return any(isinstance(sub, ast.Name) and sub.id == name and isinstance(sub.ctx, ast.Load) for sub in ast.walk(node))
def _references_any(node: ast.AST | None, names: set[str]) -> bool:
    if node is None or not names: return False
    return any(isinstance(sub, ast.Name) and sub.id in names and isinstance(sub.ctx, ast.Load) for sub in ast.walk(node))
def _make_fscope(fn: ast.AST, own: list[ast.AST], raise_helpers: dict | None = None) -> dict:
    asserts = sorted((n for n in own if isinstance(n, ast.Assert)), key=_pos)
    return {"fn": fn, "parent": _parents(fn), "own": own, "asserts": asserts, "raise_helpers": raise_helpers or {}}
def _enclosing_assignment(call_node: ast.AST, fscope: dict) -> ast.AST | None:
    parent, fn = fscope["parent"], fscope["fn"]
    cur: ast.AST = call_node
    while cur in parent:
        par = parent[cur]
        if par is fn: break
        if isinstance(par, (ast.Assign, ast.AnnAssign)) \
                and getattr(par, "value", None) is cur:
            return par
        if isinstance(par, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): break
        cur = par
    return None
def _assign_targets(assign_node: ast.AST) -> list[str]:
    if isinstance(assign_node, ast.Assign):
        out: list[str] = []
        for target in assign_node.targets: out.extend(_target_names(target))
        return out
    if isinstance(assign_node, ast.AnnAssign): return _target_names(assign_node.target)
    return []
def _tainted_assert_after(assign_node: ast.AST, targets: list[str], fscope: dict) -> bool:
    if not targets: return False
    assign_pos, tainted = _pos(assign_node), set(targets)
    events = sorted((n for n in fscope["own"] if isinstance( n, (ast.Assign, ast.AnnAssign, ast.Assert))), key=_pos)
    for event in events:
        if _pos(event) <= assign_pos: continue
        if isinstance(event, ast.Assert):
            if _references_any(event.test, tainted): return True
        elif isinstance(event, ast.Assign):
            if _references_any(event.value, tainted): tainted.update(_assign_targets(event))
        elif isinstance(event, ast.AnnAssign) and event.value is not None:
            if _references_any(event.value, tainted): tainted.update(_assign_targets(event))
    return False
def _observer_assert_after(call_node: ast.AST, instance_name: str, fscope: dict) -> bool:
    if not instance_name: return False
    call_pos = _pos(call_node)
    return any(_pos(assertion) > call_pos and _references_name(assertion.test, instance_name) for assertion in fscope["asserts"])
def _link_info(call_node: ast.AST, fscope: dict, inherited: dict | None = None, receiver_instance: str = "") -> dict:
    out = {"linked": False, "reasons": [], "raises": False, "raises_names": set(), "raises_dynamic": False, "uncertain": []}
    if inherited:
        if inherited.get("linked"):
            out["linked"] = True
            for reason in inherited.get("reasons") or ["caller_link"]:
                if reason not in out["reasons"]: out["reasons"].append(reason)
        if inherited.get("raises"):
            out["raises"] = True
            out["raises_names"].update(inherited.get("raises_names") or [])
            out["raises_dynamic"] = bool(inherited.get("raises_dynamic"))
        out["uncertain"].extend(inherited.get("uncertain") or [])
    parent, fn = fscope["parent"], fscope["fn"]
    cur: ast.AST = call_node
    while cur in parent:
        par = parent[cur]
        if par is fn: break
        if isinstance(par, ast.Assert):
            if cur is par.test:
                out["linked"] = True
                if "assert" not in out["reasons"]: out["reasons"].append("assert")
        elif isinstance(par, ast.With):
            for item in par.items:
                context = item.context_expr
                if isinstance(context, ast.Call) and _is_negative_helper_call( context):
                    out["linked"] = True
                    if "raises" not in out["reasons"]: out["reasons"].append("raises")
                    out["raises"] = True
                    expected = _extract_expected_exceptions(context)
                    out["raises_names"].update(expected["names"])
                    out["raises_dynamic"] |= expected["dynamic"]
                    if expected["dynamic"]: out["uncertain"].append("dynamic_raises_expectation")
        elif isinstance(par, ast.Try):
            if any(cur is stmt for stmt in par.body) and par.handlers:
                out["linked"] = True
                if "raises" not in out["reasons"]: out["reasons"].append("raises")
                out["raises"] = True
                for handler in par.handlers:
                    if handler.type is None: continue
                    names, dyn = _extract_exc_node(handler.type)
                    out["raises_names"].update(names)
                    out["raises_dynamic"] |= dyn
        elif isinstance(par, ast.Call):
            capture = er.call_capture(par, cur, fscope.get("raise_helpers"))
            if capture is not None or _is_negative_helper_call(par):
                out["linked"] = True
                if "raises" not in out["reasons"]: out["reasons"].append("raises")
                out["raises"] = True
                expected = capture if capture is not None else _extract_expected_exceptions(par)
                out["raises_names"].update(expected.get("exceptions") if capture is not None else expected["names"])
                out["raises_dynamic"] |= bool(expected.get("dynamic"))
                if expected.get("dynamic"): out["uncertain"].append("dynamic_raises_expectation")
        elif isinstance(par, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): break
        cur = par
    enclosing = _enclosing_assignment(call_node, fscope)
    if enclosing is not None and _tainted_assert_after( enclosing, _assign_targets(enclosing), fscope):
        out["linked"] = True
        if "assigned_assert" not in out["reasons"]: out["reasons"].append("assigned_assert")
    if receiver_instance and _observer_assert_after( call_node, receiver_instance, fscope):
        out["linked"] = True
        if "observer_assert" not in out["reasons"]: out["reasons"].append("observer_assert")
    return out
def _test_functions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    out: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test_"):
            out.append(node)
        elif isinstance(node, ast.ClassDef):
            bases = [_leaf_name(b) for b in node.bases]
            if node.name.startswith("Test") or any( b.endswith("TestCase") for b in bases):
                out.extend(m for m in node.body if isinstance( m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test_"))
    return out
def _helper_functions(tree: ast.Module, test_ids: set[int]) -> dict[str, dict]:
    helpers: dict[str, dict] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and id(node) not in test_ids and node.name not in helpers:
            helpers[node.name] = {"node": node, "is_method": False}
    return helpers
def _helper_call_target(func: ast.AST, env: dict, maps: dict, helpers: dict[str, dict]) -> dict | None:
    if isinstance(func, ast.Name):
        name = func.id
        if name in helpers and not any(name in env[bucket] for bucket in ( "names", "params", "instances", "modules", "ambiguous",
                "dynamic_aliases", "unresolved_imports", "call_aliases")):
            return helpers[name]
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) \
            and func.value.id in ("self", "cls"):
        entry = helpers.get(func.attr)
        if entry: return {"node": entry["node"], "is_method": True}
    return None
def _helper_param_names(helper: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool) -> list[str]:
    args = helper.args
    names = [a.arg for a in list(getattr(args, "posonlyargs", [])) + list(args.args)]
    if is_method and names: names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]
def _bind_helper_param(arg: ast.AST, pname: str, caller_env: dict, target: dict, maps: dict) -> None:
    if isinstance(arg, ast.Starred): return
    if isinstance(arg, ast.Call) and _leaf_name(arg.func) != "getattr":
        kind_alias, payload = _resolve_alias_value(arg, caller_env, maps)
        if kind_alias == "instance": target["instances"][pname] = payload  # type: ignore[assignment]
        elif kind_alias == "dynamic": target["dynamic_aliases"][pname] = dict(payload)  # type: ignore[arg-type]
        return
    res = _resolve_callee_expr(arg, caller_env, maps)
    if res and res.get("key"):
        rec = maps["by_key"].get(res["key"], {})
        if res.get("instance"): target["call_aliases"][pname] = dict(res)
        elif _is_class_record(rec): target["names"][pname] = res["key"]
        else: target["params"][pname] = res["key"]
        return
    if res and res.get("unresolved"):
        target["dynamic_aliases"][pname] = dict(res["unresolved"])
        return
    if isinstance(arg, ast.Name) and arg.id in caller_env["instances"]:
        target["instances"][pname] = caller_env["instances"][arg.id]
        return
    mod = _resolve_module_expr(arg, caller_env, maps)
    if mod:
        target["modules"][pname] = mod
        return
    kind_alias, payload = _resolve_alias_value(arg, caller_env, maps)
    if kind_alias == "bound": target["call_aliases"][pname] = dict(payload)  # type: ignore[arg-type]
    elif kind_alias == "instance": target["instances"][pname] = payload  # type: ignore[assignment]
    elif kind_alias in ("class", "name"): target["names"][pname] = payload  # type: ignore[assignment]
    elif kind_alias == "dynamic": target["dynamic_aliases"][pname] = dict(payload)  # type: ignore[arg-type]
def _bind_helper(helper: ast.AST, call: ast.Call, caller_env: dict, maps: dict, *, is_method: bool) -> dict:
    if not isinstance(helper, (ast.FunctionDef, ast.AsyncFunctionDef)): return _clone_env(caller_env)
    env = _clone_env(caller_env)
    params = _helper_param_names(helper, is_method)
    for param in params: _clear_binding(env, param)
    for idx, arg in enumerate(call.args):
        if idx < len(params): _bind_helper_param(arg, params[idx], caller_env, env, maps)
    for kw in call.keywords:
        if kw.arg and kw.arg in params: _bind_helper_param(kw.value, kw.arg, caller_env, env, maps)
    return env
def _add_evidence(store: dict, key: str, test_name: str, node: ast.AST, link: dict, resolution: dict | None = None) -> None:
    bucket = store.setdefault(key, [])
    if len(bucket) >= MAX_EVIDENCE: return
    res = resolution or {}
    bucket.append({ "test": test_name, "line": int(getattr(node, "lineno", 0) or 0), "col": int(getattr(node, "col_offset", 0) or 0),
        "expression": _clip(_unparse(node), 160), "linked": bool(link.get("linked")), "reasons": sorted(set(link.get("reasons") or [])),
        "raises": bool(link.get("raises")), "raises_names": sorted(set(link.get("raises_names") or [])),
        "raises_dynamic": bool(link.get("raises_dynamic")), "uncertain": sorted(set(link.get("uncertain") or [])),
        "instance": _text(res.get("instance"))})
def _warn_unresolved(warnings: list[dict], test_name: str, node: ast.AST, reason: str, detail: str = "") -> None:
    expr = _clip(_unparse(node), 160)
    warnings.append({ "test": test_name, "rule": "unresolved_export_call",
        "severity": "warning", "line": int(getattr(node, "lineno", 0) or 0), "expression": expr, "reason": reason,
        "message": (f"unresolved/ambiguous public export call {expr!r} " f"({reason}{': ' + detail if detail else ''})")})
def _record_unresolved(warnings: list[dict], test_name: str, node: ast.AST, res: dict | None) -> None:
    unresolved = res.get("unresolved") if isinstance(res, dict) else None
    if isinstance(unresolved, dict):
        _warn_unresolved(warnings, test_name, node, _text(unresolved.get("reason")) or "ambiguous", _text(unresolved.get("detail")))
def _collect_evidence(tests: list, index: dict) -> tuple[dict, list[dict]]:
    maps = _index_maps(index)
    evidence: dict[str, list[dict]] = {}
    warnings: list[dict] = []
    for test in tests or []:
        if not isinstance(test, dict): continue
        test_name = _text(test.get("name")) or "test"
        try: tree = ast.parse(str(test.get("code") or ""))
        except SyntaxError as exc:
            warnings.append({ "test": test_name, "rule": "unparsable_test_code", "severity": "warning",
                "message": ("test code could not be parsed for coverage: " + (_text(exc.msg) or "invalid syntax"))})
            continue
        test_fns = _test_functions(tree)
        helpers = _helper_functions(tree, {id(fn) for fn in test_fns})
        raise_helpers = er.analyze_raise_helpers(helpers)
        module_env = _new_env()
        top_nodes = [n for n in tree.body if isinstance( n, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign))]
        _apply_imports([n for n in top_nodes if isinstance(n, (ast.Import, ast.ImportFrom))], module_env, maps)
        _apply_assignments(module_env, top_nodes, maps)
        scan_budget = {"used": 0}
        def _scan_helper_call(call: ast.Call, caller_env: dict, fscope: dict, inherited: dict | None,
                              helper_entry: dict, active: tuple[int, ...]) -> None:
            helper = helper_entry["node"]
            if id(helper) in active or len(active) >= MAX_HELPER_DEPTH \
                    or scan_budget["used"] >= MAX_HELPER_SCANS:
                return
            scan_budget["used"] += 1
            helper_link = _link_info(call, fscope, inherited)
            for arg in call.args:
                if isinstance(arg, ast.Name) \
                        and arg.id in caller_env["instances"] \
                        and _observer_assert_after(call, arg.id, fscope):
                    helper_link["linked"] = True
                    if "observer_assert" not in helper_link["reasons"]: helper_link["reasons"].append("observer_assert")
            for target_name, capture in er.named_helper_argument_captures(call, raise_helpers, helpers):
                target_entry = helpers.get(target_name)
                target_node = target_entry.get("node") if target_entry else None
                if target_node is None or id(target_node) in active or id(target_node) == id(helper): continue
                link = {"linked": bool(helper_link.get("linked")), "reasons": list(helper_link.get("reasons") or []), "raises": True,
                    "raises_names": set(capture.get("exceptions") or ()), "raises_dynamic": bool(capture.get("dynamic")), "uncertain": list(helper_link.get("uncertain") or [])}
                if "raises" not in link["reasons"]: link["reasons"].append("raises")
                if capture.get("dynamic"): link["uncertain"].append("dynamic_raises_expectation")
                _scan_function(target_node, caller_env, test_name, link, active + (id(target_node),))
            child_env = _bind_helper( helper, call, caller_env, maps, is_method=bool(helper_entry.get("is_method")))
            _scan_function(helper, child_env, test_name, helper_link, active + (id(helper),))
        def _scan_function(fn: ast.AST, base_env: dict, test_name: str, inherited: dict | None, active: tuple[int, ...]) -> None:
            env = _collect_scope(fn, base_env, maps)
            own = _iter_own_nodes(fn)
            fscope = _make_fscope(fn, own, raise_helpers)
            for node in own:
                if not isinstance(node, ast.Call): continue
                if _leaf_name(node.func) == "getattr":
                    _record_unresolved( warnings, test_name, node, _resolve_getattr(node, env, maps))
                    continue
                res = _resolve_callee_expr(node.func, env, maps)
                if res and (res.get("key") or res.get("unresolved")):
                    _record_unresolved(warnings, test_name, node, res)
                    if res.get("key"):
                        link = _link_info( node, fscope, inherited, receiver_instance=_text(res.get("instance")))
                        _add_evidence(evidence, res["key"], test_name, node, link, res)
                        if "dynamic_raises_expectation" in link.get( "uncertain", []):
                            _warn_unresolved( warnings, test_name, node, "dynamic_raises_expectation", "raises expectation is not static")
                    continue
                helper_entry = _helper_call_target( node.func, env, maps, helpers)
                if helper_entry is not None:
                    _scan_helper_call(node, env, fscope, inherited, helper_entry, active)
                    continue
                if not _is_negative_helper_call(node): continue
                expected = _extract_expected_exceptions(node)
                for arg in list(node.args) + [ kw.value for kw in node.keywords]:
                    if isinstance(arg, ast.Lambda): continue
                    if isinstance(arg, ast.Call) and _leaf_name( arg.func) != "getattr": continue
                    ares = _resolve_callee_expr(arg, env, maps)
                    _record_unresolved(warnings, test_name, arg, ares)
                    if not (ares and ares.get("key")): continue
                    link = { "linked": True, "reasons": ["raises"], "raises": True, "raises_names": set(expected["names"]),
                        "raises_dynamic": bool(expected["dynamic"]), "uncertain": (["dynamic_raises_expectation"]
                                      if expected["dynamic"] else [])}
                    if inherited and inherited.get("linked"): link["linked"] = True
                    if inherited and inherited.get("raises"): link["raises_names"].update( inherited.get("raises_names") or [])
                    _add_evidence(evidence, ares["key"], test_name, arg, link, ares)
                    if expected["dynamic"]: _warn_unresolved( warnings, test_name, arg, "dynamic_raises_expectation", "raises expectation is not static")
        for fn in test_fns: _scan_function(fn, module_env, test_name, None, ())
    for key in list(evidence):
        deduped: dict[tuple, dict] = {}
        for rec in evidence[key]:
            sig = (rec["test"], rec["line"], rec["col"], rec["linked"], rec["raises"], tuple(rec["raises_names"]))
            if sig not in deduped: deduped[sig] = rec
        evidence[key] = sorted( deduped.values(), key=lambda r: ( r["test"], r["line"], r["col"], not r["linked"],
                not r["raises"], r["expression"]))[:MAX_EVIDENCE]
    return evidence, warnings
def _metadata_parts(test: dict) -> tuple[list[str], str]:
    raw_covers = test.get("covers")
    if isinstance(raw_covers, str): covers = [raw_covers]
    elif isinstance(raw_covers, (list, tuple)): covers = [str(x) for x in raw_covers if str(x or "").strip()]
    else: covers = []
    return covers, str(test.get("intent") or "")
def _metadata_claims_clause(test: dict, clause_id: str) -> bool:
    if not clause_id: return False
    covers, intent = _metadata_parts(test)
    return any(clause_id == c or clause_id in c for c in covers) \
        or clause_id in intent
def _metadata_claims_export(test: dict, rec: dict, clause_ids: list[str]) -> bool:
    tokens = [t for t in (rec["id"], rec.get("symbol"), rec.get("leaf")) if t]
    covers, intent = _metadata_parts(test)
    for cover in covers:
        base = cover.split("(", 1)[0].strip()
        if base in tokens or any(base == cid for cid in clause_ids): return True
        if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}" rf"(?![A-Za-z0-9_])", cover) for tok in tokens): return True
        if any(cid and cid in cover for cid in clause_ids): return True
    if intent:
        if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}" rf"(?![A-Za-z0-9_])", intent) for tok in tokens): return True
        if any(cid and cid in intent for cid in clause_ids): return True
    return False
def _finalize(items: list[dict], cap: int) -> list[dict]:
    def _key(item: dict) -> tuple:
        return (str(item.get("rule") or ""), str(item.get("export") or item.get("clause_id") or ""),
                str(item.get("test") or ""), int(item.get("line") or 0), str(item.get("message") or ""))
    out: list[dict] = []
    seen: set[tuple] = set()
    for item in sorted(items, key=_key):
        sig = (item.get("test"), item.get("rule"), item.get("message"), item.get("export"), item.get("clause_id"), item.get("line"),
               item.get("reason"))
        if sig in seen: continue
        seen.add(sig)
        out.append(item)
        if len(out) >= cap: break
    return out
def _clause_evidence_ok(clause: dict, evidence_by_key: dict) -> tuple[bool, list[str], list[dict]]:
    missing: list[str] = []
    used: list[dict] = []
    exceptions = set(clause.get("exceptions") or [])
    for owner in clause.get("owners") or []:
        records = [r for r in evidence_by_key.get(owner, []) if r["linked"]]
        satisfied = False
        for rec in records:
            if clause.get("requires_raises"):
                if not rec["raises"]: continue
                if exceptions and not (rec.get("raises_dynamic") or er.exceptions_satisfy(rec["raises_names"], exceptions)): continue
            satisfied = True
            used.append(rec)
            break
        if not satisfied: missing.append(owner)
    return bool(used), missing, used
def exercised_coverage_problems(tests: list[dict], contract: object = None, invariants: object = None, invariant: object = None,
                                features: dict[str, bool] | None = None) -> dict:
    """Validate static exercised public export/clause coverage."""
    feats = features if isinstance(features, dict) else {}
    if feats.get("exercised_coverage") is False:
        return {"ok": True, "blocking": [], "warnings": [], "stats": {"enabled": False, "exports": 0, "clauses": 0},
                "exports": [], "clauses": []}
    index = build_export_index(contract, invariants=invariants, invariant=invariant)
    export_records = index.get("exports") or []
    clause_records = index.get("clauses") or []
    test_list = [t for t in (tests or []) if isinstance(t, dict)]
    if not export_records and not clause_records:
        return {"ok": True, "blocking": [], "warnings": [], "stats": {"enabled": True, "exports": 0, "clauses": 0, "tests": len(test_list)},
                "exports": [], "clauses": []}
    evidence, scan_warnings = _collect_evidence(test_list, index)
    tests_by_name = {_text(t.get("name")) or "test": t for t in test_list}
    blocking: list[dict] = []
    warnings: list[dict] = list(scan_warnings)
    export_results: list[dict] = []
    for rec in export_records:
        rec_evidence = evidence.get(rec["id"], [])
        linked = [r for r in rec_evidence if r["linked"]]
        unlinked = [r for r in rec_evidence if not r["linked"]]
        linked_tests = sorted({r["test"] for r in linked})
        unlinked_tests = sorted({r["test"] for r in unlinked} - set(linked_tests))
        exercised = bool(linked)
        out = dict(rec)
        out.update({ "exercised": exercised, "linked_tests": linked_tests,
            "unlinked_tests": unlinked_tests, "call_count": len(rec_evidence), "linked_call_count": len(linked), "evidence": rec_evidence})
        export_results.append(out)
        if not exercised:
            message = (f"required public export {rec['id']} has no call " f"linked to an assertion, raises check, or state " f"observation")
            if unlinked_tests: message += ("; called without linked assertion in test(s): " + ", ".join(unlinked_tests))
            blocking.append({ "test": "", "rule": "unexercised_export", "severity": "coverage", "hard_blocking": True,
                "message": message, "export": rec["id"], "symbol": rec.get("symbol") or "", "kind": rec.get("kind") or "function"})
            if unlinked_tests:
                warnings.append({ "test": unlinked_tests[0], "rule": "unlinked_export_call", "severity": "warning", "export": rec["id"],
                    "message": (f"public export {rec['id']} is called in " f"test(s) {', '.join(unlinked_tests)} but "
                                f"not linked to an assertion, raises check, " f"or state observation")})
        else:
            clause_ids = list(rec.get("clauses") or [])
            if not any(_metadata_claims_export(tests_by_name.get(t, {}), rec, clause_ids) for t in linked_tests):
                warnings.append({ "test": linked_tests[0], "rule": "clause_metadata_gap", "severity": "warning", "export": rec["id"],
                    "message": (f"export {rec['id']} is exercised by code in " f"test {linked_tests[0]} but covers/intent "
                                f"metadata does not cite it; annotate the " f"existing test metadata rather than " f"duplicating a test")})
    clause_results: list[dict] = []
    for clause in clause_records:
        if not clause.get("owners"):
            warnings.append({ "test": "", "rule": "clause_metadata_gap", "severity": "warning", "clause_id": clause["id"],
                "message": (f"clause {clause['id']} has no owning public " f"export; annotate invariant target/covers or "
                            f"contract symbol")})
            out = dict(clause)
            out.update({"exercised": False, "missing_owners": [], "evidence_tests": []})
            clause_results.append(out)
            continue
        ok, missing, used = _clause_evidence_ok(clause, evidence)
        evidence_tests = sorted({r["test"] for r in used})
        out = dict(clause)
        out.update({"exercised": ok, "missing_owners": missing, "evidence_tests": evidence_tests})
        clause_results.append(out)
        if not ok:
            rule = ("unexercised_raises" if clause.get("kind") == "raises" else "unexercised_clause")
            detail = (f"clause {clause['id']} ({clause.get('kind')}) for " f"{', '.join(clause.get('owners') or [])} has no linked "
                      f"call satisfying its requirement")
            if clause.get("requires_raises"):
                exc = clause.get("exceptions") or []
                detail += ("; requires a raises context" + (f" expecting {', '.join(exc)}" if exc else ""))
            if missing: detail += ("; missing linked evidence for: " + ", ".join(missing))
            blocking.append({ "test": "", "rule": rule, "severity": "coverage", "hard_blocking": True, "message": detail,
                "clause_id": clause["id"], "clause_kind": clause.get("kind"), "owners": list(clause.get("owners") or []),
                "export": clause.get("export") or "", "symbol": clause.get("export") or "",
                "exception_names": list(clause.get("exceptions") or []), "missing_owners": missing})
        elif evidence_tests and not any(_metadata_claims_clause( tests_by_name.get(t, {}), clause["id"]) for t in evidence_tests):
            warnings.append({ "test": evidence_tests[0], "rule": "clause_metadata_gap", "severity": "warning", "clause_id": clause["id"],
                "export": clause.get("export") or "", "message": (f"clause {clause['id']} is exercised by code in "
                            f"test {evidence_tests[0]} but covers/intent " f"metadata does not cite the clause; annotate the "
                            f"existing test metadata rather than duplicating " f"a test")})
    blocking = _finalize(blocking, MAX_BLOCKING)
    warnings = _finalize(warnings, MAX_WARNINGS)
    exercised_exports = sum(1 for rec in export_results if rec["exercised"])
    exercised_clauses = sum(1 for rec in clause_results if rec["exercised"])
    stats = { "enabled": True, "tests": len(test_list), "exports": len(export_results), "exports_exercised": exercised_exports,
        "exports_missing": len(export_results) - exercised_exports, "clauses": len(clause_results), "clauses_exercised": exercised_clauses,
        "clauses_missing": len(clause_results) - exercised_clauses, "raises_clauses": sum(1 for c in clause_results
                              if c.get("kind") == "raises"), "raises_exercised": sum(1 for c in clause_results if c.get("kind") == "raises"
                                and c.get("exercised")), "unlinked_calls": sum(len([r for r in recs if not r["linked"]])
                              for recs in evidence.values()), "unresolved_calls": sum(1 for w in warnings
                                if w.get("rule") == "unresolved_export_call"), "runtime_merged": False}
    return { "ok": not blocking, "blocking": blocking, "warnings": warnings,
        "stats": stats, "exports": export_results, "clauses": clause_results}
def render_exercised_coverage_card(index_or_contract: object, *, max_chars: int = 2200) -> str:
    """Render a compact required export/clause card for prompt grounding."""
    if isinstance(index_or_contract, dict) and "exports" in index_or_contract \
            and "clauses" in index_or_contract \
            and "stats" in index_or_contract:
        index = index_or_contract
    else: index = build_export_index(index_or_contract)
    exports = [e for e in (index.get("exports") or []) if isinstance(e, dict)]
    clauses = [c for c in (index.get("clauses") or []) if isinstance(c, dict)]
    if not exports and not clauses: return ""
    lines = [ "REQUIRED PUBLIC EXPORTS AND CLAUSES (each must be called in test "
        "code and linked to an assertion, raises check, or state observation; " "covers/intent metadata alone is not proof):"]
    entries: list[tuple[str, str, bool]] = []
    for rec in sorted(exports, key=lambda r: str(r.get("id") or "")):
        eid = _text(rec.get("id"))
        if eid: entries.append((eid, f"- export {eid} " f"({_text(rec.get('kind')) or 'callable'})", True))
    for clause in sorted(clauses, key=lambda c: str(c.get("id") or "")):
        cid = _text(clause.get("id"))
        if not cid: continue
        owners = ",".join(clause.get("owners") or [])
        kind = _text(clause.get("kind")) or "clause"
        req = (" REQUIRES RAISES CONTEXT" if clause.get("requires_raises") else "")
        line = (f"- {kind} {cid} [owners: {owners or '-'}]{req} " f"{_clip(clause.get('text'), 160)}")
        entries.append((cid, line, True))
    return "\n".join(ic.render_prioritized_obligation_lines( lines, entries, max_chars=max(400, int(max_chars)),
        manifest_label="REQUIRED PUBLIC EXPORT/CLAUSE IDS")) + "\n"
def merge_runtime_coverage(result: dict, per_test_lines: object = None, export_spans: object = None,
                           baseline_failing: object = None) -> dict:
    """Attach diagnostic runtime coverage; static gate remains authoritative."""
    if not isinstance(result, dict): return result
    lines_map = {_text(n): sorted({int(x) for x in v if isinstance(x, int) and not isinstance(x, bool)})
                 for n, v in (per_test_lines.items() if isinstance(per_test_lines, dict) else [])
                 if isinstance(v, (list, tuple, set, frozenset))}
    spans = {_text(k): (int(v[0]), int(v[1])) for k, v in (export_spans.items() if isinstance(export_spans, dict) else [])
             if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)}
    failing = {_text(x) for x in baseline_failing if _text(x)} if isinstance(baseline_failing, (list, tuple, set, frozenset)) else set()
    executed = {}
    if isinstance(result.get("exports"), list):
        for rec in result["exports"]:
            if not isinstance(rec, dict): continue
            key, span = _text(rec.get("id")), spans.get(_text(rec.get("id")))
            if not key or span is None: continue
            tests = sorted(n for n, ls in lines_map.items() if n not in failing and any(span[0] <= ln <= span[1] for ln in ls))
            rec["runtime_executed_tests"] = executed[key] = tests
    if isinstance(result.get("stats"), dict):
        result["stats"]["runtime_merged"] = True
        result["stats"]["runtime_export_hits"] = len(executed)
    result["runtime_coverage"] = {"diagnostic_only": True, "static_gate_authoritative": True,
                                  "baseline_failing_excluded": sorted(failing), "executed_by_export": executed}
    return result
