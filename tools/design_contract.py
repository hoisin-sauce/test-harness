"""Contract + invariant co-design validation and standard answer lookup store.

The planning agent designs a public API contract and its invariants together
before generating tests or code.  This module holds the deterministic half of
that loop:

* normalisation of a lenient model-authored ``api_contract`` document;
* signature parsing for parameter order/defaults/keyword-only markers;
* completeness checks in both directions (invariant -> contract and
  contract -> invariant/tests/requirements);
* structured question generation for unresolved contract gaps;
* the standard answers lookup file used by the test environment
  (``<task_dir>/answers.json`` and ``<workspace>/tests/answers.json``), with a
  question->answer ``lookup`` map alongside the normal clarifications list.

No model calls happen here and no held-out gold source/tests are read.
"""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

STANDARD_ANSWERS_FILENAME = "answers.json"
STANDARD_ANSWERS_RELPATH = "tests/answers.json"
STANDARD_ANSWERS_SCHEMA = "harness-clarifications-v1"

CONTRACT_KINDS = (
    "function", "method", "class", "constant", "exception", "protocol",
    "property", "attribute", "module",
)
CALLABLE_KINDS = ("function", "method", "class", "protocol", "property")

_KIND_ALIASES = {
    "func": "function", "callable": "function", "constructor": "class",
    "interface": "protocol", "error": "exception", "const": "constant",
    "value": "constant", "attr": "attribute", "field": "attribute",
}

BUILTIN_EXCEPTIONS = frozenset({
    "Exception", "BaseException", "ValueError", "TypeError", "KeyError",
    "IndexError", "AttributeError", "RuntimeError", "OSError", "IOError",
    "EOFError", "StopIteration", "NotImplementedError", "AssertionError",
    "LookupError", "ZeroDivisionError", "OverflowError", "ArithmeticError",
    "TimeoutError", "ConnectionError", "PermissionError", "FileNotFoundError",
    "ImportError", "ModuleNotFoundError", "NameError", "UnboundLocalError",
    "UnicodeError", "UnicodeDecodeError", "UnicodeEncodeError", "Warning",
    "UserWarning", "DeprecationWarning", "RecursionError", "MemoryError",
})

_COMMON_WORDS = frozenset({
    "None", "True", "False", "self", "cls", "int", "str", "bool", "float",
    "list", "dict", "set", "tuple", "object", "type", "bytes", "callable",
    "len", "range", "min", "max", "sum", "any", "all", "open", "print",
})


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _kind(value: object) -> str:
    k = str(value or "").strip().lower().replace("_", "-")
    k = _KIND_ALIASES.get(k, k)
    return k


def _str_list(value: object) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value
                if isinstance(x, (str, int, float)) and str(x).strip()]
    return []


def _normalise_parameters(value: object) -> dict[str, str]:
    if isinstance(value, dict):
        out: dict[str, str] = {}
        for k, v in value.items():
            if isinstance(v, dict):
                detail = (v.get("purpose") or v.get("description")
                          or v.get("why") or v.get("behavior") or "")
                out[str(k)] = str(detail).strip()
            elif v is True:
                out[str(k)] = "required parameter"
            elif v is None:
                out[str(k)] = ""
            else:
                out[str(k)] = str(v).strip() if isinstance(v, str) else str(v)
        return out
    if isinstance(value, (list, tuple)):
        out = {}
        for item in value:
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("param") or "").strip()
                if not name:
                    continue
                out[name] = str(item.get("purpose") or item.get("description")
                                or item.get("why") or "").strip()
            elif isinstance(item, str) and item.strip():
                out[item.strip()] = ""
        return out
    return {}


def _normalise_behavior(value: object) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value
                if isinstance(x, (str, int, float)) and str(x).strip()]
    return []


def _normalise_refs(value: object) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value
                if isinstance(x, (str, int, float)) and str(x).strip()]
    return []


def _normalise_constant_value(value: object) -> object:
    """Normalise JSON encodings of Python sets into sorted literal lists.

    JSON has no set type, so models often encode a constant set such as
    ``{429, 500}`` as an object whose keys are the members and whose values are
    ``null``/``true`` placeholders.  Compare/represent that as a sorted list of
    its converted members.
    """
    if (isinstance(value, dict) and value
            and all(v is None or v is True or v == "" for v in value.values())
            or (isinstance(value, dict) and value
                and all(re.fullmatch(r"-?\d+(?:\.\d+)?", str(k).strip())
                        for k in value.keys()))):
        items: list = []
        for k in value.keys():
            s = str(k).strip()
            if re.fullmatch(r"-?\d+", s):
                items.append(int(s))
            else:
                try:
                    num = float(s)
                except ValueError:
                    items.append(s)
                else:
                    items.append(num)
        try:
            return sorted(items)
        except TypeError:
            return items
    return value


def normalize_contract(raw: object) -> dict:
    """Return a canonical ``api_contract`` dict from lenient model output."""
    if isinstance(raw, list):
        raw = {"exports": list(raw)}
    if not isinstance(raw, dict):
        return {"exports": [], "testability": [], "open_questions": [],
                "assumptions": []}
    default_module = str(raw.get("module") or raw.get("package") or "").strip()
    raw_exports = raw.get("exports")
    if not isinstance(raw_exports, list):
        raw_exports = raw.get("api") if isinstance(raw.get("api"), list) else []
    items: list = [x for x in raw_exports if isinstance(x, dict)]
    for top_key, default_kind in (
            ("constants", "constant"), ("exceptions", "exception"),
            ("protocols", "protocol")):
        group = raw.get(top_key)
        if isinstance(group, list):
            for x in group:
                if not isinstance(x, dict):
                    continue
                item = dict(x)
                item.setdefault("kind", default_kind)
                if not item.get("symbol") and item.get("name"):
                    item["symbol"] = item["name"]
                if not item.get("module") and default_module:
                    item["module"] = default_module
                items.append(item)
    exports: list[dict] = []
    for raw_item in items:
        e = dict(raw_item)
        module = str(e.get("module") or e.get("package") or default_module or "").strip()
        symbol = str(e.get("symbol") or e.get("qualname") or e.get("name") or "").strip()
        kind = _kind(e.get("kind") or e.get("type"))
        if kind not in CONTRACT_KINDS and kind:
            kind = kind
        signature = e.get("signature")
        if signature is None:
            signature = e.get("sig")
        params_raw = None
        for key in ("parameters", "params", "args"):
            if key in e:
                params_raw = e.get(key)
                break
        returns = None
        for key in ("returns", "return", "return_type", "returns_type",
                    "returns_description"):
            if e.get(key) is not None:
                returns = e.get(key)
                break
        if isinstance(returns, list):
            returns = "; ".join(_str_list(returns))
        raises_raw = e.get("raises")
        if isinstance(raises_raw, str):
            raises = _str_list(raises_raw)
        elif isinstance(raises_raw, list):
            raises = _str_list(raises_raw)
        else:
            raises = None
        behavior_raw = None
        for key in ("behavior", "behaviour", "semantics", "contract",
                    "purpose", "doc", "description"):
            if e.get(key) is not None:
                behavior_raw = e.get(key)
                break
        refs_raw = None
        for key in ("contract_refs", "requirements", "requirement_refs",
                    "req_refs", "satisfies", "requirement"):
            if e.get(key) is not None:
                refs_raw = e.get(key)
                break
        testability = e.get("testability")
        if testability is None:
            testability = e.get("injection")
        out_entry = {
            "module": module,
            "symbol": symbol,
            "kind": kind,
            "signature": str(signature).strip() if isinstance(signature, str) else "",
            "parameters": _normalise_parameters(params_raw),
            "returns": str(returns).strip() if isinstance(returns, str) else (
                "" if returns is None else str(returns)),
            "raises": raises if raises is not None else None,
            "behavior": _normalise_behavior(behavior_raw),
            "contract_refs": _normalise_refs(refs_raw),
        }
        if testability is not None:
            out_entry["testability"] = (
                _str_list(testability) if isinstance(testability, (list, tuple))
                else str(testability).strip())
        for key in ("value", "bases", "when", "methods", "attributes",
                    "out_of_scope", "defaults", "keyword_only"):
            if key in e:
                val = e[key]
                if key == "value":
                    val = _normalise_constant_value(val)
                out_entry[key] = val
        exports.append(out_entry)
    out = {
        "exports": exports,
        "testability": (_str_list(raw.get("testability")
                                  or raw.get("testability_rules")
                                  or raw.get("injection"))
                        if not isinstance(raw.get("testability"), str)
                        else ([raw["testability"].strip()]
                              if raw["testability"].strip() else [])),
        "open_questions": raw.get("open_questions")
                           if isinstance(raw.get("open_questions"), list)
                           else (raw.get("questions")
                                 if isinstance(raw.get("questions"), list) else []),
        "assumptions": _str_list(raw.get("assumptions")),
    }
    for key in ("version", "notes"):
        if key in raw:
            out[key] = raw[key]
    return out


def _extract_paren(text: str) -> str:
    if not text.startswith("("):
        raise ValueError("signature has no parameter list")
    depth = 0
    quote = ""
    escaped = False
    for i, ch in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = ""
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[:i + 1]
    raise ValueError("unbalanced parameter list")


def signature_info(signature: object) -> dict:
    """Parse an API signature into ordered params/defaults/keyword-only markers.

    Accepts ``name(a, b=1, *, c=None)``, ``def name(...) -> T``,
    ``async def``, ``Class(a, b=2)`` and ``class Class(...)`` forms.
    Raises ``ValueError`` on an unusable signature.
    """
    text = str(signature or "").strip()
    if not text:
        raise ValueError("signature is empty")
    if text.startswith("class "):
        m = re.match(r"^class\s+([A-Za-z_][A-Za-z0-9_.]*)\s*(.*)$", text, re.S)
        if not m:
            raise ValueError("invalid class signature")
        rest = m.group(2).strip()
        if not rest or rest.startswith(":"):
            args = "()"
        elif rest.startswith("("):
            args = _extract_paren(rest)
        else:
            raise ValueError("class signature needs a parameter list")
        code = f"def _f{args}: pass"
    elif text.startswith(("def ", "async def ")):
        code = text if re.search(r":\s*(?:\.\.\.|pass)?\s*$", text) else text + ": pass"
    else:
        if text.startswith("("):
            code = f"def _f{text}: pass"
        else:
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*(\(.*)$", text, re.S)
            if not m:
                raise ValueError("invalid signature")
            code = f"def _f{_extract_paren(m.group(2))}: pass"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"invalid signature syntax: {exc.msg}") from exc
    node = tree.body[0] if tree.body else None
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("signature does not parse to a callable")
    args = node.args
    positional = list(getattr(args, "posonlyargs", [])) + list(args.args)
    defaults = list(args.defaults)
    default_by_name: dict[str, str] = {}
    first_default = len(positional) - len(defaults)
    for idx, a in enumerate(positional):
        if idx >= first_default:
            try:
                default_by_name[a.arg] = ast.unparse(defaults[idx - first_default])
            except Exception:
                default_by_name[a.arg] = "?"
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        if d is not None:
            try:
                default_by_name[a.arg] = ast.unparse(d)
            except Exception:
                default_by_name[a.arg] = "?"
    posonly_names = {a.arg for a in getattr(args, "posonlyargs", [])}
    params: list[dict] = []
    skip_self = positional and positional[0].arg in ("self", "cls")
    for idx, a in enumerate(positional):
        if skip_self and idx == 0:
            continue
        params.append({
            "name": a.arg,
            "kind": "positional-only" if a.arg in posonly_names else "positional",
            "default": default_by_name.get(a.arg),
        })
    for a in args.kwonlyargs:
        params.append({"name": a.arg, "kind": "keyword-only",
                       "default": default_by_name.get(a.arg)})
    if args.vararg is not None:
        params.append({"name": args.vararg.arg, "kind": "varargs", "default": None})
    if args.kwarg is not None:
        params.append({"name": args.kwarg.arg, "kind": "kwargs", "default": None})
    return {
        "signature": text,
        "params": params,
        "defaults": default_by_name,
        "keyword_only": [p["name"] for p in params if p["kind"] == "keyword-only"],
        "required": [p["name"] for p in params
                     if p["default"] is None and p["kind"] in
                     ("positional", "positional-only", "keyword-only")],
        "has_varargs": args.vararg is not None,
        "has_kwargs": args.kwarg is not None,
    }


def _contract_symbol_map(contract: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for e in contract.get("exports") or []:
        if not isinstance(e, dict):
            continue
        sym = str(e.get("symbol") or "").strip()
        mod = str(e.get("module") or "").strip()
        if not sym:
            continue
        out.setdefault(sym, e)
        if mod:
            out.setdefault(f"{mod}:{sym}", e)
            out.setdefault(f"{mod}.{sym}", e)
    return out


def _match_export(ref: str, contract: dict) -> dict | None:
    ref = str(ref or "").strip()
    if not ref:
        return None
    smap = _contract_symbol_map(contract)
    if ref in smap:
        return smap[ref]
    if ":" in ref:
        mod, sym = (x.strip() for x in ref.split(":", 1))
        for e in contract.get("exports") or []:
            if str(e.get("module") or "") == mod and str(e.get("symbol") or "") == sym:
                return e
    # Match a unique symbol/method suffix (e.g. Class.method vs method).
    hits = [e for e in contract.get("exports") or []
            if isinstance(e, dict)
            and (str(e.get("symbol") or "") == ref
                 or str(e.get("symbol") or "").endswith("." + ref)
                 or ref.endswith("." + str(e.get("symbol") or "")))]
    return hits[0] if len(hits) == 1 else None


def invariant_entries(invariants: object) -> list[dict]:
    out: list[dict] = []
    if not isinstance(invariants, list):
        return out
    for i, inv in enumerate(invariants):
        if isinstance(inv, str):
            stmt = inv.strip()
            if not stmt:
                continue
            out.append({"id": f"I{i + 1}", "statement": stmt,
                        "contract_refs": [], "covers": [], "oracle": "relation"})
        elif isinstance(inv, dict):
            stmt = str(inv.get("statement") or inv.get("text")
                       or inv.get("description") or "").strip()
            if not stmt:
                continue
            refs = _normalise_refs(
                inv.get("contract_refs") if inv.get("contract_refs") is not None
                else (inv.get("covers") if inv.get("covers") is not None
                      else inv.get("refs")))
            out.append({
                "id": str(inv.get("id") or f"I{i + 1}"),
                "statement": stmt,
                "contract_refs": refs,
                "covers": _normalise_refs(inv.get("covers")),
                "target": str(inv.get("target") or "").strip(),
                "oracle": str(inv.get("oracle") or "relation"),
            })
    return out


def _derived_refs(statement: str, contract: dict) -> list[str]:
    refs: list[str] = []
    for e in contract.get("exports") or []:
        sym = str(e.get("symbol") or "").strip()
        if not sym:
            continue
        mod = str(e.get("module") or "").strip()
        patterns = [re.escape(sym)]
        tail = sym.rsplit(".", 1)[-1]
        if tail and tail != sym:
            patterns.append(re.escape(tail))
        if mod:
            patterns.append(re.escape(f"{mod}:{sym}"))
        for pat in patterns:
            if re.search(r"(?<![A-Za-z0-9_])" + pat + r"(?![A-Za-z0-9_])",
                         statement):
                if sym not in refs:
                    refs.append(sym)
                break
    return refs


def _api_like_tokens(statement: str) -> list[str]:
    """Extract code-like API references from an invariant statement."""
    tokens: list[str] = []
    dotted = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b",
                        statement)
    tokens.extend(dotted)
    calls = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", statement)
    tokens.extend(c for c in calls if "_" in c or c.endswith(("Error", "Exception")))
    allcaps = re.findall(r"\b([A-Z][A-Z0-9]*_[A-Z0-9_]+)\b", statement)
    tokens.extend(allcaps)
    camel = re.findall(r"\b([A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+)\b",
                       statement)
    tokens.extend(camel)
    out: list[str] = []
    for t in tokens:
        if t not in out:
            out.append(t)
    return out


def _module_problem(module: str, targets: dict[str, set[str]],
                    required_mods: set[str]) -> str:
    if not module:
        return "export has no module"
    if not all(part.isidentifier() for part in module.split(".")):
        return f"module '{module}' is not a dotted module name"
    known_pkgs = {m.split(".", 1)[0] for m in list(targets) + list(required_mods)
                  if m}
    if known_pkgs and module.split(".", 1)[0] not in known_pkgs:
        known = ", ".join(sorted(known_pkgs))
        return f"module '{module}' is not in {known}"
    if module not in targets and module not in required_mods:
        return f"module '{module}' does not exist"
    return ""


def _test_target_matches(sym_ref: str, target_sym: str) -> bool:
    return (sym_ref == target_sym
            or sym_ref.startswith(target_sym + ".")
            or target_sym.startswith(sym_ref + "."))


def contract_check(api_contract: object, invariants: object, task: dict,
                   ws: Path, *, requirements: list | None = None,
                   tests: list | None = None,
                   targets: dict[str, set[str]] | None = None,
                   required_mods: set[str] | None = None) -> list[dict]:
    """Validate the paired contract+invariant set; return failure items."""
    if targets is None or required_mods is None:
        try:
            import design as _design
            default_targets, default_mods = _design.collect_symbols(ws, task)
        except Exception:
            default_targets, default_mods = {}, set()
        targets = default_targets if targets is None else targets
        required_mods = default_mods if required_mods is None else required_mods
    contract = normalize_contract(api_contract)
    fails: list[dict] = []

    def fail(rule: str, item: str, evidence: str) -> None:
        rec = {"id": rule, "item": str(item), "ok": False, "evidence": evidence}
        if rec not in fails:
            fails.append(rec)

    exports = contract.get("exports") or []
    req_ids = [str(r.get("id")) for r in (requirements or [])
               if isinstance(r, dict) and r.get("id") is not None]
    req_set = set(req_ids)
    if not exports:
        fail("contract_schema", "api_contract",
             "api_contract must define a non-empty exports list")

    seen_symbols: set[str] = set()
    export_exception_names: set[str] = set()
    contract_symbols = _contract_symbol_map(contract)
    parsed_signatures: dict[int, dict] = {}
    for idx, e in enumerate(exports):
        if not isinstance(e, dict):
            fail("contract_schema", f"exports[{idx}]", "export is not an object")
            continue
        module = str(e.get("module") or "").strip()
        symbol = str(e.get("symbol") or "").strip()
        kind = _kind(e.get("kind"))
        label = symbol or f"exports[{idx}]"
        if not module:
            fail("contract_schema", label, "export has no module")
        if not symbol:
            fail("contract_schema", label, "export has no symbol")
        elif not all(part.isidentifier() for part in symbol.split(".")):
            fail("contract_symbol", symbol, f"symbol '{symbol}' is invalid")
        if kind not in CONTRACT_KINDS:
            fail("contract_schema", label,
                 f"kind '{e.get('kind')}' must be one of {list(CONTRACT_KINDS)}")
        mod_problem = _module_problem(module, targets, required_mods)
        if mod_problem:
            fail("contract_module", label, mod_problem)
        key = f"{module}:{symbol}"
        if symbol and key in seen_symbols:
            fail("contract_symbol", label, f"duplicate contract export {key}")
        seen_symbols.add(key)
        if kind == "exception":
            export_exception_names.add(symbol)
            export_exception_names.add(symbol.rsplit(".", 1)[-1])

        sig = e.get("signature")
        if kind in CALLABLE_KINDS or (kind in CONTRACT_KINDS and sig):
            if not _nonempty_str(sig):
                if kind in CALLABLE_KINDS:
                    fail("contract_signature", label,
                         "callable export needs a signature with parameter names, "
                         "defaults and keyword-only markers")
            else:
                try:
                    parsed_signatures[idx] = signature_info(sig)
                except ValueError as exc:
                    fail("contract_signature", label,
                         f"signature '{sig}' is invalid: {exc}")
        info = parsed_signatures.get(idx)
        if kind in CALLABLE_KINDS and info is not None:
            params = e.get("parameters")
            if not isinstance(params, dict):
                fail("contract_params", label,
                     "callable export needs a parameters mapping with a purpose per parameter")
                params = {}
            sig_names = [p["name"] for p in info["params"]
                         if p["kind"] not in ("varargs", "kwargs")]
            for pname in sig_names:
                if pname not in params:
                    fail("contract_params", label,
                         f"parameter '{pname}' in signature has no purpose")
                elif not _nonempty_str(params.get(pname)):
                    fail("contract_params", label,
                         f"parameter '{pname}' has an empty purpose")
            for pname in params:
                if pname not in sig_names and pname not in (
                        info["params"][-1]["name"] if info["params"] else "",):
                    fail("contract_params", label,
                         f"parameters names unknown parameter '{pname}'")
            # Defaults/keyword-only markers are already encoded in the
            # signature; reject keyword-only-style names missing from 'signature'
            # via the signature parser above.  Explicit default map, if given,
            # must agree with the parsed signature.
            explicit_defaults = e.get("defaults")
            if isinstance(explicit_defaults, dict):
                for pname, dval in explicit_defaults.items():
                    if pname not in info["defaults"]:
                        fail("contract_signature", label,
                             f"default for '{pname}' is not present in the signature")
                    elif str(dval).strip() not in (
                            info["defaults"][pname],
                            info["defaults"][pname].strip("'\"")):
                        fail("contract_signature", label,
                             f"default for '{pname}' does not match the signature")
            if not _nonempty_str(e.get("returns")):
                fail("contract_returns", label, "callable export has no return contract")
            raises = e.get("raises")
            if not isinstance(raises, list):
                fail("contract_raises", label,
                     "callable export needs a raises list (may be empty)")
                raises = []
            for r in raises:
                rn = str(r or "").strip().split(":", 1)[0].strip()
                rn = rn.rsplit(".", 1)[-1]
                if not rn:
                    fail("contract_raises", label, "raises entry is empty")
                elif rn not in BUILTIN_EXCEPTIONS \
                        and rn not in export_exception_names \
                        and not _match_export(rn, contract):
                    fail("contract_raises", label,
                         f"raises unknown exception '{r}' (declare it as a "
                         "contract exception or use a built-in exception)")

        behavior = e.get("behavior") or []
        if not isinstance(behavior, list) or not behavior \
                or not all(_nonempty_str(x) for x in behavior):
            fail("contract_behavior", label,
                 "export needs at least one non-empty observable behavior statement")
        if kind == "constant" and "value" not in e:
            fail("contract_behavior", label,
                 "constant export needs an explicit value")
        if kind == "exception":
            when = e.get("when") or behavior
            if not _nonempty_str(when) and not behavior:
                fail("contract_behavior", label,
                     "exception export needs a when/behavior statement")
        if kind == "protocol":
            if not e.get("methods") and info is None:
                fail("contract_signature", label,
                     "protocol export needs methods or a callable signature")

        refs = e.get("contract_refs")
        if requirements is not None:
            if not isinstance(refs, list) or not refs:
                fail("contract_requirements", label,
                     "export has no contract_refs linking it to a requirement")
            else:
                for ref in refs:
                    if req_set and str(ref) not in req_set:
                        fail("contract_requirements", label,
                             f"unknown requirement reference '{ref}'")
    if requirements is not None:
        for rid in req_ids:
            if not any(isinstance(e, dict) and rid in (e.get("contract_refs") or [])
                       for e in exports):
                fail("contract_requirements", rid,
                     f"requirement {rid} is not represented in api_contract")

    # Global testability rules.
    testability = contract.get("testability") or []
    testability_text = (" ".join(testability) if isinstance(testability, list)
                        else str(testability or "")).strip()
    if not testability_text:
        fail("contract_testability", "testability",
             "api_contract needs explicit testability rules")
    else:
        blob = " ".join(
            " ".join(_normalise_behavior(e.get("behavior"))) + " " +
            str(e.get("returns") or "") + " " + str(e.get("testability") or "")
            for e in exports if isinstance(e, dict)).lower()
        risky = ("http://", "https://", "socket", "requests.", "httpx.",
                 "urllib.", "time.sleep(", "sleep(", "datetime.now(",
                 "clock(", "open(", "network call", "network request",
                 "performs network", "writes to disk", "reads from disk")
        injection = ("inject", "fake", "stub", "protocol", "mock",
                     "monkeypatch", "no real", "offline", "callback",
                     "callable", "supplied", "passed in", "no client",
                     "no network", "no external")
        if any(k in blob for k in risky) and not any(k in testability_text.lower()
                                                      for k in injection):
            fail("contract_testability", "testability",
                 "external I/O/time behavior needs an injection/testability rule "
                 "(protocol, fake, clock, sleep, offline)")

    # Invariants <-> contract cross-audit.
    inv_entries = invariant_entries(invariants)
    if not inv_entries:
        fail("plan_invariants", "invariants",
             "invariants must be a non-empty list of strings or statements")
    inv_ref_entries: list[tuple[dict, list[str]]] = []
    for inv in inv_entries:
        iid = str(inv.get("id") or "I")
        statement = str(inv.get("statement") or "")
        refs = list(inv.get("contract_refs") or [])
        if not refs:
            refs = _derived_refs(statement, contract)
        if not refs:
            fail("invariant_contract_refs", iid,
                 "invariant does not reference any symbol from api_contract")
        resolved: list[str] = []
        for ref in refs:
            if _match_export(ref, contract) is None:
                fail("invariant_contract_unknown", iid,
                     f"invariant references '{ref}' which is not in api_contract")
            else:
                resolved.append(ref)
        inv_ref_entries.append((inv, resolved))
        # Additional code-like tokens in the statement must also be contract
        # names or allowed Python built-ins/exceptions.
        for token in _api_like_tokens(statement):
            base = token.split(".", 1)[0]
            if token in _COMMON_WORDS or base in _COMMON_WORDS:
                continue
            if token in BUILTIN_EXCEPTIONS or base in BUILTIN_EXCEPTIONS:
                continue
            if _match_export(token, contract) is not None:
                continue
            # Any API-like token in the statement must be a declared contract
            # export or an allowed Python built-in/common name.
            fail("invariant_contract_unknown", iid,
                 f"invariant names '{token}' which is not in api_contract")

    # Every invariant must be observable through at least one designed test.
    if tests is not None:
        target_syms: list[str] = []
        for t in tests:
            if not isinstance(t, dict):
                continue
            target = str(t.get("target") or "").strip()
            if ":" in target:
                target_syms.append(target.split(":", 1)[1].strip())
        for inv, refs in inv_ref_entries:
            if not refs:
                continue
            if not any(any(_test_target_matches(r, ts) for ts in target_syms)
                       for r in refs):
                fail("invariant_tested", str(inv.get("id") or "I"),
                     "no designed white/black test targets an API referenced by "
                     f"this invariant ({', '.join(refs)})")

    # Test targets must exist in the contract.
    if tests is not None:
        for t in tests:
            if not isinstance(t, dict):
                continue
            target = str(t.get("target") or "").strip()
            tid = str(t.get("id") or "test")
            if ":" not in target:
                continue
            mod, sym = (x.strip() for x in target.split(":", 1))
            matched = any(
                str(e.get("module") or "").strip() == mod
                and str(e.get("symbol") or "").strip() == sym
                for e in exports if isinstance(e, dict))
            if not matched:
                fail("contract_test_target", tid,
                     f"test target {mod}:{sym} is not defined in api_contract")

    # Flag contract exports not referenced by any invariant, test, exception
    # raise, or other export behavior.
    used_symbols: set[str] = set()
    inv_text = " ".join(str(inv.get("statement") or "")
                        for inv in inv_entries)
    if tests is not None:
        for t in tests:
            if isinstance(t, dict) and ":" in str(t.get("target") or ""):
                used_symbols.add(str(t["target"]).split(":", 1)[1].strip())
    for _, refs in inv_ref_entries:
        used_symbols.update(refs)
    for e in exports:
        if not isinstance(e, dict):
            continue
        sym = str(e.get("symbol") or "")
        for r in e.get("raises") or []:
            used_symbols.add(str(r).split(":", 1)[0].strip().rsplit(".", 1)[-1])
        own_pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(sym) + r"(?![A-Za-z0-9_])")
        for other in exports:
            if other is e or not isinstance(other, dict):
                continue
            text = " ".join([
                " ".join(_normalise_behavior(other.get("behavior"))),
                str(other.get("returns") or ""),
                " ".join(f"{k} {v}" for k, v in
                         (other.get("parameters") or {}).items()),
                " ".join(str(r) for r in (other.get("raises") or [])),
            ])
            if sym and own_pat.search(text):
                used_symbols.add(sym)
    for e in exports:
        if not isinstance(e, dict):
            continue
        sym = str(e.get("symbol") or "")
        tail = sym.rsplit(".", 1)[-1]
        if sym and not any(_test_target_matches(u, sym) or _test_target_matches(sym, u)
                           for u in used_symbols) \
                and sym not in inv_text and tail not in used_symbols:
            fail("contract_unused_api", sym,
                 "contract export is not used by any invariant, test, protocol, "
                 "exception or behavior clause")

    if not fails:
        return [{"id": "design_checks", "ok": True}]
    return fails


def is_contract_failure(failure: object) -> bool:
    fid = str(failure.get("id") or "") if isinstance(failure, dict) else ""
    return (fid.startswith("contract_")
            or fid.startswith("invariant_contract")
            or fid == "invariant_tested")


def questions_from_failures(failures: list[dict], limit: int = 5) -> list[dict]:
    """Turn contract gaps into deterministic clarifying questions."""
    out: list[dict] = []
    seen: set[str] = set()
    for f in failures or []:
        if not isinstance(f, dict) or not is_contract_failure(f):
            continue
        item = str(f.get("item") or "contract")
        evidence = str(f.get("evidence") or f.get("id") or "").strip()
        key = (item, evidence)
        if key in seen:
            continue
        seen.add(key)
        text = (f"What should the API contract specify for {item}? "
                f"{evidence}")
        out.append({
            "id": f"Q{len(out) + 1}",
            "text": text[:600],
            "why": evidence[:400],
            "item": item,
            "options": [],
            "default": None,
            "quote": "",
            "gap": str(f.get("id") or ""),
        })
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# standard answers lookup file (test environment)
# ---------------------------------------------------------------------------

def _qkey(text: object) -> str:
    return re.sub(r"[^\w]+", " ", str(text or "").casefold()).strip()


def clarify_from_payload(source: object) -> list[dict]:
    """Parse accepted clarification/answer file shapes (including lookups)."""
    if source is None:
        return []
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            return []
        try:
            source = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return []
    items: list = []
    if isinstance(source, dict):
        if isinstance(source.get("clarifications"), list):
            items = source["clarifications"]
        elif isinstance(source.get("answers"), list):
            items = source["answers"]
        elif isinstance(source.get("answers"), dict):
            for k, v in source["answers"].items():
                if isinstance(v, str):
                    items.append({"id": str(k), "question": str(k), "answer": v})
        elif isinstance(source.get("by_id"), dict):
            qmap = (source.get("by_question") if isinstance(
                source.get("by_question"), dict)
                else (source.get("lookup")
                      if isinstance(source.get("lookup"), dict) else {}))
            q_for_id = {}
            for q, a in qmap.items():
                q_for_id[str(a)] = str(q)
            for k, v in source["by_id"].items():
                if isinstance(v, str) and v.strip():
                    items.append({"id": str(k), "question": str(q_for_id.get(v, "")),
                                  "answer": v})
        elif isinstance(source.get("lookup"), dict):
            for k, v in source["lookup"].items():
                if isinstance(v, str) and v.strip():
                    items.append({"question": str(k), "answer": v})
        elif isinstance(source.get("by_question"), dict):
            for k, v in source["by_question"].items():
                if isinstance(v, str) and v.strip():
                    items.append({"question": str(k), "answer": v})
        else:
            items = [{"id": str(k), "question": str(k), "answer": v}
                     for k, v in source.items() if isinstance(v, str)]
    elif isinstance(source, list):
        items = source
    out: list[dict] = []
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        ans = str(it.get("answer") or it.get("response") or "").strip()
        if not ans:
            continue
        qid = it.get("id")
        if qid is None or str(qid).strip() == "":
            qid = ""
        out.append({
            "id": str(qid),
            "question": str(it.get("question") or it.get("text") or "").strip(),
            "answer": ans,
        })
    return out


def _merge_lookup(existing: list[dict], new: list[dict]) -> list[dict]:
    merged = [dict(c) for c in existing if isinstance(c, dict) and c.get("answer")]
    for c in new:
        if not isinstance(c, dict):
            continue
        ans = str(c.get("answer") or "").strip()
        if not ans:
            continue
        q = str(c.get("question") or "").strip()
        cid = str(c.get("id") or "").strip()
        qk = _qkey(q)
        idx = None
        if qk:
            for j, old in enumerate(merged):
                if _qkey(old.get("question")) == qk:
                    idx = j
                    break
        if idx is None and cid:
            for j, old in enumerate(merged):
                if str(old.get("id") or "") == cid and (
                        not q or not old.get("question")
                        or _qkey(old.get("question")) == qk):
                    idx = j
                    break
        if idx is not None:
            old = dict(merged[idx])
            old["answer"] = ans
            if q:
                old["question"] = q
            if cid and not old.get("id"):
                old["id"] = cid
            merged[idx] = old
            continue
        used_ids = {str(x.get("id") or "") for x in merged if x.get("id")}
        if not cid or cid in used_ids:
            n = len(merged) + 1
            while f"Q{n}" in used_ids:
                n += 1
            cid = f"Q{n}"
        merged.append({"id": cid, "question": q, "answer": ans})
    return merged


def _write_lookup(path: Path, clarifications: list[dict]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = clarify_from_payload(path) if path.exists() else []
        merged = _merge_lookup(existing, clarifications)
        payload = {
            "schema": STANDARD_ANSWERS_SCHEMA,
            "clarifications": [
                {"id": c.get("id") or f"Q{i + 1}",
                 "question": c.get("question", ""),
                 "answer": c.get("answer", "")}
                for i, c in enumerate(merged)],
            "lookup": {str(c.get("question") or c.get("id") or ""):
                       str(c.get("answer") or "") for c in merged
                       if c.get("question") or c.get("id")},
            "by_id": {str(c.get("id") or f"Q{i + 1}"): str(c.get("answer") or "")
                      for i, c in enumerate(merged)},
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        tmp.replace(path)
        return True
    except OSError:
        return False


def standard_answer_paths(ws: Path | str | None = None,
                          task: dict | None = None,
                          task_dir: Path | str | None = None) -> list[Path]:
    paths: list[Path] = []
    raw_task_dir = task_dir
    if raw_task_dir is None and isinstance(task, dict):
        raw_task_dir = task.get("_task_dir") or task.get("task_dir")
    if raw_task_dir:
        td = Path(raw_task_dir)
        paths.append(td / STANDARD_ANSWERS_FILENAME)
        if isinstance(task, dict):
            extra = task.get("answers_file") or task.get("clarification_answers")
            if isinstance(extra, str) and extra.strip():
                p = Path(extra)
                p = p if p.is_absolute() else td / p
                if p not in paths:
                    paths.append(p)
            # Existing QA lookup convention: optional answer_key file if it
            # carries clarification answers.  Never required and skipped when
            # it is a QA q/a key (entries without answer fields).
            ak = task.get("answer_key")
            if isinstance(ak, str) and ak.strip():
                p = Path(ak)
                p = p if p.is_absolute() else td / p
                if p not in paths and p.is_file():
                    paths.append(p)
    if ws is not None:
        w = Path(ws)
        paths.append(w / STANDARD_ANSWERS_RELPATH)
        fallback = w / "tests" / "clarification_answers.json"
        if fallback not in paths:
            paths.append(fallback)
    return paths


def load_standard_answers(ws: Path | str | None = None,
                          task: dict | None = None,
                          task_dir: Path | str | None = None) -> list[dict]:
    """Load answered clarifications from standard test-environment files."""
    merged: list[dict] = []
    for p in standard_answer_paths(ws=ws, task=task, task_dir=task_dir):
        if not p.is_file():
            continue
        try:
            if p.stat().st_size > 1_000_000:
                continue
        except OSError:
            continue
        found = clarify_from_payload(p)
        if found:
            merged = _merge_lookup(merged, found)
    return merged


def persist_standard_answers(ws: Path | str | None = None,
                             clarifications: list[dict] | None = None,
                             task: dict | None = None,
                             task_dir: Path | str | None = None,
                             out_path: Path | str | None = None) -> list[str]:
    """Persist answered clarifications to standard lookup file(s)."""
    answers = [c for c in (clarifications or [])
               if isinstance(c, dict) and str(c.get("answer") or "").strip()]
    if not answers:
        return []
    written: list[str] = []
    for p in standard_answer_paths(ws=ws, task=task, task_dir=task_dir):
        # Do not overwrite a task's unrelated answer_key.json; only write the
        # standard answers file (or an explicitly configured answers_file).
        if p.name == "answer_key.json":
            continue
        if p.name != STANDARD_ANSWERS_FILENAME and not (
                isinstance(task, dict)
                and str(task.get("answers_file") or task.get("clarification_answers")
                        or "") and str(p).endswith(
                            str(task.get("answers_file")
                                or task.get("clarification_answers")))):
            continue
        if _write_lookup(p, answers):
            written.append(str(p))
    if out_path:
        op = Path(out_path)
        # Existing GUI/CLI convention: <out>.answers.json sidecar.
        side = op.with_suffix(".answers.json")
        if _write_lookup(side, answers):
            written.append(str(side))
    return written
