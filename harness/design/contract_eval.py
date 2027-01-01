"""Shared contract semantic predicates used by production checks and grading.

This module holds generic interpretations of contract fields independent of any
task: signature parsing, testability/injection rules, raises-entry parsing,
constant value equivalence, API-surface matching, structured obligation facts
and invariant-target validation.  Both the production contract checker and the
held-out benchmark grader import these helpers so equivalent representations
are judged the same way and invalid forms are rejected consistently.
"""
from __future__ import annotations

import ast
import re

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

RISKY_IO_MARKERS = (
    "http://", "https://", "socket", "requests.", "httpx.", "urllib.",
    "time.sleep(", "sleep(", "datetime.now(", "clock(", "open(",
    "network call", "network request", "performs network",
    "writes to disk", "reads from disk",
)

INJECTION_RULE_MARKERS = (
    "inject", "fake", "stub", "protocol", "mock", "monkeypatch",
    "no real", "offline", "callback", "callable", "supplied",
    "passed in", "no network", "no external",
)

_OUT_OF_CONTRACT_MARKERS = (
    "outside the contract", "out of contract", "out-of-contract",
    "not part of the contract", "may be raised", "incidental",
    "not required by the contract",
)
_PROPAGATED_MARKERS = (
    "propagat", "injected dependency", "supplied dependency",
    "passed-in dependency", "dependency error",
)
_EXC_NAME_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Exit|Interrupt)?)\b")


def _norm_entry(value: object) -> str:
    return str(value or "").strip()


def _is_exception_name(token: str) -> bool:
    if not token:
        return False
    if token in BUILTIN_EXCEPTIONS:
        return True
    return bool(re.search(r"(Error|Exception|Warning|Exit|Interrupt)$", token))


def parse_raises_entry(entry: object) -> dict:
    """Parse one raises entry into exception names plus semantic flags.

    Entries are normally strings, optionally with a leading exception name and
    explanatory text (``"ValueError: when invalid"`` or
    ``"CustomError when the stated condition holds"``).  An explicit object
    entry with ``out_of_contract: true`` documents an incidental runtime error
    that is not part of the declared contract surface.
    """
    explicit_out = False
    if isinstance(entry, dict):
        explicit_out = bool(entry.get("out_of_contract"))
        text = _norm_entry(
            entry.get("exception") or entry.get("text")
            or entry.get("entry") or entry.get("name"))
    else:
        text = _norm_entry(entry)
    low = text.lower()
    prefix = text.split(":", 1)[0]
    names: list[str] = []
    if not explicit_out:
        for match in _EXC_NAME_RE.finditer(prefix):
            tok = match.group(1)
            if _is_exception_name(tok) and tok not in names:
                names.append(tok)
        # Some entries omit a colon and put the name at the start of the
        # sentence.
        if not names:
            first = re.split(r"[\s,;:]+", text, maxsplit=1)[0].strip(
                "`'\"()[]")
            if _is_exception_name(first):
                names.append(first)
    return {
        "text": text,
        "names": names,
        "out_of_contract": explicit_out or any(
            k in low for k in _OUT_OF_CONTRACT_MARKERS),
        "explicit_out_of_contract": explicit_out,
        "propagated": any(k in low for k in _PROPAGATED_MARKERS),
    }


def parse_raises_list(entries: object) -> list[dict]:
    if not isinstance(entries, (list, tuple)):
        return []
    out: list[dict] = []
    for entry in entries:
        parsed = parse_raises_entry(entry)
        if parsed["text"]:
            out.append(parsed)
    return out


def declared_raises_names(entries: object) -> list[str]:
    names: list[str] = []
    for parsed in parse_raises_list(entries):
        if parsed.get("explicit_out_of_contract"):
            continue
        for name in parsed["names"]:
            if name not in names:
                names.append(name)
    return names


def raises_match(expected: object, actual: object) -> bool:
    """Compare raises contracts semantically.

    - When the reference declares own exception types, the set of declared
      exception names must match; explanatory wording and modal phrases do not
      change the exception name.
    - When the reference declares no own raises, documented built-in
      exceptions are tolerated as propagated/runtime failures, while custom
      undeclared exception types are rejected.
    """
    exp_names = set(declared_raises_names(expected))
    act_names = set(declared_raises_names(actual))
    if exp_names:
        return exp_names == act_names
    return all(n in BUILTIN_EXCEPTIONS for n in act_names)


def has_injection_rule(text: object) -> bool:
    low = str(text or "").lower()
    return any(k in low for k in INJECTION_RULE_MARKERS)


def external_io_requires_injection(blob: object) -> bool:
    low = str(blob or "").lower()
    return any(k in low for k in RISKY_IO_MARKERS)


def contract_io_blob(contract: object) -> str:
    """Textual behavior/dependency surface of a normalized contract."""
    if not isinstance(contract, dict):
        return str(contract or "")
    parts: list[str] = []
    for e in contract.get("exports") or []:
        if not isinstance(e, dict):
            continue
        for key in ("behavior", "returns", "testability"):
            val = e.get(key)
            if isinstance(val, (list, tuple)):
                parts.extend(str(x) for x in val)
            elif val is not None:
                parts.append(str(val))
        params = e.get("parameters")
        if isinstance(params, dict):
            parts.extend(str(v) for v in params.values())
    return " ".join(parts).lower()


def testability_rule_ok(required: object, actual: object) -> bool:
    """Shared testability/injection gate for production and benchmark."""
    required_text = " ".join(
        str(x) for x in required) if isinstance(required, (list, tuple)) else str(required or "")
    actual_text = " ".join(
        str(x) for x in actual) if isinstance(actual, (list, tuple)) else str(actual or "")
    if not actual_text.strip():
        return False
    req_low = required_text.lower()
    requires_injection_rule = (
        external_io_requires_injection(req_low)
        or any(k in req_low for k in ("inject", "no real", "offline", "fake"))
    )
    if requires_injection_rule:
        return has_injection_rule(actual_text)
    return True


def derived_testability_ok(contract: object, required_contract: object) -> bool:
    """Shared derived testability check from structured contract surfaces."""
    actual = contract if isinstance(contract, dict) else {}
    required = required_contract if isinstance(required_contract, dict) else {}
    actual_testability = actual.get("testability") or []
    blob = " ".join([
        contract_io_blob(required),
        " ".join(str(x) for x in (required.get("testability") or []))
        if isinstance(required.get("testability"), (list, tuple))
        else str(required.get("testability") or ""),
    ])
    return testability_rule_ok(blob, actual_testability)


def normalize_constant_value(value: object) -> object:
    """Normalize JSON representations of Python sequence/set constants.

    JSON has no set type, so model output occasionally encodes a set as an
    object whose keys are members with null/true/string values, or as an
    object with numeric keys. Convert those to JSON arrays. Numeric strings
    become ints/floats so token/model encodings compare semantically.
    """
    if isinstance(value, dict) and value:
        numeric_keys = all(
            re.fullmatch(r"-?\d+(?:\.\d+)?", str(k).strip())
            for k in value.keys())
        placeholder_values = all(
            v is None or v is True or v == ""
            for v in value.values())
        if numeric_keys or placeholder_values:
            items: list = []
            for k in value.keys():
                s = str(k).strip()
                if re.fullmatch(r"-?\d+", s):
                    items.append(int(s))
                else:
                    try:
                        items.append(float(s))
                    except ValueError:
                        items.append(s)
            try:
                return sorted(items)
            except TypeError:
                return items
    return value


def constant_values_equal(actual: object, expected: object,
                          value_kind: str | None = None) -> bool:
    """Compare constant values, treating set kind order-insensitively."""
    a = normalize_constant_value(actual)
    e = normalize_constant_value(expected)
    kind = str(value_kind or "").strip().lower()
    if kind in ("set", "frozenset", "unordered"):
        if not isinstance(a, (list, tuple)) or not isinstance(e, (list, tuple)):
            return False
        try:
            return sorted(a) == sorted(e)
        except TypeError:
            return {repr(x) for x in a} == {repr(x) for x in e}
    return a == e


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
            except (ValueError, TypeError):
                default_by_name[a.arg] = "?"
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        if d is not None:
            try:
                default_by_name[a.arg] = ast.unparse(d)
            except (ValueError, TypeError):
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


def _signature_key(sig: object) -> tuple | None:
    try:
        info = signature_info(sig)
    except ValueError:
        return None
    return (tuple((p["name"], p["kind"], p.get("default"))
                  for p in info["params"]),
            info["has_varargs"], info["has_kwargs"])


def signature_matches(actual: object, expected: object) -> bool:
    """Compare two signatures by parameter names/kinds/defaults."""
    exp_sig = str(expected or "").strip()
    if not exp_sig:
        return True
    act_sig = str(actual or "").strip()
    k_exp, k_act = _signature_key(exp_sig), _signature_key(act_sig)
    return bool(k_exp and k_act and k_exp == k_act)


def _identifier_matches(value: object, symbol: object) -> bool:
    text = str(value or "").strip()
    sym = str(symbol or "").strip()
    if not text or not sym:
        return False
    return text == sym or text == sym.rsplit(".", 1)[-1]


def _annotation_signature_problem(text: str, symbol: object) -> str:
    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError as exc:
        return f"invalid annotation syntax: {exc.msg}"
    if len(tree.body) != 1:
        return "annotation signature must be one declaration"
    node = tree.body[0]
    target = node.target if isinstance(node, ast.AnnAssign) else None
    if not isinstance(target, ast.Name) or not _identifier_matches(target.id, symbol):
        return "annotation target does not match the export symbol"
    return ""


def non_callable_signature_problem(kind: object, symbol: object,
                                   signature: object) -> str:
    """Validate optional signatures for non-callable contract exports."""
    k = str(kind or "").strip().lower().split(":", 1)[0]
    text = str(signature or "").strip()
    if not text:
        return ""
    sym = str(symbol or "").strip()
    if k == "exception":
        if _identifier_matches(text, sym):
            return ""
        m = re.match(
            r"^(?:async\s+)?(?:class|def)\s+([A-Za-z_][A-Za-z0-9_.]*)", text)
        if m and _identifier_matches(m.group(1), sym):
            try:
                signature_info(text)
            except ValueError as exc:
                return f"invalid exception signature syntax: {exc}"
            return ""
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*(\(.*)$", text, re.S)
        if m and _identifier_matches(m.group(1), sym):
            try:
                signature_info(text)
            except ValueError as exc:
                return f"invalid exception signature syntax: {exc}"
            return ""
        if ":" in text and "(" not in text:
            ann = _annotation_signature_problem(text, sym)
            if not ann:
                return ""
            return ann
        return ("exception signature must be a matching symbol name, "
                "constructor signature, or NAME: type annotation")
    if _identifier_matches(text, sym):
        return ""
    if ":" in text:
        ann = _annotation_signature_problem(text, sym)
        if not ann:
            return ""
        return ann
    return ("non-callable signature must be a matching symbol name or "
            "NAME: type annotation")


def is_builtin_exception_export(entry: object) -> bool:
    """Built-in exceptions documented as extras are raises, not module API."""
    if not isinstance(entry, dict):
        return False
    module = str(entry.get("module") or "").strip()
    kind = str(entry.get("kind") or "").split(":", 1)[0].strip().lower()
    symbol = str(entry.get("symbol") or "").split(":", 1)[0].strip()
    return (module in ("builtins", "__builtins__")
            and kind == "exception"
            and symbol in BUILTIN_EXCEPTIONS)


def export_key(entry: object) -> tuple[str, str]:
    if not isinstance(entry, dict):
        return ("", "")
    return (str(entry.get("module") or "").strip(),
            str(entry.get("symbol") or "").strip())


def export_lookup(contract: object, module: str | None = None,
                  symbol: str | None = None) -> dict | None:
    if not isinstance(contract, dict):
        return None
    for e in contract.get("exports") or []:
        if not isinstance(e, dict):
            continue
        em = str(e.get("module") or "").strip()
        es = str(e.get("symbol") or "").strip()
        if module is not None and em != str(module).strip():
            continue
        if symbol is not None and es != str(symbol).strip():
            continue
        return e
    return None


def required_exports_match(actual: object, expected: object,
                           extra_policy: str = "documented_builtin_exceptions"
                           ) -> dict:
    """Compare required API exports and classify extras generically.

    ``extra_policy``:
      - ``documented_builtin_exceptions``: allow only documented built-in
        exception descriptors as extras;
      - ``allow_all``: ignore extras (diagnostic mode);
      - ``strict``: any extra export is a mismatch.
    """
    a_exports = [e for e in (actual.get("exports") if isinstance(actual, dict)
                             else []) or [] if isinstance(e, dict)]
    e_exports = [e for e in (expected.get("exports") if isinstance(expected, dict)
                             else []) or [] if isinstance(e, dict)]
    actual_by = {export_key(e): e for e in a_exports}
    exp_by = {export_key(e): e for e in e_exports}
    missing = sorted(f"{m}:{s}" for (m, s) in set(exp_by) - set(actual_by))
    extra_keys = set(actual_by) - set(exp_by)
    extras: list[str] = []
    for key in extra_keys:
        entry = actual_by[key]
        if extra_policy == "allow_all":
            continue
        if extra_policy == "documented_builtin_exceptions" \
                and is_builtin_exception_export(entry):
            continue
        extras.append(f"{key[0]}:{key[1]}")
    extras.sort()
    return {"ok": not missing and not extras, "missing": missing,
            "extra": extras, "expected_exports": len(exp_by),
            "actual_exports": len(actual_by)}


def invariant_target_problem(target: object, contract: object | None = None
                             ) -> str:
    """Validate an invariant target ('module:symbol' or module path)."""
    raw = str(target or "").strip()
    if not raw:
        return "target is empty"
    if raw.endswith(".py") and ":" not in raw:
        rel = raw.replace("\\", "/")
        if rel.startswith("/") or ".." in rel.split("/"):
            return f"target path '{raw}' is not a safe relative path"
        stem = rel[:-3].replace("/", ".")
        if not all(p.isidentifier() for p in stem.split(".")):
            return f"target path '{raw}' is not a dotted python path"
        return ""
    if ":" not in raw:
        return f"target '{raw}' must be 'module:symbol' or a .py path"
    mod, sym = (x.strip() for x in raw.split(":", 1))
    if not mod or not sym:
        return f"target '{raw}' must name both module and symbol"
    if not all(p.isidentifier() for p in mod.split(".")):
        return f"target module '{mod}' is not a dotted module name"
    if not all(p.isidentifier() for p in sym.split(".")):
        return f"target symbol '{sym}' is invalid"
    if isinstance(contract, dict):
        exports = [e for e in contract.get("exports") or []
                   if isinstance(e, dict)]
        matched = any(
            str(e.get("module") or "").strip() == mod
            and (str(e.get("symbol") or "").strip() == sym
                 or str(e.get("symbol") or "").strip().startswith(sym + "."))
            for e in exports)
        if not matched:
            return f"target '{raw}' is not declared in api_contract"
    return ""


def normalize_semantic_text(text: object) -> str:
    """Normalize public behavior/obligation text without synonym tables.

    The blind pipeline must not encode fixture-shaped equivalence phrases.
    Callers that need rubric-only compatibility can append their own canonical
    terms outside the core harness.
    """
    return re.sub(r"\s+", " ", str(text or "").lower().replace("==", "=")).strip()


def obligation_fact_result(fact: object, contract: object) -> dict:
    """Evaluate one structured obligation fact against a normalized contract."""
    if not isinstance(fact, dict):
        return {"ok": False, "op": "invalid", "detail": "fact is not an object"}
    op = str(fact.get("op") or "").strip()
    module = fact.get("module")
    symbol = fact.get("symbol")
    exp = export_lookup(contract, module, symbol)
    if op == "export_present":
        ok = exp is not None
        return {"ok": ok, "op": op, "symbol": symbol,
                "detail": None if ok else f"missing export {module}:{symbol}"}
    if exp is None:
        return {"ok": False, "op": op, "symbol": symbol,
                "detail": f"export {module}:{symbol} is missing"}
    if op == "export_kind":
        want = str(fact.get("kind") or "").split(":", 1)[0].strip().lower()
        got = str(exp.get("kind") or "").split(":", 1)[0].strip().lower()
        return {"ok": got == want, "op": op, "symbol": symbol,
                "detail": None if got == want else f"kind {got!r} != {want!r}"}
    if op == "raises_includes":
        want = str(fact.get("exception") or "").split(".", 1)[-1].strip()
        names = declared_raises_names(exp.get("raises"))
        ok = want in names or (not names and want in BUILTIN_EXCEPTIONS
                               and any(parsed["out_of_contract"]
                                       for parsed in parse_raises_list(
                                           exp.get("raises"))))
        return {"ok": ok, "op": op, "symbol": symbol,
                "detail": None if ok else f"{want} not declared in raises"}
    if op == "constant_equals":
        ok = ("value" in exp
              and constant_values_equal(exp.get("value"), fact.get("value"),
                                        fact.get("value_kind")
                                        or exp.get("value_kind")))
        return {"ok": ok, "op": op, "symbol": symbol,
                "detail": None if ok else "constant value differs"}
    if op == "constant_kind":
        want = str(fact.get("value_kind") or "").strip().lower()
        got = str(exp.get("value_kind") or fact.get("value_kind") or "").strip().lower()
        ok = bool(want) and want == got
        return {"ok": ok, "op": op, "symbol": symbol,
                "detail": None if ok else f"constant kind {got!r} != {want!r}"}
    if op == "signature_matches":
        ok = signature_matches(exp.get("signature"), fact.get("signature"))
        return {"ok": ok, "op": op, "symbol": symbol,
                "detail": None if ok else "signature differs"}
    if op == "bases_include":
        want = str(fact.get("base") or "").split(".", 1)[-1].strip()
        got = [str(b).split(".")[-1].strip()
               for b in (exp.get("bases") or []) if isinstance(b, str)]
        ok = want in got
        return {"ok": ok, "op": op, "symbol": symbol,
                "detail": None if ok else f"base {want} not declared"}
    return {"ok": False, "op": op, "symbol": symbol,
            "detail": f"unknown obligation fact op {op!r}"}


def grade_obligation_facts(obligation: object, contract: object) -> dict:
    if not isinstance(obligation, dict):
        return {"ok": False, "items": []}
    facts = obligation.get("facts")
    if not isinstance(facts, list) or not facts:
        return {"ok": True, "items": []}
    items = [obligation_fact_result(f, contract) for f in facts]
    return {"ok": all(i["ok"] for i in items), "items": items}
