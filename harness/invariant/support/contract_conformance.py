"""Spec-only pre-freeze conformance checks for generated invariant tests.

Inputs are restricted to the public normalized API contract, public invariants,
and generated test code.  No workspace, source file, held-out fixture, gold
test, mutant, or baseline result is accepted.  Checks are intentionally
conservative and fail closed only on objective, statically identifiable
contract violations.
"""
from __future__ import annotations

import ast
import re
import sys

from harness.design import contract_eval as ce

_STDLIB_MODULES = set(getattr(sys, "stdlib_module_names", ())) | {
    "pytest", "unittest",
}
_CALLABLE_KINDS = {
    "function", "method", "class", "protocol", "property",
    "callable", "staticmethod", "classmethod",
}
_EXCEPTION_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Exit|Interrupt))\b")
_FAILURE_WORDS = re.compile(
    r"\b(?:raise|raises|raised|reject|rejects|rejected|invalid|error|"
    r"exception|otherwise|warn|warns|warning)\b", re.IGNORECASE)
_BUILTIN_EXC_PARENTS = {
    "BaseException": [],
    "Exception": ["BaseException"],
    "ArithmeticError": ["Exception"],
    "ZeroDivisionError": ["ArithmeticError", "Exception"],
    "OverflowError": ["ArithmeticError", "Exception"],
    "FloatingPointError": ["ArithmeticError", "Exception"],
    "AssertionError": ["Exception"],
    "AttributeError": ["Exception"],
    "BufferError": ["Exception"],
    "EOFError": ["Exception"],
    "ImportError": ["Exception"],
    "ModuleNotFoundError": ["ImportError", "Exception"],
    "LookupError": ["Exception"],
    "IndexError": ["LookupError", "Exception"],
    "KeyError": ["LookupError", "Exception"],
    "MemoryError": ["Exception"],
    "NameError": ["Exception"],
    "UnboundLocalError": ["NameError", "Exception"],
    "OSError": ["Exception"],
    "FileNotFoundError": ["OSError", "Exception"],
    "PermissionError": ["OSError", "Exception"],
    "IsADirectoryError": ["OSError", "Exception"],
    "NotADirectoryError": ["OSError", "Exception"],
    "ChildProcessError": ["OSError", "Exception"],
    "BrokenPipeError": ["ConnectionError", "OSError", "Exception"],
    "ConnectionError": ["OSError", "Exception"],
    "ConnectionAbortedError": ["ConnectionError", "OSError", "Exception"],
    "ConnectionRefusedError": ["ConnectionError", "OSError", "Exception"],
    "ConnectionResetError": ["ConnectionError", "OSError", "Exception"],
    "BlockingIOError": ["OSError", "Exception"],
    "InterruptedError": ["OSError", "Exception"],
    "TimeoutError": ["OSError", "Exception"],
    "RuntimeError": ["Exception"],
    "NotImplementedError": ["RuntimeError", "Exception"],
    "RecursionError": ["RuntimeError", "Exception"],
    "StopIteration": ["Exception"],
    "SyntaxError": ["Exception"],
    "IndentationError": ["SyntaxError", "Exception"],
    "SystemExit": ["BaseException"],
    "KeyboardInterrupt": ["BaseException"],
    "TypeError": ["Exception"],
    "ValueError": ["Exception"],
    "UnicodeError": ["ValueError", "Exception"],
    "UnicodeDecodeError": ["UnicodeError", "ValueError", "Exception"],
    "UnicodeEncodeError": ["UnicodeError", "ValueError", "Exception"],
    "Warning": ["Exception"],
    "UserWarning": ["Warning", "Exception"],
    "DeprecationWarning": ["Warning", "Exception"],
    "PendingDeprecationWarning": ["Warning", "Exception"],
    "RuntimeWarning": ["Warning", "Exception"],
    "SyntaxWarning": ["Warning", "Exception"],
    "ResourceWarning": ["Warning", "Exception"],
    "FutureWarning": ["Warning", "Exception"],
    "ImportWarning": ["Warning", "Exception"],
    "UnicodeWarning": ["Warning", "Exception"],
}


def _text(value: object) -> str:
    return str(value or "").strip()


def _extract_exception_names(node: ast.AST | None,
                             aliases: dict[str, str] | None = None) -> list[str]:
    if node is None:
        return []
    if isinstance(node, ast.Name):
        name = node.id
        if aliases and name in aliases:
            return [aliases[name]]
        return [name]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in node.elts:
            out.extend(_extract_exception_names(elt, aliases))
        return out
    return []


def _is_sentinel_expr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assert):
            if isinstance(sub.test, ast.Constant) and sub.test.value is False:
                return True
        if isinstance(sub, ast.Raise) and sub.exc is not None:
            exc = sub.exc
            if isinstance(exc, ast.Call):
                exc = exc.func
            name = exc.id if isinstance(exc, ast.Name) else (
                exc.attr if isinstance(exc, ast.Attribute) else "")
            if name == "AssertionError":
                return True
        if isinstance(sub, ast.Call):
            fn = sub.func
            fname = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else "")
            if fname == "fail":
                return True
    return False


def _contract_exports(contract: object) -> list[dict]:
    if not isinstance(contract, dict):
        return []
    return [dict(e) for e in (contract.get("exports") or [])
            if isinstance(e, dict)]


def _direct_symbol(entry: dict) -> str:
    symbol = _text(entry.get("symbol"))
    if not symbol or "." in symbol:
        return ""
    return symbol


def _contract_index(contract: object) -> dict:
    exports = _contract_exports(contract)
    modules: dict[str, dict] = {}
    all_exports: list[dict] = []
    for entry in exports:
        module = _text(entry.get("module"))
        if not module:
            continue
        bucket = modules.setdefault(module, {"direct": {}, "entries": {}})
        bucket["entries"][_text(entry.get("symbol"))] = entry
        direct = _direct_symbol(entry)
        if direct:
            bucket["direct"][direct] = entry
        all_exports.append(entry)
    declared_raises: set[str] = set()
    for entry in exports:
        for parsed in ce.parse_raises_list(entry.get("raises")):
            for name in parsed.get("names") or []:
                if name not in declared_raises:
                    declared_raises.add(name)
    modules_set = set(modules)
    package_roots = {m.split(".", 1)[0] for m in modules_set}
    try:
        import json as _json
        contract_text = _json.dumps(contract, default=str).lower()
    except (TypeError, ValueError):
        contract_text = ""
    exception_parents: dict[str, set[str]] = {
        name: set(parents) for name, parents in _BUILTIN_EXC_PARENTS.items()}
    for entry in exports:
        if _text(entry.get("kind")).lower() != "exception":
            continue
        sym = _text(entry.get("symbol"))
        if not sym:
            continue
        parents: set[str] = set()
        bases = entry.get("bases")
        if isinstance(bases, (list, tuple)):
            for base in bases:
                text = _text(base).split("(", 1)[0].rsplit(".", 1)[-1]
                if text:
                    parents.add(text)
                    parents.update(_BUILTIN_EXC_PARENTS.get(text, ()))
        parents.update({"Exception", "BaseException"})
        exception_parents[sym] = parents
    protocols: dict[str, list[dict]] = {}
    for entry in exports:
        if _text(entry.get("kind")).lower() != "protocol":
            continue
        symbol = _text(entry.get("symbol"))
        sig = _text(entry.get("signature"))
        if "." in symbol:
            owner, method = symbol.rsplit(".", 1)
            protocols.setdefault(owner, []).append(
                {"method": method, "signature": sig, "entry": entry})
        else:
            methods = entry.get("methods")
            if isinstance(methods, (list, tuple)):
                for raw in methods:
                    text = _text(raw)
                    if not text:
                        continue
                    mname = text.split("(", 1)[0].strip()
                    msig = text if "(" in text else ""
                    protocols.setdefault(symbol, []).append(
                        {"method": mname, "signature": msig, "entry": entry})
            elif sig:
                methods_name = sig.split("(", 1)[0].strip()
                if methods_name:
                    protocols.setdefault(symbol, []).append(
                        {"method": methods_name, "signature": sig,
                         "entry": entry})
    return {
        "exports": exports,
        "modules": modules,
        "module_set": modules_set,
        "package_roots": package_roots,
        "declared_raises": declared_raises,
        "protocols": protocols,
        "contract_text": contract_text,
        "exception_parents": exception_parents,
    }


_EXCEPTION_AFTER_WORD_RE = re.compile(
    r"\b(?:raise|raises|raising|warn|warns|warning)\s+"
    r"([A-Z][A-Za-z0-9_]*)")


def _allowed_exception_context(contract: object, invariants: object) -> dict:
    index = _contract_index(contract)
    names = set(index["declared_raises"])
    failure_stated = bool(index["declared_raises"])
    for entry in index["exports"]:
        sym = _text(entry.get("symbol"))
        if _text(entry.get("kind")).lower() == "exception" \
                and sym and "." not in sym:
            names.add(sym)
        for field in ("behavior", "raises", "returns"):
            raw = entry.get(field)
            texts = raw if isinstance(raw, (list, tuple)) else [raw]
            for item in texts:
                text = _text(item)
                if not text:
                    continue
                names.update(_EXCEPTION_RE.findall(text))
                names.update(_EXCEPTION_AFTER_WORD_RE.findall(text))
    invs = (list(invariants) if isinstance(invariants, (list, tuple))
            else [invariants] if isinstance(invariants, dict) else [])
    for inv in invs:
        if not isinstance(inv, dict):
            continue
        text = " ".join(_text(inv.get(k)) for k in ("statement", "oracle"))
        names.update(_EXCEPTION_RE.findall(text))
        names.update(_EXCEPTION_AFTER_WORD_RE.findall(text))
        if _FAILURE_WORDS.search(text):
            failure_stated = True
    if failure_stated and not names:
        names.update(getattr(ce, "BUILTIN_EXCEPTIONS", set()))
    return {"names": names, "failure_stated": failure_stated}


def _entry_info(entry: dict) -> dict | None:
    sig = _text(entry.get("signature"))
    if not sig:
        return None
    try:
        return ce.signature_info(sig)
    except (ValueError, TypeError):
        return None


def _validate_call_args(node: ast.Call, label: str, entry: dict,
                        issues: list[dict], test_name: str) -> None:
    kind = _text(entry.get("kind")).lower()
    if kind in ("constant", "module", "attribute"):
        issues.append({
            "test": test_name, "rule": "calling_non_callable",
            "message": f"contract export {label!r} is declared as {kind} "
                       f"and cannot be called"})
        return
    info = _entry_info(entry)
    if info is None:
        return
    params = info.get("params") or []
    all_names = {p.get("name") for p in params if p.get("name")}
    positional_names = [p.get("name") for p in params
                        if p.get("kind") in ("positional", "positional-only")]
    posonly_names = {p.get("name") for p in params
                     if p.get("kind") == "positional-only"}
    required = set(info.get("required") or [])
    has_varargs = bool(info.get("has_varargs"))
    has_kwargs = bool(info.get("has_kwargs"))
    star = any(isinstance(a, ast.Starred) for a in node.args)
    supplied: set[str] = set()

    for i, arg in enumerate(node.args):
        if isinstance(arg, ast.Starred):
            supplied.update(all_names)
            continue
        if i < len(positional_names):
            supplied.add(positional_names[i])
        elif not has_varargs and not star:
            issues.append({
                "test": test_name, "rule": "too_many_positional_arguments",
                "message": f"call to {label!r} passes {len(node.args)} "
                           f"positional arguments but signature {info.get('signature')!r} "
                           f"accepts {len(positional_names)}"})
            break

    for kw in node.keywords:
        if kw.arg is None:
            supplied.update(required)
            continue
        if kw.arg in posonly_names:
            issues.append({
                "test": test_name, "rule": "positional_only_keyword",
                "message": f"call to {label!r} passes positional-only parameter "
                           f"{kw.arg!r} as a keyword"})
        if kw.arg not in all_names and not has_kwargs:
            issues.append({
                "test": test_name, "rule": "unknown_keyword_argument",
                "message": f"call to {label!r} uses keyword {kw.arg!r} not "
                           f"present in signature {info.get('signature')!r}"})
        elif kw.arg in all_names:
            supplied.add(kw.arg)

    if not star and not has_kwargs:
        missing = sorted(required - supplied)
        if missing:
            issues.append({
                "test": test_name, "rule": "missing_required_argument",
                "message": f"call to {label!r} is missing required parameter(s) "
                           f"{', '.join(missing)} for signature {info.get('signature')!r}"})


class _ConformanceVisitor(ast.NodeVisitor):
    """Validate imports, calls, private access, exceptions and return checks."""

    def __init__(self, test_name: str, index: dict, exc_ctx: dict,
                 invariants_text: str, issues: list[dict],
                 warnings: list[dict],
                 local_classes: dict[str, dict[str, str]] | None = None,
                 local_functions: dict[str, ast.AST] | None = None) -> None:
        self.test_name = test_name
        self.index = index
        self.exc_ctx = exc_ctx
        self.invariants_text = invariants_text
        self.issues = issues
        self.warnings = warnings
        self.module_alias: dict[str, str] = {}
        self.symbol_alias: dict[str, dict] = {}
        self.exception_alias: dict[str, str] = {}
        self.dynamic_names: set[str] = set()
        self.type_error_helpers: set[str] = set()
        self.current_function: str = ""
        self.shadowed_names: set[str] = set()
        self.pytest_names: set[str] = set()
        self.pytest_helpers: set[str] = set()
        self.class_vars: dict[str, dict] = {}
        self.local_classes = dict(local_classes or {})
        self.local_functions = dict(local_functions or {})
        self.local_class_vars: dict[str, str] = {}
        self.empty_return_vars: set[str] = set()
        self.suppress_shape_errors = 0
        self.skip_raises_validation = 0

    def _issue(self, rule: str, message: str) -> None:
        self.issues.append({"test": self.test_name, "rule": rule,
                            "message": message})

    def _warn(self, rule: str, message: str) -> None:
        self.warnings.append({"test": self.test_name, "rule": rule,
                              "message": message})

    def _is_allowed_module(self, module: str) -> bool:
        if not module:
            return False
        root = module.split(".", 1)[0]
        if root in _STDLIB_MODULES:
            return True
        if module in self.index["module_set"]:
            return True
        if any(m.startswith(module + ".") for m in self.index["module_set"]):
            return True
        # Public contracts may explicitly document third-party input types
        # (e.g. numpy.ndarray); allow imports named in the public contract text.
        contract_text = self.index.get("contract_text") or ""
        if contract_text and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(module.lower())}"
                rf"(?![A-Za-z0-9_])", contract_text):
            return True
        return False

    def _submodule_symbol_candidates(self, module: str,
                                     symbol: str) -> list[dict]:
        out: list[dict] = []
        for mod, bucket in self.index["modules"].items():
            if mod != module and not mod.startswith(module + "."):
                continue
            entry = bucket["direct"].get(symbol)
            if entry is not None:
                out.append((mod, entry))
        return out

    def _lookup_module_symbol(self, module: str,
                              symbol: str) -> tuple[str, dict] | None:
        bucket = self.index["modules"].get(module)
        if bucket is not None:
            entry = bucket["direct"].get(symbol) \
                or bucket["entries"].get(symbol)
            if entry is not None:
                return f"{module}.{symbol}", entry
        candidates = self._submodule_symbol_candidates(module, symbol)
        if len(candidates) == 1:
            mod, entry = candidates[0]
            return f"{mod}.{symbol}", entry
        return None

    def _clear_alias_for_name(self, name: str) -> None:
        if not name:
            return
        self.symbol_alias.pop(name, None)
        self.module_alias.pop(name, None)
        self.exception_alias.pop(name, None)
        self.shadowed_names.add(name)

    def _clear_target_names(self, target: ast.AST | None) -> set[str]:
        names: set[str] = set()
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                names.update(self._clear_target_names(elt))
        elif isinstance(target, ast.Starred):
            names.update(self._clear_target_names(target.value))
        for name in names:
            self._clear_alias_for_name(name)
            self.class_vars.pop(name, None)
            self.local_class_vars.pop(name, None)
            self.empty_return_vars.discard(name)
        return names

    def _is_pytest_helper(self, func: ast.AST) -> bool:
        if isinstance(func, ast.Name):
            if func.id in self.pytest_helpers:
                return True
            return (func.id in ("raises", "warns")
                    and func.id not in self.shadowed_names)
        if isinstance(func, ast.Attribute) \
                and func.attr in ("raises", "warns"):
            base = func.value
            return isinstance(base, ast.Name) \
                and base.id in self.pytest_names
        return False

    def _collect_helper_calls(self, stmts: list[ast.stmt],
                              seen: set[str]) -> set[str]:
        found: set[str] = set()
        for stmt in stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) \
                        and isinstance(sub.func, ast.Name) \
                        and sub.func.id in self.local_functions:
                    name = sub.func.id
                    if name not in seen:
                        seen.add(name)
                        found.add(name)
                        fn = self.local_functions[name]
                        body = getattr(fn, "body", None)
                        if isinstance(body, list):
                            found.update(self._collect_helper_calls(
                                body, seen))
        return found

    def _shape_invalid_in_helpers(self, helper_names: set[str]) -> bool:
        for name in helper_names:
            fn = self.local_functions.get(name)
            if fn is None:
                continue
            body = getattr(fn, "body", None)
            if isinstance(body, list) and self._shape_invalid_calls_in(body):
                return True
        return False

    def _register_type_error_helpers(self, stmts: list[ast.stmt],
                                     seen: set[str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.With):
                expects_te = False
                for item in stmt.items:
                    expr = item.context_expr
                    if isinstance(expr, ast.Call) \
                            and self._is_pytest_helper(expr.func) \
                            and expr.args \
                            and "TypeError" in _extract_exception_names(
                                expr.args[0], self.exception_alias):
                        expects_te = True
                if expects_te:
                    helpers = self._collect_helper_calls(stmt.body, set())
                    if self._shape_invalid_in_helpers(helpers):
                        self.type_error_helpers.update(helpers)
                    self._register_type_error_helpers(stmt.body, seen)
            elif isinstance(stmt, ast.Try):
                expects_te = any(
                    "TypeError" in _extract_exception_names(
                        h.type, self.exception_alias)
                    for h in stmt.handlers)
                if expects_te:
                    helpers = self._collect_helper_calls(stmt.body, set())
                    if self._shape_invalid_in_helpers(helpers):
                        self.type_error_helpers.update(helpers)
                self._register_type_error_helpers(stmt.body, seen)
                for h in stmt.handlers:
                    self._register_type_error_helpers(h.body, seen)
                self._register_type_error_helpers(stmt.orelse, seen)
                self._register_type_error_helpers(stmt.finalbody, seen)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Analyze helper bodies too for nested expect-raises helpers.
                self._register_type_error_helpers(stmt.body, seen)
            else:
                nested = getattr(stmt, "body", None)
                if isinstance(nested, list):
                    self._register_type_error_helpers(nested, seen)

    def _is_stdlib_module(self, module: str) -> bool:
        return module.split(".", 1)[0] in _STDLIB_MODULES

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.name
            local = alias.asname or name.split(".", 1)[0]
            if name.startswith("_") and not name.startswith("__"):
                self._issue("private_import_alias",
                            f"private import alias {local!r}")
            if not self._is_allowed_module(name):
                self._issue("undeclared_import_module",
                            f"imports module {name!r} not present in the public contract")
            else:
                if name == "pytest":
                    self.pytest_names.add(local)
                if not self._is_stdlib_module(name) and (
                        name in self.index["module_set"]
                        or any(m.startswith(name + ".")
                               for m in self.index["module_set"])):
                    if alias.asname:
                        self.module_alias[local] = name
                    else:
                        # ``import pkg.sub`` binds ``pkg``; dotted attribute
                        # chains are resolved against declared modules.
                        self.module_alias[local] = local
                self.shadowed_names.discard(local)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._warn("relative_import",
                       "relative import cannot be checked against contract modules")
            self.generic_visit(node)
            return
        module = node.module or ""
        if not self._is_allowed_module(module):
            self._issue("undeclared_import_module",
                        f"imports module {module!r} not present in the public contract")
            return
        if self._is_stdlib_module(module) or module == "pytest":
            if module == "pytest":
                for alias in node.names:
                    imported = alias.name
                    local = alias.asname or imported
                    if imported in ("raises", "warns"):
                        self.pytest_helpers.add(local)
                    elif imported in ("fixture", "mark", "parametrize"):
                        self.pytest_names.add(local)
                    self.shadowed_names.discard(local)
            else:
                for alias in node.names:
                    local = alias.asname or alias.name
                    if local != "*":
                        self._clear_alias_for_name(local)
                        self.dynamic_names.add(local)
            return
        bucket = self.index["modules"].get(module)
        for alias in node.names:
            imported = alias.name
            local = alias.asname or imported
            if imported == "*":
                continue
            if imported.startswith("_") and not (
                    imported.startswith("__") and imported.endswith("__")):
                self._issue("private_import_symbol",
                            f"imports private symbol {imported!r} from {module!r}")
            if imported.startswith("__") and imported.endswith("__"):
                continue
            if any(m == f"{module}.{imported}"
                   for m in self.index["module_set"]):
                self.module_alias[local] = f"{module}.{imported}"
                self.shadowed_names.discard(local)
                continue
            entry = None
            if bucket is not None:
                entry = bucket["direct"].get(imported)
            if entry is not None:
                self.symbol_alias[local] = entry
                if _text(entry.get("kind")).lower() == "exception" \
                        or imported in self.exc_ctx["names"]:
                    self.exception_alias[local] = imported
                self.shadowed_names.discard(local)
                continue
            # Allow a package import of a declared symbol from a submodule,
            # but treat ambiguous duplicate names as unverifiable rather than
            # guessing the wrong contract entry.
            candidates = self._submodule_symbol_candidates(module, imported)
            unique_entries = {
                (str(e.get("module") or ""), str(e.get("symbol") or "")): e
                for _mod, e in candidates
            }
            if len(unique_entries) == 1:
                entry = next(iter(unique_entries.values()))
                self.symbol_alias[local] = entry
                if _text(entry.get("kind")).lower() == "exception" \
                        or imported in self.exc_ctx["names"]:
                    self.exception_alias[local] = imported
                self.shadowed_names.discard(local)
            elif len(unique_entries) > 1:
                self.shadowed_names.add(local)
                self.symbol_alias.pop(local, None)
            else:
                self._issue("undeclared_import_symbol",
                            f"symbol {imported!r} is not declared in contract module {module!r}")
        self.generic_visit(node)

    def _module_for_alias(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            if node.id in self.shadowed_names:
                return ""
            return self.module_alias.get(node.id, "")
        if isinstance(node, ast.Attribute):
            base = self._module_for_alias(node.value)
            if base:
                candidate = f"{base}.{node.attr}"
                if candidate in self.index["module_set"]:
                    return candidate
        return ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        module = self._module_for_alias(node.value)
        if node.attr.startswith("_") and not (
                node.attr.startswith("__") and node.attr.endswith("__")):
            private_scope = bool(module)
            if isinstance(node.value, ast.Name):
                private_scope = private_scope or (
                    node.value.id in self.module_alias
                    or node.value.id in self.symbol_alias
                    or node.value.id in self.class_vars)
            if private_scope:
                self._issue("private_attribute_access",
                            f"accesses private attribute {node.attr!r}")
        if module and not self._is_stdlib_module(module) \
                and not (node.attr.startswith("__")
                         and node.attr.endswith("__")):
            if self._lookup_module_symbol(module, node.attr) is None \
                    and not any(m == f"{module}.{node.attr}"
                                for m in self.index["module_set"]):
                self._issue("undeclared_module_symbol",
                            f"accesses {node.attr!r} on contract module {module!r} "
                            f"where it is not declared")
        self.generic_visit(node)

    def _call_target(self, func: ast.AST) -> tuple[str, dict] | None:
        if isinstance(func, ast.Name):
            if func.id in self.shadowed_names:
                return None
            if func.id in self.symbol_alias:
                entry = self.symbol_alias[func.id]
                return f"{_text(entry.get('module'))}.{_text(entry.get('symbol'))}", entry
            return None
        if isinstance(func, ast.Attribute):
            module = self._module_for_alias(func.value)
            if module and not self._is_stdlib_module(module):
                target = self._lookup_module_symbol(module, func.attr)
                if target is not None:
                    return target
            if isinstance(func.value, ast.Name) \
                    and func.value.id in self.class_vars:
                class_symbol = _text(self.class_vars[func.value.id].get("symbol"))
                method_symbol = f"{class_symbol}.{func.attr}"
                for entry in self.index["exports"]:
                    if _text(entry.get("symbol")) == method_symbol:
                        return method_symbol, entry
                if not func.attr.startswith("_"):
                    self._warn("undeclared_method_call",
                               f"calls method {func.attr!r} on {class_symbol!r} "
                               f"not declared in the public contract")
        return None

    def _exception_name_for_value(self, value: ast.AST) -> str:
        node = value
        if isinstance(node, ast.Call):
            node = node.func
        if isinstance(node, ast.Name):
            return self.exception_alias.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return node.attr
        return ""

    def _record_assignment(self, target: ast.AST, value: ast.AST) -> None:
        if not isinstance(target, ast.Name):
            self._clear_target_names(target)
            return
        name = target.id
        self._clear_alias_for_name(name)
        exc_name = self._exception_name_for_value(value)
        if exc_name and exc_name.endswith(
                ("Error", "Exception", "Warning", "Exit", "Interrupt")) \
                or exc_name in self.exc_ctx["names"]:
            self.exception_alias[name] = exc_name
            self.dynamic_names.discard(name)
        else:
            self.dynamic_names.add(name)
        if isinstance(value, ast.Call):
            func = value.func
            class_name = func.id if isinstance(func, ast.Name) else ""
            if class_name and class_name in self.local_classes:
                self.local_class_vars[name] = class_name
            else:
                self.local_class_vars.pop(name, None)
            resolved = self._call_target(value.func)
            if resolved is None:
                self.class_vars.pop(name, None)
                self.empty_return_vars.discard(name)
                return
            _label, entry = resolved
            kind = _text(entry.get("kind")).lower()
            if kind in ("class", "protocol"):
                self.class_vars[name] = entry
            else:
                self.class_vars.pop(name, None)
            returns = _text(entry.get("returns"))
            # Constructors/classes return instances even when the contract
            # omits a returns field; never treat them as void callables.
            if kind in _CALLABLE_KINDS \
                    and kind not in ("class", "protocol") \
                    and not returns:
                self.empty_return_vars.add(name)
            else:
                self.empty_return_vars.discard(name)
        else:
            self.class_vars.pop(name, None)
            self.local_class_vars.pop(name, None)
            self.empty_return_vars.discard(name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._clear_target_names(target)
        for target in node.targets:
            self._record_assignment(target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._clear_target_names(node.target)
            self._record_assignment(node.target, node.value)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._clear_target_names(node.target)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._clear_target_names(node.target)
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self._clear_target_names(node.target)
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._clear_target_names(node.target)
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        allow_type_error = False
        expected_sets: list[tuple[ast.AST, list[str]]] = []
        for item in node.items:
            expr = item.context_expr
            if isinstance(expr, ast.Call) and self._is_pytest_helper(expr.func) \
                    and expr.args:
                names = _extract_exception_names(
                    expr.args[0], self.exception_alias)
                expected_sets.append((expr, names))
                if "TypeError" in names:
                    helpers = self._collect_helper_calls(node.body, set())
                    if self._shape_invalid_calls_in(node.body) \
                            or self._shape_invalid_in_helpers(helpers):
                        allow_type_error = True
                if self._is_pytest_helper(expr.func):
                    # raises(...) arguments are exception class expressions;
                    # avoid validating their internals as contract calls.
                    pass
        local_names = self._context_exception_names(node.body)
        old_exc_ctx = self.exc_ctx
        if local_names is not None:
            self.exc_ctx = {
                "names": local_names,
                "failure_stated": bool(local_names) or bool(
                    old_exc_ctx.get("failure_stated")),
            }
        try:
            for _expr, names in expected_sets:
                self._validate_expected_names(
                    names, allow_type_error=allow_type_error)
        finally:
            self.exc_ctx = old_exc_ctx
        old_skip = self.skip_raises_validation
        self.skip_raises_validation += 1
        try:
            for item in node.items:
                self.visit(item.context_expr)
                if item.optional_vars is not None:
                    self._clear_target_names(item.optional_vars)
        finally:
            self.skip_raises_validation = old_skip
        old_suppress = self.suppress_shape_errors
        if allow_type_error:
            self.suppress_shape_errors += 1
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self.suppress_shape_errors = old_suppress

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_With(node)

    def _context_exception_names(self, stmts: list[ast.stmt]
                                 ) -> set[str] | None:
        names: set[str] = set()
        found = False
        for stmt in stmts:
            for sub in ast.walk(stmt):
                if not isinstance(sub, ast.Call):
                    continue
                resolved = self._call_target(sub.func)
                if resolved is None:
                    continue
                found = True
                _, entry = resolved
                for parsed in ce.parse_raises_list(entry.get("raises")):
                    for nm in parsed.get("names") or []:
                        if nm:
                            names.add(str(nm))
        if not found:
            return None
        names.update(_EXCEPTION_RE.findall(self.invariants_text))
        names.update(_EXCEPTION_AFTER_WORD_RE.findall(self.invariants_text))
        return names

    def _validate_expected_names(self, names: list[str], *,
                                 allow_type_error: bool = False) -> None:
        allowed = set(self.exc_ctx["names"])
        parents = self.index.get("exception_parents") or {}
        for declared in list(allowed):
            for parent in parents.get(declared, ()):  # type: ignore[arg-type]
                allowed.add(str(parent))
        for raw in names:
            name = self.exception_alias.get(raw, raw)
            if raw in self.dynamic_names and raw not in self.exception_alias:
                # Local helper parameter or computed exception expression;
                # cannot verify statically, do not guess a wrong class.
                continue
            if allow_type_error and name == "TypeError":
                continue
            if name in ("Exception", "BaseException") and self.exc_ctx["names"]:
                continue
            if name not in allowed:
                rule = ("unexpected_exception_class"
                        if self.exc_ctx["failure_stated"]
                        else "unstated_exception_expectation")
                self._issue(rule,
                            f"expects exception {name!r} not declared by "
                            f"the public contract or invariant")

    def _shape_invalid_calls_in(self, stmt_list: list[ast.stmt]) -> bool:
        module = ast.Module(body=list(stmt_list), type_ignores=[])
        shape_rules = {
            "unknown_keyword_argument", "too_many_positional_arguments",
            "missing_required_argument", "positional_only_keyword",
        }
        for sub in ast.walk(module):
            if not isinstance(sub, ast.Call):
                continue
            resolved = self._call_target(sub.func)
            if resolved is None:
                continue
            label, entry = resolved
            trial: list[dict] = []
            _validate_call_args(sub, label, entry, trial, self.test_name)
            if any(item.get("rule") in shape_rules for item in trial):
                return True
        return False

    def _validate_protocol_args(self, node: ast.Call, label: str,
                                entry: dict) -> None:
        info = _entry_info(entry)
        if info is None or not self.index.get("protocols"):
            return
        params = [p.get("name") for p in (info.get("params") or [])
                  if p.get("name") and p.get("kind") in
                  ("positional", "positional-only", "keyword-only")]
        bound: dict[str, ast.AST] = {}
        for idx, arg in enumerate(node.args):
            if isinstance(arg, ast.Starred):
                return
            if idx < len(params):
                bound[params[idx]] = arg
        for kw in node.keywords:
            if kw.arg is not None and kw.arg in params:
                bound[kw.arg] = kw.value
        descs = entry.get("parameters")
        for param_name, arg_node in bound.items():
            requirements = self.index["protocols"].get(param_name)
            if not requirements:
                desc = ""
                if isinstance(descs, dict):
                    desc = _text(descs.get(param_name))
                elif isinstance(descs, list):
                    for item in descs:
                        if isinstance(item, dict) \
                                and _text(item.get("name")) == param_name:
                            desc = _text(item.get("description")
                                         or item.get("desc"))
                            break
                matched: list[dict] = []
                if desc:
                    for owner, reqs in self.index["protocols"].items():
                        if re.search(
                                rf"(?<![A-Za-z0-9_]){re.escape(owner)}"
                                rf"(?![A-Za-z0-9_])", desc, re.I):
                            matched.extend(reqs)
                    if not matched and len(self.index["protocols"]) == 1:
                        owner = next(iter(self.index["protocols"]))
                        if param_name.lower() == _text(owner).lower():
                            matched.extend(
                                next(iter(self.index["protocols"].values())))
                requirements = matched
            if not requirements:
                continue
            class_name = ""
            if isinstance(arg_node, ast.Name):
                class_name = self.local_class_vars.get(arg_node.id, "")
            elif isinstance(arg_node, ast.Call) \
                    and isinstance(arg_node.func, ast.Name) \
                    and arg_node.func.id in self.local_classes:
                class_name = arg_node.func.id
            if not class_name:
                continue
            methods = self.local_classes.get(class_name, {})
            if methods.get("__unknown_base__"):
                # Inherits from an uninspectable base; do not guess which
                # protocol methods may be supplied by the base class.
                continue
            for req in requirements:
                method = req.get("method") or ""
                expected_sig = req.get("signature") or ""
                if method not in methods:
                    self._issue(
                        "protocol_fake_missing_method",
                        f"call to {label!r} passes local fake {class_name!r} "
                        f"for protocol {param_name!r} but it does not define "
                        f"required method {method!r}")
                elif expected_sig and not ce.signature_matches(
                        methods[method], expected_sig):
                    self._issue(
                        "protocol_fake_signature_mismatch",
                        f"local fake {class_name}.{method} signature "
                        f"{methods[method]!r} does not match protocol "
                        f"{param_name}.{method} signature {expected_sig!r}")

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if self._is_pytest_helper(func):
            if not self.skip_raises_validation and node.args:
                self._validate_expected_names(
                    _extract_exception_names(
                        node.args[0], self.exception_alias))
            self.generic_visit(node)
            return
        resolved = self._call_target(func)
        if resolved is not None and not self.suppress_shape_errors \
                and self.current_function not in self.type_error_helpers:
            label, entry = resolved
            _validate_call_args(node, label, entry, self.issues, self.test_name)
            self._validate_protocol_args(node, label, entry)
        self.generic_visit(node)

    def _empty_return_call(self, node: ast.Call) -> bool:
        resolved = self._call_target(node.func)
        if resolved is None:
            return False
        _label, entry = resolved
        kind = _text(entry.get("kind")).lower()
        return (kind in _CALLABLE_KINDS
                and kind not in ("class", "protocol")
                and not _text(entry.get("returns")))

    def _assert_uses_empty_return(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Call):
            if self._empty_return_call(node):
                return True
            for arg in node.args:
                if self._assert_uses_empty_return(arg):
                    return True
            for kw in node.keywords:
                if self._assert_uses_empty_return(kw.value):
                    return True
            return False
        if isinstance(node, ast.Subscript) \
                and isinstance(node.value, (ast.Tuple, ast.List)) \
                and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, int):
            elts = node.value.elts
            idx = node.slice.value
            if -len(elts) <= idx < len(elts):
                return self._assert_uses_empty_return(elts[idx])
            return False
        if isinstance(node, (ast.Lambda, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            return False
        return any(self._assert_uses_empty_return(child)
                   for child in ast.iter_child_nodes(node))

    def _assert_names_as_value(self, node: ast.AST) -> set[str]:
        if isinstance(node, ast.Name):
            return {node.id}
        if isinstance(node, ast.Subscript) \
                and isinstance(node.value, (ast.Tuple, ast.List)) \
                and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, int):
            elts = node.value.elts
            idx = node.slice.value
            if -len(elts) <= idx < len(elts):
                return self._assert_names_as_value(elts[idx])
            return set()
        if isinstance(node, (ast.Lambda, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            return set()
        out: set[str] = set()
        for child in ast.iter_child_nodes(node):
            out.update(self._assert_names_as_value(child))
        return out

    def visit_Try(self, node: ast.Try) -> None:
        if _is_sentinel_expr(node):
            expected_names: list[str] = []
            for handler in node.handlers:
                if _is_sentinel_expr(handler):
                    continue
                for name in _extract_exception_names(
                        handler.type, self.exception_alias):
                    if name in ("Exception", "BaseException"):
                        continue
                    expected_names.append(name)
            helpers = self._collect_helper_calls(node.body, set())
            allow_type_error = (
                "TypeError" in expected_names
                and (self._shape_invalid_calls_in(node.body)
                     or self._shape_invalid_in_helpers(helpers)))
            local_names = self._context_exception_names(node.body)
            old_exc_ctx = self.exc_ctx
            if local_names is not None:
                self.exc_ctx = {
                    "names": local_names,
                    "failure_stated": bool(local_names) or bool(
                        old_exc_ctx.get("failure_stated")),
                }
            try:
                self._validate_expected_names(
                    expected_names, allow_type_error=allow_type_error)
            finally:
                self.exc_ctx = old_exc_ctx
            if allow_type_error and helpers:
                self.type_error_helpers.update(helpers)
            old_suppress = self.suppress_shape_errors
            if allow_type_error:
                self.suppress_shape_errors += 1
            try:
                self.generic_visit(node)
            finally:
                self.suppress_shape_errors = old_suppress
            return
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        if self._assert_uses_empty_return(node.test):
            self._issue("unstated_return_assertion",
                        "asserts a return value for a contract callable that declares no return value")
        used = self._assert_names_as_value(node.test)
        for name in self.empty_return_vars:
            if name in used:
                self._issue("unstated_return_assertion",
                            f"asserts result {name!r} from a contract callable "
                            f"that declares no return value")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scoped_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scoped_function(node)

    def _visit_scoped_function(self, node) -> None:
        old_state = (
            self.class_vars, self.empty_return_vars,
            self.local_class_vars, self.module_alias, self.symbol_alias,
            self.exception_alias, self.shadowed_names, self.dynamic_names,
            self.pytest_names, self.pytest_helpers, self.current_function,
        )
        parent_shadowed = set(self.shadowed_names)
        # Local function definitions shadow imports in the enclosing scope.
        if node.name:
            self._clear_alias_for_name(node.name)
        self.class_vars = {}
        self.local_class_vars = {}
        self.empty_return_vars = set()
        self.module_alias = dict(self.module_alias)
        self.symbol_alias = dict(self.symbol_alias)
        self.exception_alias = dict(self.exception_alias)
        self.shadowed_names = set(parent_shadowed)
        self.dynamic_names = set(self.dynamic_names)
        self.pytest_helpers = set(self.pytest_helpers)
        arg_names = [a.arg for a in
                     list(node.args.posonlyargs) + list(node.args.args)
                     + list(node.args.kwonlyargs)]
        if node.args.vararg:
            arg_names.append(node.args.vararg.arg)
        if node.args.kwarg:
            arg_names.append(node.args.kwarg.arg)
        for arg in arg_names:
            self.shadowed_names.add(arg)
            self.dynamic_names.add(arg)
            self.symbol_alias.pop(arg, None)
            self.module_alias.pop(arg, None)
            self.exception_alias.pop(arg, None)
        self.current_function = node.name
        try:
            self.generic_visit(node)
        finally:
            (self.class_vars, self.empty_return_vars,
             self.local_class_vars, self.module_alias, self.symbol_alias,
             self.exception_alias, self.shadowed_names, self.dynamic_names,
             self.pytest_names, self.pytest_helpers,
             self.current_function) = old_state


def _collect_local_functions(tree: ast.Module) -> dict[str, ast.AST]:
    out: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(node.name, node)
    return out


def _collect_local_classes(tree: ast.Module) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        methods: dict[str, str] = {}
        for base in node.bases:
            base_name = base.id if isinstance(base, ast.Name) else ""
            if base_name in out:
                methods.update(out[base_name])
            elif base_name and base_name != "object":
                methods["__unknown_base__"] = base_name
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if item.name.startswith("__") and item.name != "__call__":
                    continue
                try:
                    args = ast.unparse(item.args)
                except (ValueError, TypeError, AttributeError):
                    args = ""
                methods[item.name] = f"{item.name}({args})"
            elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                value = item.value
                if isinstance(value, ast.Lambda):
                    targets = (item.targets if isinstance(item, ast.Assign)
                               else [item.target])
                    for target in targets:
                        if isinstance(target, ast.Name):
                            try:
                                args = ast.unparse(value.args)
                            except (ValueError, TypeError, AttributeError):
                                args = ""
                            methods[target.id] = f"{target.id}({args})"
        out[node.name] = methods
    return out


def check_test_code_conformance(code: str, test_name: str, contract: object,
                                invariants: object) -> dict:
    issues: list[dict] = []
    warnings: list[dict] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"ok": False, "blocking": [{
            "test": test_name, "rule": "syntax_error",
            "message": f"syntax error: {exc.msg}"}],
            "warnings": [], "checked": True}
    index = _contract_index(contract)
    exc_ctx = _allowed_exception_context(contract, invariants)
    invs = (list(invariants) if isinstance(invariants, (list, tuple))
            else [invariants] if isinstance(invariants, dict) else [])
    inv_text = " ".join(_text(i.get("statement")) for i in invs if isinstance(i, dict))
    local_functions = _collect_local_functions(tree)
    visitor = _ConformanceVisitor(test_name, index, exc_ctx, inv_text,
                                  issues, warnings,
                                  local_classes=_collect_local_classes(tree),
                                  local_functions=local_functions)
    # Bind imports first so helper/TypeError analysis can resolve pytest and
    # contract symbol aliases before any helper body is visited.
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            visitor.visit(stmt)
    visitor._register_type_error_helpers(tree.body, set())
    visitor.visit(tree)
    # Deduplicate identical issue messages produced by repeated nodes.
    seen: set[tuple] = set()
    unique: list[dict] = []
    for item in issues:
        key = (item.get("test"), item.get("rule"), item.get("message"))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return {"ok": not unique, "blocking": unique, "warnings": warnings,
            "checked": True}


def check_test_conformance(tests: list[dict], contract: object,
                           invariants: object) -> dict:
    """Check generated tests against public contract/invariant facts only."""
    blocking: list[dict] = []
    warnings: list[dict] = []
    checked = 0
    for test_entry in tests or []:
        if not isinstance(test_entry, dict):
            continue
        name = _text(test_entry.get("name")) or "test"
        code = str(test_entry.get("code") or "")
        checked += 1
        result = check_test_code_conformance(code, name, contract, invariants)
        blocking.extend(result["blocking"])
        warnings.extend(result["warnings"])
    return {
        "ok": not blocking,
        "blocking": blocking,
        "warnings": warnings,
        "checked_tests": checked,
        "checked": checked > 0,
    }
