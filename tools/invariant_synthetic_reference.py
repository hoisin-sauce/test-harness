"""Synthetic reference material + critique loop (experimental candidate).

A first model role synthesizes an explicit behavioral reference from the
invariant (and source/API card when allowed); a second critic role reviews it
against the invariant/source for contradictions and missing edge obligations;
the corrected material is then added to the test-generation prompt.

No gold tests or gold mutants are inputs; held-out gold remains grading-only.
"""
from __future__ import annotations

import ast
import builtins
import json
import re
import sys
from pathlib import Path

import invariant_tests as it

_BUILTIN_NAMES = set(dir(builtins))


def _statement_api_symbols(inv: dict) -> list[str]:
    """Public API-like identifiers explicitly named by the invariant statement.

    Only generic naming conventions are required: ALL_CAPS constants and
    names written as calls (`name(...)`). Everything else is handled by
    target/covers.
    """
    stmt = str(inv.get("statement") or "")
    out: list[str] = []
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stmt):
        if tok in _BUILTIN_NAMES or re.fullmatch(r"[A-Za-z]\d+", tok):
            continue
        if (("_" in tok and tok.isupper())
                or tok.endswith(("Error", "Exception"))
                or re.search(r"\b" + re.escape(tok) + r"\s*\(", stmt)):
            if tok not in out:
                out.append(tok)
    return out


def _statement_named_identifiers(inv: dict) -> list[str]:
    """Identifiers literally written in the invariant statement."""
    stmt = str(inv.get("statement") or "")
    out: list[str] = []
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stmt):
        if tok in _BUILTIN_NAMES or len(tok) < 3:
            continue
        if ("_" in tok or (tok.isupper() and len(tok) > 1)
                or re.search(r"[a-z][A-Z]", tok)):
            if tok not in out:
                out.append(tok)
    return out


def _allowed_public_names(inv: dict) -> set[str]:
    """Public classes/functions/methods explicitly justified by invariant."""
    names: set[str] = set()
    target = str(inv.get("target") or "")
    qual = target.split(":", 1)[1] if ":" in target else target
    names.update(p for p in qual.split(".") if p)
    for c in inv.get("covers") or []:
        raw = str(c).strip().split("(")[0]
        names.update(p for p in raw.split(".") if p)
    names.update(_statement_api_symbols(inv))
    stmt = str(inv.get("statement") or "")
    for m in re.finditer(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", stmt):
        names.add(m.group(1))
    api_verbs = (
        "is", "are", "returns", "raises", "masks", "never", "must",
        "always", "has", "have", "holds", "honours", "accepts", "rejects",
        "assigns", "stores", "keeps", "uses", "allows", "evicts", "deletes",
        "removes", "provides", "exposes", "supports", "ignores", "truncates",
    )
    for m in re.finditer(
            r"\b([a-z_][a-z0-9_]*)\b(?=\s+(?:" + "|".join(api_verbs)
            + r")\b)", stmt):
        names.add(m.group(1))
    # Allow natural snake_case names of two adjacent lowercase invariant words
    # (e.g. "identity key" -> identity_key).
    words = re.findall(r"[A-Za-z][A-Za-z0-9_]*", stmt)
    for a, b in zip(words, words[1:]):
        if (a.isalpha() and b.isalpha() and a.islower() and b.islower()):
            names.add(f"{a}_{b}")
    return names

SYNTH_SYS = (
    "You build an explicit SYNTHETIC REFERENCE MATERIAL bundle for one "
    "invariant. Given the invariant and (when provided) the target API/source, "
    "produce: the exact public contract, state transitions, return values/"
    "types, exception classes and when each is raised, defaults/None/falsy "
    "rules, ordering/normalization rules, copy/alias behavior, a concrete "
    "edge-case matrix (input -> expected result/exception), AND a complete "
    "self-contained Python module `implementation_source` that implements the "
    "target module according to the invariant and given API signatures. "
    "Derive the API strictly from the invariant text, target and covers: use "
    "the exact parameter/keyword/method/class/constant spellings mentioned, "
    "preserve parameter order as named or implied, and use the stated "
    "defaults. Optional modes/flags described by the invariant become keyword "
    "parameters with stated defaults unless persistent state is stated. "
    "Prefer plain built-in containers and simple structures over custom "
    "wrapper classes. Do not rename invariant nouns, add extra parameters, "
    "add unrequested public helper methods, or add validation branches that "
    "the invariant does not state; make internal helpers underscore-private. "
    "Identifiers written in ALL_CAPS in the invariant are module-level "
    "constants (define them as named constants), not record fields or "
    "parameters; lowercase singular nouns written in the invariant are the "
    "exact field/key names, so do not add suffixes or synonyms. Define every "
    "function, class and constant named in the invariant statement (including "
    "snake_case operations), not only those in target/covers. If the invariant "
    "does not state a return value for a mutator, omit that return contract "
    "and return None rather than inventing an event/object structure. For "
    "stateful classes, expose observable state through plain public "
    "attributes/accessors named after invariant nouns instead of only private "
    "underscore containers. When a named mapping constant is used for "
    "ranking/lookup, define that mapping and use its entries rather than "
    "fabricating a numeric field. Never invent APIs "
    "absent from the target; if source is not provided, "
    "make only assumptions forced by the invariant/API signatures and flag "
    "uncertainty. Reply with ONLY JSON: "
    '{"semantics":"...", "public_contract":["..."], "state_model":"...", '
    '"edge_cases":[{"input":"...", "expected":"...", "why":"..."}], '
    '"uncertainties":["..."], "implementation_source":"def ..."}'
)

CRITIC_SYS = (
    "You audit SYNTHETIC REFERENCE MATERIAL against the invariant and target "
    "API/source. Find contradictions, invented behavior, missed edge classes "
    "(validation/type/bool/None/falsy, exact boundaries, ordering/case/"
    "whitespace, copy/alias, state transitions/resets, exhaustion/counts, "
    "cross-function composition), and bugs in implementation_source. Return a "
    "corrected spec AND corrected complete implementation_source. Reply with ONLY "
    'JSON: {"issues":["..."], "corrected_reference": {"semantics":"...", '
    '"public_contract":["..."], "state_model":"...", '
    '"edge_cases":[{"input":"...","expected":"...","why":"..."}], '
    '"uncertainties":["..."], "implementation_source":"def ..."}}'
)


CODE_SYS = (
    "You write a complete, self-contained Python module that implements the "
    "target API for one invariant. Reply with ONLY raw Python source code: no "
    "markdown fences, no JSON, no prose. Define every public class/function/"
    "constant required by TARGET, COVERS, and the invariant statement. Derive "
    "the API strictly from the invariant text and target/covers: use the exact "
    "parameter/keyword/method/class/constant spellings mentioned, preserve "
    "parameter order as named or implied, and use the stated defaults. "
    "Optional modes/flags described by the invariant become keyword "
    "parameters with stated defaults unless persistent state is stated. "
    "Prefer plain built-in containers and simple structures over custom "
    "wrapper classes. Do not rename invariant nouns, add extra parameters, "
    "add unrequested public helper methods, or add validation branches that "
    "the invariant does not state; make internal helpers underscore-private. "
    "Identifiers written in ALL_CAPS in the invariant are module-level "
    "constants (define them as named constants), not record fields or "
    "parameters; lowercase singular nouns written in the invariant are the "
    "exact field/key names, so do not add suffixes or synonyms. Define every "
    "function, class and constant named in the invariant statement (including "
    "snake_case operations), not only target/covers. If the invariant does "
    "not state a return value for a mutator, return None rather than "
    "inventing an event/object structure. For stateful classes, expose "
    "observable state through plain public attributes/accessors named after "
    "invariant nouns instead of only private underscore containers. When a "
    "named mapping "
    "constant is used for ranking/lookup, define that mapping and use its "
    "entries rather than fabricating a numeric field. "
    "Implement the exact behavior, return types/values, ordering/normalization, "
    "copy/alias behavior, state transitions and exception classes described by "
    "the invariant. Use only the Python standard library; do not import "
    "third-party or network libraries. Keep the module importable on its own."
)

CODE_CRITIC_SYS = (
    "You audit a synthetic Python module against the invariant and synthetic "
    "reference spec. Find behavior bugs, wrong exception classes, missing "
    "validation/edge cases (None/falsy/type/empty/boundaries/ordering/case/"
    "whitespace/copy/alias/state/exhaustion/counts), signature mismatches, and "
    "contradictions with the invariant. Enforce minimal API discipline: use "
    "only the parameter/default/keyword/method/constant names stated or "
    "clearly implied by the invariant, preserve parameter order and stated "
    "defaults, remove extra parameters or public helpers that the invariant "
    "does not require (make internal helpers underscore-private), and do not "
    "add validation rules the invariant does not state. Reply with ONLY raw "
    "corrected complete Python source code: no markdown fences, no JSON, no "
    "prose. If you have audit notes, put them as leading comment lines "
    "starting with '# ISSUE: '."
)

def _context(inv: dict, ws: Path | None, include_source: bool,
             include_api_card: bool = True) -> str:
    parts = [f"INVARIANT {inv['id']}: {inv['statement']}\n"
             f"TARGET: {inv.get('target') or ''}\n"
             f"COVERS: {', '.join(inv.get('covers') or []) or '(none)'}"]
    named = _statement_named_identifiers(inv)
    if named:
        parts.append("IDENTIFIERS LITERALLY NAMED IN INVARIANT: "
                     + ", ".join(named))
    if include_source and ws is not None:
        targets = it.target_files(inv, ws)
        src = "\n\n".join(
            f"FILE {p.relative_to(ws).as_posix()}:\n"
            f"{p.read_text(encoding='utf-8', errors='replace')}"
            for p in targets)
        if src:
            parts.append("TARGET SOURCE:\n" + src)
    if include_api_card and ws is not None:
        card = it.api_card(inv, ws, include_metadata=include_source)
        if card:
            parts.append(card)
    return "\n\n".join(parts)


def parse_reference(text: object) -> dict | None:
    obj = it.json_obj_lenient(text)
    if not isinstance(obj, dict):
        return None
    if not any(k in obj for k in ("semantics", "public_contract", "edge_cases",
                                  "state_model", "implementation_source")):
        return None
    return {
        "semantics": str(obj.get("semantics") or "")[:2000],
        "public_contract": [str(x)[:300] for x in (obj.get("public_contract") or [])[:20]],
        "state_model": str(obj.get("state_model") or "")[:2000],
        "edge_cases": [c for c in (obj.get("edge_cases") or [])[:30] if isinstance(c, dict)],
        "uncertainties": [str(x)[:300] for x in (obj.get("uncertainties") or [])[:12]],
        "implementation_source": str(obj.get("implementation_source") or ""),
    }


def build_synthesis_prompt(inv: dict, ws: Path | None, *,
                           include_source: bool = True,
                           include_api_card: bool = True) -> list[dict]:
    user = (_context(inv, ws, include_source, include_api_card)
            + "\n\nWrite the synthetic reference material JSON now.")
    return [{"role": "system", "content": SYNTH_SYS},
            {"role": "user", "content": user}]


def build_reference_critic_prompt(inv: dict, ws: Path | None, reference: dict,
                                  *, include_source: bool = True,
                                  include_api_card: bool = True) -> list[dict]:
    user = (_context(inv, ws, include_source, include_api_card)
            + "\n\nSYNTHETIC REFERENCE TO AUDIT:\n"
            + json.dumps(reference, ensure_ascii=False)[:9000]
            + "\n\nReply with the audit + corrected reference JSON now.")
    return [{"role": "system", "content": CRITIC_SYS},
            {"role": "user", "content": user}]


def generate_synthetic_reference(chat_fn, inv: dict, ws: Path | None, *,
                                 include_source: bool = True,
                                 include_api_card: bool = True,
                                 n_predict: int = 2000) -> dict:
    try:
        res = chat_fn(build_synthesis_prompt(
            inv, ws, include_source=include_source,
            include_api_card=include_api_card), int(n_predict))
        ref = parse_reference(res.get("content") or "")
    except Exception as exc:  # pragma: no cover
        return {"reference": None, "raw_tail": "", "error": str(exc)[:200]}
    return {"reference": ref,
            "raw_tail": "" if ref else str((res or {}).get("content") or "")[-400:]}


def critique_and_revise_reference(chat_fn, inv: dict, reference: dict,
                                  ws: Path | None, *, include_source: bool = True,
                                  include_api_card: bool = True,
                                  n_predict: int = 2000) -> dict:
    if not reference:
        return {"issues": [], "reference": None, "status": "no_reference"}
    try:
        res = chat_fn(build_reference_critic_prompt(
            inv, ws, reference, include_source=include_source,
            include_api_card=include_api_card), int(n_predict))
        obj = it.json_obj_lenient(res.get("content") or "")
    except Exception as exc:  # pragma: no cover
        return {"issues": [], "reference": reference,
                "status": "error", "error": str(exc)[:200]}
    if not isinstance(obj, dict):
        return {"issues": [], "reference": reference, "status": "unparsed"}
    corrected = parse_reference(json.dumps(obj.get("corrected_reference") or {}))
    issues = [str(x)[:300] for x in (obj.get("issues") or [])[:12]]
    return {"issues": issues, "reference": corrected or reference,
            "status": "revised" if corrected else "issues_only"}


def _spec_for_code(reference: dict | None) -> str:
    ref = reference if isinstance(reference, dict) else {}
    slim = {
        "semantics": ref.get("semantics") or "",
        "public_contract": ref.get("public_contract") or [],
        "state_model": ref.get("state_model") or "",
        "edge_cases": (ref.get("edge_cases") or [])[:20],
        "uncertainties": ref.get("uncertainties") or [],
    }
    return json.dumps(slim, ensure_ascii=False)[:5000]


def _target_rel(inv: dict) -> str:
    mod = str(inv.get("target") or "").split(":")[0].strip()
    return (mod.replace(".", "/") + ".py") if mod else "module.py"


def build_implementation_prompt(inv: dict, reference: dict | None,
                                ws: Path | None = None, *,
                                include_source: bool = False,
                                include_api_card: bool = False) -> list[dict]:
    user = (_context(inv, ws, include_source, include_api_card)
            + f"\n\nMODULE PATH: {_target_rel(inv)}"
            + "\n\nSYNTHETIC REFERENCE SPEC (use only where consistent with "
              "the invariant):\n" + _spec_for_code(reference)
            + "\n\nReply with the complete raw Python module source now.")
    return [{"role": "system", "content": CODE_SYS},
            {"role": "user", "content": user}]


def build_implementation_critic_prompt(inv: dict, reference: dict | None,
                                       source: str, ws: Path | None = None, *,
                                       include_source: bool = False,
                                       include_api_card: bool = False) -> list[dict]:
    user = (_context(inv, ws, include_source, include_api_card)
            + f"\n\nMODULE PATH: {_target_rel(inv)}"
            + "\n\nSYNTHETIC REFERENCE SPEC:\n" + _spec_for_code(reference)
            + "\n\nCURRENT SYNTHETIC MODULE SOURCE:\n" + str(source or "")[:8000]
            + "\n\nReply with the corrected complete raw Python source now.")
    return [{"role": "system", "content": CODE_CRITIC_SYS},
            {"role": "user", "content": user}]


def strip_code_response(text: object) -> str:
    """Extract raw Python source from a model reply (fences/prose tolerated)."""
    t = text if isinstance(text, str) else ("" if text is None else str(text))
    t = t.strip()
    if not t:
        return ""
    # Some models still wrap source in JSON despite instructions.
    if t.startswith("{"):
        obj = it.json_obj_lenient(t)
        if isinstance(obj, dict):
            for k in ("implementation_source", "source", "code"):
                if isinstance(obj.get(k), str) and obj[k].strip():
                    t = obj[k].strip()
                    break
    m = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", t,
                  re.DOTALL | re.IGNORECASE)
    if m:
        t = m.group(1).strip()
    else:
        lines = t.splitlines()
        start = 0
        code_line = re.compile(
            r"^\s*(?:#|\"\"\"|'''|(?:async\s+)?def\s|class\s|import\s|from\s|@"
            r"|[A-Za-z_]\w*\s*=)")
        for i, ln in enumerate(lines):
            if code_line.match(ln):
                start = i
                break
        t = "\n".join(lines[start:]).strip()
    # Drop standalone markdown fence lines (e.g. trailing ``` from the model).
    t = "\n".join(ln for ln in t.splitlines()
                  if not re.match(r"^\s*```", ln)).strip()
    return (t.rstrip() + "\n") if t else ""


def _defined_symbols(code: str) -> tuple[set[str], dict[str, set[str]], set[str]]:
    tree = ast.parse(code)
    top: set[str] = set()
    methods: dict[str, set[str]] = {}
    any_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            top.add(node.name)
            if isinstance(node, ast.ClassDef):
                methods[node.name] = {
                    n.name for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        elif isinstance(node, ast.Assign):
            for tg in node.targets:
                if isinstance(tg, ast.Name):
                    top.add(tg.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target,
                                                            ast.Name):
            top.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                top.add(a.asname or a.name.split(".")[0])
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            any_names.add(node.name)
        elif isinstance(node, ast.arg):
            any_names.add(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            any_names.add(node.value)
        elif isinstance(node, ast.Name):
            any_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            any_names.add(node.attr)
    return top, methods, any_names


def demote_extra_public_helpers(code: str, inv: dict) -> tuple[str, list[str]]:
    """Prefix underscore onto internal public helpers the invariant never named."""
    if not str(code or "").strip():
        return code, []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []
    allowed = _allowed_public_names(inv)
    extra_funcs: set[str] = set()
    extra_classes: set[str] = set()
    extra_methods: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_") and node.name not in allowed:
                extra_funcs.add(node.name)
        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("_") and node.name not in allowed:
                extra_classes.add(node.name)
            for m in node.body:
                if (isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and not m.name.startswith("_")
                        and m.name not in allowed):
                    extra_methods.add(m.name)
    if not extra_funcs and not extra_methods and not extra_classes:
        return code, []
    func_map = {n: "_" + n for n in extra_funcs}
    class_map = {n: "_" + n for n in extra_classes}
    method_map = {n: "_" + n for n in extra_methods}

    class _Renamer(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            node = self.generic_visit(node)
            if node.name in func_map:
                node.name = func_map[node.name]
            elif node.name in method_map:
                node.name = method_map[node.name]
            return node

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, node):
            node = self.generic_visit(node)
            if node.name in class_map:
                node.name = class_map[node.name]
            return node

        def visit_Name(self, node):
            if node.id in func_map:
                node.id = func_map[node.id]
            elif node.id in class_map:
                node.id = class_map[node.id]
            return node

        def visit_Attribute(self, node):
            node = self.generic_visit(node)
            if node.attr in method_map:
                node.attr = method_map[node.attr]
            return node

    tree = _Renamer().visit(tree)
    ast.fix_missing_locations(tree)
    try:
        out = ast.unparse(tree).rstrip() + "\n"
    except Exception:
        return code, []
    return out, sorted(extra_funcs | extra_methods | extra_classes)


def validate_implementation(inv: dict, code: str) -> list[str]:
    """Static checks: compilable module defining target/covered symbols."""
    if not str(code or "").strip():
        return ["empty implementation_source"]
    try:
        top, methods, any_names = _defined_symbols(code)
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax: {exc}"]
    except Exception as exc:
        return [f"parse_error: {exc}"]
    errs: list[str] = []
    bad_imports: set[str] = set()
    for node in ast.walk(tree):
        roots: list[str] = []
        if isinstance(node, ast.Import):
            for a in node.names:
                full = a.name
                if full == "urllib.parse" or full.startswith("urllib.parse."):
                    continue
                roots.append(full.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module == "urllib.parse" or node.module.startswith(
                    "urllib.parse."):
                continue
            roots = [node.module.split(".")[0]]
        for root in roots:
            if root in it.BANNED_IMPORTS or (
                    root not in sys.stdlib_module_names and root not in top):
                bad_imports.add(root)
    for root in sorted(bad_imports):
        errs.append(f"non-stdlib/network import {root}")
    target = str(inv.get("target") or "")
    qual = target.split(":", 1)[1] if ":" in target else target
    parts = [p for p in qual.split(".") if p]
    if parts:
        first = parts[0]
        if first not in top:
            errs.append(f"missing target symbol {first}")
        elif len(parts) >= 2:
            if first in methods:
                if parts[1] not in methods[first]:
                    errs.append(f"missing target member {first}.{parts[1]}")
            elif parts[1] not in any_names:
                errs.append(f"missing target member {parts[1]}")
    for c in inv.get("covers") or []:
        name = str(c).strip().split("(")[0].strip()
        if not name or re.fullmatch(r"[A-Za-z]\d+", name):
            continue
        parts = [p for p in name.split(".") if p]
        first = parts[0]
        if first not in top and first not in any_names:
            errs.append(f"missing covered symbol {name}")
        elif len(parts) >= 2 and first in methods and parts[1] not in methods[first]:
            errs.append(f"missing covered member {first}.{parts[1]}")
    allowed = _allowed_public_names(inv)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)) and not node.name.startswith("_"):
            if node.name not in allowed:
                errs.append(
                    f"extra public helper {node.name} not required by invariant")
        if isinstance(node, ast.ClassDef):
            for m in node.body:
                if (isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and not m.name.startswith("_")):
                    if m.name not in allowed:
                        errs.append(
                            f"extra public helper {node.name}.{m.name} not "
                            "required by invariant")
    return errs


def _issue_comments(code: str) -> list[str]:
    out = []
    for ln in str(code or "").splitlines():
        m = re.match(r"^\s*#\s*ISSUE:\s*(.+)$", ln, re.IGNORECASE)
        if m:
            out.append(m.group(1).strip()[:300])
    return out[:12]


def synthesize_implementation(chat_fn, inv: dict, reference: dict | None,
                              ws: Path | None = None, *,
                              include_source: bool = False,
                              include_api_card: bool = False,
                              n_predict: int = 3400) -> dict:
    """Generate + statically validate a synthetic module, with one repair."""
    msgs = build_implementation_prompt(
        inv, reference, ws, include_source=include_source,
        include_api_card=include_api_card)
    attempts = []
    code = ""
    try:
        res = chat_fn(msgs, int(n_predict))
        raw = str((res or {}).get("content") or "")
        code = strip_code_response(raw)
        code, demoted = demote_extra_public_helpers(code, inv)
        errs = validate_implementation(inv, code)
        attempts.append({"stage": "initial", "chars": len(code),
                         "errors": errs, "demoted": demoted})
        if errs:
            prev_raw = raw
            for rnd in range(2):
                stage = "repair" if rnd == 0 else "repair2"
                repair = msgs + [
                    {"role": "assistant", "content": prev_raw[-1500:]},
                    {"role": "user", "content": (
                        "That module failed validation: " + "; ".join(errs)
                        + ". Reply again with ONLY one compact complete raw "
                          "Python module source (no fences/JSON/prose, no "
                          "duplicate module blocks) that defines the target "
                          "and covered symbols, removes extra public helpers "
                          "not required by the invariant (make internal "
                          "helpers private), and uses only standard-library "
                          "imports.")}]
                res2 = chat_fn(repair, int(n_predict))
                raw2 = str((res2 or {}).get("content") or "")
                code2 = strip_code_response(raw2)
                code2, demoted2 = demote_extra_public_helpers(code2, inv)
                errs2 = validate_implementation(inv, code2)
                attempts.append({"stage": stage, "chars": len(code2),
                                 "errors": errs2, "demoted": demoted2})
                if not errs2:
                    code, errs = code2, errs2
                    break
                if code2.strip():
                    code, errs = code2, errs2
                prev_raw = raw2
    except Exception as exc:  # pragma: no cover
        return {"source": code, "ok": False, "errors": [str(exc)[:200]],
                "attempts": attempts, "n_predict": int(n_predict)}
    return {"source": code, "ok": not errs, "errors": errs,
            "attempts": attempts, "n_predict": int(n_predict)}


def critique_implementation(chat_fn, inv: dict, reference: dict | None,
                            source: str, ws: Path | None = None, *,
                            include_source: bool = False,
                            include_api_card: bool = False,
                            n_predict: int = 3400) -> dict:
    """Critic returns corrected raw Python; keep only if it validates."""
    if not str(source or "").strip():
        return {"source": source, "status": "no_source", "issues": [],
                "validation": ["empty source"]}
    try:
        res = chat_fn(build_implementation_critic_prompt(
            inv, reference, source, ws, include_source=include_source,
            include_api_card=include_api_card), int(n_predict))
        raw = str((res or {}).get("content") or "")
    except Exception as exc:  # pragma: no cover
        return {"source": source, "status": "error", "issues": [],
                "error": str(exc)[:200], "validation": []}
    cand = strip_code_response(raw)
    cand, _demoted = demote_extra_public_helpers(cand, inv)
    errs = validate_implementation(inv, cand)
    issues = _issue_comments(raw)
    if errs or not cand.strip():
        return {"source": source, "status": "kept_original", "issues": issues,
                "validation": errs or ["empty candidate"]}
    return {"source": cand, "status": "revised", "issues": issues,
            "validation": []}


def build_blind_bundle(chat_fn, inv: dict, ws: Path | None = None, *,
                       include_source: bool = False,
                       include_api_card: bool = False,
                       n_spec: int = 1500, n_code: int = 3400) -> dict:
    """Two-phase oracle-free reference build: spec -> code -> code critic.

    Spec synthesis and critique use the existing JSON prompts; implementation
    synthesis/critique use raw Python prompts so truncation cannot silently
    drop `implementation_source`.
    """
    first = generate_synthetic_reference(
        chat_fn, inv, ws, include_source=include_source,
        include_api_card=include_api_card, n_predict=n_spec)
    ref = first.get("reference")
    crit = (critique_and_revise_reference(
        chat_fn, inv, ref, ws, include_source=include_source,
        include_api_card=include_api_card, n_predict=n_spec) if ref else {
            "reference": None, "issues": [], "status": "no_reference"})
    refined = crit.get("reference") or ref
    impl = synthesize_implementation(
        chat_fn, inv, refined, ws, include_source=include_source,
        include_api_card=include_api_card, n_predict=n_code)
    src = str(impl.get("source") or "")
    crit_impl = critique_implementation(
        chat_fn, inv, refined, src, ws, include_source=include_source,
        include_api_card=include_api_card, n_predict=n_code)
    if crit_impl.get("status") == "revised":
        src = str(crit_impl.get("source") or src)
        impl["ok"] = not validate_implementation(inv, src)
        impl["errors"] = validate_implementation(inv, src)
    if isinstance(refined, dict):
        refined = dict(refined, implementation_source=src)
    return {
        "reference": refined,
        "spec_synthesis": {"parsed": bool(ref)},
        "spec_critique": {"status": crit.get("status"),
                          "issues": crit.get("issues") or []},
        "implementation": impl,
        "implementation_source": src,
        "implementation_ok": bool(impl.get("ok")) and not validate_implementation(inv, src),
        "implementation_errors": validate_implementation(inv, src),
        "implementation_critique": {
            "status": crit_impl.get("status"),
            "issues": crit_impl.get("issues") or [],
            "validation": crit_impl.get("validation") or []},
    }


def append_reference_to_messages(msgs: list[dict],
                                 reference: dict | None) -> list[dict]:
    if not reference:
        return msgs
    slim = {k: v for k, v in reference.items() if k != "implementation_source"}
    card = ("SYNTHETIC REFERENCE SPEC (critique-reviewed; use it only where it "
            "agrees with the invariant/source):\n"
            + json.dumps(slim, ensure_ascii=False)[:5000])
    out = [dict(m) for m in msgs]
    marker = "Reply with the tests and counterexample mutations as JSON now."
    user = out[1]["content"]
    if marker in user:
        user = user.replace(marker, card + "\n\n" + marker)
    else:
        user += "\n\n" + card
    out[1]["content"] = user
    return out


def build_prompt_with_reference(inv: dict, ws: Path,
                                tests_per_invariant: int = 2,
                                reference: dict | None = None, *,
                                include_source: bool = True,
                                include_api_card: bool = True,
                                include_exemplar: bool = False,
                                synthetic_source: bool = False) -> list[dict]:
    msgs = it.build_generation_prompt(
        inv, ws, tests_per_invariant, include_source=include_source,
        include_api_card=include_api_card, include_exemplar=include_exemplar,
        synthetic_source=synthetic_source)
    return append_reference_to_messages(msgs, reference)
