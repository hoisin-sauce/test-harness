"""Test-blind static recovery for generated invariant tests.

Recovery uses only public contract/invariant metadata, generated test code, and
deterministic AST/structure/conformance diagnostics.  It never receives
held-out source, gold tests, visible probes, mutants, baseline tails, coverage
or evaluation results; any retry is still a test-blind authoring attempt.
"""
from __future__ import annotations

import ast
import copy
import json
import os
import re
from . import gate_policy as _gp
from . import recovery_guidance as _rg
from . import recovery_reasoning as _rr
from . import repair_budget as _rb

_MAX_DIAGNOSTICS = 20
_MAX_MESSAGE_CHARS = 2200
_MAX_REPLY_CHARS = 6000
_MAX_SNAPSHOT_CHARS = 16000
_MAX_SNAPSHOT_TESTS = 8
_COVERAGE_ROUNDS_ENV = "DESIGN_HELDOUT_STATIC_RECOVERY_COVERAGE_ROUNDS"
_DEFAULT_COVERAGE_ROUNDS = 1
_COVERAGE_RULES = _rb.COVERAGE_RULES
_SYNTAX_RULES = _rb.SYNTAX_RULES
_CONTRADICTION_RECONCILE = (
    "reconciliation: align or remove the conflicting literal/assertion so "
    "all assertions match the public rule, or fix the local helper if it "
    "disagrees with the public rule; do not add a third assertion"
)

def _text(value: object) -> str:
    return str(value or "").strip()

def _code_for_test(tests: object, name: str) -> str:
    if not name or not isinstance(tests, (list, tuple)):
        return ""
    for test in tests:
        if isinstance(test, dict) and _text(test.get("name")) == name:
            return str(test.get("code") or "")
    return ""

def _assertion_details(code: str, var_name: str) -> list[tuple[int, str]]:
    if not code:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        try:
            expr = ast.unparse(node.test)
        except (ValueError, TypeError, AttributeError, RecursionError):
            expr = ""
        out.append((int(getattr(node, "lineno", 0) or 0), expr))
    out.sort()
    if var_name:
        matched = [(ln, ex) for ln, ex in out if var_name in ex]
        if matched:
            out = matched
    return out[:8]

def _param_row_from_code(code: str) -> str:
    if not code:
        return ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call) or len(dec.args) < 2:
                continue
            func = dec.func
            fname = func.attr if isinstance(func, ast.Attribute) else (
                func.id if isinstance(func, ast.Name) else "")
            if fname != "parametrize":
                continue
            names_node = dec.args[0]
            names = [n.strip() for n in names_node.value.split(",")
                     if n.strip()] if (
                isinstance(names_node, ast.Constant)
                and isinstance(names_node.value, str)) else []
            try:
                rows = ast.literal_eval(dec.args[1])
            except (ValueError, TypeError, SyntaxError, MemoryError,
                    RecursionError):
                continue
            if not isinstance(rows, (list, tuple)) or not rows:
                continue
            row = rows[0]
            if len(names) == 1:
                return repr({names[0]: row})
            if isinstance(row, (list, tuple)) and len(row) == len(names):
                return repr(dict(zip(names, row)))
            return repr(row)
    return ""

def _contradiction_values(message: str, item: dict) -> list[str]:
    raw = item.get("conflicting_values")
    if raw is None:
        raw = item.get("values")
    out = [_text(x) for x in raw if _text(x)] \
        if isinstance(raw, (list, tuple)) else (
            [_text(raw)] if raw is not None and _text(raw) else [])
    if out:
        return out
    for marker, stops in (
            ("conflicting concrete values ",
             (" for parametrized inputs ", "; local helper", "; reconcile",
              " | ")),
            ("has conflicting expected values ",
             (" across tests", "; ", " | "))):
        if marker in message:
            tail = message.split(marker, 1)[1]
            for stop in stops:
                if stop in tail:
                    tail = tail.split(stop, 1)[0]
            if tail.strip():
                out.append(tail.strip())
            break
    if not out:
        out = list(dict.fromkeys(re.findall(r"\[[^\[\]]*\]", message)))[:8]
    return out

def _contradiction_row(message: str, item: dict, code: str) -> str:
    raw = item.get("row_inputs")
    if isinstance(raw, (dict, list, tuple)):
        return repr(raw)
    if raw is not None and _text(raw):
        return _text(raw)
    if item.get("env") is not None:
        return repr(item.get("env"))
    if "for parametrized inputs " in message:
        tail = message.split("for parametrized inputs ", 1)[1]
        for stop in ("; ", " | "):
            if stop in tail:
                tail = tail.split(stop, 1)[0]
        if tail.strip():
            return tail.strip()
    return _param_row_from_code(code)

def _enrich_contradiction(message: str, item: dict, code: str) -> str:
    if not message:
        return message
    parts: list[str] = []
    match = re.search(r"result\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
                      message)
    var_name = match.group(1) if match else ""
    assertions = _assertion_details(code, var_name)
    if not assertions:
        raw_assertions = (item.get("conflicting_assertions")
                          or item.get("assertions"))
        if isinstance(raw_assertions, (list, tuple)):
            for entry in raw_assertions[:8]:
                if isinstance(entry, dict):
                    expr = _text(entry.get("expression") or entry.get("expr")
                                 or entry.get("message"))
                    if expr:
                        assertions.append(
                            (int(entry.get("line") or 0), expr))
                elif _text(entry):
                    assertions.append((0, _text(entry)))
    if not assertions and item.get("line"):
        assertions = [(int(item.get("line") or 0),
                       _text(item.get("excerpt")) or "assertion")]
    if assertions:
        parts.append("conflicting assertions: " + "; ".join(
            f"line {ln}: `{expr}`" if ln else f"`{expr}`"
            for ln, expr in assertions))
    values = _contradiction_values(message, item)
    if values:
        parts.append("concrete values: " + ", ".join(values))
    row = _contradiction_row(message, item, code)
    if row:
        parts.append("row inputs: " + row)
    parts.append(_CONTRADICTION_RECONCILE)
    return message + " | " + " | ".join(parts)

def _compact_issue(item: object, tests: object = None) -> dict | None:
    if not isinstance(item, dict):
        if _text(item):
            return {"test": "", "rule": "static_validation",
                    "message": _text(item)[:_MAX_MESSAGE_CHARS]}
        return None
    test = _text(item.get("test") or item.get("name"))
    rule = _text(item.get("rule") or item.get("id") or "static_validation")
    message = _text(item.get("message") or item.get("detail")
                    or item.get("evidence"))
    line = item.get("line")
    excerpt = _text(item.get("excerpt"))
    if line:
        message += f" (line {line})"
    if excerpt:
        message += f" [code: {excerpt}]"
    rule_low = rule.lower()
    if "contradict" in rule_low:
        code = _code_for_test(tests, test) or str(item.get("code") or "")
        message = _enrich_contradiction(message, item, code)
    if len(message) > _MAX_MESSAGE_CHARS:
        if "reconciliation:" in message:
            half = _MAX_MESSAGE_CHARS // 2
            message = message[:half] + " ... " + message[-half:]
        else:
            message = message[:_MAX_MESSAGE_CHARS]
    if not message:
        return None
    out = {"test": test, "rule": rule, "message": message}
    if line:
        out["line"] = line
    if excerpt:
        out["excerpt"] = excerpt[:160]
    if item.get("obligation_id"):
        out["obligation_id"] = _text(item.get("obligation_id"))
    if item.get("family"):
        out["family"] = _text(item.get("family"))
    severity = _text(item.get("severity"))
    if rule in _COVERAGE_RULES:
        severity = "coverage"
    if severity:
        out["severity"] = severity
    if isinstance(item.get("hard_blocking"), bool):
        out["hard_blocking"] = item["hard_blocking"]
    return out

def _is_syntax_issue(item: dict) -> bool:
    return _rb.is_syntax_issue(item)

def _preferred_syntax_issue(current: dict | None, candidate: dict) -> dict:
    if current is None:
        return candidate
    cur_msg = _text(current.get("message"))
    new_msg = _text(candidate.get("message"))
    cur_score = (len(cur_msg) > 25, len(cur_msg))
    new_score = (len(new_msg) > 25, len(new_msg))
    return candidate if new_score > cur_score else current

def compact_diagnostics(blocking: object, limit: int = _MAX_DIAGNOSTICS,
                        *, tests: object = None) -> list[dict]:
    """Normalize blocking diagnostics into compact public-only records."""
    if not isinstance(blocking, (list, tuple)):
        blocking = [blocking] if blocking else []
    normalized: list[dict] = []
    seen: set[tuple] = set()
    for item in blocking:
        compact = _compact_issue(item, tests)
        if compact is None:
            continue
        key = (compact["test"], compact["rule"],
               compact.get("obligation_id", ""), compact["message"])
        if key in seen:
            continue
        seen.add(key)
        normalized.append(compact)
    syntax_by_test: dict[str, dict] = {}
    for item in normalized:
        if _is_syntax_issue(item):
            tname = item.get("test") or ""
            syntax_by_test[tname] = _preferred_syntax_issue(
                syntax_by_test.get(tname), item)
    invalid_tests = set(syntax_by_test)
    if not invalid_tests:
        return normalized[:max(1, int(limit))]
    out: list[dict] = []
    for tname in sorted(syntax_by_test):
        syntax = dict(syntax_by_test[tname])
        syntax["rule"] = "syntax_error"
        syntax["severity"] = "blocking"
        out.append(syntax)
    for item in normalized:
        if _is_syntax_issue(item):
            continue
        if item.get("test") in invalid_tests:
            continue
        if not _gp.is_hard_blocker(item) and (
                item.get("severity") == "coverage"
                or item.get("rule") in _COVERAGE_RULES
                or item.get("rule") == "parse_or_empty"):
            continue
        out.append(item)
    return out[:max(1, int(limit))]

def coverage_only_blockers(blocking: object) -> bool:
    """True when every remaining blocker is soft/advisory coverage debt."""
    total = len(blocking) if isinstance(blocking, (list, tuple)) else 1
    items = compact_diagnostics(blocking, limit=max(1, total))
    return _gp.all_soft(items)

def _coverage_round_limit(override: int | None = None) -> int:
    if override is not None:
        try:
            return max(0, int(override))
        except (TypeError, ValueError):
            return _DEFAULT_COVERAGE_ROUNDS
    raw = os.environ.get(_COVERAGE_ROUNDS_ENV)
    if raw is None or not str(raw).strip():
        return _DEFAULT_COVERAGE_ROUNDS
    try:
        return max(0, int(str(raw).strip()))
    except (TypeError, ValueError):
        return _DEFAULT_COVERAGE_ROUNDS

def build_static_diagnostics(blocking: object,
                             limit: int = _MAX_DIAGNOSTICS,
                             *, tests: object = None) -> str:
    """Render a compact static-diagnostic block with no held-out information."""
    items = compact_diagnostics(blocking, limit=limit, tests=tests)
    lines = [
        "STATIC CONTRACT/GATE DIAGNOSTICS (public contract/invariant/code "
        "checks only; no implementation was inspected or executed):",
    ]
    if not items:
        lines.append("- (none)")
    for item in items:
        prefix = f"- {item['test']}: " if item["test"] else "- "
        line = f"{prefix}rule={item['rule']}: {item['message']}"
        oid = item.get("obligation_id")
        if oid and oid not in item["message"]:
            line += f" [obligation_id={oid}]"
        lines.append(_rg.decorate_diagnostic(line, item))
    return "\n".join(lines)

def _signature_message(item: dict) -> str:
    return _rb.signature_message(item)


def _normalize_signature_message(message: str) -> str:
    return _rb.normalize_signature_message(message)


def _signature(blocking: object) -> tuple:
    total = len(blocking) if isinstance(blocking, (list, tuple)) else 1
    items = compact_diagnostics(blocking, limit=max(1, total))
    return _rb.signature(items)


def _blocker_family_keys(blocking: object) -> set[tuple]:
    total = len(blocking) if isinstance(blocking, (list, tuple)) else 1
    items = compact_diagnostics(blocking, limit=max(1, total))
    return _rb.blocker_family_keys(items)


def _blocker_family_labels(keys: set[tuple]) -> list[str]:
    return _rb.blocker_family_labels(keys)

def _targeted_names(blocking: object) -> list[str]:
    total = len(blocking) if isinstance(blocking, (list, tuple)) else 1
    out: list[str] = []
    for item in compact_diagnostics(blocking, limit=max(1, total)):
        name = _text(item.get("test"))
        if name and name not in out:
            out.append(name)
    return out

def _code_snapshots(tests: object, blocking: object) -> dict[str, str]:
    """Bounded per-attempt full-code snapshots for diagnostic-targeted tests."""
    names = _targeted_names(blocking)
    by_name: dict[str, str] = {}
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        name = _text(test.get("name"))
        code = test.get("code")
        if name and name not in by_name and isinstance(code, str):
            by_name[name] = code
    out: dict[str, str] = {}
    used = 0
    for name in names:
        code = by_name.get(name)
        if not code:
            continue
        if len(out) >= _MAX_SNAPSHOT_TESTS:
            break
        if out and used + len(code) > _MAX_SNAPSHOT_CHARS:
            break
        out[name] = code
        used += len(code)
        if used >= _MAX_SNAPSHOT_CHARS:
            break
    return out

def _previous_test_inventory(tests: object) -> str:
    lines = ["Previous generated tests (existing inventory):"]
    for item in tests or []:
        if not isinstance(item, dict):
            continue
        name = _text(item.get("name"))
        if not name:
            continue
        intent = _text(item.get("intent"))
        group = _text(item.get("group"))
        suffix = []
        if group:
            suffix.append(f"group={group}")
        if intent:
            suffix.append(f"intent={intent}")
        lines.append(f"- {name}" + (f" ({', '.join(suffix)})" if suffix else ""))
    if len(lines) == 1:
        return ""
    return "\n".join(lines)

def _reply_is_parseable_reply(raw: object) -> bool:
    from ..prompts import json_obj_lenient
    try:
        obj = json_obj_lenient(str(raw or ""))
    except (ValueError, TypeError, RecursionError):
        return False
    return isinstance(obj, dict) and bool(obj)

def _compact_test_record(item: object) -> dict | None:
    if not isinstance(item, dict):
        return None
    out: dict = {}
    for key in ("name", "kind", "intent", "group"):
        val = _text(item.get(key))
        if val:
            out[key] = val[:240]
    covers = item.get("covers")
    if isinstance(covers, str):
        covers = [covers]
    if isinstance(covers, (list, tuple)):
        vals = [str(x).strip()[:200] for x in covers
                if str(x).strip()][:24]
        if vals:
            out["covers"] = vals
    if isinstance(item.get("code"), str):
        out["code"] = item["code"]
    if isinstance(item.get("parametrize"), dict):
        out["parametrize"] = item["parametrize"]
    return out or None

def _bounded_compact_json(compact: dict, max_chars: int,
                          preserve_names: object = ()) -> str:
    def _dump(value: object) -> str:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

    text = _dump(compact)
    if len(text) <= max_chars:
        return text
    list_key = next(
        (key for key in ("tests", "patches")
         if isinstance(compact.get(key), list)), "")
    if not list_key:
        return text
    records = [dict(rec) for rec in compact[list_key]
               if isinstance(rec, dict)]
    preserve = set(preserve_names or ())
    kept = [dict(rec) for rec in records if rec.get("name") in preserve]
    if kept:
        others = [dict(rec) for rec in records
                  if rec.get("name") not in preserve]
        for rec in others:
            rec.pop("code", None)
        included: list[dict] = []
        for rec in others:
            candidate = kept + included + [rec]
            if len(_dump({list_key: candidate})) <= max_chars:
                included.append(rec)
        if included:
            return _dump({list_key: kept + included})
        return _dump({list_key: kept})
    shrunk: list[dict] = []
    for cap in (1200, 600, 300, 120, 0):
        shrunk = []
        for rec in records:
            item = dict(rec)
            code = item.get("code")
            if isinstance(code, str):
                if cap <= 0:
                    item.pop("code", None)
                elif len(code) > cap:
                    item["code"] = (
                        code[:cap]
                        + "\n# ... code shortened for recovery context ...")
            shrunk.append(item)
        candidate = _dump({list_key: shrunk})
        if len(candidate) <= max_chars:
            return candidate
    while shrunk and len(_dump({list_key: shrunk})) > max_chars:
        shrunk.pop()
    return _dump({list_key: shrunk})

def _compact_reply_context(raw_text: str,
                           max_chars: int = _MAX_REPLY_CHARS,
                           preserve_names: object = ()) -> str | None:
    from ..prompts import json_obj_lenient
    try:
        obj = json_obj_lenient(raw_text)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(obj, dict) or not obj:
        return None
    compact: dict = {}
    for key in ("tests", "patches"):
        raw_list = obj.get(key)
        if not isinstance(raw_list, list):
            continue
        records = [rec for rec in (_compact_test_record(x)
                                   for x in raw_list) if rec is not None]
        compact[key] = records
    if not compact:
        return None
    return _bounded_compact_json(compact, max_chars,
                                 preserve_names=preserve_names)

def _current_suite_context(tests: object, blocking: object,
                           max_chars: int = _MAX_REPLY_CHARS) -> str:
    records = [rec for rec in (_compact_test_record(t)
                               for t in (tests or [])) if rec is not None]
    if not records:
        return ""
    return _bounded_compact_json(
        {"tests": records}, max_chars,
        preserve_names=_targeted_names(blocking))

def _reply_context(raw_text: str, previous_tests: object,
                   blocking: object = None) -> str:
    preserve = _targeted_names(blocking) if blocking else []
    compact = _compact_reply_context(raw_text, preserve_names=preserve)
    if compact is not None:
        return compact
    if previous_tests:
        current = _current_suite_context(previous_tests, blocking)
        if current:
            return current
        return _previous_test_inventory(previous_tests)
    return "(previous reply was not valid JSON; regenerate a complete JSON object)"

def build_recovery_messages(original_messages: list[dict],
                            raw_reply: object,
                            blocking: object,
                            previous_tests: object = None,
                            *, tests: object = None) -> list[dict]:
    """Append one public static-repair turn to the original conversation."""
    diagnostic_tests = tests if tests is not None else previous_tests
    diagnostics = build_static_diagnostics(
        blocking, tests=diagnostic_tests)
    reply = _reply_context(str(raw_reply or ""), previous_tests, blocking)
    instruction = (
        "Your previous generated tests failed static validation. Fix ALL "
        "diagnostics above using only the public contract and invariant. "
        "Do not invent new APIs, attributes, validation, return values, or "
        "exception classes, and do not change behavior not mentioned in a "
        "diagnostic. Combine literal-variation tests into "
        "@pytest.mark.parametrize or a looped case table where requested. "
        "Do not repeat existing tests; add concise tests for every missing "
        "symbol or clause named in the diagnostics. Keep each test compact and "
        "avoid duplicating near-identical functions. Follow each diagnostic hint line and the system prompt's test-local helper-class and snapshot guidance. "
        "For parametrize or coverage diagnostics you may return either the "
        'complete JSON {"tests": [...]} object or a patch-only object '
        '{"patches": [{"name": "test_name", "code": "complete corrected or '
        'new test function code with decorator"}]}; a patch name that already '
        "exists replaces that test, and a new test name appends a new test. "
        "Include intent, covers and group metadata on any replaced or added "
        "test when needed. Reply with ONLY one complete valid JSON object."
    )
    prior = ([{"role": "assistant", "content": reply}] if reply else [])
    return list(original_messages) + prior + [
        {"role": "user",
         "content": diagnostics + "\n\n" + instruction},
    ]

def build_coverage_recovery_messages(
        original_messages: list[dict], raw_reply: object, blocking: object,
        previous_tests: object = None) -> list[dict]:
    """Build a compact coverage/metadata-only repair turn without the full prompt."""
    diagnostics = build_static_diagnostics(blocking, tests=previous_tests)
    reply = _reply_context(str(raw_reply or ""), previous_tests, blocking)
    inventory = _previous_test_inventory(previous_tests)
    system_messages = [
        dict(msg) for msg in (original_messages or [])
        if isinstance(msg, dict) and msg.get("role") == "system"][:1]
    instruction = (
        "Coverage/metadata recovery only. Your previous generated tests failed "
        "static coverage or metadata validation (diagnostics above). Fix ALL "
        "diagnostics using only the public contract and invariant. Do not "
        "rewrite the whole suite or repeat the full original prompt. Use the "
        "exact missing validator-required obligation/branch IDs named in the "
        "diagnostics in covers/intent metadata. Keep existing test behavior "
        "unless a diagnostic names a missing required case; add only compact "
        "distinguishing tests for genuinely missing cases. Do not invent new "
        "APIs, attributes, validation, return values, or exception classes. "
        "Reply with ONLY one complete valid JSON object. Prefer a patch-only "
        'object {"patches": [{"name": "test_name", "code": "complete '
        'corrected or new test function code with decorator", "intent": '
        '"<required id>", "covers": ["<required id>"], "group": "<group>"}]}: '
        "a patch name that already exists replaces that test, and a new test "
        "name appends a new test. Include intent, covers and group metadata on "
        "any replaced or added test."
    )
    parts = [diagnostics]
    if inventory:
        parts.append(inventory)
    parts.append(instruction)
    prior = ([{"role": "assistant", "content": reply}] if reply else [])
    return system_messages + prior + [
        {"role": "user", "content": "\n\n".join(parts)},
    ]

def should_retry(previous_signatures: list[tuple], blocking: object,
                 max_rounds: int, round_index: int) -> bool:
    """Retry only for new public diagnostics within the bounded budget."""
    if int(round_index) >= int(max_rounds):
        return False
    signature = _signature(blocking)
    if not signature:
        return False
    if signature in previous_signatures:
        return False
    return True

def _changed_tests(initial_tests: list[dict],
                   final_tests: list[dict]) -> list[str]:
    def _by_name(items: list[dict]) -> dict[str, str]:
        out: dict[str, str] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            name = _text(item.get("name"))
            if name:
                out[name] = json.dumps(item, sort_keys=True, default=str)
        return out
    first = _by_name(initial_tests)
    last = _by_name(final_tests)
    return sorted(name for name in set(first) | set(last)
                  if first.get(name) != last.get(name))

def _apply_patch_response(content: str,
                          previous_tests: list[dict]) -> tuple[list[dict] | None, str]:
    from ..prompts import json_obj_lenient
    obj = json_obj_lenient(content)
    if not isinstance(obj, dict) or not isinstance(obj.get("patches"), list):
        return None, ""
    merged = [copy.deepcopy(t) for t in previous_tests if isinstance(t, dict)]
    by_name = {str(t.get("name") or ""): i for i, t in enumerate(merged)}
    if not by_name:
        return None, ""
    applied = 0
    for patch in obj.get("patches") or []:
        if not isinstance(patch, dict):
            continue
        name = str(patch.get("name") or "").strip()
        code = patch.get("code")
        if not name or not isinstance(code, str) or not code.strip():
            continue
        idx = by_name.get(name)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        defs = [n.name for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if name not in defs:
            continue
        if idx is None:
            if not name.startswith("test_"):
                continue
            updated = {
                "name": name,
                "kind": str(patch.get("kind") or "property"),
                "code": code,
                "intent": str(patch.get("intent") or ""),
                "group": str(patch.get("group") or ""),
                "covers": list(patch.get("covers") or []),
            }
            merged.append(updated)
            by_name[name] = len(merged) - 1
            applied += 1
            continue
        updated = dict(merged[idx])
        updated["code"] = code
        for key in ("kind", "intent", "group", "covers"):
            if key in patch:
                updated[key] = patch[key]
        updated.pop("parametrize", None)
        merged[idx] = updated
        applied += 1
    if not applied:
        return None, ""
    try:
        from . import test_preprocess as _tp
        split = _tp.split_multifunction_tests(merged)
        if isinstance(split.get("tests"), list) and split["tests"]:
            merged = split["tests"]
    except (ImportError, ValueError, TypeError):
        pass
    return merged, "patch"

def build_fresh_messages(original_messages: list[dict],
                         blocking: object,
                         previous_tests: object = None,
                         raw_reply: object = "") -> list[dict]:
    diagnostics = build_static_diagnostics(blocking, tests=previous_tests)
    parts = [diagnostics]
    context = (_reply_context(str(raw_reply or ""), previous_tests, blocking)
               if raw_reply else
               _current_suite_context(previous_tests, blocking))
    if context and previous_tests:
        parts.append("CURRENT COMPACT SUITE SNAPSHOT (full code retained for "
                     "diagnostic-targeted tests):\n" + context)
    parts.append(
        "Generate a fresh complete corrected JSON tests+mutations object from "
        "the original public prompt, avoiding the failed structure above. Use "
        "only public contract/invariant evidence. For parametrize tests prefer "
        "the structured parametrize object or exact valid row tuples. Never "
        "invent APIs, validation, exceptions, or unstated behavior. Follow diagnostic hint lines and the system prompt's helper-class/snapshot guidance.")
    return list(original_messages) + [{
        "role": "user", "content": "\n\n".join(parts)}]

def build_syntax_repair_messages(original_messages: list[dict],
                                 raw_reply: object, blocking: object,
                                 previous_tests: object = None) -> list[dict]:
    """One bounded syntax-only repair turn with compact current suite."""
    diagnostics = build_static_diagnostics(blocking, tests=previous_tests)
    reply = _reply_context(str(raw_reply or ""), previous_tests, blocking)
    instruction = (
        "Syntax repair only. The previous generated test code is not parseable "
        "Python. Fix ONLY the reported parse/syntax errors so every test is "
        "valid Python and return one complete valid JSON object with full "
        "test code; do not add unrelated tests or behavior.")
    prior = [{"role": "assistant", "content": reply}] if reply else []
    return list(original_messages) + prior + [{
        "role": "user", "content": diagnostics + "\n\n" + instruction}]

def generate_with_static_recovery(
        chat_fn, inv: dict, ws, prompt_fn, validator, *,
        tests_per_invariant: int = 2, max_rounds: int = 2,
        n_predict: int = 2000, max_n_predict: int | None = None,
        extend_step: int = 1600, retries: int = 0,
        fresh_fallback: bool = True,
        coverage_rounds: int | None = None,
        overall_budget: int | None = None,
        issue_budgets: dict | None = None) -> dict:
    """Generate tests with bounded public static-diagnostic recovery.

    ``validator(tests)`` must return at least ``{"ok": bool,
    "blocking": [...]}`` using public inputs only.  The final attempt is
    returned with ``static_recovery`` metadata; the caller still freezes and
    evaluates it without any held-out authoring feedback.
    """
    from .. import execution as ex

    original_messages = list(prompt_fn(inv, ws, tests_per_invariant))
    messages = list(original_messages)
    attempts: list[dict] = []
    previous: list[tuple] = []
    initial_tests: list[dict] = []
    final_tests: list[dict] = []
    rec: dict = {}
    blocking: list[dict] = []
    best_rec: dict | None = None
    best_tests: list[dict] = []
    best_blocking: list[dict] = []
    best_score: tuple | None = None
    best_round = -1
    best_phase = ""
    best_progress: dict = {}
    initial_families: set[tuple] | None = None
    last_tests: list[dict] = []
    max_rounds = max(0, int(max_rounds))
    coverage_round_limit = _coverage_round_limit(coverage_rounds)
    coverage_attempts = 0
    budget = _rb.RepairBudget(
        overall_budget=overall_budget, issue_budgets=issue_budgets)
    fresh_signatures: set[tuple] = set()

    def _compact_blocking(blocking_items: object) -> list[dict]:
        total = len(blocking_items) if isinstance(
            blocking_items, (list, tuple)) else 1
        return compact_diagnostics(blocking_items, limit=max(1, total))

    def _run_attempt(messages_for_attempt, *, phase: str, allow_patch: bool, deep: bool = False):
        strategy_box = {"name": "full"}
        phase_setter = getattr(chat_fn, "set_recovery_phase", None)
        if callable(phase_setter):
            phase_setter(phase)
        messages_for_attempt, attempt_chat = _rr.prepare(deep, messages_for_attempt, chat_fn)
        gen_map = ex.generate_once(
            attempt_chat, [inv], ws,
            prompt_fn=lambda _inv, _ws, _n: list(messages_for_attempt),
            fanout=1, n_predict=n_predict,
            tests_per_invariant=tests_per_invariant,
            max_n_predict=max_n_predict, extend_step=extend_step,
            retries=retries)
        out_rec = dict(gen_map.get(inv["id"]) or {})
        raw_out = str(out_rec.get("raw") or "")
        if allow_patch and last_tests:
            merged, strategy = _apply_patch_response(raw_out, list(last_tests))
            if merged is not None:
                strategy_box["name"] = strategy or "patch"
                synthetic_content = json.dumps(
                    {"tests": merged, "mutations": []})
                out_rec["generation"] = ex.parse_generation(synthetic_content)
                out_rec["raw"] = (
                    _compact_reply_context(synthetic_content)
                    or synthetic_content)
        tests = list((out_rec.get("generation") or {}).get("tests") or [])
        validation = validator(tests) or {}
        if not isinstance(validation, dict):
            validation = {}
        processed = validation.get("processed_tests")
        if isinstance(processed, list):
            tests = list(processed)
            if isinstance(out_rec.get("generation"), dict):
                gen_copy = dict(out_rec["generation"])
                gen_copy["tests"] = tests
                out_rec["generation"] = gen_copy
        blocking_out = compact_diagnostics(
            validation.get("blocking") or [], tests=tests)
        return out_rec, tests, blocking_out, strategy_box["name"], phase

    def _record_attempt(round_index: int, out_rec: dict, tests: list[dict],
                        blocking_out: list[dict], strategy: str,
                        phase: str) -> None:
        nonlocal best_rec, best_tests, best_blocking, best_score
        nonlocal best_round, best_phase, best_progress, initial_families
        fams = _blocker_family_keys(blocking_out)
        if initial_families is None:
            initial_families = set(fams)
        baseline = initial_families or set()
        resolved = len(baseline - fams)
        new = len(fams - baseline)
        hard = len(_gp.hard_blockers(blocking_out))
        has_syntax = any(_is_syntax_issue(item) for item in blocking_out)
        score = (0 if tests else 1, 1 if has_syntax else 0, -resolved,
                 new, hard, len(blocking_out))
        progress = {
            "resolved_initial": resolved,
            "new_families": new,
            "remaining_families": len(fams),
            "syntax_blocking": bool(has_syntax),
        }
        if best_score is None or score < best_score:
            best_rec, best_tests, best_blocking, best_score = (
                out_rec, list(tests), blocking_out, score)
            best_round, best_phase = round_index, phase
            best_progress = dict(progress)
        attempts.append({
            "round": round_index,
            "phase": phase,
            "strategy": strategy,
            "n_tests": len(tests),
            "test_names": [_text(t.get("name")) for t in tests
                           if isinstance(t, dict)],
            "ok": not blocking_out,
            "diagnostics": blocking_out,
            "blocker_families": _blocker_family_labels(fams),
            "progress": progress,
            "code_snapshots": _code_snapshots(tests, blocking_out),
            "error": out_rec.get("error"),
            "continuation_turns": int(out_rec.get("continuation_turns") or 0),
            "reasoning_chars": int(out_rec.get("reasoning_chars") or 0),
            "reasoning_budget_tokens": out_rec.get("reasoning_budget_tokens"),
            "predicted_n": int(out_rec.get("predicted_n") or 0),
            "prompt_n": int(out_rec.get("prompt_n") or 0),
        })

    for round_index in range(max_rounds + 1):
        rec, tests, blocking, strategy, phase = _run_attempt(
            messages,
            phase=("initial" if round_index == 0 else "recovery"),
            allow_patch=(round_index > 0), deep=_rr.use_reasoning(len(attempts), chat_fn))
        if round_index == 0:
            initial_tests = list(tests)
        final_tests = list(tests)
        last_tests = list(tests)
        _record_attempt(round_index, rec, tests, blocking, strategy, phase)
        if not blocking:
            break
        coverage_only = coverage_only_blockers(blocking)
        if coverage_only and coverage_attempts >= coverage_round_limit:
            break
        if not should_retry(previous, blocking, max_rounds, round_index):
            break
        if not budget.spend(_compact_blocking(blocking)):
            break
        previous.append(_signature(blocking))
        if coverage_only:
            messages = build_coverage_recovery_messages(
                original_messages, rec.get("raw") or "", blocking,
                previous_tests=list(tests))
            coverage_attempts += 1
        else:
            messages = build_recovery_messages(
                original_messages, rec.get("raw") or "", blocking,
                previous_tests=list(tests), tests=list(tests))

    if (best_blocking and fresh_fallback
            and not coverage_only_blockers(best_blocking)
            and len(attempts) <= max_rounds + 1
            and budget.spend(_compact_blocking(best_blocking))):
        fresh_signatures.add(_signature(best_blocking))
        fresh = build_fresh_messages(
            original_messages, best_blocking, previous_tests=list(best_tests),
            raw_reply=best_rec.get("raw") if isinstance(best_rec, dict) else "")
        rec2, tests2, blocking2, strategy2, phase2 = _run_attempt(fresh, phase="fresh", allow_patch=False, deep=_rr.use_reasoning(len(attempts), chat_fn))
        _record_attempt(len(attempts), rec2, tests2, blocking2, strategy2, phase2)
        final_tests = last_tests = list(tests2)
        if any(_is_syntax_issue(item) for item in blocking2) \
                and not any(a.get("phase") == "syntax_repair" for a in attempts) \
                and budget.spend(_compact_blocking(blocking2)):
            repair = build_syntax_repair_messages(original_messages, rec2.get("raw") or "", blocking2, previous_tests=list(tests2))
            rec3, tests3, blocking3, strategy3, phase3 = _run_attempt(repair, phase="syntax_repair", allow_patch=False, deep=_rr.use_reasoning(len(attempts), chat_fn))
            _record_attempt(len(attempts), rec3, tests3, blocking3, strategy3, phase3)
            final_tests = last_tests = list(tests3)

    while best_blocking and fresh_fallback:
        cov_only = coverage_only_blockers(best_blocking)
        if cov_only and coverage_attempts >= coverage_round_limit:
            break
        items = _compact_blocking(best_blocking)
        sig = _signature(best_blocking)
        use_fresh = sig in previous and sig not in fresh_signatures
        if not budget.spend(items):
            break
        prior = best_rec.get("raw") if isinstance(best_rec, dict) else ""
        if any(_is_syntax_issue(item) for item in items):
            msgs = build_syntax_repair_messages(
                original_messages, prior, best_blocking, previous_tests=list(best_tests))
            phase, allow_patch = "syntax_repair", False
        elif cov_only:
            msgs = build_coverage_recovery_messages(
                original_messages, prior, best_blocking, previous_tests=list(best_tests))
            phase, allow_patch = "recovery", True
            coverage_attempts += 1
        elif use_fresh:
            fresh_signatures.add(sig)
            msgs = build_fresh_messages(
                original_messages, best_blocking, previous_tests=list(best_tests), raw_reply=prior)
            phase, allow_patch = "fresh", False
        else:
            msgs = build_recovery_messages(
                original_messages, prior, best_blocking, previous_tests=list(best_tests), tests=list(best_tests))
            phase, allow_patch = "recovery", True
        previous.append(sig)
        rec4, tests4, blocking4, strategy4, phase4 = _run_attempt(
            msgs, phase=phase, allow_patch=allow_patch, deep=_rr.use_reasoning(len(attempts), chat_fn))
        _record_attempt(len(attempts), rec4, tests4, blocking4, strategy4, phase4)
        final_tests = last_tests = list(tests4)

    exhausted = bool(best_blocking)
    strategies = [a.get("strategy") for a in attempts]
    if "patch" in strategies:
        strategy_name = "patch"
    elif any(a.get("phase") == "fresh" for a in attempts):
        strategy_name = "fresh_fallback"
    else:
        strategy_name = "full"
    last_round = attempts[-1]["round"] if attempts else -1
    reverted = bool(best_round >= 0 and best_round != last_round)
    if reverted:
        selection_reason = (
            f"kept earlier attempt round {best_round} ({best_phase}) over "
            f"latest round {last_round}: it made better blocker-family "
            "progress (more initial families resolved / fewer new families "
            "or syntax blockers)")
    else:
        selection_reason = (
            f"selected latest attempt round {best_round} ({best_phase}) with "
            f"progress {best_progress}")
    out = dict(best_rec or rec)
    out["static_recovery"] = {
        "mode": "static",
        "max_rounds": max_rounds,
        "repair_budget": budget.snapshot(),
        "attempts": attempts,
        "extra_attempts": max(0, len(attempts) - 1),
        "recovered": bool(len(attempts) > 1 and not exhausted),
        "exhausted": exhausted,
        "blocking": best_blocking,
        "changed_tests": _changed_tests(initial_tests, best_tests),
        "recovery_strategy": strategy_name,
        "strategies": strategies,
        "coverage_round_limit": coverage_round_limit,
        "coverage_recovery_attempts": coverage_attempts,
        "coverage_only_blockers": (
            bool(best_blocking) and coverage_only_blockers(best_blocking)),
        "selected_round": best_round,
        "selected_phase": best_phase,
        "reverted_to_earlier": reverted,
        "selection_reason": selection_reason,
        "selection": {
            "chosen_round": best_round,
            "chosen_phase": best_phase,
            "latest_round": last_round,
            "reverted_to_earlier": reverted,
            "reason": selection_reason,
            "progress": dict(best_progress),
        },
    }
    return out
