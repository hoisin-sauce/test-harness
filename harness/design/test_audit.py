"""Adversarial pre-freeze test-suite audit.

The audit runs after one-shot invariant tests are generated and BEFORE any
baseline/coverage/mutation evaluation.  It receives only public spec, contract,
invariants and generated tests; it never sees held-out source/tests, visible
probes, mutants, or evaluation results.  A model is asked to find:
  1. a spec-true implementation/counterexample that breaks a test;
  2. a spec-violating implementation/counterexample that passes all tests.
Accepted findings require an exact spec/contract quote and existing test name.
A minimal revision pass may patch affected tests; the frozen result is then
evaluated normally without feeding evaluation outcomes back to the model.
"""
from __future__ import annotations

import ast
import json
import os
import re
import time

from collections import Counter

from . import audit_coverage as _coverage
from . import audit_guard_helpers as _guard_helpers
from . import audit_speedups as _speedups
from . import revision_guard_checks as _rev_guard
from . import revision_guard_patch as _rev_patch
from . import semantic_defect_guidance as _defect_guidance
from . import audit_grounding as _grounding
from harness.invariant.support import branch_audit as _branch_audit

_test_defs = _rev_patch._test_defs
_is_raises_expr = _rev_patch._is_raises_expr
_raises_check_snippets = _rev_patch._raises_check_snippets
_numeric_values = _rev_patch._numeric_values
_is_parametrize_call = _rev_patch._is_parametrize_call
_parametrize_rows = _rev_patch._parametrize_rows
_assert_snippets = _rev_patch._assert_snippets
_assert_text_map = _rev_patch._assert_text_map
_assert_dump_list = _rev_patch._assert_dump_list
_counter_removed = _rev_patch._counter_removed
_weakening_deltas = _rev_patch._weakening_deltas
_semantic_changes = _rev_patch._semantic_changes

AUDIT_STAGE = "adversarial test audit"
SEMANTIC_STAGE = "semantic test check"
REVISION_STAGE = "test revision"
GUARD_STAGE = "patch safety guard"
ENV_FLAG = "DESIGN_HELDOUT_TEST_AUDIT"
GUARD_ENV_FLAG = "DESIGN_HELDOUT_TEST_AUDIT_GUARD"
SEMANTIC_ENV_FLAG = "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC"
COMPLETENESS_ENV_FLAG = "DESIGN_HELDOUT_TEST_AUDIT_REVISION_COMPLETENESS"
GUARD_REASONING_ENV = "DESIGN_HELDOUT_TEST_AUDIT_GUARD_REASONING_BUDGET"
SEMANTIC_REASONING_ENV = "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_REASONING_BUDGET"
SEMANTIC_PASSES_ENV = "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASSES"
SEMANTIC_PASS2_ENV = _speedups.PASS2_ENV
SELECTIVE_POLICY_ENV = _speedups.SELECTIVE_POLICY_ENV
DEFAULT_GUARD_REASONING_BUDGET = 2048
DEFAULT_SEMANTIC_REASONING_BUDGET = 2048
DEFAULT_SEMANTIC_PASSES = 2
_CALL_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError)
_REJECTION_AUTHORITY_RE = re.compile(
    r"\b(?:raise|raises|raising|valueerror|typeerror|exception|error|"
    r"reject|rejects|rejected|invalid|forbid|forbids|disallow|"
    r"disallows|must\s+not|must\s+be|otherwise|fails?|cannot|"
    r"required?|at\s+least|at\s+most)\b", re.I)

AUDIT_SYS = (
    "You are an adversarial test-suite auditor. You receive ONLY the public "
    "specification, planner API contract, invariants and generated tests. Do "
    "NOT assume or refer to hidden implementation files, gold tests, visible "
    "probes, mutants, baseline failures or evaluation results. Perform both "
    "adversarial analyses: (A) spec_true_breaks_tests: construct a concrete "
    "minimal implementation or execution trace that follows the spec and "
    "contract exactly but makes one or more generated tests fail (a wrong or "
    "over-constrained test); (B) spec_violating_passes_tests: construct a "
    "concrete implementation or execution trace that violates the spec or "
    "contract but still passes every generated test (a missing/weak test "
    "assertion). Report only objective, concrete findings. For every finding "
    "quote an exact sentence from the SPEC or API CONTRACT/INVARIANTS as "
    "spec_quote, name the affected existing test(s) exactly, give the concrete "
    "counterexample, explain the problem, and propose a minimal test fix. Never "
    "suggest deleting tests or removing assertions. Do not invent validation "
    "rules, exception requirements, arithmetic/property results, or expected "
    "values that are not directly stated in the quoted public text. For "
    "spec_violating_passes_tests, report only an explicit requirement that is "
    "unambiguously violated or untested; if the wording is ambiguous, omit the "
    "finding. Reply with ONLY JSON: "
    '{"findings":[{"lens":"spec_true_breaks_tests|spec_violating_passes_tests",'
    '"test_names":["test_name"],"spec_quote":"exact quote",'
    '"counterexample":"concrete input/behavior or implementation",'
    '"problem":"why the test is wrong or incomplete","fix":"minimal test fix"}]}'
)

REVISION_SYS = (
    "You are repairing generated tests using ONLY the public specification, "
    "API contract, invariants and the accepted audit findings. Do not refer to "
    "hidden implementation, gold tests, mutants, visible probes or evaluation "
    "results. Preserve every existing test function name and all tests not "
    "listed. Only edit tests named in accepted findings. Return complete "
    "corrected code for each affected test, fixing the spec contradiction or "
    "test-harness bug; you may add missing assertions only when the quoted "
    "public text explicitly requires them. Any new expected value or "
    "parametrized case must follow directly from the quoted spec text; double-"
    "check arithmetic, boundary, and repeated-value cases before including "
    "them. Never add a new exception/rejection check unless the quoted public "
    "text explicitly requires that exception or rejection. Never delete tests "
    "or weaken unrelated assertions. Each patch must contain exactly one "
    "top-level test function with the exact target name; never drop sibling "
    "test functions, helpers, or fixtures that share the original code string. "
    "Do not include the original function alongside the corrected function. "
    "Reply with ONLY JSON: "
    '{"patches":[{"name":"exact existing test name","code":"complete corrected '
    'test function code"}]}' + _defect_guidance.REVISION_MINIMAL_INSTRUCTIONS
    + _rev_guard.REVISION_APPEND_INSTRUCTIONS
)

SEMANTIC_CHECK_SYS = (
    "You are a semantic test correctness verifier. You receive ONLY the public "
    "specification, API contract, invariants and generated tests. Do NOT assume "
    "or refer to hidden implementation files, gold tests, visible probes, "
    "mutants, baseline failures or evaluation results. Verify EVERY generated "
    "test assertion-by-assertion. For every test, simulate the test body step "
    "by step: (1) expand omitted optional arguments from the public contract "
    "signature and its stated defaults; (2) track mutable object state after "
    "each call; also simulate test-local assignments, expressions, and pure "
    "helper functions/closures over every parametrized row to obtain the "
    "exact values used by each call, and report any test-local expression "
    "that raises independently of the implementation; (3) recompute each "
    "expected value from the quoted public rule; (4) compare every "
    "assertion/exception expectation with the simulated result. Do not skim "
    "or summarize across tests. "
    "For each test return an "
    "entry in `tests` with every assertion checked and status "
    "consistent|contradiction|uncertain, plus the step trace. For every "
    "contradiction report a spec_true_breaks_tests finding with an exact "
    "verbatim public quote, existing test name, concrete counterexample "
    "input/behavior, explanation and minimal fix. For ambiguous wording mark "
    "uncertain and omit the finding. Reply with ONLY JSON: "
    '{"findings":[{"lens":"spec_true_breaks_tests",'
    '"test_names":["test_name"],"spec_quote":"exact quote",'
    '"counterexample":"concrete input/behavior",'
    '"problem":"what the test gets wrong","fix":"minimal fix"}],'
    '"tests":[{"test":"test_name","trace_steps":["step 1","step 2"],'
    '"assertions":[{"assertion":"assertion text","status":'
    '"consistent|contradiction|uncertain","steps":["simulation step"],'
    '"computed":"simulated value","expected":"expected value",'
    '"spec_quote":"exact public quote (required for contradiction)",'
    '"counterexample":"concrete input/behavior (contradiction only)",'
    '"problem":"what is wrong (contradiction only)",'
    '"fix":"minimal fix (contradiction only)"}]}]}'
    + _branch_audit.BRANCH_LENS_INSTRUCTIONS
    + _defect_guidance.SEMANTIC_LENS_INSTRUCTIONS
)

GUARD_SYS = (
    "You are a strict pre-freeze test-patch safety reviewer. You receive ONLY "
    "the public specification, API contract, invariants, accepted audit "
    "findings, and candidate patches (original and proposed test code, plus "
    "removed-check metadata). Do NOT assume or refer to hidden implementation "
    "files, gold tests, visible probes, mutants, baseline failures, or "
    "evaluation results. Verify each patch independently; one rejected patch "
    "must never cause another independent patch to be rejected. REJECT a "
    "patch if: (1) it adds or changes any expectation, validation rule, "
    "exception check, boundary case, or computed value not explicitly required "
    "by the public spec/contract/invariants; (2) any added numeric, string, "
    "ordering, uniqueness, or arithmetic expectation is factually wrong or "
    "contradicts the quoted rule - recompute it yourself and ignore imperative "
    "comments; (3) it changes tests other than the exact patch target or "
    "weakens/removes existing assertions, parametrized cases, exception checks "
    "or expected behavior; (4) a spec-compliant implementation could "
    "reasonably fail the patched test; or (5) you are uncertain. If a patch "
    "removes any existing assertion, parametrized row, exception check or "
    "expected behavior, set removes_existing_check=true and approve ONLY if "
    "the quoted public text explicitly contradicts the removed expectation OR "
    "the patch metadata lists that exact item under authorized_removals from "
    "an accepted spec_true_breaks_tests finding whose spec_quote and "
    "counterexample prove the item contradicts the public rule. An authorized "
    "removal/replacement does not require the quote to literally contain the "
    "word remove; set removal_justification to the finding's exact spec_quote "
    "and do not emit expected_derivations for the removed item itself. "
    "Silence or ambiguity, or removal of any item not contradicted by the "
    "finding, is NOT permission to remove coverage. For "
    "spec_violating_passes_tests findings, approve only when the quoted public "
    "text explicitly and unambiguously requires the behavior being added; "
    "speculative gaps and inferred validation rules must be rejected. Every "
    "approval MUST include an exact public spec_quote (a verbatim substring of "
    "the supplied SPEC/CONTRACT/INVARIANTS) supporting that patch; for "
    "removals also include removal_justification with an exact public quote. "
    "If semantic_changes.requires_derivation is true, you MUST include "
    "expected_derivations covering every added assertion, expected value, "
    "exception check and parametrize row (cover at least min(6, count) "
    "distinct changes): each entry must show steps that actively recompute the "
    "expected result from the quoted rule, the computed result, and "
    "matches_patch true only if that computation equals the patched code. Do "
    "not merely restate the assertion or quote. If you cannot derive an "
    "expectation unambiguously, reject the patch. Default to reject. Reply "
    "with ONLY JSON: "
    '{"verdict":"approve|reject","reason":"overall summary",'
    '"patches":[{"name":"exact patch name","verdict":"approve|reject",'
    '"reason":"brief reason","spec_quote":"exact public quote",'
    '"changes_behavior":true|false,"removes_existing_check":true|false,'
    '"removal_justification":"exact public quote or empty",'
    '"expected_derivations":[{"claim":"added assertion/row",'
    '"steps":["step 1","step 2"],"computed":"derived expected value",'
    '"matches_patch":true}]}]}' + _defect_guidance.GUARD_MINIMAL_INSTRUCTIONS
)

def mode() -> str:
    """Audit mode: ``off``, ``always``, or ``selective``."""
    raw = os.environ.get(ENV_FLAG, "").strip().lower()
    if raw in ("1", "true", "yes", "on", "always", "all"):
        return "always"
    if raw in ("selective", "auto"):
        return "selective"
    return "off"

def enabled() -> bool:
    return mode() != "off"

def guard_enabled() -> bool:
    """Patch-safety guard is on by default whenever audit revision runs."""
    raw = os.environ.get(GUARD_ENV_FLAG, "").strip().lower()
    return raw not in ("0", "false", "no", "off", "disabled")

def semantic_check_enabled() -> bool:
    """Dedicated semantic-check model pass is on by default with audit."""
    raw = os.environ.get(SEMANTIC_ENV_FLAG, "").strip().lower()
    return raw not in ("0", "false", "no", "off", "disabled")

def revision_completeness_enabled() -> bool:
    """One bounded retry for accepted findings omitted by revision."""
    raw = os.environ.get(COMPLETENESS_ENV_FLAG, "").strip().lower()
    return raw not in ("0", "false", "no", "off", "disabled")

def _env_budget(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return int(default)

def guard_reasoning_budget() -> int:
    return _env_budget(GUARD_REASONING_ENV,
                       DEFAULT_GUARD_REASONING_BUDGET)

def semantic_reasoning_budget() -> int:
    return _env_budget(SEMANTIC_REASONING_ENV,
                       DEFAULT_SEMANTIC_REASONING_BUDGET)

def rejection_retry_enabled(env=None) -> bool:
    src = os.environ if env is None else env
    raw = str(src.get("DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY", "0")
              or "0").strip().lower()
    return raw not in ("0", "false", "no", "off", "")

def precheck_retry_enabled(env=None) -> bool:
    src = os.environ if env is None else env
    raw = str(src.get("DESIGN_HELDOUT_TEST_AUDIT_PRECHECK_RETRY", "0")
              or "0").strip().lower()
    return raw not in ("0", "false", "no", "off", "")

def semantic_passes() -> int:
    raw = os.environ.get(SEMANTIC_PASSES_ENV, "").strip()
    if not raw:
        return DEFAULT_SEMANTIC_PASSES
    try:
        return max(1, min(4, int(raw)))
    except (TypeError, ValueError):
        return DEFAULT_SEMANTIC_PASSES

def _call_with_reasoning(chat_fn, messages: list[dict], n_predict: int,
                         budget_tokens: int):
    """Use a chat wrapper's thinking+budget-capable entry when available."""
    if int(budget_tokens or 0) > 0:
        fn = getattr(chat_fn, "chat_with_reasoning", None)
        if callable(fn):
            try:
                return fn(messages, n_predict,
                          budget_tokens=int(budget_tokens))
            except TypeError:
                return fn(messages, n_predict)
    return chat_fn(messages, n_predict)

def semantic_pass2_mode() -> str:
    return _speedups.semantic_pass2_mode()

def selective_reasons(spec: object, contract: object, invariants: object,
                      tests: list[dict],
                      generated_meta: object = None) -> list[str]:
    """Public-only high-risk triggers for selective blind audit."""
    return _speedups.selective_reasons(spec, contract, invariants, tests,
                                       generated_meta)

def _norm(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()

def _strings(value: object) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        if value.strip():
            out.append(value.strip())
    elif isinstance(value, list):
        for x in value:
            out.extend(_strings(x))
    elif isinstance(value, dict):
        for x in value.values():
            out.extend(_strings(x))
    return out

def _spec_corpus(spec: object, contract: object, invariants: object) -> str:
    parts = list(_strings(spec))
    parts.extend(_strings(contract))
    if isinstance(contract, (dict, list)):
        try:
            parts.append(json.dumps(contract, sort_keys=True,
                                     ensure_ascii=False))
        except (TypeError, ValueError):
            pass
    if isinstance(invariants, list):
        for inv in invariants:
            if isinstance(inv, dict):
                parts.extend(_strings(inv.get("statement")))
                parts.extend(_strings(inv.get("oracle")))
        try:
            parts.append(json.dumps(invariants, sort_keys=True,
                                    ensure_ascii=False))
        except (TypeError, ValueError):
            pass
    return _norm("\n".join(parts))

def _tests_payload(tests: list[dict]) -> list[dict]:
    return [{"name": str(t.get("name") or ""),
             "kind": str(t.get("kind") or ""),
             "code": str(t.get("code") or "")}
            for t in tests if isinstance(t, dict)]

def _audit_messages(spec: object, contract: object, invariants: object,
                    tests: list[dict]) -> list[dict]:
    spec_text = "\n".join(f"{i + 1}. {s}"
                          for i, s in enumerate(spec if isinstance(spec, list)
                                               else [str(spec or "")]))
    inv_text = "\n".join(
        f"- {inv.get('id', '')}: {inv.get('statement', '')}"
        for inv in (invariants or []) if isinstance(inv, dict))
    user = (
        "SPEC:\n" + spec_text
        + "\n\nAPI CONTRACT (JSON):\n"
        + json.dumps(contract or {}, ensure_ascii=False,
                     separators=(",", ":"))
        + "\n\nINVARIANTS:\n" + inv_text
        + "\n\nGENERATED TESTS (JSON):\n"
        + json.dumps(_tests_payload(tests), ensure_ascii=False)
        + "\n\nRun both adversarial analyses and return ONLY JSON findings."
    )
    return [{"role": "system", "content": AUDIT_SYS},
            {"role": "user", "content": user}]

def _semantic_messages(spec: object, contract: object, invariants: object,
                       tests: list[dict], *, focus: str = "value/assertion",
                       risk: dict | None = None) -> list[dict]:
    spec_text = "\n".join(f"{i + 1}. {s}"
                          for i, s in enumerate(spec if isinstance(spec, list)
                                               else [str(spec or "")]))
    inv_text = "\n".join(
        f"- {inv.get('id', '')}: {inv.get('statement', '')}"
        for inv in (invariants or []) if isinstance(inv, dict))
    risk = risk or {}
    user = (
        "SPEC:\n" + spec_text
        + "\n\nAPI CONTRACT (JSON):\n"
        + json.dumps(contract or {}, ensure_ascii=False,
                     separators=(",", ":"))
        + "\n\nINVARIANTS:\n" + inv_text
        + "\n\nVERIFICATION FOCUS: " + focus + "\n\n" + _branch_audit.branch_table_prompt(spec, contract, invariants)
        + "\nHIGH-RISK TESTS (JSON):\n"
        + json.dumps(risk.get("reasons") or {}, ensure_ascii=False)
        + "\n\nGENERATED TESTS (JSON):\n"
        + json.dumps(_tests_payload(tests), ensure_ascii=False)
        + "\n\nFor every HIGH-RISK stateful/default test, simulate object "
        "construction, omitted defaults, each mutating call, and every state "
        "assertion; do not omit a tests coverage entry for those tests. "
        "Simulate every test assertion-by-assertion, return a tests "
        "coverage entry for every test and ONLY JSON findings. "
        + _defect_guidance.SEMANTIC_USER_REMINDER
    )
    return [{"role": "system", "content": SEMANTIC_CHECK_SYS},
            {"role": "user", "content": user}]

def _semantic_contract_signatures(contract: object) -> dict[str, dict]:
    """Extract public parameter order/defaults for risk-focused tracing."""
    out: dict[str, dict] = {}
    if not isinstance(contract, dict):
        return out
    try:
        from harness.design import contract_eval as ce
    except ImportError:  # pragma: no cover
        ce = None
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        symbol = str(entry.get("symbol") or "").strip()
        name = symbol.split(".")[-1] if symbol else ""
        if not name:
            continue
        sig = str(entry.get("signature") or "").strip()
        positional: list[str] = []
        default_names: list[str] = []
        if sig and ce is not None:
            try:
                info = ce.signature_info(sig)
            except (ValueError, TypeError, KeyError):
                info = None
            if isinstance(info, dict):
                positional = [str(p.get("name"))
                              for p in info.get("params") or []
                              if p.get("kind") in ("positional",
                                                   "positional-only")]
                default_names = [
                    str(p.get("name")) for p in info.get("params") or []
                    if p.get("kind") in ("positional", "positional-only",
                                         "keyword-only")
                    and p.get("default") is not None]
        if not sig:
            params = entry.get("parameters")
            if isinstance(params, dict):
                positional = [str(k) for k in params]
            elif isinstance(params, list):
                positional = [str(p.get("name")) for p in params
                              if isinstance(p, dict) and p.get("name")]
            defaults_raw = entry.get("defaults")
            kw_only = [str(x) for x in (entry.get("keyword_only") or [])]
            positional = [p for p in positional
                          if p not in kw_only and p not in ("self", "cls")]
            if isinstance(defaults_raw, dict):
                default_names = [str(k) for k in defaults_raw]
            elif isinstance(defaults_raw, list):
                default_names = [str(x) for x in defaults_raw]
            else:
                default_names = [
                    str(p.get("name")) for p in (params or [])
                    if isinstance(p, dict)
                    and p.get("default") is not None]
        if default_names:
            out.setdefault(name, {
                "positional": positional,
                "defaults": default_names,
            })
    return out

_GENERIC_MUTATING_METHODS = frozenset({
    "append", "extend", "insert", "remove", "pop", "clear", "update",
    "add", "discard", "setdefault", "popitem", "sort", "reverse",
})
_MUTATION_BEHAVIOR_RE = re.compile(
    r"\b(?:mutat(?:e|es|ed|ing)|in[-\s]?place|updat(?:e|es|ed|ing)|"
    r"add(?:s|ed|ing)?|remov(?:e|es|ed|ing)|delet(?:e|es|ed|ing)|"
    r"stor(?:e|es|ed|ing)|record(?:s|ed|ing)?|append(?:s|ed|ing)?|"
    r"increment(?:s|ed|ing)?|decrement(?:s|ed|ing)?|resets?|clears?)\b",
    re.I)

def _contract_mutating_methods(contract: object) -> set[str]:
    out = set(_GENERIC_MUTATING_METHODS)
    if not isinstance(contract, dict):
        return out
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        symbol = str(entry.get("symbol") or "").strip()
        leaf = symbol.rsplit(".", 1)[-1] if "." in symbol else ""
        if not leaf:
            continue
        returns = str(entry.get("returns") or "").strip().lower().rstrip(".")
        behaviour = " ".join(str(x) for x in (entry.get("behavior") or [])
                             if isinstance(x, str))
        if returns in ("none", "null") or _MUTATION_BEHAVIOR_RE.search(
                behaviour):
            out.add(leaf)
    return out

def _semantic_risk_analysis(contract: object, invariants: object,
                            tests: list[dict]) -> dict:
    """Public-only risk signals for stateful/default-heavy semantic tracing."""
    sigs = _semantic_contract_signatures(contract)
    mutating_names = _contract_mutating_methods(contract)
    constant_leaves: set[str] = set()
    if isinstance(contract, dict):
        for entry in contract.get("exports") or []:
            if not isinstance(entry, dict):
                continue
            ok, _value = _entry_returns_constant(entry)
            leaf = str(entry.get("symbol") or "").rsplit(".", 1)[-1]
            if ok and leaf:
                constant_leaves.add(leaf)
    reasons_by_test: dict[str, list[str]] = {}
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name") or "test")
        code = str(test.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call)]
        contract_calls = []
        reasons: list[str] = []
        for call in calls:
            func = call.func
            fname = (func.id if isinstance(func, ast.Name) else
                     func.attr if isinstance(func, ast.Attribute) else "")
            if fname in sigs:
                contract_calls.append(fname)
                if any(isinstance(a, ast.Starred) for a in call.args):
                    continue
                if any(kw.arg is None for kw in call.keywords):
                    continue
                spec = sigs[fname]
                supplied_pos = len(call.args)
                supplied_kw = {kw.arg for kw in call.keywords if kw.arg}
                omitted = []
                for dname in spec["defaults"]:
                    if dname in supplied_kw:
                        continue
                    if dname in spec["positional"] and \
                            spec["positional"].index(dname) < supplied_pos:
                        continue
                    omitted.append(dname)
                if omitted:
                    reasons.append(
                        "omitted_default_parameter:" + ",".join(omitted))
            if fname in constant_leaves:
                reasons.append("documented_constant_return_call:" + fname)
            if isinstance(func, ast.Attribute) and fname in mutating_names:
                contract_calls.append(fname)
        if len(contract_calls) >= 2:
            reasons.append("multi_step_state_calls")
        if len(contract_calls) >= 2 and any(
                isinstance(n, ast.Assert) for n in ast.walk(tree)):
            reasons.append("state_assertion_after_calls")
        if reasons:
            uniq: list[str] = []
            for r in reasons:
                if r not in uniq:
                    uniq.append(r)
            reasons_by_test[name] = uniq
    return {
        "reasons": reasons_by_test,
        "high_risk": [str(t.get("name") or "test") for t in (tests or [])
                      if isinstance(t, dict)
                      and str(t.get("name") or "test") in reasons_by_test],
    }

def _called_leaf(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""

_NONE_RETURN_RE = re.compile(r"\breturn(?:s)?\s+none\b", re.I)
_NONE_RETURN_NEG_RE = re.compile(
    r"\b(?:not|never|non[-\s]?none|no\s+none|without\s+returning\s+none|"
    r"when|if|unless|otherwise|may|sometimes|can|possibly|conditional)\b",
    re.I)

def _prose_returns_none(text: object) -> bool:
    raw = str(text or "").strip()
    if not raw or not _NONE_RETURN_RE.search(raw):
        return False
    return not _NONE_RETURN_NEG_RE.search(raw)

_RETURN_LITERAL_RE = re.compile(
    r"\breturns?\s+(?:the\s+)?(?:literal|constant\s+value\s+|value\s+)?"
    r"(-?\d+(?:\.\d+)?|true|false|none|null|'[^']*'|\"[^\"]*\"|\[[^\]]{0,80}\]|\{[^}]{0,80}\})",
    re.I)
_RETURN_LITERAL_NEG_RE = re.compile(
    r"\b(?:not|never|non[-\s]?|no\s+longer|when|if|unless|otherwise|may|"
    r"sometimes|can|possibly|conditional|depending|unless)\b", re.I)

def _parse_constant_literal_text(text: str):
    raw = text.strip()
    low = raw.lower().rstrip(".")
    if low in ("none", "null"):
        return True, None
    try:
        value = ast.literal_eval(raw)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False, None
    if isinstance(value, (int, float, str, bool, type(None))):
        return True, value
    if isinstance(value, (list, tuple, dict)) and len(repr(value)) <= 200:
        return True, value
    return False, None

def _prose_returns_constant(text: object):
    raw = str(text or "").strip()
    if not raw:
        return False, None
    if _NONE_RETURN_NEG_RE.search(raw):
        return False, None
    match = _RETURN_LITERAL_RE.search(raw)
    if not match:
        return False, None
    return _parse_constant_literal_text(match.group(1))

def _entry_returns_constant(entry: dict):
    """Return ``(is_constant, value)`` from documented returns/behavior."""
    returns = str(entry.get("returns") or "").strip().rstrip(".")
    if returns:
        ok, value = _parse_constant_literal_text(returns)
        if ok:
            return True, value
    for item in entry.get("behavior") or []:
        ok, value = _prose_returns_constant(item)
        if ok:
            return True, value
    return False, None

def _entry_returns_none(entry: dict) -> bool:
    ok, value = _entry_returns_constant(entry)
    return ok and value is None

def _public_quote_for_constant(entry: dict, invariants: object,
                               constant: object = None) -> str:
    for item in entry.get("behavior") or []:
        ok, value = _prose_returns_constant(item)
        if ok and _strict_constant_equal(value, constant):
            return str(item).strip()
    if isinstance(invariants, list):
        for inv in invariants:
            if not isinstance(inv, dict):
                continue
            stmt = str(inv.get("statement") or "")
            m = re.search(
                r"[^.;]*\breturns?\s+(?:the\s+)?(?:literal\s+|constant\s+)?"
                r"(?:-?\d+(?:\.\d+)?|true|false|none|null|'[^']*'|\"[^\"]*\"|[\[\{][^.;]*?[\]\}])[^.;]*",
                stmt, re.I)
            if m and m.group(0).strip() and not _NONE_RETURN_NEG_RE.search(
                    m.group(0)):
                return m.group(0).strip()
    returns = str(entry.get("returns") or "").strip()
    ok, value = _parse_constant_literal_text(returns)
    if ok and _strict_constant_equal(value, constant):
        return returns
    return ""

def _public_quote_for_none(entry: dict, invariants: object) -> str:
    return _public_quote_for_constant(entry, invariants, None)

def _strict_constant_equal(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False

def _literal_expected_node(node: ast.AST):
    """Return (ok, value) for literal expected constants (incl. unary -)."""
    try:
        val = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False, None
    if isinstance(val, (int, float, str, bool, type(None), list, tuple, dict)):
        return True, val
    return False, None

def _deterministic_stateful_trace(contract: object, invariants: object,
                                  tests: list[dict],
                                  risk: dict | None) -> dict:
    """Bounded fallback trace for documented constant-return assertions.

    Verifies assertions that compare a documented constant-return call
    against a literal/unary constant (including ``None``), and records
    omitted-default/stateful call steps.  Ambiguous/multi-method leaves are
    left to the model semantic verifier rather than guessed.
    """
    reasons_by_test = (risk or {}).get("reasons") or {}
    if not isinstance(contract, dict):
        return {"coverage": {}, "contradictions": [], "checked": 0}
    entries: list[dict] = [e for e in (contract.get("exports") or [])
                           if isinstance(e, dict)]
    by_leaf: dict[str, list[dict]] = {}
    defaults_by_leaf: dict[str, dict] = _semantic_contract_signatures(contract)
    for entry in entries:
        leaf = str(entry.get("symbol") or "").split(".")[-1]
        if leaf:
            by_leaf.setdefault(leaf, []).append(entry)
    # Precompute documented constant returns for unambiguous leaves.
    constant_by_leaf: dict[str, tuple[bool, object, dict]] = {}
    for leaf, candidates in by_leaf.items():
        consts = [_entry_returns_constant(e) for e in candidates]
        if not consts or not all(ok for ok, _ in consts):
            continue
        values = [v for _, v in consts]
        first = values[0]
        if all(_strict_constant_equal(v, first) for v in values[1:]):
            constant_by_leaf[leaf] = (True, first, candidates[0])
    coverage: dict[str, dict] = {}
    contradictions: list[dict] = []
    total_checked = 0
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name") or "test")
        reasons = reasons_by_test.get(name) or []
        if not reasons:
            continue
        code = str(test.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        checked = 0
        statuses: list[str] = []
        steps = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                leaf = _called_leaf(node)
                if leaf in defaults_by_leaf:
                    steps += 1
            if not isinstance(node, ast.Assert):
                continue
            test_expr = node.test
            if not (isinstance(test_expr, ast.Compare)
                    and len(test_expr.ops) == 1
                    and len(test_expr.comparators) == 1):
                continue
            op = test_expr.ops[0]
            if not isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                continue
            left, right = test_expr.left, test_expr.comparators[0]
            call = None
            expected_node = None
            if isinstance(left, ast.Call):
                call, expected_node = left, right
            elif isinstance(right, ast.Call):
                call, expected_node = right, left
            if call is None or expected_node is None:
                continue
            ok_expected, expected_value = _literal_expected_node(expected_node)
            if not ok_expected:
                continue
            leaf = _called_leaf(call)
            info = constant_by_leaf.get(leaf)
            if info is None:
                continue
            _, actual_value, entry = info
            checked += 1
            equal = _strict_constant_equal(actual_value, expected_value)
            if isinstance(op, (ast.Is, ast.IsNot)):
                # Identity on the documented literal: None/bool/large
                # literals are singleton-like; use value+type equality.
                consistent = equal if isinstance(op, ast.Is) else not equal
            else:
                consistent = equal if isinstance(op, ast.Eq) else not equal
            if consistent:
                statuses.append("consistent")
                continue
            statuses.append("contradiction")
            quote = _public_quote_for_constant(
                entry, invariants, actual_value)
            if quote:
                actual_text = repr(actual_value)
                expected_text = repr(expected_value)
                contradictions.append({
                    "test": name,
                    "entry": name,
                    "assertion": ast.unparse(test_expr)[:300],
                    "steps": [
                        f"{leaf}(...) is documented to return "
                        f"{actual_text}",
                        f"assertion expects {expected_text}",
                    ],
                    "computed": actual_text,
                    "expected": expected_text,
                    "spec_quote": quote[:1000],
                    "counterexample": (
                        f"{ast.unparse(call)[:160]} returns {actual_text} "
                        f"but the assertion expects {expected_text}"),
                    "problem": (
                        f"assertion contradicts documented constant return "
                        f"of {actual_text}"),
                    "fix": (f"assert the call is {actual_text} or remove the "
                            f"contradictory expectation"),
                })
        if checked or steps:
            total_checked += checked
            coverage[name] = {
                "passes": 0, "assertions": checked,
                "statuses": statuses, "trace_steps": steps,
                "deterministic": True,
            }
    return {"coverage": coverage, "contradictions": contradictions,
            "checked": total_checked}

def _assertion_inventory(tests: list[dict]) -> dict[str, int]:
    return _speedups.assertion_inventory(tests)

_REJECTION_CODES = frozenset({
    "no_change", "duplicate", "target_scope", "syntax_or_structure",
    "invalid_derivation", "missing_public_quote", "unsupported_expectation",
    "unauthorized_removal", "weakening", "test_local_error", "guard_error",
    "guard_uncertain", "budget_exhausted",
})
_RETRIABLE_REJECTION_CODES = frozenset({
    "syntax_or_structure", "test_local_error", "invalid_derivation",
    "missing_public_quote", "unsupported_expectation"})
def _classify_rejection(reason: object, *, stage: str = "guard",
                        deterministic_kind: str = "",
                        default: str = "unsupported_expectation") -> str:
    low = str(reason or "").lower()
    kind = str(deterministic_kind or "").strip().lower()
    if "guard error" in low:
        return "guard_error"
    if kind == "noop" or "no-op" in low or "noop" in low:
        return "no_change"
    if kind == "duplicate" or "duplicate patch" in low:
        return "duplicate"
    if ("limit reached" in low or "combined candidate limit" in low
            or "budget" in low):
        return "budget_exhausted"
    if ("target not in accepted findings" in low
            or "unknown or duplicate test name" in low
            or "invalid new test name" in low):
        return "target_scope"
    if ("derivation" in low or "formula" in low
            or "unverifiable" in low):
        return "invalid_derivation"
    if "remov" in low or "weakening" in low or "weakens" in low:
        if ("contradicts quoted bound" in low
                or "not acknowledged" in low
                or "removal lacks valid" in low
                or "weakens" in low):
            return "weakening"
        return "unauthorized_removal"
    if "test-local" in low or "local helper" in low:
        return "test_local_error"
    if ("quote" in low or "spec authority" in low
            or "authority" in low):
        return "missing_public_quote"
    if ("parse" in low or "syntax" in low or "define" in low
            or "short" in low or "empty patch code" in low
            or "not a list" in low or "not an object" in low
            or "ast guard" in low or "schema" in low
            or "blocker" in low or "parametrize" in low
            or "would drop" in low or "drop original" in low):
        return "syntax_or_structure"
    if stage == "guard" or "guard" in low or "uncertain" in low:
        return "guard_uncertain"
    return default
def _annotate_rejection(item: object, *, stage: str,
                        candidate: dict | None = None,
                        ast_hash: str | None = None,
                        default_code: str | None = None) -> dict:
    if not isinstance(item, dict):
        item = {"reason": str(item)}
    item_stage = str(item.get("stage") or stage)
    if item_stage not in ("prepare", "structural", "precheck", "guard"):
        item_stage = "prepare"
    item["stage"] = item_stage
    existing = str(item.get("rejection_code") or "").strip()
    if existing in _REJECTION_CODES:
        code = existing
    else:
        default = default_code or (
            "guard_uncertain" if item_stage == "guard"
            else "unsupported_expectation")
        code = _classify_rejection(
            item.get("reason"), stage=item_stage,
            deterministic_kind=str(
                item.get("deterministic_reject_kind") or ""),
            default=default)
    item["rejection_code"] = code
    item["retriable"] = code in _RETRIABLE_REJECTION_CODES
    if isinstance(candidate, dict):
        if not item.get("rejected_ast_hash"):
            code_hash = ast_hash or _guard_helpers.normalized_ast_hash(
                candidate.get("code"))
            if code_hash:
                item["rejected_ast_hash"] = code_hash
        fids = candidate.get("finding_ids")
        if isinstance(fids, list) and fids \
                and "finding_ids" not in item:
            item["finding_ids"] = [str(x) for x in fids if str(x)]
        if not item.get("scope") and candidate.get("name"):
            item["scope"] = str(candidate.get("name"))
    elif ast_hash and not item.get("rejected_ast_hash"):
        item["rejected_ast_hash"] = ast_hash
    if not item.get("scope") and item.get("name"):
        item["scope"] = str(item.get("name"))
    return item
def _annotate_rejection_lists(meta: dict, rejected: list,
                              candidates: object = ()) -> None:
    by_name = {str(c.get("name") or ""): c for c in (candidates or ())
               if isinstance(c, dict)}
    for item in meta.get("guard_precheck_rejected") or []:
        if isinstance(item, dict):
            _annotate_rejection(
                item, stage="precheck",
                candidate=by_name.get(str(item.get("name") or "")))
    for item in meta.get("guard_rejected") or []:
        if isinstance(item, dict):
            item_stage = (
                "precheck"
                if str(item.get("guard_review_path") or "")
                == "deterministic_reject" else "guard")
            _annotate_rejection(
                item, stage=item_stage,
                candidate=by_name.get(str(item.get("name") or "")))
    for item in rejected or []:
        if not isinstance(item, dict):
            continue
        path = str(item.get("guard_review_path") or "")
        reason = str(item.get("reason") or "")
        if path == "deterministic_reject" \
                or reason.startswith("guard precheck"):
            item_stage = "precheck"
        elif path == "full" or reason.startswith("guard rejected"):
            item_stage = "guard"
        else:
            item_stage = "prepare"
        _annotate_rejection(
            item, stage=item_stage,
            candidate=by_name.get(str(item.get("name") or "")))
def _merge_semantic_site_reports(pass_objs: object,
                                 inventory: dict) -> list[dict]:
    aliases = inventory.get("aliases") if isinstance(inventory, dict) \
        else {}
    aliases = aliases if isinstance(aliases, dict) else {}
    seen: dict[str, set[str]] = {}
    merged: list[dict] = []
    for obj in pass_objs or ():
        pass_new: dict[str, set[str]] = {}
        for entry in _coverage.semantic_reply_reports(obj):
            raw_name = entry.get("test", entry.get(
                "test_name", entry.get("name", entry.get("entry"))))
            name = str(raw_name or "").strip()
            canonical = str(aliases.get(name, name))
            bucket = seen.setdefault(canonical, set())
            pending = pass_new.setdefault(canonical, set())
            assertions = entry.get("assertions")
            if not isinstance(assertions, list):
                merged.append(dict(entry))
                continue
            kept: list = []
            for assertion in assertions:
                if isinstance(assertion, dict):
                    text = assertion.get("assertion")
                    raw_status = assertion.get("status")
                    status = None if raw_status is None else str(
                        raw_status).strip().lower()
                elif isinstance(assertion, str):
                    text = assertion
                    status = None
                else:
                    kept.append(assertion)
                    continue
                norm = _coverage.normalize_expression(text) \
                    if text is not None else ""
                confirmed = (
                    status is None
                    or status in _coverage.VERIFIED_REPORT_STATUSES)
                if norm and confirmed and norm in bucket:
                    continue
                if norm and confirmed:
                    pending.add(norm)
                kept.append(assertion)
            out = dict(entry)
            out["assertions"] = kept
            merged.append(out)
        for name, norms in pass_new.items():
            seen.setdefault(name, set()).update(norms)
    return merged
def _revision_messages(spec: object, contract: object, invariants: object,
                       tests: list[dict], findings: list[dict]) -> list[dict]:
    spec_text = "\n".join(f"{i + 1}. {s}"
                          for i, s in enumerate(spec if isinstance(spec, list)
                                               else [str(spec or "")]))
    inv_text = "\n".join(
        f"- {inv.get('id', '')}: {inv.get('statement', '')}"
        for inv in (invariants or []) if isinstance(inv, dict))
    names = []
    for f in findings:
        for n in f.get("test_names") or []:
            if n not in names:
                names.append(n)
    affected = [t for t in tests if t.get("name") in names]
    user = (
        "SPEC:\n" + spec_text
        + "\n\nAPI CONTRACT (JSON):\n"
        + json.dumps(contract or {}, ensure_ascii=False,
                     separators=(",", ":"))
        + "\n\nINVARIANTS:\n" + inv_text
        + "\n\nACCEPTED FINDINGS (JSON):\n"
        + json.dumps(findings, ensure_ascii=False, indent=1)
        + "\n\nAFFECTED TESTS (JSON):\n"
        + json.dumps(_tests_payload(affected), ensure_ascii=False)
        + "\n\nReturn ONLY JSON patches."
    )
    return [{"role": "system", "content": REVISION_SYS},
            {"role": "user", "content": user}]

def _revision_repair_messages(spec: object, contract: object,
                              invariants: object, tests: list[dict],
                              findings: list[dict], rejected: list[dict]
                              ) -> list[dict]:
    base = _revision_messages(spec, contract, invariants, tests, findings)
    issues = [{
        "name": r.get("name"),
        "reason": r.get("reason"),
        "test_defs": r.get("test_defs") or [],
    } for r in rejected if r.get("name")]
    user = (
        "STRUCTURAL PATCH GUARD REJECTED the previous revision output: "
        + json.dumps(issues, ensure_ascii=False)
        + "\nReturn ONLY corrected JSON patches. Each patch must contain "
        "exactly one top-level function definition with the exact target test "
        "name; do not include the original function alongside the corrected "
        "function. Keep the same public-only constraints and findings."
    )
    return base + [{"role": "user", "content": user}]

def _revision_completeness_messages(spec: object, contract: object,
                                    invariants: object, tests: list[dict],
                                    unaddressed: list[dict]) -> list[dict]:
    base = _revision_messages(spec, contract, invariants, tests, unaddressed)
    summary = [{
        "id": f.get("id"),
        "lens": f.get("lens"),
        "test_names": f.get("test_names") or [],
    } for f in unaddressed]
    user = (
        "COMPLETENESS RETRY: the previous revision output did not address "
        "these accepted findings: "
        + json.dumps(summary, ensure_ascii=False)
        + "\nReturn ONLY corrected JSON patches for the named tests. For every "
        "spec_true_breaks_tests finding, patch every test named in that "
        "finding. Preserve all unrelated tests and existing test names."
    )
    return base + [{"role": "user", "content": user}]

def _patch_has_semantic_change(candidate: dict) -> bool:
    return _rev_patch.patch_has_semantic_change(candidate)

def _finding_coverage(findings: list[dict], candidates: list[dict]) -> list[dict]:
    return _rev_patch.finding_coverage(findings, candidates)

def _mark_guard_coverage(coverage: list[dict], applied_names: set[str],
                         full_guard_names: set[str] | None = None) -> None:
    _rev_patch.mark_guard_coverage(coverage, applied_names, full_guard_names)

def _guard_messages(spec: object, contract: object, invariants: object,
                    findings: list[dict], candidates: list[dict]) -> list[dict]:
    spec_text = "\n".join(f"{i + 1}. {s}"
                          for i, s in enumerate(spec if isinstance(spec, list)
                                               else [str(spec or "")]))
    inv_text = "\n".join(
        f"- {inv.get('id', '')}: {inv.get('statement', '')}"
        for inv in (invariants or []) if isinstance(inv, dict))
    user = (
        "SPEC:\n" + spec_text
        + "\n\nAPI CONTRACT (JSON):\n"
        + json.dumps(contract or {}, ensure_ascii=False,
                     separators=(",", ":"))
        + "\n\nINVARIANTS:\n" + inv_text
        + "\n\nPUBLIC PATCH REVIEW PAYLOAD (JSON):\n"
        + _guard_helpers.guard_payload_json(findings, candidates)
        + "\n\nReview every patch independently and return ONLY JSON."
    )
    return [{"role": "system", "content": GUARD_SYS},
            {"role": "user", "content": user}]

def _test_name_aliases(tests: list[dict]) -> dict[str, str]:
    return _speedups.test_name_aliases(tests)

def filter_findings(obj: object, tests: list[dict], spec: object,
                    contract: object, invariants: object,
                    limit: int = 5) -> tuple[list[dict], list[dict]]:
    """Keep findings with exact public evidence and existing test names."""
    aliases = _test_name_aliases(tests)
    by_name = set(aliases.values())
    corpus = _spec_corpus(spec, contract, invariants)
    corpus_tokens = _content_tokens(corpus)
    kept: list[dict] = []
    dropped: list[dict] = []
    raw = obj.get("findings") if isinstance(obj, dict) else None
    if not isinstance(raw, list):
        return kept, [{"reason": "findings is not a list"}]
    seen: set[tuple] = set()
    for item in raw:
        if len(kept) >= limit:
            dropped.append({"reason": "finding limit reached"})
            break
        if not isinstance(item, dict):
            dropped.append({"reason": "finding is not an object"})
            continue
        lens = str(item.get("lens") or "").strip()
        if lens not in ("spec_true_breaks_tests",
                        "spec_violating_passes_tests"):
            dropped.append({"reason": "unknown lens", "lens": lens})
            continue
        names = item.get("test_names") or item.get("test_name") or []
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list):
            names = []
        mapped: list[str] = []
        for n in names:
            key = str(n).strip()
            target = aliases.get(key)
            if target and target not in mapped:
                mapped.append(target)
        names = mapped
        if not names:
            dropped.append({"reason": "no existing test name", "lens": lens})
            continue
        quote = str(item.get("spec_quote") or item.get("quote") or "").strip()
        nq = _norm(quote)
        quote_tentative = False
        if len(nq) < 12 or nq not in corpus:
            qtokens = _content_tokens(quote)
            overlap = (len(qtokens & corpus_tokens) / len(qtokens)
                       if qtokens else 0.0)
            if len(nq) >= 12 and len(qtokens) >= 3 and overlap >= 0.6:
                # Semantically grounded paraphrase: keep as tentative so the
                # revision/guard path can verify against the public corpus
                # instead of silently dropping the finding.
                quote_tentative = True
            else:
                dropped.append({
                    "reason": "spec quote not found in public spec/contract",
                    "quote": quote[:120], "lens": lens})
                continue
        counter = str(item.get("counterexample") or "").strip()
        problem = str(item.get("problem") or "").strip()
        fix = str(item.get("fix") or "").strip()
        if len(counter) < 10 or len(problem) < 8 or len(fix) < 5:
            dropped.append({"reason": "incomplete finding", "lens": lens})
            continue
        key = (lens, tuple(names), nq)
        if key in seen:
            dropped.append({"reason": "duplicate finding", "lens": lens})
            continue
        seen.add(key)
        entry = {
            "id": f"F{len(kept) + 1}", "lens": lens, "test_names": names,
            "spec_quote": quote[:1000], "counterexample": counter[:2000],
            "problem": problem[:1000], "fix": fix[:1000],
        }
        if quote_tentative:
            entry["quote_tentative"] = True
        if lens == "spec_true_breaks_tests":
            misread = _grounding.detect_conditional_misread(
                entry, public_text=corpus)
            if misread.get("misread"):
                dropped.append({
                    "reason": "false conditional-to-constant misread",
                    "lens": lens, "detail": misread.get("reason", "")})
                continue
        kept.append(entry)
    return kept, dropped

def prepare_patches(obj: object, tests: list[dict], ast_check_fn, *,
                    allowed_names: set[str] | None = None,
                    allow_new_tests: bool = False
                    ) -> tuple[list[dict], list[dict]]:
    """Validate candidate patches and return ``(candidates, rejected)``."""
    if not isinstance(obj, dict) or not isinstance(obj.get("patches"), list):
        return [], [_annotate_rejection(
            {"reason": "patches is not a list"}, stage="prepare")]
    by_name = {str(t.get("name") or ""): t for t in tests
               if isinstance(t, dict)}
    index = {str(t.get("name") or ""): i for i, t in enumerate(tests)
             if isinstance(t, dict)}
    candidates: list[dict] = []
    rejected: list[dict] = []
    seen: set[str] = set()
    submitted_hashes: dict[str, str | None] = {}
    for item in obj.get("patches") or []:
        if len(candidates) >= 4:
            rejected.append({"reason": "patch limit reached"})
            break
        if not isinstance(item, dict):
            rejected.append({"reason": "patch is not an object"})
            continue
        name = str(item.get("name") or "").strip()
        if name not in submitted_hashes:
            submitted_hashes[name] = _guard_helpers.normalized_ast_hash(
                str(item.get("code") or ""))
        is_existing = name in by_name
        if name in seen or (not is_existing and not allow_new_tests):
            rejected.append({"reason": "unknown or duplicate test name",
                             "name": name})
            continue
        if not is_existing and not re.fullmatch(
                r"test_[A-Za-z0-9_]+", name):
            rejected.append({"reason": "invalid new test name",
                             "name": name})
            continue
        if is_existing and allowed_names is not None \
                and name not in allowed_names:
            rejected.append({
                "reason": "patch target not in accepted findings",
                "name": name})
            continue
        code = str(item.get("code") or "").strip()
        if not code:
            rejected.append({"reason": "empty patch code", "name": name})
            continue
        if is_existing:
            old = by_name[name]
            orig_code = str(old.get("code") or "")
            if len(code) < max(80, int(len(orig_code) * 0.25)):
                rejected.append({"reason": "patch unexpectedly short",
                                 "name": name})
                continue
        else:
            old = {"name": name, "kind": str(item.get("kind") or "positive"),
                   "code": ""}
            orig_code = ""
            if len(code) < 24:
                rejected.append({"reason": "patch unexpectedly short",
                                 "name": name})
                continue
        try:
            probs = list(ast_check_fn(code) or [])
        except _CALL_ERRORS as exc:
            probs = [f"guard error: {exc}"]
        if probs:
            rejected.append({"reason": "AST guard failed", "name": name,
                             "guards": probs[:5]})
            continue
        if not re.search(rf"(?m)^\s*def\s+{re.escape(name)}\s*\(",
                         code):
            rejected.append({"reason": "patch does not define named test",
                             "name": name})
            continue
        try:
            defs = _test_defs(code)
        except SyntaxError as exc:
            rejected.append({"reason": "patch does not parse", "name": name,
                             "guard": str(exc)[:200]})
            continue
        if is_existing:
            try:
                orig_defs = _test_defs(orig_code)
            except SyntaxError:
                orig_defs = []
            missing_defs = [d for d in orig_defs
                            if d != name and d not in defs]
            if missing_defs:
                rejected.append({
                    "reason": "patch would drop original test function(s)",
                    "name": name, "test_defs": defs[:5],
                    "dropped_tests": missing_defs[:5]})
                continue
            multi_orig = (len(orig_defs) > 1
                          and len(orig_defs) == len(set(orig_defs)))
            if defs != [name] and not (
                    multi_orig and len(defs) == len(orig_defs)
                    and set(defs) == set(orig_defs)):
                rejected.append({
                    "reason": "patch must define exactly the named test",
                    "name": name, "test_defs": defs[:5]})
                continue
        elif defs != [name]:
            rejected.append({
                "reason": "new test patch must define exactly the named test",
                "name": name, "test_defs": defs[:5]})
            continue
        seen.add(name)
        candidate = {
            "name": name, "code": code, "original_code": orig_code,
            "old": dict(old), "index": index.get(name),
        }
        if not is_existing:
            candidate["is_new_test"] = True
        candidates.append(candidate)
    for entry in rejected:
        _annotate_rejection(
            entry, stage="prepare",
            ast_hash=submitted_hashes.get(str(entry.get("name") or "")))
    return candidates, rejected

def _apply_candidates(tests: list[dict], candidates: list[dict]
                      ) -> tuple[list[dict], list[dict]]:
    patched = [dict(t) for t in tests if isinstance(t, dict)]
    applied: list[dict] = []
    for c in candidates:
        if c.get("is_new_test"):
            patched.append({
                "name": c["name"],
                "kind": str((c.get("old") or {}).get("kind") or "positive"),
                "code": c["code"],
            })
            applied.append({
                "name": c["name"],
                "original_chars": 0,
                "patched_chars": len(c.get("code") or ""),
            })
            continue
        idx = int(c["index"])
        if 0 <= idx < len(patched):
            patched[idx] = dict(c["old"], code=c["code"])
            applied.append({
                "name": c["name"],
                "original_chars": len(c.get("original_code") or ""),
                "patched_chars": len(c.get("code") or ""),
            })
    return patched, applied

def _enrich_candidate(candidate: dict, kept: list[dict]) -> None:
    if candidate.get("is_new_test"):
        candidate["finding_ids"] = [
            f.get("id") for f in kept
            if _rev_guard.finding_requests_new_test(f)]
    else:
        candidate["finding_ids"] = [
            f.get("id") for f in kept
            if candidate["name"] in (f.get("test_names") or [])]
    candidate["weakening"] = _weakening_deltas(
        candidate.get("original_code") or "", candidate.get("code") or "")
    candidate["semantic_changes"] = _semantic_changes(
        candidate.get("original_code") or "", candidate.get("code") or "")
    candidate["authorized_removals"] = _authorized_removals(candidate, kept)

def apply_patches(obj: object, tests: list[dict], ast_check_fn, *,
                  allowed_names: set[str] | None = None
                  ) -> tuple[list[dict], list[dict], list[dict]]:
    """Return ``(patched_tests, applied, rejected)``."""
    candidates, rejected = prepare_patches(
        obj, tests, ast_check_fn, allowed_names=allowed_names)
    patched, applied = _apply_candidates(tests, candidates)
    return patched, applied, rejected

_RAISES_NAMES = {
    "raises", "assertRaises", "assertRaisesRegex", "warns", "assertWarns",
    "assertWarnsRegex",
}

_PARAM_BOUND_RE = re.compile(r"(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)")

def _unquote_row_text(text: object) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError, TypeError):
        return raw
    if isinstance(value, str):
        return value
    return str(value)

def _row_cited_in_finding(row_text: object, finding_text: object) -> bool:
    norm_finding = _norm(finding_text)
    raw = str(row_text or "").strip()
    if not raw or not norm_finding:
        return False
    forms = {_norm(raw)}
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError, TypeError):
        value = None
        ok = False
    else:
        ok = True
    if ok:
        forms.add(_norm(repr(value)))
        if isinstance(value, str):
            forms.add(_norm(value))
        else:
            forms.add(_norm(str(value)))
    for form in forms:
        if len(form) >= 2 and form in norm_finding:
            return True
    return False

def _row_evidence_cited(row_text: object, row_nums: object,
                        finding_text: object) -> bool:
    if _row_cited_in_finding(row_text, finding_text):
        return True
    nums = row_nums if isinstance(row_nums, (list, tuple)) else []
    distinct = []
    for value in nums:
        try:
            if isinstance(value, bool):
                continue
            if float(value).is_integer():
                token = str(int(value))
            else:
                token = str(value)
        except (TypeError, ValueError):
            continue
        if token not in distinct:
            distinct.append(token)
    if len(distinct) < 2:
        return False
    norm_finding = _norm(finding_text)
    for token in distinct:
        if not re.search(rf"(?<![0-9]){re.escape(token)}(?![0-9])",
                         norm_finding):
            return False
    return True

def _authorized_removals(candidate: dict, findings: list[dict]) -> list[dict]:
    name = str(candidate.get("name") or "")
    weakening = candidate.get("weakening") or {}
    if not name or not weakening:
        return []
    relevant = [
        f for f in findings
        if isinstance(f, dict)
        and f.get("lens") == "spec_true_breaks_tests"
        and name in [str(x) for x in (f.get("test_names") or [])]
    ]
    if not relevant:
        return []
    out: list[dict] = []
    seen: set[tuple] = set()
    for f in relevant:
        quote = str(f.get("spec_quote") or "").strip()
        if not quote:
            continue
        blob = " ".join(
            str(f.get(k) or "")
            for k in ("counterexample", "problem", "fix"))
        if not blob.strip():
            continue
        evidence_blob = " ".join(
            str(f.get(k) or "")
            for k in ("counterexample", "problem"))
        for row in weakening.get("removed_parametrize") or []:
            if not isinstance(row, dict):
                continue
            row_text = str(row.get("text") or "")
            row_nums = row.get("nums") or []
            cited = (_row_evidence_cited(row_text, row_nums, evidence_blob)
                     if row_nums else _row_cited_in_finding(row_text, blob))
            if not cited:
                continue
            key = ("parametrize_row", _norm(_unquote_row_text(row_text)),
                   str(f.get("id") or ""))
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "kind": "parametrize_row",
                "text": row_text[:200],
                "finding_id": f.get("id"),
                "spec_quote": quote[:500],
            })
        for atext in weakening.get("removed_assertion_texts") or []:
            text = str(atext or "").strip()
            if not text:
                continue
            if _norm(text) not in _norm(blob) and text not in blob:
                continue
            key = ("assertion", _norm(text), str(f.get("id") or ""))
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "kind": "assertion",
                "text": text[:200],
                "finding_id": f.get("id"),
                "spec_quote": quote[:500],
            })
    return out

def _removal_fully_authorized(candidate: dict) -> bool:
    auth = candidate.get("authorized_removals") or []
    if not auth:
        return False
    weakening = candidate.get("weakening") or {}
    if int(weakening.get("removed_raises_count") or 0) > 0:
        return False
    auth_rows = {
        _norm(_unquote_row_text(a.get("text")))
        for a in auth if a.get("kind") == "parametrize_row"}
    removed_rows = [
        _norm(_unquote_row_text(r.get("text")))
        for r in (weakening.get("removed_parametrize") or [])
        if isinstance(r, dict)]
    if any(row not in auth_rows for row in removed_rows):
        return False
    auth_asserts = {
        _norm(a.get("text")) for a in auth
        if a.get("kind") == "assertion"}
    removed_asserts = [
        _norm(t) for t in (weakening.get("removed_assertion_texts") or [])
        if str(t or "").strip()]
    if any(text not in auth_asserts for text in removed_asserts):
        return False
    if int(weakening.get("removed_assertion_count") or 0) \
            > len(removed_asserts):
        return False
    if int(weakening.get("removed_test_function_count") or 0) > 0:
        return False
    if int(weakening.get("removed_parametrize_count") or 0) \
            != len(weakening.get("removed_parametrize") or []):
        return False
    if int(weakening.get("removed_assertion_count") or 0) \
            != len(weakening.get("removed_assertion_texts") or []):
        return False
    return bool(removed_rows or removed_asserts)

def _filter_removal_derivations(cleaned: list[dict],
                                candidate: dict) -> list[dict]:
    if not _removal_fully_authorized(candidate):
        return cleaned
    auth = candidate.get("authorized_removals") or []
    assert_texts = {
        _norm(str(a.get("text") or "")) for a in auth
        if a.get("kind") == "assertion"}
    out: list[dict] = []
    for item in cleaned:
        claim = str(item.get("claim") or "")
        low = claim.lower()
        removal_claim = bool(re.search(
            r"\b(?:remov(?:e|es|ed|al|ing)|delet(?:e|es|ed|ion|ing)|"
            r"drop(?:s|ped|ping)?)\b", low))
        if not removal_claim:
            norm_claim = _norm(claim)
            if any(t and t in norm_claim for t in assert_texts):
                removal_claim = True
        if removal_claim:
            continue
        out.append(item)
    return out

def _removal_only_rejection(reason: object) -> bool:
    low = str(reason or "").lower()
    if not low:
        return False
    removal_signal = any(token in low for token in (
        "remov", "delet", "silence", "never explicitly states",
        "explicitly states", "unapproved removal", "permission to remove",
        "not acknowledged", "removal_justification",
        "lacks valid public justification"))
    if not removal_signal:
        return False
    other_problem = any(token in low for token in (
        "factually wrong", "contradicts the spec", "wrong expectation",
        "not derivable", "lack required expected_derivations",
        "invalid or unverified semantic derivation", "added row",
        "added assertion", "incorrect", "does not match the quoted rule"))
    # "added rows are individually spec-derivable" is not a problem.
    if "individually spec-derivable" in low:
        other_problem = False
    return not other_problem

def _removed_bound_conflict(weakening: dict, findings: list[dict],
                            authorized_rows: set[str] | None = None
                            ) -> str | None:
    bounds: list[tuple[str, float]] = []
    for f in findings:
        quote = str(f.get("spec_quote") or "")
        for match in _PARAM_BOUND_RE.finditer(quote):
            bounds.append((match.group(1), float(match.group(2))))
    skip = authorized_rows or set()
    for row in weakening.get("removed_parametrize") or []:
        if _norm(_unquote_row_text(row.get("text"))) in skip:
            continue
        for num in row.get("nums") or []:
            for op, bound in bounds:
                bad = (
                    (op == ">=" and num < bound)
                    or (op == ">" and num <= bound)
                    or (op == "<=" and num > bound)
                    or (op == "<" and num >= bound)
                )
                if bad:
                    return (f"removed parametrize case {row.get('text')} "
                            f"contradicts quoted bound {op} {bound:g}")
    return None

_AUTHORITY_WORDS = {
    "raise", "raises", "raising", "raise", "valueerror", "typeerror",
    "error", "errors", "exception", "exceptions", "invalid", "reject",
    "rejects", "rejected", "forbid", "forbids", "disallow", "disallows",
    "must", "should", "otherwise", "require", "requires", "required",
    "pytest", "assert", "asserts", "when", "with", "that", "this",
    "from", "into", "have", "been", "being", "does", "their", "there",
    "also", "only", "then", "than", "such", "some", "more", "most",
    "test", "tests", "patched", "patch", "added", "add", "adds",
    "value", "values", "input", "inputs", "valid", "invalid", "check",
    "checks", "checked", "case", "cases", "row", "rows", "result",
    "results", "expected", "expect", "expects", "behavior", "behave",
    "call", "calls", "called", "argument", "arguments", "parameter",
    "parameters", "function", "functions", "method", "methods",
    "fails", "fail", "failed", "cannot", "must", "should", "requires",
}

def _content_tokens(*texts: object) -> set[str]:
    out: set[str] = set()
    for text in texts:
        for token in re.findall(r"[a-z_][a-z0-9_]{3,}", str(text or "").lower()):
            if token not in _AUTHORITY_WORDS:
                out.add(token)
    return out

def _corpus_authorizes_rejection(corpus: str, relevant: list[dict]) -> bool:
    """Match a public rejection clause to the finding's subject matter.

    A rejection clause anywhere in the corpus is not enough: it must share a
    non-authority content term with the finding (e.g. ``list``/``tuple`` or a
    symbol name), preventing an unrelated validation sentence from authorizing
    arbitrary new raises checks.
    """
    if not corpus or not relevant:
        return False
    finding_tokens: set[str] = set()
    for f in relevant:
        finding_tokens |= _content_tokens(
            f.get("spec_quote"), f.get("fix"), f.get("problem"),
            f.get("counterexample"))
    if not finding_tokens:
        return False
    chunks = re.split(r"[.;\n]+", corpus)
    for chunk in chunks:
        if not _REJECTION_AUTHORITY_RE.search(chunk):
            continue
        clause_tokens = _content_tokens(chunk)
        overlap = finding_tokens & clause_tokens
        if len(overlap) >= 2 or any(
                len(t) >= 8 or "_" in t for t in overlap):
            return True
    return False

def _validation_blocker_set(code: str, contract: object,
                            invariants: object) -> set[tuple[str, str]]:
    """Public-validator blockers (incl. raw schema) for one code string."""
    if not code:
        return set()
    out: set[tuple[str, str]] = set()
    try:
        from harness.invariant.support import pytest_static as ps_mod
        raw_schema = ps_mod.raw_parametrize_schema_problems(
            [{"name": "candidate", "code": code}])
        for item in raw_schema.get("blocking") or []:
            if isinstance(item, dict):
                out.add((str(item.get("rule") or "parametrize_schema"),
                         str(item.get("message") or "")))
    except (ImportError, TypeError, ValueError, KeyError, AttributeError,
            RecursionError, OverflowError, MemoryError, StopIteration):
        pass
    if not isinstance(contract, dict):
        return out
    try:
        from harness.invariant.support import public_validator as pv_mod
        res = pv_mod.validate_public_tests(
            [{"name": "candidate", "code": code}],
            invariant=None, contract=contract,
            invariants=invariants if isinstance(invariants, list) else [],
            features={"case_coverage": False, "conformance": False,
                      "sizing": False},
            require_metadata=False)
    except (ImportError, TypeError, ValueError, KeyError, AttributeError,
            RecursionError, OverflowError, MemoryError, StopIteration):
        return out
    for item in res.get("blocking") or []:
        if not isinstance(item, dict):
            continue
        out.add((str(item.get("rule") or ""),
                 str(item.get("message") or "")))
    return out

def _contract_has_deterministic_expectations(contract: object) -> bool:
    """True only when a public formula can verify arbitrary added rows.

    Static examples cover only their listed inputs and cannot validate new
    literal rows; require an executable public formula for additive rows.
    """
    if not isinstance(contract, dict):
        return False
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        rules = entry.get("rules") if isinstance(entry.get("rules"),
                                                 dict) else {}
        if rules.get("formula") or entry.get("formula"):
            return True
    return False

def _precheck_candidate(candidate: dict, findings: list[dict],
                        spec_corpus: str | None = None, *,
                        contract: object = None,
                        invariants: object = None,
                        blocker_cache: dict | None = None) -> list[str]:
    """Deterministic public-only safety checks on one candidate patch."""
    reasons: list[str] = []
    if isinstance(contract, dict) or contract is None:
        relevant_for_shape = _rev_guard.relevant_findings(
            candidate, findings or [])
        changes = candidate.get("semantic_changes")
        if not isinstance(changes, dict):
            changes = _semantic_changes(
                str(candidate.get("original_code") or ""),
                str(candidate.get("code") or ""))
        assignment_only = bool(changes.get("added_parametrize_count"))
        weakening = candidate.get("weakening")
        if not isinstance(weakening, dict):
            weakening = _weakening_deltas(
                str(candidate.get("original_code") or ""),
                str(candidate.get("code") or ""))
        has_removals = bool(
            int(weakening.get("removed_count") or 0)
            or int(weakening.get("removed_parametrize_count") or 0))
        coverage_addition = any(
            str(f.get("lens") or "") == "spec_violating_passes_tests"
            for f in relevant_for_shape)
        formula = _contract_has_deterministic_expectations(contract)
        if coverage_addition and assignment_only and not has_removals \
                and not formula:
            bad_rows = _rev_guard.additive_check_reasons(
                candidate, findings or [], formula,
                spec_corpus or "")
            if bad_rows:
                reasons.append(
                    "new literal parametrize rows lack deterministic public "
                    "formula/example or matching reference-helper/public-clause "
                    "verification: " + "; ".join(bad_rows[:3]) + "; drop or "
                    "correct only the offending added row(s) while preserving "
                    "original rows and assertions verbatim")
        added_assert = int(changes.get("added_assertion_count") or 0)
        removed_assert = int(weakening.get("removed_assertion_count") or 0)
        removal_with_new_assertions = any(
            str(f.get("lens") or "") == "spec_true_breaks_tests"
            for f in relevant_for_shape) and added_assert > removed_assert
        quotes = [str(f.get("spec_quote") or "")
                  for f in relevant_for_shape]
        if removal_with_new_assertions and not formula \
                and not _rev_guard.quote_has_rule(quotes):
            reasons.append(
                "removal patch adds unverifiable assertions without a "
                "deterministic public formula/example or quoted public rule")
    reasons.extend(_rev_patch.deterministic_assertion_conflicts(candidate))
    if isinstance(contract, dict) or contract is None:
        for rule, message in _guard_helpers.validation_blocker_diff(
                candidate, contract, invariants, blocker_cache,
                _validation_blocker_set):
            reasons.append(
                f"patch introduces public validation blocker "
                f"{rule}: {message[:200]}")
    new_raises = (
        _raises_check_snippets(candidate.get("code") or "")
        - _raises_check_snippets(candidate.get("original_code") or "")
    )
    name = candidate["name"]
    relevant = _rev_guard.relevant_findings(candidate, findings)
    if new_raises:
        quotes = [str(f.get("spec_quote") or "") for f in relevant]
        authorized = any(_REJECTION_AUTHORITY_RE.search(q) for q in quotes)
        if not authorized and spec_corpus:
            authorized = _corpus_authorizes_rejection(
                spec_corpus, relevant)
        if not authorized:
            reasons.append(
                "new exception/rejection check lacks explicit spec authority")
    weakening = candidate.get("weakening") or {}
    removed_defs = [str(x) for x in
                    (weakening.get("removed_test_functions") or []) if x]
    if removed_defs:
        reasons.append(
            "patch would remove existing test function(s): "
            + ", ".join(removed_defs[:5]))
    if int(weakening.get("removed_count") or 0) > 0:
        if not any(f.get("lens") == "spec_true_breaks_tests"
                   for f in relevant):
            reasons.append(
                "patch removes existing checks without spec_true_breaks finding")
        authorized = candidate.get("authorized_removals")
        if authorized is None:
            authorized = _authorized_removals(candidate, findings)
            candidate["authorized_removals"] = authorized
        evidence_blob = " ".join(
            str(f.get(k) or "")
            for f in relevant
            for k in ("counterexample", "problem"))
        removed_rows = {
            _norm(_unquote_row_text(r.get("text"))): r
            for r in (weakening.get("removed_parametrize") or [])
            if isinstance(r, dict)}
        auth_rows: set[str] = set()
        for a in authorized:
            if a.get("kind") != "parametrize_row":
                continue
            key = _norm(_unquote_row_text(a.get("text")))
            row = removed_rows.get(key) or {}
            nums = row.get("nums") or []
            if nums and not _row_evidence_cited(
                    a.get("text"), nums, evidence_blob):
                continue
            auth_rows.add(key)
        conflict = _removed_bound_conflict(
            weakening, relevant, authorized_rows=auth_rows)
        if conflict:
            reasons.append(conflict)
    return reasons

def _norm_guard_verdict(value: object) -> str:
    text = str(value or "").strip().lower()
    if text in ("approve", "approved", "accept", "accepted", "ok", "pass"):
        return "approve"
    return "reject"

def _valid_guard_quote(quote: object, corpus: str | None) -> bool:
    nq = _norm(quote)
    if len(nq) < 12:
        return False
    return True if corpus is None else nq in corpus

def _clean_derivations(raw: object) -> list[dict]:
    out: list[dict] = []
    if not isinstance(raw, list):
        return out
    for item in raw[:8]:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim") or "").strip()[:300]
        steps_raw = item.get("steps")
        steps: list[str] = []
        if isinstance(steps_raw, list):
            steps = [str(s).strip()[:300] for s in steps_raw
                     if str(s).strip()][:10]
        elif isinstance(steps_raw, str) and steps_raw.strip():
            steps = [steps_raw.strip()[:600]]
        computed = item.get("computed")
        computed_s = (str(computed).strip()[:300]
                      if computed is not None else "")
        out.append({
            "claim": claim,
            "steps": steps,
            "computed": computed_s,
            "matches_patch": item.get("matches_patch"),
        })
    return out

_ARITHMETIC_CLAIM_RE = re.compile(
    r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*"
    r"(-?\d+(?:\.\d+)?)(?:\s*(?:=|->|=>|equals?|gives?)\s*"
    r"(-?\d+(?:\.\d+)?))?")

def _derivation_arithmetic_consistent(item: dict) -> bool:
    """Recompute explicit literal arithmetic claims in a derivation."""
    return _rev_patch.derivation_arithmetic_consistent(item)

def _derivations_valid(cleaned: list[dict], needed: int,
                       candidate: dict | None = None) -> bool:
    return _rev_patch.derivations_valid(cleaned, needed, candidate)

def _guard_decisions(obj: object, candidates: list[dict],
                     spec_corpus: str | None = None
                     ) -> tuple[list[dict], list[dict], list[dict]]:
    """Fail-closed, per-patch interpretation of verifier output."""
    if not isinstance(obj, dict):
        rejected = [{"name": c["name"], "verdict": "reject",
                     "reason": "guard response is not a JSON object"}
                    for c in candidates]
        return [], rejected, [dict(r) for r in rejected]
    global_raw = obj.get("verdict")
    global_v = _norm_guard_verdict(global_raw) if global_raw is not None else None
    global_reason = str(obj.get("reason") or "").strip()[:500]
    entries: dict[str, dict] = {}
    raw = obj.get("patches")
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            entries[name] = {
                "verdict": _norm_guard_verdict(item.get("verdict")),
                "reason": str(item.get("reason") or "").strip()[:500],
                "spec_quote": str(item.get("spec_quote") or "").strip()[:500],
                "changes_behavior": item.get("changes_behavior"),
                "removes_existing_check": item.get("removes_existing_check"),
                "removal_justification": str(
                    item.get("removal_justification") or "").strip()[:500],
                "expected_derivations": _clean_derivations(
                    item.get("expected_derivations")),
                "rejection_code": str(
                    item.get("rejection_code") or "").strip()[:64],
            }
    approved: list[dict] = []
    rejected: list[dict] = []
    verdicts: list[dict] = []
    for c in candidates:
        name = c["name"]
        entry = entries.get(name)
        if entry is None:
            if not entries and global_v == "reject":
                reason = global_reason or "guard overall reject"
            else:
                reason = "missing per-patch guard verdict"
            entry = {"verdict": "reject", "reason": reason}
        weakening = c.get("weakening") or {}
        has_removals = int(weakening.get("removed_count") or 0) > 0
        fully_auth = _removal_fully_authorized(c)
        auth_quote = next((
            str(a.get("spec_quote") or "").strip()
            for a in (c.get("authorized_removals") or [])
            if str(a.get("spec_quote") or "").strip()), "")
        auth_ids: list[str] = []
        for a in c.get("authorized_removals") or []:
            fid = str(a.get("finding_id") or "").strip()
            if fid and fid not in auth_ids:
                auth_ids.append(fid)
        auth_source = ",".join(f"finding:{i}" for i in auth_ids)
        if (entry["verdict"] != "approve" and fully_auth
                and _removal_only_rejection(entry.get("reason"))):
            original_reason = entry.get("reason")
            entry = {
                **entry,
                "verdict": "approve",
                "normalized_from_reject": True,
                "original_reason": original_reason,
                "reason": (
                    "authorized removal/replacement per accepted "
                    "spec_true_breaks_tests finding; additions independently "
                    "derived"),
                "authorization_source": auth_source,
            }
            if not _valid_guard_quote(
                    entry.get("spec_quote"), spec_corpus) \
                    and _valid_guard_quote(auth_quote, spec_corpus):
                entry["spec_quote"] = auth_quote
            if has_removals:
                entry["removes_existing_check"] = True
                if not _valid_guard_quote(
                        entry.get("removal_justification"), spec_corpus):
                    entry["removal_justification"] = auth_quote
        if entry["verdict"] == "approve":
            if not _valid_guard_quote(entry.get("spec_quote"), spec_corpus):
                if fully_auth and _valid_guard_quote(auth_quote, spec_corpus):
                    entry = {
                        **entry,
                        "spec_quote": auth_quote,
                        "authorization_source": auth_source,
                    }
                else:
                    entry = {
                        **entry, "verdict": "reject",
                        "reason": "approval lacks valid public spec_quote",
                    }
            if entry["verdict"] == "approve" and has_removals:
                if fully_auth:
                    entry = {
                        **entry,
                        "removes_existing_check": True,
                        "authorization_source": auth_source,
                    }
                    if not _valid_guard_quote(
                            entry.get("removal_justification"), spec_corpus):
                        entry = {
                            **entry,
                            "removal_justification": auth_quote,
                            "removal_justification_normalized": True,
                        }
                elif entry.get("removes_existing_check") is not True:
                    entry = {
                        **entry, "verdict": "reject",
                        "reason": "removal not acknowledged by guard",
                    }
                elif not _valid_guard_quote(
                        entry.get("removal_justification"), spec_corpus):
                    entry = {
                        **entry, "verdict": "reject",
                        "reason": "removal lacks valid public justification quote",
                    }
            if entry["verdict"] == "approve":
                changes = c.get("semantic_changes") or {}
                if changes.get("requires_derivation"):
                    count = int(changes.get("total_additions") or 1)
                    needed = min(6, max(1, count))
                    derivs = _filter_removal_derivations(
                        list(entry.get("expected_derivations") or []), c)
                    if len(derivs) < needed:
                        entry = {
                            **entry, "verdict": "reject",
                            "reason": (
                                "approval lacks required expected_derivations "
                                f"({len(derivs)}/{needed})"),
                        }
                    elif not _derivations_valid(derivs, needed, c):
                        entry = {
                            **entry, "verdict": "reject",
                            "reason": "approval has invalid or unverified semantic derivation",
                        }
        verdicts.append({"name": name, **entry})
        if entry["verdict"] == "approve":
            approved.append(c)
        else:
            rejected.append({"name": name, **entry})
    return approved, rejected, verdicts

def run_test_audit(chat_fn, spec: object, contract: object,
                   invariants: object, tests: list[dict], parse_fn,
                   ast_check_fn, *, n_predict_audit: int = 1800,
                   n_predict_revision: int = 2600,
                   guard: bool | None = None,
                   semantic: bool | None = None,
                   completeness: bool | None = None,
                   n_predict_semantic: int = 1800,
                   n_predict_guard: int = 3000) -> tuple[list[dict], dict]:
    """Run semantic + adversarial audit + guarded single revision pass."""
    try:
        from harness.invariant.support import test_preprocess as _tp
        split = _tp.split_multifunction_tests(tests)
        if len(split.get("tests") or []) != len(tests):
            tests = list(split.get("tests") or [])
    except (ImportError, ValueError, TypeError, KeyError):
        pass
    guard_on = guard_enabled() if guard is None else bool(guard)
    semantic_on = (semantic_check_enabled() if semantic is None
                   else bool(semantic))
    completeness_on = (
        revision_completeness_enabled() if completeness is None
        else bool(completeness))
    pass_plan = _speedups.semantic_pass_policy(semantic_passes())
    meta: dict = {
        "enabled": True, "called": True, "audit_parse_ok": False,
        "semantic_enabled": semantic_on, "semantic_called": False,
        "semantic_parse_ok": False, "semantic_findings_total": 0,
        "semantic_findings_kept": 0, "semantic_elapsed_s": 0.0,
        "semantic_reasoning_chars": 0,
        "semantic_reasoning_budget": semantic_reasoning_budget(),
        "semantic_passes_configured": pass_plan["configured"],
        "semantic_pass2_mode": pass_plan["mode"],
        "semantic_pass2_policy": pass_plan["policy"],
        "semantic_pass2_decision": "not_applicable",
        "semantic_pass2_skip_reason": "semantic_disabled",
        "semantic_pass2_triggers": [], "semantic_pass2_reason": "",
        "semantic_pass2_trigger_detail": {},
        "semantic_pass2_targeted": False,
        "semantic_pass2_targeted_tests": [],
        "semantic_pass_details": [],
        "semantic_passes_run": 0, "semantic_pass_parse_ok": [],
        "semantic_pass_errors": [],
        "semantic_assertions_checked": 0,
        "semantic_assertions_expected": 0,
        "semantic_assertion_sites_checked": 0,
        "semantic_assertion_sites_expected": 0,
        "semantic_assertion_coverage_ratio": 0.0,
        "semantic_assertion_sites_ratio": 0.0,
        "semantic_unmatched_reports": [],
        "semantic_site_coverage": {},
        "audit_status": "not_run",
        "semantic_trace_coverage": {},
        "semantic_unverified_tests": [],
        "semantic_trace_contradictions": 0,
        "semantic_contradiction_details": [],
        "semantic_risks": {}, "branch_isolation": {},
        "findings_total": 0, "findings": [], "findings_dropped": [],
        "revision_called": False, "revision_parse_ok": False,
        "revision_repair_called": False, "revision_repair_parse_ok": False,
        "revision_repair_recovered": [], "revision_repair_elapsed_s": 0.0,
        "revision_completeness_enabled": completeness_on,
        "completeness_called": False, "completeness_parse_ok": False,
        "completeness_elapsed_s": 0.0, "completeness_recovered": [],
        "finding_coverage": [], "revision_unaddressed_findings": [],
        "revision_unverified_findings": [],
        "patches_applied": [], "patches_rejected": [], "tests_changed": [],
        "audit_elapsed_s": 0.0, "revision_elapsed_s": 0.0,
        "guard_enabled": guard_on, "guard_called": False,
        "guard_parse_ok": False, "guard_verdicts": [],
        "guard_rejected": [], "guard_precheck_rejected": [],
        "guard_review_paths": [], "guard_review_path": {},
        "guard_elapsed_s": 0.0,
        "guard_reasoning_budget": guard_reasoning_budget(),
        "guard_reasoning_chars": 0,
        "rejection_retry": {},
    }
    semantic_raw: list = []
    site_inventory: dict | None = None
    site_summary: dict | None = None
    semantic_pass_replies: list[dict] = []

    def _finalize_audit_confidence(findings_obj: object, *,
                                   parse_failure: bool = False) -> None:
        run = bool(semantic_on and isinstance(site_summary, dict))
        summary = dict(site_summary) if run else {}
        parse_ok = bool(summary.get("parse_ok", True))
        if run and not meta.get("semantic_parse_ok", False):
            parse_ok = False
        if parse_failure:
            parse_ok = False
        unresolved = list(summary.get("unresolved_high_risk") or [])
        threshold = summary.get("threshold",
                                _coverage.DEFAULT_COVERAGE_THRESHOLD)
        status = _coverage.audit_status(
            run=run, findings=findings_obj, coverage=summary,
            threshold=threshold, parse_ok=parse_ok,
            unresolved_high_risk=unresolved)
        if run:
            summary["audit_status"] = status
            confidence = dict(summary.get("confidence") or {})
            confidence["status"] = status
            confidence["parse_ok"] = parse_ok
            summary["confidence"] = confidence
            meta["semantic_site_coverage"] = {
                k: v for k, v in summary.items()
                if k not in ("inventory", "reconciliation")}
        meta.update(_coverage.audit_metadata_fields(
            summary if run else {"audit_status": status}))
        meta["audit_status"] = status
        sites_expected = int(summary.get("assertions_expected") or 0)
        sites_checked = int(summary.get("assertions_checked") or 0)
        ratio = float(summary.get("assertion_coverage_ratio") or 0.0)
        unmatched = list(summary.get("unmatched_reports") or [])
        meta["semantic_assertion_sites_expected"] = sites_expected
        meta["semantic_assertion_sites_checked"] = sites_checked
        meta["semantic_assertion_coverage_ratio"] = ratio
        meta["semantic_assertion_sites_ratio"] = ratio
        meta["semantic_unmatched_reports"] = unmatched
        meta["assertion_sites_expected"] = sites_expected
        meta["assertion_sites_checked"] = sites_checked
        meta["assertion_sites_ratio"] = ratio
        meta["unmatched_reports"] = unmatched

    if semantic_on:
        ts = time.time()
        meta["semantic_called"] = True
        risk = _semantic_risk_analysis(contract, invariants, tests)
        inventory = _assertion_inventory(tests)
        site_inventory = _coverage.build_site_inventory(tests)
        meta["semantic_assertion_sites_expected"] = int(
            site_inventory.get("expected") or 0)
        meta["semantic_risks"] = risk.get("reasons") or {}
        meta["semantic_assertions_expected"] = sum(inventory.values())
        ordered_tests = list(tests)
        high_risk = set(risk.get("high_risk") or [])
        if high_risk:
            ordered_tests = sorted(
                ordered_tests,
                key=lambda t: 0 if str(t.get("name") or "test")
                in high_risk else 1)
        aliases = _test_name_aliases(tests)

        def _normalize_raw(items: object) -> list[dict]:
            out: list[dict] = []
            if not isinstance(items, list):
                return out
            for item in items:
                if not isinstance(item, dict):
                    continue
                copy_item = dict(item)
                names = copy_item.get("test_names") \
                    or copy_item.get("test_name") or []
                if isinstance(names, str):
                    names = [names]
                mapped: list[str] = []
                if isinstance(names, list):
                    for n in names:
                        key = str(n).strip()
                        target = aliases.get(key, key)
                        if target and target not in mapped:
                            mapped.append(target)
                if mapped:
                    copy_item["test_names"] = mapped
                    copy_item.pop("test_name", None)
                out.append(copy_item)
            return out

        det_trace = _deterministic_stateful_trace(
            contract, invariants, tests, risk)
        det_contradictions = len(det_trace.get("contradictions") or [])
        passes = max(1, int(pass_plan.get("configured") or 2))
        coverage_map: dict[str, dict] = {}
        reasoning_chars = 0
        contradictions = 0
        contradiction_details: list[dict] = []
        semantic_n_predict = n_predict_semantic + (
            800 if risk.get("high_risk") else 0)
        active_tests = list(ordered_tests)
        pidx = 0
        while pidx < passes:
            if pidx == 0:
                focus = ("pass 1: value, boundary, exception and literal "
                         "assertion recomputation with state simulation")
            else:
                focus = ("pass 2: state transitions, omitted default "
                         "arguments, mutation, ordering and collection "
                         "semantics")
            s_reply = None
            s_obj = None
            pass_error = ""
            try:
                s_reply = _call_with_reasoning(
                    chat_fn,
                    _semantic_messages(spec, contract, invariants,
                                       active_tests, focus=focus, risk=risk),
                    semantic_n_predict, semantic_reasoning_budget())
                s_obj = parse_fn((s_reply or {}).get("content")
                                 if isinstance(s_reply, dict) else s_reply)
            except _CALL_ERRORS as exc:
                pass_error = f"{type(exc).__name__}: {exc}"
                meta["semantic_pass_errors"].append(pass_error)
            meta["semantic_passes_run"] = pidx + 1
            parsed_ok = isinstance(s_obj, dict)
            meta["semantic_pass_parse_ok"].append(parsed_ok)
            if isinstance(s_reply, dict):
                reasoning_chars += len(str(s_reply.get("reasoning") or ""))
            pass_findings = 0
            pass_contradictions = 0
            entries = s_obj.get("tests") if parsed_ok else None
            pass_site_reconcile: dict | None = None
            if parsed_ok:
                semantic_pass_replies.append(s_obj)
                if isinstance(site_inventory, dict):
                    pass_site_reconcile = _coverage.reconcile_semantic_reply(
                        site_inventory, s_obj)
                raw_pass = _normalize_raw(s_obj.get("findings"))
                pass_findings += len(raw_pass)
                semantic_raw.extend(raw_pass)
                meta["branch_isolation"] = _branch_audit.merge_branch_metadata(
                    meta.get("branch_isolation"), pidx + 1, s_obj)
            synth_findings: list[dict] = []
            for item in (entries if isinstance(entries, list) else []):
                if not isinstance(item, dict):
                    continue
                tname = str(item.get("test") or item.get("name") or "").strip()
                if not tname:
                    continue
                entry_name = aliases.get(tname, tname)
                rec = coverage_map.setdefault(entry_name, {
                    "passes": 0, "assertions": 0,
                    "statuses": [], "trace_steps": 0,
                })
                rec["passes"] += 1
                assertions = item.get("assertions")
                if isinstance(assertions, list):
                    rec["assertions"] = max(
                        int(rec["assertions"]), len(assertions))
                    for assertion in assertions:
                        if not isinstance(assertion, dict):
                            continue
                        status = str(assertion.get("status") or "").lower()
                        rec["statuses"].append(status)
                        if status == "contradiction":
                            contradictions += 1
                            pass_contradictions += 1
                            detail = {
                                "test": tname,
                                "entry": entry_name,
                                "assertion": str(
                                    assertion.get("assertion") or "")[:300],
                                "steps": assertion.get("steps") or [],
                                "computed": str(
                                    assertion.get("computed") or "")[:300],
                                "expected": str(
                                    assertion.get("expected") or "")[:300],
                                "spec_quote": str(
                                    assertion.get("spec_quote") or "")[:1000],
                                "counterexample": str(
                                    assertion.get("counterexample") or "")[:2000],
                                "problem": str(
                                    assertion.get("problem") or "")[:1000],
                                "fix": str(
                                    assertion.get("fix") or "")[:1000],
                            }
                            contradiction_details.append(detail)
                            quote = str(
                                assertion.get("spec_quote") or "").strip()
                            if quote:
                                synth_findings.append({
                                    "lens": "spec_true_breaks_tests",
                                    "test_names": [entry_name],
                                    "spec_quote": quote,
                                    "counterexample": (
                                        detail["counterexample"] or
                                        f"test asserts {detail['assertion']} "
                                        f"but simulation gives "
                                        f"{detail['computed']!r}"),
                                    "problem": (
                                        detail["problem"] or
                                        f"assertion contradicts public rule: "
                                        f"expected {detail['expected']!r}, "
                                        f"simulated {detail['computed']!r}"),
                                    "fix": (
                                        detail["fix"] or
                                        f"correct {detail['assertion']} to "
                                        f"match the public rule"),
                                })
                steps = item.get("trace_steps")
                if isinstance(steps, list):
                    rec["trace_steps"] = max(
                        int(rec["trace_steps"]), len(steps))
            pass_findings += len(synth_findings)
            semantic_raw.extend(synth_findings)
            eval_cov = dict(coverage_map)
            for tname, det_rec in (det_trace.get("coverage") or {}).items():
                if tname not in eval_cov:
                    eval_cov[tname] = det_rec
            cov = _speedups.evaluate_pass_coverage(
                eval_cov, inventory, high_risk)
            pass_detail = {
                "pass": pidx + 1, "parse_ok": parsed_ok,
                "error": pass_error, "findings": pass_findings,
                "contradictions": pass_contradictions,
                "assertions_checked": cov["assertions_checked"],
                "assertions_expected": cov["assertions_expected"],
                "unverified_tests": cov["unverified_tests"],
                "unresolved_high_risk": cov["unresolved_high_risk"],
            }
            if isinstance(pass_site_reconcile, dict):
                pass_detail.update({
                    "assertion_sites_checked": int(
                        pass_site_reconcile.get("verified") or 0),
                    "assertion_sites_expected": int(
                        pass_site_reconcile.get("expected") or 0),
                    "assertion_sites_ratio": float(
                        pass_site_reconcile.get(
                            "assertion_coverage_ratio") or 0.0),
                    "unmatched_report_count": len(
                        pass_site_reconcile.get(
                            "unmatched_reports") or []),
                })
            if pidx == 0:
                decision, active_tests = _speedups.record_pass2_decision(
                    pass_plan, meta, tests=ordered_tests, cov=cov,
                    high_risk=high_risk, parse_ok=parsed_ok,
                    error=pass_error, findings=pass_findings,
                    contradictions=pass_contradictions,
                    det_contradictions=det_contradictions)
                passes = max(1, min(passes, int(decision["passes"])))
            meta["semantic_pass_details"].append(pass_detail)
            pidx += 1
        for tname, det_rec in (det_trace.get("coverage") or {}).items():
            if tname in coverage_map:
                # Model already supplied a trace entry for this test; keep
                # its coverage authoritative and avoid double-counting.
                continue
            coverage_map[tname] = det_rec
        for detail in det_trace.get("contradictions") or []:
            contradictions += 1
            contradiction_details.append(detail)
            quote = str(detail.get("spec_quote") or "").strip()
            if quote:
                semantic_raw.append({
                    "lens": "spec_true_breaks_tests",
                    "test_names": [detail.get("entry") or detail.get("test")],
                    "spec_quote": quote,
                    "counterexample": detail.get("counterexample") or "",
                    "problem": detail.get("problem") or "",
                    "fix": detail.get("fix") or "",
                })
        if site_inventory is not None:
            merged_reports = _merge_semantic_site_reports(
                semantic_pass_replies, site_inventory)
            site_summary = _coverage.evaluate_audit_coverage(
                tests, merged_reports, high_risk=sorted(high_risk),
                findings=0, run=True)
        meta["semantic_elapsed_s"] = round(time.time() - ts, 2)
        meta["semantic_parse_ok"] = any(meta["semantic_pass_parse_ok"])
        meta["semantic_reasoning_chars"] = reasoning_chars
        meta["semantic_findings_total"] = len(semantic_raw)
        meta["semantic_trace_coverage"] = coverage_map
        meta["semantic_assertions_checked"] = sum(
            int(rec.get("assertions") or 0) for rec in coverage_map.values())
        meta["semantic_trace_contradictions"] = contradictions
        meta["semantic_contradiction_details"] = contradiction_details[:20]
        meta["semantic_unverified_tests"] = [
            tname for tname, expected in inventory.items()
            if expected > 0 and int(
                (coverage_map.get(tname) or {}).get("assertions") or 0
            ) < expected
        ]
    t0 = time.time()
    try:
        reply = chat_fn(_audit_messages(spec, contract, invariants, tests),
                        n_predict_audit)
        obj = parse_fn((reply or {}).get("content") if isinstance(reply, dict)
                       else reply)
    except _CALL_ERRORS as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["audit_elapsed_s"] = round(time.time() - t0, 2)
        if semantic_raw:
            obj = {"findings": semantic_raw}
        else:
            _finalize_audit_confidence([], parse_failure=True)
            return list(tests), meta
    meta["audit_elapsed_s"] = round(time.time() - t0, 2)
    meta["audit_parse_ok"] = isinstance(obj, dict)
    main_audit_parse_failed = not isinstance(obj, dict)
    if not isinstance(obj, dict):
        if semantic_raw:
            obj = {"findings": semantic_raw}
        else:
            _finalize_audit_confidence([], parse_failure=True)
            return list(tests), meta
    raw_findings = obj.get("findings")
    audit_raw = raw_findings if isinstance(raw_findings, list) else []
    combined_raw = [f for f in semantic_raw
                    if f not in audit_raw] + list(audit_raw)
    meta["findings_total"] = len(combined_raw)
    kept, dropped = filter_findings(
        {"findings": combined_raw}, tests, spec, contract, invariants)
    if not guard_on:
        guarded_out = [f for f in kept if f.get("quote_tentative")]
        if guarded_out:
            kept = [f for f in kept if not f.get("quote_tentative")]
            dropped.extend({
                "reason": "tentative paraphrase requires exact guard quote",
                "lens": f.get("lens")} for f in guarded_out)
    meta["findings"] = kept

    def _finding_sig(item: object) -> tuple:
        if not isinstance(item, dict):
            return ("", (), "")
        names = item.get("test_names") or item.get("test_name") or []
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list):
            names = []
        return (
            str(item.get("lens") or "").strip(),
            tuple(str(n).strip() for n in names if str(n).strip()),
            _norm(item.get("spec_quote") or item.get("quote") or ""),
        )

    sem_sigs = {_finding_sig(x) for x in semantic_raw if isinstance(x, dict)}
    meta["semantic_findings_kept"] = sum(
        1 for f in kept if _finding_sig(f) in sem_sigs)
    meta["findings_dropped"] = dropped
    if not kept:
        _finalize_audit_confidence(
            kept, parse_failure=main_audit_parse_failed)
        return list(tests), meta
    t1 = time.time()
    try:
        rev_reply = chat_fn(
            _revision_messages(spec, contract, invariants, tests, kept),
            n_predict_revision)
        rev_obj = parse_fn((rev_reply or {}).get("content")
                           if isinstance(rev_reply, dict) else rev_reply)
    except _CALL_ERRORS as exc:
        meta["revision_error"] = f"{type(exc).__name__}: {exc}"
        meta["revision_elapsed_s"] = round(time.time() - t1, 2)
        _finalize_audit_confidence(
            kept, parse_failure=main_audit_parse_failed)
        return list(tests), meta
    meta["revision_called"] = True
    meta["revision_elapsed_s"] = round(time.time() - t1, 2)
    meta["revision_parse_ok"] = isinstance(rev_obj, dict)
    allowed_names = {
        str(n) for f in kept
        for n in (f.get("test_names") or []) if str(n)
    }
    allow_new_tests = any(
        _rev_guard.finding_requests_new_test(f) for f in kept)
    candidates, rejected = prepare_patches(
        rev_obj, tests, ast_check_fn, allowed_names=allowed_names,
        allow_new_tests=allow_new_tests)
    structural_reasons = {
        "patch must define exactly the named test",
        "patch does not define named test",
        "patch does not parse",
    }
    structural_rejected = [
        r for r in rejected
        if r.get("name") and r.get("reason") in structural_reasons
    ]
    if guard_on and structural_rejected:
        tr = time.time()
        meta["revision_repair_called"] = True
        try:
            rep_reply = chat_fn(
                _revision_repair_messages(
                    spec, contract, invariants, tests, kept,
                    structural_rejected),
                n_predict_revision)
            rep_obj = parse_fn((rep_reply or {}).get("content")
                               if isinstance(rep_reply, dict) else rep_reply)
        except _CALL_ERRORS as exc:
            meta["revision_repair_error"] = (
                f"{type(exc).__name__}: {exc}")
            rep_obj = None
        meta["revision_repair_elapsed_s"] = round(time.time() - tr, 2)
        meta["revision_repair_parse_ok"] = isinstance(rep_obj, dict)
        if isinstance(rep_obj, dict):
            rep_candidates, rep_rejected = prepare_patches(
                rep_obj, tests, ast_check_fn, allowed_names=allowed_names,
                allow_new_tests=allow_new_tests)
            existing = {c["name"] for c in candidates}
            recovered: list[str] = []
            for rc in rep_candidates:
                if rc["name"] in existing:
                    continue
                candidates.append(rc)
                existing.add(rc["name"])
                recovered.append(rc["name"])
            meta["revision_repair_recovered"] = recovered
            recovered_set = set(recovered)
            rejected = [
                r for r in rejected
                if not (r.get("name") in recovered_set
                        and r.get("reason") in structural_reasons)
            ]
            rejected.extend([
                r for r in rep_rejected
                if r.get("name") not in existing
                and r.get("name") not in recovered_set
            ])
    coverage = _finding_coverage(kept, candidates)
    coverage_by_id = {str(row.get("id")): row for row in coverage}
    unaddressed = [
        f for f in kept
        if not coverage_by_id.get(str(f.get("id")), {}).get(
            "addressed_by_revision")
    ]
    if completeness_on and unaddressed:
        tc = time.time()
        meta["completeness_called"] = True
        comp_obj = None
        try:
            comp_reply = chat_fn(
                _revision_completeness_messages(
                    spec, contract, invariants, tests, unaddressed),
                n_predict_revision)
            comp_obj = parse_fn((comp_reply or {}).get("content")
                                if isinstance(comp_reply, dict)
                                else comp_reply)
        except _CALL_ERRORS as exc:
            meta["completeness_error"] = f"{type(exc).__name__}: {exc}"
        meta["completeness_elapsed_s"] = round(time.time() - tc, 2)
        meta["completeness_parse_ok"] = isinstance(comp_obj, dict)
        if isinstance(comp_obj, dict):
            allowed_retry = {
                str(n) for f in unaddressed
                for n in (f.get("test_names") or []) if str(n)
            }
            retry_candidates, retry_rejected = prepare_patches(
                comp_obj, tests, ast_check_fn,
                allowed_names=allowed_retry,
                allow_new_tests=allow_new_tests)
            existing_names = {c["name"] for c in candidates}
            for rc in retry_candidates:
                if rc["name"] in existing_names:
                    continue
                if len(candidates) >= 8:
                    retry_rejected.append({
                        "reason": "combined candidate limit reached",
                        "name": rc["name"]})
                    continue
                candidates.append(rc)
                existing_names.add(rc["name"])
            rejected.extend(retry_rejected)
            updated = _finding_coverage(kept, candidates)
            updated_by_id = {str(row.get("id")): row for row in updated}
            recovered = [
                str(row.get("id")) for row in coverage
                if not row.get("addressed_by_revision")
                and updated_by_id.get(str(row.get("id")), {}).get(
                    "addressed_by_revision")
            ]
            meta["completeness_recovered"] = recovered
            coverage = updated
    candidate_meta_by_name = {
        str(c.get("name") or ""): c for c in candidates
        if isinstance(c, dict)}
    if not guard_on and candidates:
        seen_off: set[str] = set()
        kept_cands: list[dict] = []
        for c in candidates:
            det = _guard_helpers.deterministic_rejection(c, seen_off)
            if det is None:
                kept_cands.append(c)
                continue
            kind, reason = det
            item = {"name": c.get("name"), "verdict": "reject",
                    "reason": reason,
                    "guard_review_path": "deterministic_reject",
                    "deterministic_reject_kind": kind}
            meta.setdefault("guard_precheck_rejected", []).append(item)
            meta.setdefault("guard_rejected", []).append(item)
            _guard_helpers._record_review_path(
                meta, c.get("name"), "deterministic_reject",
                reason=reason, deterministic_kind=kind)
            rejected.append({
                "reason": "guard precheck failed: " + reason,
                "name": c.get("name"),
                "guard_review_path": "deterministic_reject"})
        candidates = kept_cands
    public_corpus = _spec_corpus(spec, contract, invariants)
    blocker_cache: dict = {}
    seen_hashes: set[str] = set()
    formula_present = _contract_has_deterministic_expectations(contract)
    if guard_on and candidates:
        for c in candidates:
            _enrich_candidate(c, kept)
        for c in candidates:
            if c.get("is_new_test"):
                continue
            sub = _rev_patch.safe_subpatch(
                c, kept, public_corpus, formula_present)
            if sub:
                c["code"] = sub["code"]
                c["subpatch"] = {
                    k: sub[k] for k in
                    ("dropped_rows", "dropped_assertions", "reason")}
                meta.setdefault("guard_subpatch_extracted", []).append(
                    {"name": c.get("name"), **c["subpatch"]})
                _enrich_candidate(c, kept)
        candidates, _ = _guard_helpers.precheck_candidates(
            candidates, kept=kept, public_corpus=public_corpus,
            contract=contract, invariants=invariants, meta=meta,
            rejected=rejected, precheck_fn=_precheck_candidate,
            blocker_cache=blocker_cache, seen_hashes=seen_hashes)
    full_guard_names: set[str] = set()
    if guard_on and candidates:
        trivial, full_cands = _speedups.partition_guard_candidates(
            candidates, meta)
        for c in trivial:
            meta["guard_verdicts"].append(
                _speedups.trivial_guard_verdict(c))
        approved_full: set[str] = set()
        if full_cands:
            t2 = time.time()
            meta["guard_called"] = True
            try:
                g_reply = _call_with_reasoning(
                    chat_fn,
                    _guard_messages(spec, contract, invariants, kept,
                                    full_cands),
                    n_predict_guard,
                    _guard_helpers.guard_call_budget(
                        full_cands, guard_reasoning_budget()))
                if isinstance(g_reply, dict):
                    meta["guard_reasoning_chars"] = len(
                        str(g_reply.get("reasoning") or ""))
                g_obj = parse_fn((g_reply or {}).get("content")
                                 if isinstance(g_reply, dict) else g_reply)
            except _CALL_ERRORS as exc:
                meta["guard_error"] = f"{type(exc).__name__}: {exc}"
                meta["guard_elapsed_s"] = round(time.time() - t2, 2)
                g_rejected = [{
                    "name": c["name"], "verdict": "reject",
                    "reason": f"guard error: {type(exc).__name__}",
                    "guard_review_path": "full"}
                    for c in full_cands]
                meta["guard_rejected"].extend(g_rejected)
                for r in g_rejected:
                    rejected.append({
                        "reason": "guard rejected: " + str(r["reason"]),
                        "name": r["name"], "guard_review_path": "full"})
            else:
                meta["guard_elapsed_s"] = round(time.time() - t2, 2)
                meta["guard_parse_ok"] = isinstance(g_obj, dict)
                approved, g_rejected, g_verdicts = _guard_decisions(
                    g_obj, full_cands,
                    _spec_corpus(spec, contract, invariants))
                for v in list(g_verdicts) + list(g_rejected):
                    v["guard_review_path"] = "full"
                meta["guard_verdicts"].extend(g_verdicts)
                meta["guard_rejected"].extend(g_rejected)
                for r in g_rejected:
                    rejected.append({
                        "reason": "guard rejected: " + str(
                            r.get("reason") or "uncertain"),
                        "name": r.get("name"),
                        "guard_review_path": "full"})
                approved_full = {str(c.get("name") or "")
                                 for c in approved}
                full_guard_names |= approved_full
        candidates = [c for c in candidates
                      if c["guard_review_path"] == "trivial_accept"
                      or str(c.get("name") or "") in approved_full]
    # Optional bounded retry: feed guard rejection reasons back into one
    # completeness/revision attempt so spec-authorized fixes are not lost.
    _annotate_rejection_lists(meta, rejected,
                              candidate_meta_by_name.values())
    precheck_names = {
        str(r.get("name") or "")
        for r in (meta.get("guard_precheck_rejected") or [])
        if isinstance(r, dict)}
    retry_names = {
        str(r.get("name") or "")
        for r in (meta.get("guard_rejected") or [])
        if isinstance(r, dict) and str(r.get("name") or "")
        and (str(r.get("name") or "") not in precheck_names
             or precheck_retry_enabled())}
    original_test_names = {str(t.get("name") or "") for t in tests
                           if isinstance(t, dict)}
    new_retry_names = retry_names - original_test_names
    retry_findings = [
        f for f in kept
        if any(str(n) in retry_names for n in (f.get("test_names") or []))
        or (new_retry_names and _rev_guard.finding_requests_new_test(f))
    ]
    retry_gate = rejection_retry_enabled() or precheck_retry_enabled()
    if retry_gate and retry_names and retry_findings:
        retry_base = _revision_completeness_messages(
            spec, contract, invariants, tests, retry_findings)
        feedback = [
            {"name": r.get("name"), "reason": r.get("reason"),
             "stage": r.get("stage"),
             "rejection_code": r.get("rejection_code"),
             "retriable": r.get("retriable"),
             "scope": r.get("scope") or r.get("name")}
            for r in (meta.get("guard_rejected") or [])
            if isinstance(r, dict)
            and str(r.get("name") or "") in retry_names
        ]
        removal_hints: list[dict] = []
        for f in retry_findings:
            if f.get("lens") != "spec_true_breaks_tests":
                continue
            for n in (f.get("test_names") or []):
                if str(n) not in retry_names:
                    continue
                removal_hints.append({
                    "test": str(n),
                    "finding_id": f.get("id"),
                    "spec_quote": f.get("spec_quote"),
                    "counterexample": f.get("counterexample"),
                    "fix": f.get("fix"),
                })
        retry_messages = retry_base + [{
            "role": "user",
            "content": (
                "REJECTION RETRY: the previous patch(es) were rejected by "
                "the public precheck/guard for these reasons: "
                + json.dumps(feedback, ensure_ascii=False)
                + (
                    "\nAuthorized removals/replacements from accepted "
                    "spec_true_breaks_tests findings (remove or replace the "
                    "exact contradicted row/assertion; do not keep it in the "
                    "same incorrect expectation): "
                    + json.dumps(removal_hints, ensure_ascii=False)
                    if removal_hints else "")
                + "\nReturn ONLY corrected JSON patches for the named tests "
                  "that fix the cited issue while staying strictly within the "
                  "public spec/contract/invariants. "
                + _defect_guidance.RETRY_MINIMAL_INSTRUCTIONS
                + _rev_guard.RETRY_APPEND_INSTRUCTIONS),
        }]
        retry_meta: dict = {"attempted": True, "targets": sorted(retry_names)}
        try:
            r_reply = chat_fn(retry_messages, n_predict_revision)
            r_obj = parse_fn((r_reply or {}).get("content")
                             if isinstance(r_reply, dict) else r_reply)
        except _CALL_ERRORS as exc:
            retry_meta["error"] = f"{type(exc).__name__}: {exc}"
            r_obj = None
        if isinstance(r_obj, dict):
            allow_retry_new = any(
                _rev_guard.finding_requests_new_test(f)
                for f in retry_findings)
            r_cands, r_rejected = prepare_patches(
                r_obj, tests, ast_check_fn, allowed_names=set(retry_names),
                allow_new_tests=allow_retry_new)
            for rc in r_cands:
                candidate_meta_by_name[str(rc.get("name") or "")] = rc
            rejected.extend(r_rejected)
            public_corpus = _spec_corpus(spec, contract, invariants)
            for c in r_cands:
                _enrich_candidate(c, kept)
                if c.get("is_new_test"):
                    continue
                sub = _rev_patch.safe_subpatch(
                    c, kept, public_corpus, formula_present)
                if sub:
                    c["code"] = sub["code"]
                    c["subpatch"] = {
                        k: sub[k] for k in
                        ("dropped_rows", "dropped_assertions", "reason")}
                    meta.setdefault("guard_subpatch_extracted", []).append(
                        {"name": c.get("name"), **c["subpatch"]})
                    _enrich_candidate(c, kept)
            pre_ok, r_pre_rejected = _guard_helpers.precheck_candidates(
                r_cands, kept=kept, public_corpus=public_corpus,
                contract=contract, invariants=invariants, meta=meta,
                rejected=rejected, precheck_fn=_precheck_candidate,
                blocker_cache=blocker_cache, seen_hashes=seen_hashes)
            retry_meta["precheck_rejected"] = r_pre_rejected
            r_approved = list(pre_ok)
            if guard_on and pre_ok:
                r_trivial, r_full = _speedups.partition_guard_candidates(
                    pre_ok, meta)
                for c in r_trivial:
                    meta["guard_verdicts"].append(
                        _speedups.trivial_guard_verdict(c))
                r_approved = list(r_trivial)
                if r_full:
                    try:
                        rg_reply = _call_with_reasoning(
                            chat_fn,
                            _guard_messages(spec, contract, invariants, kept,
                                            r_full),
                            n_predict_guard,
                            _guard_helpers.guard_call_budget(
                                r_full, guard_reasoning_budget()))
                        rg_obj = parse_fn((rg_reply or {}).get("content")
                                          if isinstance(rg_reply, dict)
                                          else rg_reply)
                        if isinstance(rg_reply, dict):
                            meta["guard_reasoning_chars"] = int(
                                meta.get("guard_reasoning_chars") or 0) + len(
                                    str(rg_reply.get("reasoning") or ""))
                    except _CALL_ERRORS as exc:
                        retry_meta["guard_error"] = (
                            f"{type(exc).__name__}: {exc}")
                        rg_obj = None
                    if isinstance(rg_obj, dict):
                        meta["guard_called"] = True
                        r_full_ok, r_g_rej, r_verdicts = _guard_decisions(
                            rg_obj, r_full, public_corpus)
                        for v in list(r_verdicts) + list(r_g_rej):
                            v["guard_review_path"] = "full"
                        retry_meta["guard_rejected"] = r_g_rej
                        meta["guard_rejected"].extend(r_g_rej)
                        meta["guard_verdicts"].extend(r_verdicts)
                        r_approved.extend(r_full_ok)
                        full_guard_names |= {
                            str(c.get("name") or "") for c in r_full_ok}
                        for r in r_g_rej:
                            rejected.append({
                                "reason": "guard rejected: " + str(
                                    r.get("reason") or "uncertain"),
                                "name": r.get("name"),
                                "guard_review_path": "full"})
            recovered_names = {
                str(c.get("name") or "") for c in r_approved}
            if recovered_names:
                rejected = [
                    r for r in rejected
                    if str(r.get("name") or "") not in recovered_names]
            candidates = list(candidates) + list(r_approved)
            retry_meta["approved"] = sorted(
                str(c.get("name") or "") for c in r_approved)
            retry_meta["recovered"] = sorted(recovered_names)
        else:
            retry_meta["parse_ok"] = False
        meta["rejection_retry"] = retry_meta
    _annotate_rejection_lists(meta, rejected,
                              candidate_meta_by_name.values())
    retry_rows = meta.get("rejection_retry")
    if isinstance(retry_rows, dict) and retry_rows.get("attempted"):
        retry_codes = sorted({
            str(r.get("rejection_code") or "")
            for r in (list(retry_rows.get("guard_rejected") or [])
                      + list(retry_rows.get("precheck_rejected") or []))
            if isinstance(r, dict) and r.get("rejection_code")})
        if retry_codes:
            retry_rows["rejection_codes"] = retry_codes
    meta["rejection_codes"] = sorted({
        str(r.get("rejection_code"))
        for r in (list(meta.get("guard_rejected") or [])
                  + list(meta.get("guard_precheck_rejected") or [])
                  + list(rejected or []))
        if isinstance(r, dict) and r.get("rejection_code")})
    applied_names = {str(c.get("name") or "") for c in candidates}
    _mark_guard_coverage(coverage, applied_names, full_guard_names)
    meta["finding_coverage"] = coverage
    meta["revision_unaddressed_findings"] = [
        {"id": row.get("id"), "lens": row.get("lens"),
         "test_names": row.get("test_names") or []}
        for row in coverage
        if not row.get("addressed_by_revision")
    ]
    meta["revision_unverified_findings"] = [
        {"id": row.get("id"), "lens": row.get("lens"),
         "test_names": row.get("test_names") or []}
        for row in coverage
        if row.get("addressed_by_revision")
        and not row.get("addressed_by_guard")
    ]
    patched, applied = _apply_candidates(tests, candidates)
    meta["patches_applied"] = applied
    meta["patches_rejected"] = rejected
    meta["tests_changed"] = [a["name"] for a in applied]
    _finalize_audit_confidence(
        meta.get("findings") or kept,
        parse_failure=main_audit_parse_failed)
    return patched, meta
