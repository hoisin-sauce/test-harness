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

AUDIT_STAGE = "adversarial test audit"
REVISION_STAGE = "test revision"
ENV_FLAG = "DESIGN_HELDOUT_TEST_AUDIT"
_CALL_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError)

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
    "suggest deleting tests or removing assertions. Reply with ONLY JSON: "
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
    "listed. Return complete corrected code for each affected test, fixing the "
    "spec contradiction or test-harness bug; you may add missing assertions. "
    "Never delete tests or weaken unrelated assertions. Reply with ONLY JSON: "
    '{"patches":[{"name":"exact existing test name","code":"complete corrected '
    'test function code"}]}'
)


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in (
        "1", "true", "yes", "on")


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
    if isinstance(invariants, list):
        for inv in invariants:
            if isinstance(inv, dict):
                parts.extend(_strings(inv.get("statement")))
                parts.extend(_strings(inv.get("oracle")))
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


def filter_findings(obj: object, tests: list[dict], spec: object,
                    contract: object, invariants: object,
                    limit: int = 5) -> tuple[list[dict], list[dict]]:
    """Keep findings with exact public evidence and existing test names."""
    by_name = {str(t.get("name") or "") for t in tests
               if isinstance(t, dict) and t.get("name")}
    corpus = _spec_corpus(spec, contract, invariants)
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
        names = [str(n).strip() for n in names
                 if str(n).strip() in by_name]
        if not names:
            dropped.append({"reason": "no existing test name", "lens": lens})
            continue
        quote = str(item.get("spec_quote") or item.get("quote") or "").strip()
        nq = _norm(quote)
        if len(nq) < 12 or nq not in corpus:
            dropped.append({"reason": "spec quote not found in public spec/contract",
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
        kept.append({
            "id": f"F{len(kept) + 1}", "lens": lens, "test_names": names,
            "spec_quote": quote[:1000], "counterexample": counter[:2000],
            "problem": problem[:1000], "fix": fix[:1000],
        })
    return kept, dropped


def apply_patches(obj: object, tests: list[dict], ast_check_fn
                  ) -> tuple[list[dict], list[dict], list[dict]]:
    """Return ``(patched_tests, applied, rejected)``."""
    if not isinstance(obj, dict) or not isinstance(obj.get("patches"), list):
        return list(tests), [], [{"reason": "patches is not a list"}]
    by_name = {str(t.get("name") or ""): t for t in tests
               if isinstance(t, dict)}
    patched = [dict(t) for t in tests if isinstance(t, dict)]
    index = {str(t.get("name") or ""): i for i, t in enumerate(patched)}
    applied: list[dict] = []
    rejected: list[dict] = []
    seen: set[str] = set()
    for item in obj.get("patches") or []:
        if len(applied) >= 4:
            rejected.append({"reason": "patch limit reached"})
            break
        if not isinstance(item, dict):
            rejected.append({"reason": "patch is not an object"})
            continue
        name = str(item.get("name") or "").strip()
        if name not in by_name or name in seen:
            rejected.append({"reason": "unknown or duplicate test name",
                             "name": name})
            continue
        code = str(item.get("code") or "").strip()
        if not code:
            rejected.append({"reason": "empty patch code", "name": name})
            continue
        old = by_name[name]
        orig_code = str(old.get("code") or "")
        if len(code) < max(80, int(len(orig_code) * 0.25)):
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
        seen.add(name)
        patched[index[name]] = dict(old, code=code)
        applied.append({"name": name, "original_chars": len(orig_code),
                        "patched_chars": len(code)})
    return patched, applied, rejected


def run_test_audit(chat_fn, spec: object, contract: object,
                   invariants: object, tests: list[dict], parse_fn,
                   ast_check_fn, *, n_predict_audit: int = 1800,
                   n_predict_revision: int = 2600) -> tuple[list[dict], dict]:
    """Run pre-freeze adversarial audit + optional single revision pass."""
    meta: dict = {
        "enabled": True, "called": True, "audit_parse_ok": False,
        "findings_total": 0, "findings": [], "findings_dropped": [],
        "revision_called": False, "revision_parse_ok": False,
        "patches_applied": [], "patches_rejected": [], "tests_changed": [],
        "audit_elapsed_s": 0.0, "revision_elapsed_s": 0.0,
    }
    t0 = time.time()
    try:
        reply = chat_fn(_audit_messages(spec, contract, invariants, tests),
                        n_predict_audit)
        obj = parse_fn((reply or {}).get("content") if isinstance(reply, dict)
                       else reply)
    except _CALL_ERRORS as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["audit_elapsed_s"] = round(time.time() - t0, 2)
        return list(tests), meta
    meta["audit_elapsed_s"] = round(time.time() - t0, 2)
    meta["audit_parse_ok"] = isinstance(obj, dict)
    if not isinstance(obj, dict):
        return list(tests), meta
    raw_findings = obj.get("findings")
    meta["findings_total"] = len(raw_findings) if isinstance(raw_findings, list) else 0
    kept, dropped = filter_findings(obj, tests, spec, contract, invariants)
    meta["findings"] = kept
    meta["findings_dropped"] = dropped
    if not kept:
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
        return list(tests), meta
    meta["revision_called"] = True
    meta["revision_elapsed_s"] = round(time.time() - t1, 2)
    meta["revision_parse_ok"] = isinstance(rev_obj, dict)
    patched, applied, rejected = apply_patches(rev_obj, tests, ast_check_fn)
    meta["patches_applied"] = applied
    meta["patches_rejected"] = rejected
    meta["tests_changed"] = [a["name"] for a in applied]
    return patched, meta
