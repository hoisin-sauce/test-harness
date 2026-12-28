"""Source-grounded assertion-checklist critic (experimental pipeline candidate).

Targets two observed weaknesses of the original clause critic:
  - it never saw the target source, so it accepted shallow assertions and
    reported `uncovered: []` on weak suites;
  - it asked only "which test covers this clause", not "what exact input /
    boundary / state assertion would fail if the clause were violated".

This critic receives the invariant, the target source and the generated test
code, and must write a per-clause assertion checklist naming the exact
assertion that fails on violation or the missing assertion.  Uncovered
clauses are repaired with the source included, and re-critiqued.
"""
from __future__ import annotations

from pathlib import Path

import invariant_clause_critic as cc
import invariant_tests as it

CHECKLIST_SYS = (
    "You are a strict mutation-aware test reviewer. Given ONE invariant, the "
    "TARGET SOURCE, and the generated pytest tests, split the invariant into "
    "concrete obligations (state, return value, boundary, ordering, "
    "idempotence, validation/exception, type/case/whitespace, defaults/None). "
    "For EACH obligation, find the exact assertion in the tests that would "
    "FAIL if a plausible implementation bug violated that obligation at a "
    "specific input or edge case. Be adversarial: a test that only checks a "
    "happy path, only the first success, a broad range check that misses "
    "other members of the class, a missing error path, or an assertion that "
    "stays true under the bug does NOT cover the obligation. If no existing "
    "assertion fails under a plausible bug for that obligation, set "
    "covered_by to empty and state the exact missing assertion/input. Reply "
    "with ONLY JSON: "
    '{"clauses": [{"clause": "short obligation", '
    '"covered_by": "test name or empty string", '
    '"why": "exact assertion/input that fails, or exact missing assertion"}]}'
)

REPAIR_SYS = (
    "You extend a pytest test suite to cover uncovered obligations of ONE "
    "invariant. Use the target source for exact APIs and add concrete "
    "assertions for the missing inputs/edge cases; keep every existing test "
    "unchanged and add ONLY new tests. Use only exact module/class/function/"
    "field/parameter names shown in the source; never invent nonexistent "
    "attributes or test an attribute not present in the source; import only "
    "from the exact target package or pytest/stdlib. Reply with ONLY JSON: "
    '{"tests": [{"name": "test_...", "kind": "positive|negative|property", '
    '"code": "def test_...(): ..."}]}'
)

N_PREDICT = 1200
REPAIR_N_PREDICT = 2000


def _source_text(inv: dict, ws: Path) -> str:
    targets = it.target_files(inv, ws)
    return "\n\n".join(
        f"FILE {p.relative_to(ws).as_posix()}:\n"
        f"{p.read_text(encoding='utf-8', errors='replace')}"
        for p in targets)


def build_checklist_prompt(inv: dict, tests: list[dict], ws: Path,
                           include_source: bool = True,
                           synthetic_source: bool = False) -> list[dict]:
    body = "\n\n".join(
        f"TEST {t.get('name')} ({t.get('kind')}):\n{t.get('code')}"
        for t in tests if isinstance(t, dict))
    src_label = ("SYNTHETIC REFERENCE SOURCE (model-synthesized, NOT "
                 "authoritative; judge obligations ONLY from the invariant/"
                 "target/covers, not synthetic-only helper details):"
                 if synthetic_source else "TARGET SOURCE:")
    src_block = (src_label + "\n" + _source_text(inv, ws) + "\n\n"
                 if include_source else "")
    user = (f"INVARIANT {inv['id']}: {inv['statement']}\n"
            f"TARGET: {inv.get('target') or ''}\n\n"
            f"{src_block}"
            f"GENERATED TESTS:\n{body}\n\n"
            "Reply with the clause-by-clause assertion checklist JSON now.")
    system = CHECKLIST_SYS + (it.BLIND_SOURCE_CAVEAT if synthetic_source else "")
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def build_checklist_repair_prompt(inv: dict, tests: list[dict],
                                  uncovered: list[str], ws: Path,
                                  include_source: bool = True,
                                  synthetic_source: bool = False) -> list[dict]:
    existing = "\n".join(f"- {t.get('name')}" for t in tests if isinstance(t, dict))
    src_label = ("SYNTHETIC REFERENCE SOURCE (model-synthesized, NOT "
                 "authoritative; add tests only for obligations required by the "
                 "invariant; do not assert synthetic-only details):"
                 if synthetic_source else "TARGET SOURCE:")
    src_block = (src_label + "\n" + _source_text(inv, ws) + "\n\n"
                 if include_source else "")
    user = (f"INVARIANT {inv['id']}: {inv['statement']}\n"
            f"TARGET: {inv.get('target') or ''}\n\n"
            f"{src_block}"
            f"EXISTING TESTS (keep unchanged):\n{existing}\n\n"
            "UNCOVERED OBLIGATIONS:\n" + "\n".join(f"- {c}" for c in uncovered)
            + "\n\nWrite the additional tests as JSON now.")
    system = REPAIR_SYS + (it.BLIND_SOURCE_CAVEAT if synthetic_source else "")
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def critique_tests(chat_fn, inv: dict, tests: list[dict], ws: Path,
                   n_predict: int = N_PREDICT, *,
                   include_source: bool = True,
                   synthetic_source: bool = False) -> dict:
    try:
        res = chat_fn(build_checklist_prompt(
            inv, tests, ws, include_source=include_source,
            synthetic_source=synthetic_source), n_predict)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError, ConnectionError) as exc:  # pragma: no cover - defensive
        return {"invariant": inv.get("id"), "clauses": None, "uncovered": None,
                "raw": "", "timings": {}, "error": str(exc)[:200]}
    clauses = cc.parse_critique(res.get("content") or "")
    return {
        "invariant": inv["id"],
        "clauses": clauses,
        "uncovered": cc.uncovered(clauses) if clauses else None,
        "raw": (res.get("content") or "")[:4000],
        "timings": res.get("timings") or {},
    }


def critique_and_repair(chat_fn, inv: dict, tests: list[dict], ws: Path, *,
                        rounds: int = 1, n_predict: int = N_PREDICT,
                        repair_n_predict: int = REPAIR_N_PREDICT,
                        include_source: bool = True,
                        synthetic_source: bool = False) -> dict:
    cur = list(tests)
    history: list[dict] = []
    for k in range(max(0, int(rounds)) + 1):
        critique = critique_tests(chat_fn, inv, cur, ws, n_predict=n_predict,
                                 include_source=include_source,
                                 synthetic_source=synthetic_source)
        uncovered = critique["uncovered"]
        history.append({"round": k, "clauses": len(critique["clauses"] or []),
                        "uncovered": uncovered})
        if uncovered is None or not uncovered or k == rounds:
            break
        res = chat_fn(build_checklist_repair_prompt(
            inv, cur, uncovered, ws, include_source=include_source,
            synthetic_source=synthetic_source),
            repair_n_predict)
        new = it.parse_generation(res.get("content") or "")
        if not new:
            history[-1]["repair"] = "unparsed"
            break
        accepted = []
        for t in new["tests"]:
            code = it.normalize_test_imports(str(t.get("code") or ""), inv, ws)
            if it.ast_problems(code):
                continue
            accepted.append({"name": t.get("name") or f"test_repair_{len(accepted)}",
                             "kind": t.get("kind") or "positive",
                             "code": code})
        if not accepted:
            history[-1]["repair"] = "no accepted tests"
            break
        cur = cur + accepted
        history[-1]["repair"] = f"added {len(accepted)} test(s)"
    return {"tests": cur, "history": history,
            "final_uncovered": history[-1]["uncovered"] if history else None}
