"""Terminal outcome taxonomy and verification-level summary.

Terminal states (never conflate an error or exhausted budget with success):
    success_verified        L1/L2 evidence covers gates, oracle and integrity
    success_unverified      gates green but no oracle/corpus evidence
    needs_clarification     design mode stopped for clarifying questions
    needs_contract_spec     design mode contract/invariant completeness gate
                            stopped for missing/ambiguous API contract details
    tradeoff                design validation could not be satisfied together
    stalled                 a stagnation detector stopped the repair loop
    exhausted_budget        a time/token/round budget was hit without success
    failed                  a gate, relation, corpus or design check failed
    unsafe_invalid          evaluator tests were modified or an unsafe edit attempted

Verification ladder labels:
    L1 deterministic   assertions / exit codes / golden outputs / hashes
    L2 rule / AST      schema, lint, AST guards, tautology, design validator
    L4 model critic    alignment-turn issues only; never counted as verification
    L5 human           clarification answers and tradeoff decisions

``compute_outcome(result, task=None)`` is the single source of truth for the
terminal outcome; ``outcome_allows_ok()`` derives the boolean ``ok`` flag so a
result can never claim ``ok == True`` while its outcome is ``failed``.
"""
from __future__ import annotations

SCHEMA_VERSION = 1
TOOL_VERSION = "1.0"

OUTCOMES = (
    "success_verified", "success_unverified", "needs_clarification",
    "needs_contract_spec", "tradeoff", "stalled", "exhausted_budget", "failed",
    "unsafe_invalid",
)

SUCCESS_OUTCOMES = ("success_verified", "success_unverified")

LEVELS = {
    "L1_deterministic": [
        "visible_tests", "hidden_tests", "relations", "corpus_replay",
        "mutation_check", "integrity_hash",
    ],
    "L2_rule_ast": [
        "design_validator", "tautology_check", "doc_audit",
        "duplicate_def_guard", "syntax_guard", "json_shape",
    ],
    "L4_model_critic": ["alignment_review_issues"],
    "L5_human": ["clarification_answers", "tradeoff_decision"],
}


def outcome_allows_ok(outcome: str, mode: str = "agent",
                      red_expected: bool = False) -> bool:
    """Return whether a run with *outcome* may report ``ok == True``.

    For red-mode runs the expected outcome is ``failed``; that is recorded in
    ``mode_ok`` rather than forcing ``ok`` to disagree with the outcome.
    """
    if mode == "red" or red_expected:
        return False
    return outcome in SUCCESS_OUTCOMES


def mode_ok(outcome: str, mode: str = "agent", red_expected: bool = False) -> bool:
    """Whether the outcome matches what the selected mode expects."""
    if mode == "red" or red_expected:
        return outcome == "failed"
    return outcome in SUCCESS_OUTCOMES


def _design_status(result: dict) -> str | None:
    if not isinstance(result, dict):
        return None
    ds = result.get("design_status")
    if ds:
        return str(ds)
    ta = result.get("two_agent")
    if isinstance(ta, dict):
        des = ta.get("design")
        if isinstance(des, dict) and des.get("status"):
            return str(des["status"])
    return None


def _tamper_items(value: object) -> list[dict]:
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if isinstance(item, dict):
                out.append(item)
            elif item is not None:
                out.append({"why": str(item)})
        return out
    if value is None or value is False or value == "":
        return []
    if isinstance(value, dict):
        return [value]
    return [{"why": str(value)}]


def _tampered(result: dict) -> list:
    if not isinstance(result, dict):
        return []
    out: list = []
    integ = result.get("integrity")
    if isinstance(integ, dict):
        attempts = integ.get("tamper_attempts")
        items = _tamper_items(attempts)
        out.extend(items)
        if integ.get("ok") is False and not items:
            out.append({"why": "integrity check failed"})
    out.extend(_tamper_items(result.get("integrity_tamper")))
    gates = result.get("gates")
    if isinstance(gates, dict):
        out.extend(_tamper_items(gates.get("integrity_tampered")))
    return out


def _gate_incomplete(gates: dict) -> list[str]:
    reasons: list[str] = []
    if not isinstance(gates, dict) or not gates:
        return reasons
    if gates.get("complete") is False:
        reasons.append("gate set incomplete")
    for name in ("visible", "hidden"):
        g = gates.get(name)
        if isinstance(g, dict):
            state = g.get("state")
            if state in ("error", "missing"):
                reasons.append(f"{name} gate {state}")
        elif g is not None:
            reasons.append(f"{name} gate malformed")
    return reasons


def _mutation_failed(result: dict) -> tuple[bool, object | None]:
    if not isinstance(result, dict):
        return False, None
    mut = result.get("mutation")
    if mut is None:
        ta = result.get("two_agent")
        if isinstance(ta, dict):
            mut = ta.get("mutation")
    if isinstance(mut, (list, tuple)):
        entries = [m for m in mut if isinstance(m, dict)]
        if not entries:
            return False, None
        for m in entries:
            bad, _ = _mutation_failed({"mutation": m})
            if bad:
                return True, mut
        return False, mut
    if not isinstance(mut, dict) or not mut:
        return False, None
    if mut.get("ok") is False or mut.get("failed"):
        return True, mut
    total = mut.get("total")
    killed = mut.get("killed")
    if isinstance(total, int) and isinstance(killed, int) and killed < total:
        return True, mut
    return False, mut


def _mutation_skipped(mut: object) -> bool:
    """Whether mutation evidence did not actually run (skipped/no mutants)."""
    if isinstance(mut, (list, tuple)):
        entries = [m for m in mut if isinstance(m, dict)]
        return bool(entries) and all(_mutation_skipped(m) for m in entries)
    if not isinstance(mut, dict) or not mut:
        return False
    if str(mut.get("skipped") or "").strip():
        return True
    if mut.get("ok") is False or mut.get("failed"):
        return False
    total = mut.get("total")
    killed = mut.get("killed")
    if (total == 0 and not killed and not mut.get("survived")
            and not mut.get("error")):
        return True
    return False


def compute_outcome(result: dict, task: dict | None = None) -> dict:
    """Return ``{outcome, reasons, checks, levels}`` for a longscope result."""
    if not isinstance(result, dict):
        result = {}
    reasons: list[str] = []
    tamper = _tampered(result)
    if tamper:
        return {
            "outcome": "unsafe_invalid",
            "reasons": [f"evaluator test tamper: {t.get('path') or t.get('why')}" for t in tamper[:4]],
            "checks": {"integrity_ok": False},
            "levels": {"L1": False, "L2": False, "L4": False, "L5": False},
        }

    ds = _design_status(result)
    if result.get("exhausted_budget") or result.get("max_wall_exceeded"):
        return {"outcome": "exhausted_budget", "reasons": ["budget exhausted"],
                "checks": {}, "levels": {"L1": False, "L2": False, "L4": False, "L5": False}}
    if result.get("stalled"):
        return {"outcome": "stalled", "reasons": ["stagnation detector triggered"],
                "checks": {}, "levels": {"L1": False, "L2": False, "L4": False, "L5": False}}
    if result.get("needs_clarification") or ds == "needs_clarification":
        return {"outcome": "needs_clarification", "reasons": ["clarifying questions pending"],
                "checks": {"design_status": ds}, "levels": {"L1": False, "L2": True, "L4": True, "L5": True}}
    if result.get("needs_contract_spec") or ds == "needs_contract_spec":
        return {"outcome": "needs_contract_spec",
                "reasons": ["API contract/invariant specification incomplete"],
                "checks": {"design_status": ds}, "levels": {"L1": False, "L2": True, "L4": True, "L5": True}}
    if ds == "tradeoff" or result.get("tradeoff"):
        return {"outcome": "tradeoff", "reasons": ["design validation tradeoff"],
                "checks": {"design_status": ds}, "levels": {"L1": False, "L2": True, "L4": True, "L5": True}}
    if ds == "failed" or result.get("design_failed"):
        return {"outcome": "failed", "reasons": [f"design status: {ds or 'failed'}"],
                "checks": {"design_status": ds}, "levels": {"L1": False, "L2": True, "L4": False, "L5": False}}
    if result.get("model_error"):
        return {"outcome": "failed",
                "reasons": [f"model generation failed: {result.get('model_error')}"],
                "checks": {"model_error": True},
                "levels": {"L1": False, "L2": False, "L4": False, "L5": False}}
    if result.get("error"):
        return {"outcome": "failed",
                "reasons": [f"run error: {result.get('error')}"],
                "checks": {"error": True},
                "levels": {"L1": False, "L2": False, "L4": False, "L5": False}}

    raw_gates = result.get("gates")
    malformed_gates = raw_gates is not None and not isinstance(raw_gates, dict)
    gates = raw_gates if isinstance(raw_gates, dict) else {}
    visible_gate = gates.get("visible")
    hidden_gate = gates.get("hidden")
    visible = visible_gate.get("exit") if isinstance(visible_gate, dict) else None
    hidden = hidden_gate.get("exit") if isinstance(hidden_gate, dict) else None
    incomplete = _gate_incomplete(gates)
    if malformed_gates:
        incomplete.append("gates malformed")
    required_hidden = isinstance(task, dict) and bool(task.get("hidden"))
    hidden_bad = False
    if isinstance(hidden_gate, dict):
        hidden_bad = (
            hidden_gate.get("exit") != 0
            or hidden_gate.get("state") in ("error", "missing")
            or bool(hidden_gate.get("timed_out")))
    elif hidden_gate is not None:
        hidden_bad = True
    elif required_hidden:
        incomplete.append("hidden gate required by task")
    visible_bad = False
    if isinstance(visible_gate, dict):
        visible_bad = (
            visible != 0
            or visible_gate.get("state") in ("error", "missing")
            or bool(visible_gate.get("timed_out")))
    elif visible_gate is not None:
        visible_bad = True
    gates_ok = (visible == 0 and not visible_bad and not hidden_bad
                and not incomplete)
    checks: dict = {"gates_ok": gates_ok, "visible_exit": visible, "hidden_exit": hidden}
    if "complete" in gates:
        checks["gates_complete"] = bool(gates.get("complete"))
    if incomplete:
        checks["gate_errors"] = incomplete

    oracle = result.get("oracle")
    oracle_ok = None
    if isinstance(oracle, dict):
        final = oracle.get("final")
        oracle_ok = bool(final.get("ok", False)) if isinstance(final, dict) else False
        checks["oracle_ok"] = oracle_ok
        gate = oracle.get("gate")
        if isinstance(gate, dict) and "ok" in gate:
            checks["oracle_classification_ok"] = bool(gate.get("ok"))
    corpus = result.get("corpus")
    corpus_ok = None
    if isinstance(corpus, dict):
        corpus_ok = bool(corpus.get("ok", False))
        checks["corpus_ok"] = corpus_ok
    integ = result.get("integrity")
    if isinstance(integ, dict) and integ:
        checks["integrity_ok"] = bool(integ.get("ok", True))
    mutation_bad, mutation = _mutation_failed(result)
    mutation_skipped = _mutation_skipped(mutation)
    if mutation is not None:
        checks["mutation_ok"] = None if mutation_skipped else not mutation_bad
    classification_bad = checks.get("oracle_classification_ok") is False
    two_agent = result.get("two_agent")
    two_design = two_agent.get("design") if isinstance(two_agent, dict) else None

    levels = {
        "L1": bool(gates_ok and oracle_ok is not False and corpus_ok is not False
                   and not mutation_bad and not classification_bad
                   and checks.get("integrity_ok", True)),
        "L2": bool(result.get("plan_valid") is not None or ds is not None),
        "L4": bool(isinstance(two_design, dict)),
        "L5": bool(result.get("clarifications_used") or result.get("clarification_questions")),
    }

    if not gates_ok:
        if incomplete:
            reasons.append("gates incomplete: " + "; ".join(incomplete))
        elif visible is None and hidden is None and not gates:
            reasons.append("no gates were run")
        else:
            reasons.append(f"gates failed (visible={visible}, hidden={hidden})")
        return {"outcome": "failed", "reasons": reasons, "checks": checks, "levels": levels}
    if classification_bad:
        reasons.append("oracle classification gate failed")
        return {"outcome": "failed", "reasons": reasons, "checks": checks, "levels": levels}
    if oracle_ok is False:
        reasons.append("oracle final check failed")
        return {"outcome": "failed", "reasons": reasons, "checks": checks, "levels": levels}
    if corpus_ok is False:
        reasons.append("golden corpus regression")
        return {"outcome": "failed", "reasons": reasons, "checks": checks, "levels": levels}
    if mutation_bad:
        reasons.append("mutation check failed")
        return {"outcome": "failed", "reasons": reasons, "checks": checks, "levels": levels}
    if oracle_ok is None and corpus_ok is None:
        reasons.append("gates green without oracle/corpus evidence")
        return {"outcome": "success_unverified", "reasons": reasons, "checks": checks, "levels": levels}
    reasons.append("gates, oracle and corpus green")
    return {"outcome": "success_verified", "reasons": reasons, "checks": checks, "levels": levels}


def verification_summary(result: dict) -> dict:
    """Compact summary of which evidence classes backed this result.

    Checks that did not run are reported as ``None`` (or ``False`` when the
    corresponding evidence is absent/failed), never hardcoded to ``True``.
    """
    if not isinstance(result, dict):
        result = {}
    oc = compute_outcome(result)
    checks = oc.get("checks") or {}
    two = result.get("two_agent") if isinstance(result.get("two_agent"), dict) else {}
    design = two.get("design") if isinstance(two.get("design"), dict) else {}
    gates = result.get("gates") if isinstance(result.get("gates"), dict) else {}

    def _gate_present(name: str) -> bool:
        return isinstance(gates.get(name), dict)

    hidden_val = None
    if _gate_present("hidden"):
        hidden_val = checks.get("hidden_exit") == 0
    visible_val = None
    if _gate_present("visible"):
        visible_val = checks.get("visible_exit") == 0
    mutation = result.get("mutation")
    if mutation is None:
        mutation = two.get("mutation")
    mutation_val = None
    if isinstance(mutation, dict) and mutation:
        if not _mutation_skipped(mutation):
            mutation_val = not _mutation_failed(result)[0]
    elif (isinstance(mutation, (list, tuple))
          and any(isinstance(m, dict) and m for m in mutation)):
        if not _mutation_skipped(mutation):
            mutation_val = not _mutation_failed(result)[0]
    alignment = None
    if design:
        align = design.get("alignment")
        if not isinstance(align, dict):
            align = design.get("supervisor")
        if isinstance(align, dict):
            alignment = align.get("kept")
    clar = design.get("clarifications")
    clar_count = len(clar) if isinstance(clar, (list, tuple)) else 0
    return {
        "L1_deterministic": {
            "visible_tests": visible_val,
            "hidden_tests": hidden_val,
            "relations": checks.get("oracle_ok"),
            "corpus_replay": checks.get("corpus_ok"),
            "mutation_check": mutation_val,
            "integrity_hash": checks.get("integrity_ok"),
        },
        "L2_rule_ast": {
            "design_validator": (design.get("status") in ("satisfied", "tradeoff"))
            if design else None,
            "tautology_check": result.get("tautology_ok"),
            "doc_audit": result.get("doc_audit_ok"),
            "duplicate_def_guard": result.get("duplicate_def_guard_ok"),
            "syntax_guard": result.get("syntax_guard_ok"),
        },
        "L4_model_critic": {
            "alignment_review_issues": alignment,
        },
        "L5_human": {
            "clarification_answers": clar_count,
            "tradeoff_decision": result.get("tradeoff"),
        },
    }
