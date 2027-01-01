"""Generic public-only speed policies for the adversarial test audit.

This module owns three task-blind optimization policies:
  * adaptive semantic pass-2 selection after a clean/verified pass 1,
  * tiered selective-audit trigger aggregation, and
  * lightweight routing for provably trivial (comment/formatting-only) patches.

All inputs are public metadata already produced by the audit pipeline; no
fixture, model, or evaluation outcome is inspected here.
"""
from __future__ import annotations

import ast
import os
import re

PASS2_ENV = "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASS2"
PASS2_TARGETED_ENV = "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASS2_TARGETED"
PASSES_ENV = "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASSES"
SELECTIVE_POLICY_ENV = "DESIGN_HELDOUT_TEST_AUDIT_SELECTIVE_POLICY"
GUARD_ROUTING_ENV = "DESIGN_HELDOUT_TEST_AUDIT_GUARD_ROUTING"
PASS2_MODES = ("adaptive", "adaptive_v2", "always", "never")
SELECTIVE_POLICIES = ("legacy", "tiered")
DEFAULT_PASS2_MODE = "adaptive_v2"
DEFAULT_SELECTIVE_POLICY = "tiered"
TIERED_STRUCTURAL_THRESHOLD = 2

HIGH_PRECISION_TRIGGERS = frozenset({"literal_with_public_formula"})
STRUCTURAL_TRIGGERS = frozenset({
    "static_recovery_used",
    "multi_test_suite",
    "literal_heavy_suite",
    "literal_only_assertions",
    "parametrized_cases",
    "validation_heavy",
    "ordering_semantics",
    "state_isolation_semantics",
    "multi_invariant",
})
_SEMANTIC_CHANGE_COUNT_KEYS = (
    "added_assertion_count",
    "added_parametrize_count",
    "added_raises_count",
    "total_additions",
)
_WEAKENING_COUNT_KEYS = (
    "removed_assertion_count",
    "removed_raises_count",
    "removed_parametrize_count",
    "removed_test_function_count",
    "removed_count",
)


def _env_source(env: object = None):
    return os.environ if env is None else env


def semantic_pass2_mode(env: object = None) -> str:
    """Return the configured pass-2 policy (default: adaptive)."""
    src = _env_source(env)
    raw = str(src.get(PASS2_ENV, "") or "").strip().lower()
    return raw if raw in PASS2_MODES else DEFAULT_PASS2_MODE


def semantic_pass_policy(configured_passes: object, env: object = None) -> dict:
    """Resolve fixed pass counts and the adaptive/always/never policy.

    Explicit ``SEMANTIC_PASSES=1|N`` keeps legacy fixed-count behavior unless
    ``SEMANTIC_PASS2`` is explicitly configured.  A configured count of 1
    always runs only pass 1.
    """
    src = _env_source(env)
    raw_policy = str(src.get(PASS2_ENV, "") or "").strip().lower()
    policy_explicit = raw_policy in PASS2_MODES
    policy = raw_policy if policy_explicit else DEFAULT_PASS2_MODE
    try:
        configured = max(1, min(4, int(configured_passes or 2)))
    except (TypeError, ValueError):
        configured = 2
    raw_passes = str(src.get(PASSES_ENV, "") or "").strip()
    passes_explicit = False
    if raw_passes:
        try:
            parsed = max(1, min(4, int(raw_passes)))
        except (TypeError, ValueError):
            parsed = None
        if parsed is not None:
            configured = parsed
            passes_explicit = True
    if passes_explicit and not policy_explicit:
        mode = "fixed"
    else:
        mode = policy
    return {
        "mode": mode,
        "policy": policy,
        "configured": configured,
        "max_passes": configured,
        "passes_explicit": passes_explicit,
        "policy_explicit": policy_explicit,
    }


def decide_semantic_passes(plan: dict, triggers: list[str]) -> dict:
    """Return ``{passes, decision, skip_reason, reason}`` for pass 2."""
    try:
        configured = max(1, min(4, int(plan.get("configured") or 2)))
    except (TypeError, ValueError):
        configured = 2
    mode = str(plan.get("mode") or DEFAULT_PASS2_MODE)
    if mode in ("always", "fixed"):
        if configured >= 2:
            return {
                "passes": configured,
                "decision": "run",
                "skip_reason": "",
                "reason": f"policy_{mode}",
            }
        return {
            "passes": 1,
            "decision": "skip",
            "skip_reason": "configured_pass_count_1",
            "reason": "policy_configured_one_pass",
        }
    if mode == "never":
        return {
            "passes": 1,
            "decision": "skip",
            "skip_reason": "policy_never",
            "reason": "policy_never",
        }
    if configured < 2:
        return {
            "passes": 1,
            "decision": "skip",
            "skip_reason": "configured_pass_count_1",
            "reason": "policy_configured_one_pass",
        }
    if triggers:
        return {
            "passes": configured,
            "decision": "run",
            "skip_reason": "",
            "reason": "pass1_triggers",
        }
    return {
        "passes": 1,
        "decision": "skip",
        "skip_reason": "clean_pass1",
        "reason": "clean_verified_pass1",
    }


def semantic_pass_triggers(*, parse_ok: bool, error: str = "",
                           findings: int = 0, contradictions: int = 0,
                           det_contradictions: int = 0,
                           assertions_checked: int = 0,
                           assertions_expected: int = 0,
                           unverified_tests: object = (),
                           unresolved_high_risk: object = (),
                           coverage_policy: str = "adaptive_v2",
                           assertion_count_gaps: object = (),
                           status_noise_tests: object = ()) -> list[str]:
    """Deterministic pass-1 trigger list used by adaptive pass-2 policy."""
    triggers: list[str] = []
    if not parse_ok or str(error or "").strip():
        triggers.append("parse_failure")
    if int(contradictions or 0) > 0 or int(det_contradictions or 0) > 0:
        triggers.append("contradiction")
    if int(findings or 0) > 0:
        triggers.append("semantic_findings")
    checked = int(assertions_checked or 0)
    expected = int(assertions_expected or 0)
    if coverage_policy == "adaptive_v2":
        gaps = [str(x) for x in (assertion_count_gaps or ()) if str(x)]
        noise = {str(x) for x in (status_noise_tests or ()) if str(x)}
        unverified = [str(x) for x in (unverified_tests or ())
                      if str(x) and str(x) not in noise]
        if checked < expected or gaps or unverified:
            triggers.append("coverage_gap")
    elif checked < expected or list(unverified_tests or []):
        triggers.append("coverage_gap")
    if list(unresolved_high_risk or []):
        triggers.append("unresolved_high_risk")
    return triggers


def targeted_pass2_enabled(env: object = None) -> bool:
    """Opt-in targeted pass 2 for coverage-only gaps."""
    src = _env_source(env)
    raw = str(src.get(PASS2_TARGETED_ENV, "") or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def semantic_pass2_trigger_detail(
        *, parse_ok: bool, error: str = "", findings: int = 0,
        contradictions: int = 0, det_contradictions: int = 0,
        assertions_checked: int = 0, assertions_expected: int = 0,
        unverified_tests: object = (), unresolved_high_risk: object = (),
        assertion_count_gaps: object = (), status_noise_tests: object = (),
        coverage_policy: str = "legacy") -> dict:
    checked = int(assertions_checked or 0)
    expected = int(assertions_expected or 0)
    gaps = [str(x) for x in (assertion_count_gaps or ()) if str(x)]
    noise = [str(x) for x in (status_noise_tests or ()) if str(x)]
    unverified = [str(x) for x in (unverified_tests or ()) if str(x)]
    unresolved = [str(x) for x in (unresolved_high_risk or ()) if str(x)]
    return {
        "policy": str(coverage_policy or "legacy"),
        "parse_ok": bool(parse_ok),
        "error": str(error or ""),
        "contradictions": int(contradictions or 0),
        "deterministic_contradictions": int(det_contradictions or 0),
        "findings": int(findings or 0),
        "assertions_checked": checked,
        "assertions_expected": expected,
        "assertion_count_gaps": gaps,
        "status_noise_tests": noise,
        "unverified_tests": unverified,
        "unresolved_high_risk": unresolved,
        "status_noise_only": bool(noise) and not gaps
        and checked >= expected and not unresolved,
    }


def select_pass2_tests(tests: list[dict], cov: dict, high_risk: object,
                       *, triggers: list[str], policy: str,
                       run: bool = True, env: object = None
                       ) -> tuple[list[dict], bool, list[str]]:
    """Optionally narrow pass 2 to unverified/high-risk tests."""
    full = list(tests)
    if policy != "adaptive_v2" or not run \
            or not targeted_pass2_enabled(env):
        return full, False, []
    if not triggers or set(triggers) - {
            "coverage_gap", "unresolved_high_risk"}:
        return full, False, []
    aliases = test_name_aliases(tests)
    known = {str(t.get("name") or "test")
             for t in tests if isinstance(t, dict)}
    wanted: list[str] = []
    for raw in (list(cov.get("unverified_tests") or [])
                + list(cov.get("unresolved_high_risk") or [])
                + sorted(str(x) for x in (high_risk or ()) if str(x))):
        target = aliases.get(str(raw), str(raw))
        if target in known and target not in wanted:
            wanted.append(target)
    if not wanted:
        return full, False, []
    selected = [t for t in tests if isinstance(t, dict)
                and str(t.get("name") or "test") in wanted]
    if not selected:
        return full, False, []
    return selected, True, [
        str(t.get("name") or "test") for t in selected]


def record_pass2_decision(pass_plan: dict, meta: dict, *,
                          tests: list[dict], cov: dict,
                          high_risk: object = (), parse_ok: bool,
                          error: str = "", findings: int = 0,
                          contradictions: int = 0,
                          det_contradictions: int = 0,
                          env: object = None) -> tuple[dict, list[dict]]:
    """Compute and record the pass-2 decision and optional targeted tests."""
    mode = str(pass_plan.get("mode") or DEFAULT_PASS2_MODE)
    policy = "adaptive_v2" if mode == "adaptive_v2" else "legacy"
    triggers = semantic_pass_triggers(
        parse_ok=parse_ok, error=error, findings=findings,
        contradictions=contradictions,
        det_contradictions=det_contradictions,
        assertions_checked=cov.get("assertions_checked", 0),
        assertions_expected=cov.get("assertions_expected", 0),
        unverified_tests=cov.get("unverified_tests") or (),
        unresolved_high_risk=cov.get("unresolved_high_risk") or (),
        coverage_policy=policy,
        assertion_count_gaps=cov.get("assertion_count_gaps") or (),
        status_noise_tests=cov.get("status_noise_tests") or ())
    decision = decide_semantic_passes(pass_plan, triggers)
    detail = semantic_pass2_trigger_detail(
        parse_ok=parse_ok, error=error, findings=findings,
        contradictions=contradictions,
        det_contradictions=det_contradictions,
        assertions_checked=cov.get("assertions_checked", 0),
        assertions_expected=cov.get("assertions_expected", 0),
        unverified_tests=cov.get("unverified_tests") or (),
        unresolved_high_risk=cov.get("unresolved_high_risk") or (),
        assertion_count_gaps=cov.get("assertion_count_gaps") or (),
        status_noise_tests=cov.get("status_noise_tests") or (),
        coverage_policy=policy)
    detail["triggers"] = list(triggers)
    detail["decision"] = decision["decision"]
    meta["semantic_pass2_mode"] = mode
    meta["semantic_pass2_decision"] = decision["decision"]
    meta["semantic_pass2_skip_reason"] = decision["skip_reason"]
    meta["semantic_pass2_triggers"] = triggers
    meta["semantic_pass2_reason"] = decision["reason"]
    meta["semantic_pass2_trigger_detail"] = detail
    selected, targeted, target_names = select_pass2_tests(
        tests, cov, high_risk, triggers=triggers, policy=policy,
        run=decision["decision"] == "run", env=env)
    meta["semantic_pass2_targeted"] = targeted
    meta["semantic_pass2_targeted_tests"] = target_names
    return decision, selected


def evaluate_pass_coverage(coverage_map: dict, inventory: dict,
                          high_risk: object = ()) -> dict:
    """Summarize assertion coverage and unresolved high-risk tests."""
    checked = 0
    for rec in (coverage_map or {}).values():
        if isinstance(rec, dict):
            checked += int(rec.get("assertions") or 0)
    expected = sum(int(v or 0) for v in (inventory or {}).values())
    high_set = {str(x) for x in (high_risk or []) if str(x)}
    known_statuses = {"consistent", "contradiction", "uncertain"}
    unverified: list[str] = []
    unresolved: list[str] = []
    count_gaps: list[str] = []
    status_noise: list[str] = []
    for name, exp in (inventory or {}).items():
        need = int(exp or 0)
        if need <= 0:
            continue
        rec = (coverage_map or {}).get(name) or {}
        rec = rec if isinstance(rec, dict) else {}
        got = int(rec.get("assertions") or 0)
        statuses = rec.get("statuses")
        raw_statuses = list(statuses) \
            if isinstance(statuses, (list, tuple)) else []
        norm_statuses = [str(s or "").strip().lower()
                         for s in raw_statuses]
        status_problem = (
            len(norm_statuses) < max(need, got)
            or any(s not in known_statuses or s == "uncertain"
                   for s in norm_statuses))
        count_gap = got < need
        if count_gap:
            count_gaps.append(str(name))
        elif status_problem:
            status_noise.append(str(name))
        if count_gap or status_problem:
            unverified.append(str(name))
        if str(name) in high_set and (count_gap or status_problem):
            unresolved.append(str(name))
    for raw_name in sorted(high_set):
        if raw_name in unverified:
            continue
        rec = (coverage_map or {}).get(raw_name)
        if not isinstance(rec, dict):
            unresolved.append(raw_name)
            continue
        need = int((inventory or {}).get(raw_name, 0) or 0)
        got = int(rec.get("assertions") or 0)
        statuses = rec.get("statuses")
        raw_statuses = list(statuses) \
            if isinstance(statuses, (list, tuple)) else []
        norm_statuses = [str(s or "").strip().lower()
                         for s in raw_statuses]
        if need > 0 and (got < need
                         or len(norm_statuses) < max(need, got)
                         or any(s not in known_statuses or s == "uncertain"
                                for s in norm_statuses)):
            unresolved.append(raw_name)
    return {
        "assertions_checked": checked,
        "assertions_expected": expected,
        "unverified_tests": unverified,
        "unresolved_high_risk": unresolved,
        "assertion_count_gaps": count_gaps,
        "status_noise_tests": status_noise,
    }


def _norm_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _collect_strings(value: object) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        if value.strip():
            out.append(value.strip())
    elif isinstance(value, list):
        for item in value:
            out.extend(_collect_strings(item))
    elif isinstance(value, dict):
        for item in value.values():
            out.extend(_collect_strings(item))
    return out


_RAISES_NAMES = {
    "raises", "assertRaises", "assertRaisesRegex", "warns", "assertWarns",
    "assertWarnsRegex",
}


def _is_raises_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in _RAISES_NAMES
    if isinstance(func, ast.Attribute):
        return func.attr in _RAISES_NAMES
    return False


def _is_parametrize(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr == "parametrize"
    if isinstance(func, ast.Name):
        return func.id == "parametrize"
    return False


def _parametrize_row_count(code: str) -> int:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0
    constants: dict[str, ast.AST] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            constants[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) \
                and isinstance(stmt.target, ast.Name) \
                and stmt.value is not None:
            constants[stmt.target.id] = stmt.value

    def resolve(node: ast.AST | None, depth: int = 0) -> ast.AST | None:
        if node is None or depth > 4:
            return node
        if isinstance(node, ast.Name) and node.id in constants:
            return resolve(constants[node.id], depth + 1)
        return node

    rows = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not _is_parametrize(dec):
                continue
            values = dec.args[1] if len(dec.args) >= 2 else None
            for kw in dec.keywords:
                if kw.arg in ("argvalues", "values"):
                    values = kw.value
            values = resolve(values)
            if isinstance(values, (ast.List, ast.Tuple, ast.Set)):
                rows += len(values.elts)
    return rows


def _module_constants(tree: ast.AST) -> dict[str, ast.AST]:
    constants: dict[str, ast.AST] = {}
    for stmt in getattr(tree, "body", []):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            constants[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) \
                and isinstance(stmt.target, ast.Name) \
                and stmt.value is not None:
            constants[stmt.target.id] = stmt.value
    return constants


def _resolve_constant(node: ast.AST | None,
                      constants: dict[str, ast.AST],
                      depth: int = 0) -> ast.AST | None:
    if node is None or depth > 4:
        return node
    if isinstance(node, ast.Name) and node.id in constants:
        return _resolve_constant(constants[node.id], constants, depth + 1)
    return node


def _is_pytest_param_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr == "param"
    return isinstance(func, ast.Name) and func.id == "param"


def _is_literal_row(node: ast.AST | None,
                    constants: dict[str, ast.AST],
                    depth: int = 0) -> bool:
    """Return True for bounded literal/collection rows (no dynamic names)."""
    if node is None or depth > 4:
        return False
    node = _resolve_constant(node, constants, depth)
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub, ast.Invert, ast.Not)):
        return _is_literal_row(node.operand, constants, depth + 1)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_literal_row(e, constants, depth + 1)
                   for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is None or _is_literal_row(k, constants, depth + 1)
                   for k in node.keys) and all(
            _is_literal_row(v, constants, depth + 1)
            for v in node.values)
    if _is_pytest_param_call(node):
        return all(_is_literal_row(a, constants, depth + 1)
                   for a in node.args) and all(
            _is_literal_row(k.value, constants, depth + 1)
            for k in node.keywords)
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult)):
        return _is_literal_row(node.left, constants, depth + 1) \
            and _is_literal_row(node.right, constants, depth + 1)
    return False


def _literal_rows_count(seq: ast.AST | None,
                        constants: dict[str, ast.AST]) -> int:
    seq = _resolve_constant(seq, constants)
    if not isinstance(seq, (ast.List, ast.Tuple, ast.Set)):
        return 0
    return sum(1 for elt in seq.elts
               if _is_literal_row(elt, constants))


def _walk_body_nodes(nodes: object):
    stack = list(reversed(list(nodes or [])))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _call_leaf_name(node: ast.AST) -> str:
    if not isinstance(node, ast.Call):
        return ""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _contains_raises(nodes: object, helper_names: frozenset[str]) -> bool:
    for node in _walk_body_nodes(nodes):
        if isinstance(node, (ast.With, ast.AsyncWith)) and any(
                _is_raises_call(item.context_expr)
                for item in node.items):
            return True
        if isinstance(node, ast.Call):
            if _is_raises_call(node):
                return True
            if _call_leaf_name(node) in helper_names:
                return True
    return False


def _raise_helper_names(tree: ast.AST) -> frozenset[str]:
    defs: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and not node.name.startswith("test_"):
            defs.append((node.name, node))
    names = {name for name, node in defs
             if _contains_raises(node.body, frozenset())}
    for _ in range(2):
        for name, node in defs:
            if name not in names and _contains_raises(
                    node.body, frozenset(names)):
                names.add(name)
    return frozenset(names)


def _parametrize_literal_rows(dec: ast.Call,
                              constants: dict[str, ast.AST]) -> int:
    values = dec.args[1] if len(dec.args) >= 2 else None
    for kw in dec.keywords:
        if kw.arg in ("argvalues", "values"):
            values = kw.value
    return _literal_rows_count(values, constants)


def _has_raises_literal_matrix(tree: ast.AST) -> bool:
    """Detect a parametrized or literal-loop negative matrix with raises."""
    constants = _module_constants(tree)
    helper_names = _raise_helper_names(tree)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("test_"):
            for dec in node.decorator_list:
                if _is_parametrize(dec) and isinstance(dec, ast.Call) \
                        and _parametrize_literal_rows(dec, constants) >= 2 \
                        and _contains_raises(node.body, helper_names):
                    return True
        for child in _walk_body_nodes(node.body):
            if not isinstance(child, (ast.For, ast.AsyncFor)):
                continue
            loop_iter = _resolve_constant(child.iter, constants)
            if _literal_rows_count(loop_iter, constants) >= 2 \
                    and _contains_raises(child.body, helper_names):
                return True
    return False


def _selective_assertion_stats(tests: list[dict],
                               contract: object) -> dict | None:
    try:
        from ..invariant.support import assertion_quality as aq
    except ImportError:  # pragma: no cover - import cycle fallback
        return None
    stats_all = {"literal_expected": 0, "literal_with_formula": 0,
                 "relational": 0, "assertions": 0}
    for test in tests:
        result = aq.assertion_quality_problems([test], contract, None)
        stats = result.get("stats") or {}
        for key in stats_all:
            stats_all[key] += int(stats.get(key) or 0)
    return stats_all


def selective_policy(env: object = None) -> str:
    src = _env_source(env)
    raw = str(src.get(SELECTIVE_POLICY_ENV, "") or "").strip().lower()
    return raw if raw in SELECTIVE_POLICIES else DEFAULT_SELECTIVE_POLICY


def analyze_selective_reasons(spec: object, contract: object,
                              invariants: object, tests: list[dict],
                              generated_meta: object = None, *,
                              policy: str | None = None,
                              env: object = None) -> dict:
    """Compute ordered selective-audit signals and the tiered/legacy decision."""
    reasons: list[str] = []
    tests = [t for t in (tests or []) if isinstance(t, dict)]
    n_invs = max(1, len([i for i in (invariants or [])
                         if isinstance(i, dict)]))
    if isinstance(generated_meta, dict):
        for entry in generated_meta.get("per_invariant") or []:
            if not isinstance(entry, dict):
                continue
            if int(entry.get("static_recovery_rounds") or 0) > 0 \
                    or entry.get("static_recovery_recovered"):
                reasons.append("static_recovery_used")
                break
    if len(tests) > max(2, 2 * n_invs):
        reasons.append("multi_test_suite")
    stats_all = _selective_assertion_stats(tests, contract)
    if stats_all is not None:
        if stats_all["literal_with_formula"] > 0:
            reasons.append("literal_with_public_formula")
        if stats_all["literal_expected"] >= 4 \
                and stats_all["literal_expected"] > stats_all["relational"]:
            reasons.append("literal_heavy_suite")
        if stats_all["literal_expected"] >= 2 \
                and stats_all["relational"] == 0:
            reasons.append("literal_only_assertions")
    elif len(tests) >= 4:  # pragma: no cover
        reasons.append("multi_test_suite")
    param_rows = 0
    raises_checks = 0
    raises_literal_matrix = False
    for test in tests:
        code = str(test.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.With) and any(
                    _is_raises_call(item.context_expr)
                    for item in node.items):
                raises_checks += 1
        param_rows += _parametrize_row_count(code)
        if not raises_literal_matrix and _has_raises_literal_matrix(tree):
            raises_literal_matrix = True
    if param_rows >= 3:
        reasons.append("parametrized_cases")
    if raises_checks >= 2:
        reasons.append("validation_heavy")
    if raises_literal_matrix:
        reasons.append("raises_literal_matrix")
    public_text = _norm_text("\n".join(
        _collect_strings(spec) + _collect_strings(invariants)
        + _collect_strings(contract)))
    if re.search(r"\b(?:order\w*|sort\w*|lexicograph\w*|unique|stable)\b",
                 public_text):
        reasons.append("ordering_semantics")
    if re.search(r"\b(?:snapshot|copy|copies|independent|mutat\w*|"
                 r"immutab\w*|unchanged|alias\w*|reset\w*)\b", public_text):
        reasons.append("state_isolation_semantics")
    if n_invs >= 2:
        reasons.append("multi_invariant")
    ordered: list[str] = []
    for reason in reasons:
        if reason not in ordered:
            ordered.append(reason)
    chosen_policy = policy if policy in SELECTIVE_POLICIES \
        else selective_policy(env)
    high = [r for r in ordered if r in HIGH_PRECISION_TRIGGERS]
    structural = [r for r in ordered if r in STRUCTURAL_TRIGGERS]
    score = len(structural)
    if chosen_policy == "legacy":
        selected = bool(ordered)
        decision_reason = "legacy_any_signal" if selected else "no_signals"
    else:
        selected = bool(high) or score >= TIERED_STRUCTURAL_THRESHOLD
        if high:
            decision_reason = "high_precision_trigger"
        elif selected:
            decision_reason = "structural_threshold"
        else:
            decision_reason = "insufficient_structural_signals"
    return {
        "policy": chosen_policy,
        "selected": selected,
        "reasons": ordered if selected else [],
        "computed_reasons": ordered,
        "high_precision": high,
        "structural": structural,
        "score": score,
        "threshold": TIERED_STRUCTURAL_THRESHOLD,
        "decision_reason": decision_reason,
    }


def selective_reasons(spec: object, contract: object, invariants: object,
                      tests: list[dict], generated_meta: object = None, *,
                      policy: str | None = None,
                      env: object = None) -> list[str]:
    """Return deterministic selected selective-audit trigger reasons."""
    return analyze_selective_reasons(
        spec, contract, invariants, tests, generated_meta,
        policy=policy, env=env)["reasons"]


def test_name_aliases(tests: list[dict]) -> dict[str, str]:
    """Map entry names and contained test-function names to entry names."""
    aliases: dict[str, str] = {}
    for test in tests or []:
        if not isinstance(test, dict) or not test.get("name"):
            continue
        entry = str(test.get("name"))
        aliases[entry] = entry
        try:
            tree = ast.parse(str(test.get("code") or ""))
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and node.name.startswith("test_"):
                aliases.setdefault(node.name, entry)
            elif isinstance(node, ast.ClassDef) \
                    and node.name.startswith("Test"):
                for method in node.body:
                    if isinstance(method, (ast.FunctionDef,
                                           ast.AsyncFunctionDef)) \
                            and method.name.startswith("test_"):
                        aliases.setdefault(method.name, entry)
    return aliases


def assertion_inventory(tests: list[dict]) -> dict[str, int]:
    """Count assertions and raises-with checks expected per test entry."""
    out: dict[str, int] = {}
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name") or "test")
        code = str(test.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            out[name] = 0
            continue
        count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
        count += sum(
            1 for n in ast.walk(tree) if isinstance(n, ast.With)
            and any(_is_raises_call(item.context_expr)
                    for item in n.items))
        out[name] = count
    return out


def guard_routing_enabled(env: object = None) -> bool:
    """Lightweight routing is enabled by default; ``full`` forces full guard."""
    src = _env_source(env)
    raw = str(src.get(GUARD_ROUTING_ENV, "") or "").strip().lower()
    if not raw:
        return True
    if raw in ("0", "false", "no", "off", "full", "always", "legacy",
               "disabled"):
        return False
    return True


def trivial_guard_verdict(candidate: dict) -> dict:
    """Deterministic approval record for a provably trivial candidate."""
    return {
        "name": candidate.get("name"),
        "verdict": "approve",
        "reason": ("trivial no-semantic-change patch accepted "
                   "by deterministic prechecks"),
        "guard_review_path": "trivial_accept",
        "changes_behavior": False,
        "removes_existing_check": False,
    }


def partition_guard_candidates(candidates: list[dict], meta: dict,
                               routing_enabled: bool | None = None
                               ) -> tuple[list[dict], list[dict]]:
    """Annotate guard routes in metadata and split trivial/full candidates."""
    routing_on = (guard_routing_enabled() if routing_enabled is None
                  else bool(routing_enabled))
    trivial: list[dict] = []
    full: list[dict] = []
    paths = meta.setdefault("guard_review_paths", [])
    path_map = meta.setdefault("guard_review_path", {})
    for candidate in candidates:
        path = guard_review_route(candidate, routing_enabled=routing_on)
        candidate["guard_review_path"] = path
        paths.append({
            "name": candidate.get("name"),
            "path": path,
            "guard_review_path": path,
        })
        path_map[str(candidate.get("name") or "")] = path
        if path == "trivial_accept":
            trivial.append(candidate)
        else:
            full.append(candidate)
    return trivial, full


def guard_review_route(candidate: dict, *,
                       routing_enabled: bool = True) -> str:
    """Return ``trivial_accept`` only for provably semantic-preserving patches.

    Any missing metadata, semantic change, removal/derivation, authorized
    removal, parse failure, or AST difference falls back to ``full`` guard.
    """
    if not routing_enabled or not isinstance(candidate, dict):
        return "full"
    changes = candidate.get("semantic_changes")
    weakening = candidate.get("weakening")
    if not isinstance(changes, dict) or not isinstance(weakening, dict):
        return "full"
    if any(key not in changes for key in _SEMANTIC_CHANGE_COUNT_KEYS):
        return "full"
    if any(key not in weakening for key in _WEAKENING_COUNT_KEYS):
        return "full"
    for source, keys in ((changes, _SEMANTIC_CHANGE_COUNT_KEYS),
                         (weakening, _WEAKENING_COUNT_KEYS)):
        for key in keys:
            try:
                count = int(source.get(key))
            except (TypeError, ValueError, OverflowError):
                return "full"
            if count > 0:
                return "full"
    if changes.get("requires_derivation"):
        return "full"
    if candidate.get("authorized_removals"):
        return "full"
    original = candidate.get("original_code")
    patched = candidate.get("code")
    if not isinstance(original, str) or not isinstance(patched, str):
        return "full"
    try:
        original_ast = ast.parse(original)
        patched_ast = ast.parse(patched)
        same = ast.dump(original_ast, include_attributes=False) == ast.dump(
            patched_ast, include_attributes=False)
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return "full"
    if not same:
        return "full"
    return "trivial_accept"
