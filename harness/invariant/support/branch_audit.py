"""Generic branch-isolation lens and branch-table formatting for semantic audit.

The lens is folded into the existing semantic-audit model pass (no extra model
call/pass).  Branch tables are derived only from explicit public clauses; absent
optional metadata is ignored safely.
"""
from __future__ import annotations

import ast
from collections import defaultdict

from . import branch_isolation as bi

BRANCH_LENS_INSTRUCTIONS = (
    " Branch-isolation lens (apply within this same verification pass; do not "
    "request another pass): derive a branch table ONLY from explicit "
    "condition/outcome clauses in the supplied public SPEC, API CONTRACT and "
    "INVARIANTS. If public behavior is ambiguous or a branch cannot be derived "
    "unambiguously, mark it uncertain and omit any finding; never invent "
    "requirements or branches. For each explicit branch, determine whether an "
    "existing test exercises that branch as the sole deciding condition with "
    "every other stated precondition satisfied or non-triggering (no masking by "
    "a state that already triggers a different rejection branch). For stateful "
    "rejection or transition branches, check whether tests assert the stated "
    "outcome and any stated post-state or unchanged-state observation. For "
    "public membership, ordering, identity or position behavior, check whether "
    "tests exercise more than the default/first position or state when a "
    "different position/state would distinguish an alternative implementation. "
    "Also check generic partition/isolation gaps: one-fault negative cases "
    "whose target condition can fail while another stated precondition also "
    "fails or masks it; stated condition branches where another branch masks "
    "the tested one; boundary neighborhoods around any stated range, size, or "
    "count limit, including values just outside and far beyond the limit; "
    "type/class partitions missing required occurrences or a stated allowed "
    "or excluded category; transformation edges missing inputs at the boundary "
    "of a stated parsing, formatting, or normalization rule and the resulting "
    "output value; sequential operations missing repeats within a state or "
    "interleaved calls that expose state reset; and partition grids missing a "
    "relevant cell or parametrization. Bind every finding "
    "to any quoted precondition or state; do not treat a conditional or "
    "empty-state clause as an unconditional constant rule. "
    "Report only objective gaps as lens spec_violating_passes_tests findings "
    "using the existing finding schema: exact verbatim public spec_quote, "
    "existing test_names, concrete counterexample describing alternate behavior "
    "that passes current tests while violating the isolated branch, problem, "
    "and minimal fix. Keep all findings inside the existing filter/revision/"
    "guard pipeline; ambiguous public text yields no finding."
)


def derive_branch_table(spec: object = None, contract: object = None,
                        invariants: object = None, *,
                        max_items: int = 12) -> list[dict]:
    """Derive explicit public branch rows only; ambiguous text yields none."""
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _add(expectations: list) -> None:
        for exp in expectations:
            if len(rows) >= max(1, int(max_items)):
                return
            item = (exp.as_dict() if isinstance(exp, bi.BranchExpectation)
                    else dict(exp))
            key = (str(item.get("condition_text") or "").casefold(),
                   str(item.get("outcome_text") or "").casefold())
            if not key[0] or not key[1] or key in seen:
                continue
            seen.add(key)
            rows.append(item)

    if isinstance(invariants, dict):
        invs = [invariants]
    elif isinstance(invariants, (list, tuple)):
        invs = [i for i in invariants if isinstance(i, dict)]
    else:
        invs = []
    for inv in invs:
        _add(bi.extract_branch_expectations(contract, inv, max_items=max_items))
    if contract is not None:
        _add(bi.extract_branch_expectations(contract, None,
                                            max_items=max_items))
    spec_parts = spec if isinstance(spec, (list, tuple)) else [spec]
    for idx, part in enumerate(spec_parts):
        if not isinstance(part, str) or not part.strip():
            continue
        _add(bi.extract_branch_expectations_from_text(
            part, prefix=f"spec:{idx + 1}", max_items=max_items))
    return rows[:max(1, int(max_items))]


def branch_table_prompt(spec: object = None, contract: object = None,
                        invariants: object = None) -> str:
    """Compact public-only branch table block for the semantic-audit message."""
    rows = derive_branch_table(spec, contract, invariants)
    if not rows:
        return (
            "PUBLIC BRANCH TABLE: none explicitly derivable from public text "
            "(mark the branch-isolation lens uncertain and omit branch "
            "findings).\n"
        )
    lines = [
        "PUBLIC BRANCH TABLE (explicit public clauses only; evaluate each "
        "branch's sole-deciding-condition isolation, state post-assertions and "
        "position/state variation):"
    ]
    for row in rows:
        oid = str(row.get("id") or "")
        condition = str(row.get("condition_text") or "")
        outcome = str(row.get("outcome_text") or "")
        state = str(row.get("state_observation") or "") or "not stated"
        axis = str(row.get("variation_axis") or "") or "not stated"
        source = str(row.get("source_ref") or "")
        lines.append(
            f"- [{oid}] condition: {condition} | outcome: {outcome} | "
            f"state: {state} | variation: {axis} | source: {source}")
    return "\n".join(lines) + "\n"


def _literal_constants(tree: ast.AST) -> list[object]:
    out: list[object] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(
                node.value, (int, float, str, bool, bytes, type(None))):
            out.append(node.value)
    return out


def _has_raises_context(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Try, ast.Raise)):
            return True
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in ("raises", "assertRaises", "assertRaisesRegex", "warns",
                        "assertWarns", "assertWarnsRegex"):
                return True
    return False


def _call_nodes(tree: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def hint_evidence_in_code(code: object, hint_id: object) -> bool:
    """Conservative deterministic code evidence for a concrete hint kind."""
    text = str(code or "")
    if not text.strip():
        return False
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return False
    suffix = str(hint_id or "").strip().rsplit(":", 1)[-1]
    calls = _call_nodes(tree)
    consts = _literal_constants(tree)
    if suffix == "boundary":
        nums = sorted({c for c in consts
                       if isinstance(c, (int, float))
                       and not isinstance(c, bool)})
        return len(nums) >= 3 or (
            len(nums) >= 2 and any(n < 0 for n in nums))
    if suffix == "default_values":
        if any(call.keywords for call in calls):
            return True
        arities: dict[str, set[int]] = defaultdict(set)
        for call in calls:
            name = _call_name(call)
            if name:
                arities[name].add(len(call.args))
        return any(len(v) > 1 for v in arities.values())
    if suffix == "falsy_defaults":
        for item in consts:
            if item is None or isinstance(item, bool):
                return True
            if isinstance(item, (str, bytes, list, tuple, dict)) \
                    and len(item) == 0:
                return True
        return False
    if suffix == "type_validation":
        kinds = {type(c) for c in consts}
        return len(kinds) >= 3 or _has_raises_context(tree)
    if suffix == "validation_failure":
        return _has_raises_context(tree) or any(
            "reject" in _call_name(c).lower()
            or "raise" in _call_name(c).lower() for c in calls)
    if suffix == "order_discriminator":
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Tuple, ast.Set)) \
                    and len(node.elts) >= 2:
                try:
                    vals = [ast.literal_eval(e) for e in node.elts]
                except (ValueError, TypeError, SyntaxError, MemoryError,
                        RecursionError):
                    continue
                if len({repr(v) for v in vals}) >= 2:
                    return True
        return any(_call_name(c) in ("sorted", "reversed", "sort")
                   for c in calls)
    if suffix == "normalization":
        strs = [c for c in consts if isinstance(c, str)]
        if len(set(strs)) >= 2:
            return True
        if any(s != s.strip() or s.lower() != s or s.upper() != s
               for s in strs if s):
            return True
        return any(_call_name(c) in (
            "strip", "lstrip", "rstrip", "lower", "upper", "casefold",
            "normalize") for c in calls)
    if suffix == "copy_alias":
        mutate = {"append", "extend", "insert", "remove", "pop", "clear",
                  "update", "add", "discard", "copy", "deepcopy"}
        if any(_call_name(c) in mutate for c in calls):
            return True
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) \
                    and any(isinstance(op, (ast.Is, ast.IsNot))
                            for op in node.ops):
                return True
        return False
    if suffix in ("idempotence", "deterministic_order"):
        seen: dict[str, int] = defaultdict(int)
        for call in calls:
            try:
                key = ast.unparse(call)
            except (ValueError, TypeError, AttributeError):
                continue
            seen[key] += 1
            if seen[key] >= 2:
                return True
        return False
    if suffix in ("state_sequence", "precedence"):
        return len(calls) >= 2
    return False


def _compact_value(value: object, depth: int = 0):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return value[:240]
    if isinstance(value, (list, tuple)):
        if depth >= 2:
            return f"<{len(value)} items>"
        return [_compact_value(x, depth + 1) for x in list(value)[:12]]
    if isinstance(value, dict):
        if depth >= 2:
            return f"<{len(value)} keys>"
        out = {}
        for idx, (key, item) in enumerate(value.items()):
            if idx >= 16:
                break
            out[str(key)[:64]] = _compact_value(item, depth + 1)
        return out
    return str(value)[:120]


def normalize_branch_metadata(value: object) -> dict:
    """Compact optional branch_isolation metadata; unknown shapes are safe."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return {"fields": _compact_value(value)}
    if isinstance(value, (list, tuple)):
        return {"items": _compact_value(value)}
    if isinstance(value, str):
        return {"summary": value[:400]}
    if isinstance(value, (bool, int, float)):
        return {"value": value}
    return {}


def merge_branch_metadata(existing: object, pass_index: int,
                          obj: object) -> dict:
    """Record optional semantic reply branch_isolation metadata if present."""
    out = dict(existing) if isinstance(existing, dict) else {}
    if not isinstance(obj, dict) or "branch_isolation" not in obj:
        return out
    value = normalize_branch_metadata(obj.get("branch_isolation"))
    if value:
        out[str(pass_index)] = value
    return out


BRANCH_TABLE_PUBLIC_TEXT = (
    "Branch table rows come only from public contract/invariant text; if no "
    "row is explicit, the lens stays uncertain and omits findings."
)

__all__ = [
    "BRANCH_LENS_INSTRUCTIONS",
    "BRANCH_TABLE_PUBLIC_TEXT",
    "derive_branch_table",
    "branch_table_prompt",
    "normalize_branch_metadata",
    "merge_branch_metadata",
    "hint_evidence_in_code",
]
