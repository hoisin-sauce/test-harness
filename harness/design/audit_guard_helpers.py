"""Deterministic cost-reduction helpers for the patch-safety guard.

These helpers only inspect public candidate metadata and code already produced
by the audit pipeline. They implement no-op/duplicate rejection, cached
original-code blocker checks, candidate-focused compact guard payloads, and an
opt-in lower reasoning budget for additive patches. Anything uncertain falls
back to the existing full guard path.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re

ADDITIVE_GUARD_BUDGET_ENV = (
    "DESIGN_HELDOUT_TEST_AUDIT_GUARD_ADDITIVE_REASONING_BUDGET")
_WEAKENING_COUNT_KEYS = (
    "removed_assertion_count",
    "removed_raises_count",
    "removed_parametrize_count",
    "removed_test_function_count",
    "removed_count",
)
_QUOTE_FORMULA_RE = re.compile(
    r"([A-Za-z_]\w*)\(([^)]*)\)\s*"
    r"(?:returns?|gives?|equals?|is|produces?|yields?|->|==|=)\s*"
    r"([^.;\n]+)", re.I)


def structured_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, (int, float)) and not isinstance(left, bool) \
            and isinstance(right, (int, float)) \
            and not isinstance(right, bool):
        try:
            return math.isclose(float(left), float(right),
                                rel_tol=1e-9, abs_tol=1e-12)
        except (ValueError, OverflowError):
            return False
    if isinstance(left, (list, tuple)) \
            and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            structured_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left.keys()) != set(right.keys()):
            return False
        return all(structured_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right or left == right


def parse_value_text(text: object) -> tuple[bool, object]:
    """Parse a JSON/Python-literal derivation value, else return False."""
    raw = str(text or "").strip()
    if not raw: return False, None
    candidates = [raw]
    if raw.endswith((".", ";")) and len(raw) > 1:
        candidates.append(raw[:-1].strip())
    for cand in candidates:
        try:
            return True, json.loads(cand)
        except (ValueError, TypeError):
            pass
        try:
            return True, ast.literal_eval(cand)
        except (ValueError, SyntaxError, TypeError, MemoryError,
                RecursionError):
            pass
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
                    raw):
        try:
            return True, (float(raw) if any(ch in raw for ch in ".eE")
                          else int(raw))
        except (ValueError, OverflowError):
            pass
    return False, None


_STOP_WORDS = frozenset({
    "raise", "raises", "raising", "valueerror", "typeerror", "error",
    "errors", "exception", "exceptions", "invalid", "reject", "rejects",
    "rejected", "forbid", "forbids", "disallow", "disallows", "must",
    "should", "otherwise", "require", "requires", "required", "pytest",
    "assert", "asserts", "when", "with", "that", "this", "from", "into",
    "have", "been", "being", "does", "their", "there", "also", "only",
    "then", "than", "such", "some", "more", "most", "test", "tests",
    "patched", "patch", "added", "add", "adds", "value", "values",
    "input", "inputs", "valid", "check", "checks", "checked", "case",
    "cases", "row", "rows", "result", "results", "expected", "expect",
    "expects", "behavior", "behave", "call", "calls", "called",
    "argument", "arguments", "parameter", "parameters", "function",
    "functions", "method", "methods", "fails", "fail", "failed", "cannot",
    "missing", "new", "coverage", "boundary", "literal", "row",
})


def _content_tokens(*texts: object) -> set[str]:
    out: set[str] = set()
    for text in texts:
        for token in re.findall(r"[a-z_][a-z0-9_]{3,}",
                                str(text or "").lower()):
            if token not in _STOP_WORDS:
                out.add(token)
    return out


def _error_name_tokens(text: object) -> set[str]:
    return {m.lower() for m in re.findall(
        r"\b[A-Za-z_][A-Za-z0-9_]*(?:error|exception|warning|failure)\b",
        str(text or ""), re.I)
        if m.lower() not in ("error", "exception", "warning", "failure")}


def quote_formula_rule(quote: object) -> bool:
    """True only when *quote* states an explicit evaluable call formula."""
    try:
        from harness.invariant.support import public_rules as pr
    except ImportError:
        return False
    text = str(quote or "")
    for match in _QUOTE_FORMULA_RE.finditer(text):
        params = [p.strip() for p in match.group(2).split(",") if p.strip()]
        if not params:
            continue
        expr = re.split(r"\b(?:for|when|if|where|provided)\b",
                        match.group(3), maxsplit=1)[0]
        expr = expr.strip().strip("`").rstrip(".,;:")
        if not expr:
            continue
        try:
            node = ast.parse(expr, mode="eval").body
        except (SyntaxError, ValueError, TypeError, RecursionError,
                MemoryError):
            continue
        if isinstance(node, ast.Constant) and (
                node.value is None or isinstance(node.value, bool)):
            continue
        if pr.formula_problems(expr, set(params)):
            continue
        return True
    return False


def normalized_ast_hash(code: object) -> str | None:
    """Return a stable hash of the attribute-free normalized AST, or None."""
    if not isinstance(code, str) or not code.strip():
        return None
    try:
        tree = ast.parse(code)
        dumped = ast.dump(tree, include_attributes=False)
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        return None
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def deterministic_rejection(candidate: dict,
                            seen_hashes: set[str]) -> tuple[str, str] | None:
    """Return ``(kind, reason)`` for a no-op/duplicate patch, else None.

    A candidate whose normalized AST equals the original test code is an exact
    no-op. A candidate whose normalized AST matches an earlier candidate is a
    duplicate. Unknown/parse-failing inputs return None so later fail-closed
    checks handle them.
    """
    if not isinstance(candidate, dict):
        return None
    original = candidate.get("original_code")
    patched = candidate.get("code")
    if not isinstance(original, str) or not isinstance(patched, str):
        return None
    original_key = normalized_ast_hash(original)
    patched_key = normalized_ast_hash(patched)
    if original_key is None or patched_key is None:
        return None
    if original_key == patched_key:
        return ("noop",
                "noop/no-op patch: normalized AST equals original test code")
    if patched_key in seen_hashes:
        return ("duplicate",
                "duplicate patch: normalized AST equals an earlier candidate")
    seen_hashes.add(patched_key)
    return None


def validation_blocker_diff(candidate: dict, contract: object,
                            invariants: object, blocker_cache: object,
                            blocker_fn) -> list[tuple[str, str]]:
    """Return sorted new public-validator blockers with cached originals."""
    cache = blocker_cache if isinstance(blocker_cache, dict) else None
    name = str(candidate.get("name") or "")
    if cache is not None and name in cache:
        before = cache[name]
    else:
        before = blocker_fn(str(candidate.get("original_code") or ""),
                            contract, invariants)
        if cache is not None:
            cache[name] = before
    after = blocker_fn(str(candidate.get("code") or ""), contract, invariants)
    return sorted((set(after) - set(before)))


def _record_review_path(meta: dict, name: object, path: str,
                        *, reason: str = "",
                        deterministic_kind: str = "") -> None:
    entry = {
        "name": name,
        "path": path,
        "guard_review_path": path,
    }
    if reason:
        entry["reason"] = reason
    if deterministic_kind:
        entry["deterministic_reject_kind"] = deterministic_kind
    paths = meta.setdefault("guard_review_paths", [])
    paths.append(entry)
    meta.setdefault("guard_review_path", {})[str(name or "")] = path


def precheck_candidates(candidates: list[dict], *, kept: list[dict],
                        public_corpus: str, contract: object,
                        invariants: object, meta: dict,
                        rejected: list[dict], precheck_fn,
                        blocker_cache: dict | None = None,
                        seen_hashes: set[str] | None = None
                        ) -> tuple[list[dict], list[dict]]:
    """Deterministically reject no-op/duplicate/precheck-failing candidates."""
    remaining: list[dict] = []
    pre_rejected: list[dict] = []
    cache = blocker_cache if isinstance(blocker_cache, dict) else {}
    seen = seen_hashes if isinstance(seen_hashes, set) else set()
    for candidate in candidates:
        det = deterministic_rejection(candidate, seen)
        item: dict
        if det is not None:
            kind, reason = det
            item = {
                "name": candidate.get("name"),
                "verdict": "reject",
                "reason": reason,
                "guard_review_path": "deterministic_reject",
                "deterministic_reject_kind": kind,
            }
        else:
            reasons = precheck_fn(
                candidate, kept, public_corpus, contract=contract,
                invariants=invariants, blocker_cache=cache)
            if not reasons:
                remaining.append(candidate)
                continue
            item = {
                "name": candidate.get("name"),
                "verdict": "reject",
                "reason": "; ".join(reasons),
                "guard_review_path": "deterministic_reject",
            }
        pre_rejected.append(item)
        _record_review_path(
            meta, candidate.get("name"), "deterministic_reject",
            reason=str(item.get("reason") or ""),
            deterministic_kind=str(item.get("deterministic_reject_kind") or ""))
        rejected.append({
            "reason": "guard precheck failed: " + str(item.get("reason")),
            "name": item.get("name"),
            "guard_review_path": "deterministic_reject",
        })
    if pre_rejected:
        meta.setdefault("guard_precheck_rejected", []).extend(pre_rejected)
        meta.setdefault("guard_rejected", []).extend(pre_rejected)
    return remaining, pre_rejected


def relevant_guard_findings(findings: list[dict],
                            candidate_names: object) -> list[dict]:
    """Keep findings tied to candidate test names or shared/unnamed ones."""
    names = {str(n) for n in (candidate_names or ()) if str(n)}
    out: list[dict] = []
    for finding in findings or []:
        if not isinstance(finding, dict):
            continue
        f_names = [str(n) for n in (finding.get("test_names") or [])
                   if str(n)]
        if not f_names or any(n in names for n in f_names):
            out.append(finding)
    return out


def guard_payload(findings: list[dict], candidates: list[dict]) -> dict:
    names = [str(c.get("name") or "") for c in candidates
             if isinstance(c, dict)]
    return {
        "findings": relevant_guard_findings(findings, names),
        "patches": [
            {"name": c["name"],
             "finding_ids": c.get("finding_ids") or [],
             "original_code": c.get("original_code") or "",
             "patched_code": c.get("code") or "",
             "weakening": c.get("weakening") or {},
             "authorized_removals": c.get("authorized_removals") or [],
             "semantic_changes": c.get("semantic_changes") or {}}
            for c in candidates if isinstance(c, dict)
        ],
    }


def guard_payload_json(findings: list[dict], candidates: list[dict]) -> str:
    """Compact, candidate-focused JSON patch review payload."""
    return json.dumps(guard_payload(findings, candidates),
                      ensure_ascii=False, separators=(",", ":"))


def _is_preverified_additive(candidate: dict) -> bool:
    if not isinstance(candidate, dict):
        return False
    if candidate.get("authorized_removals"):
        return False
    changes = candidate.get("semantic_changes")
    weakening = candidate.get("weakening")
    if not isinstance(changes, dict) or not isinstance(weakening, dict):
        return False
    try:
        added_assertions = int(changes.get("added_assertion_count") or 0)
        total_additions = int(changes.get("total_additions") or 0)
        removed = sum(int(weakening.get(key) or 0)
                      for key in _WEAKENING_COUNT_KEYS)
    except (TypeError, ValueError, OverflowError):
        return False
    if removed > 0:
        return False
    return added_assertions > 0 and total_additions > 0


def guard_call_budget(candidates: list[dict], base_budget: int,
                      env: object = None) -> int:
    """Optionally lower guard reasoning budget for additive patches only."""
    base = int(base_budget or 0)
    src = os.environ if env is None else env
    raw = str(src.get(ADDITIVE_GUARD_BUDGET_ENV, "") or "").strip()
    if not raw:
        return base
    try:
        budget = max(0, int(raw))
    except (TypeError, ValueError):
        return base
    if not candidates or not all(_is_preverified_additive(c)
                                 for c in candidates):
        return base
    return min(base, budget)
