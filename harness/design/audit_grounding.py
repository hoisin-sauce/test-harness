"""Generic grounding, dedupe and partition-lens helpers for test audit.

All helpers are pure and deterministic: they inspect only public spec text,
supplied test code/metadata and test-local pure helpers.  They never call a
model, read evaluation outcomes, or mutate their inputs.  Ambiguous evidence
fails closed instead of accepting an ungrounded finding.
"""
from __future__ import annotations

import ast
import re

from harness.invariant.support import pure_eval as _pure_eval
from harness.invariant.support import pure_runtime as _pure_runtime

PARTITION_CHECKLIST_ITEMS = (
    "one-fault negative: every negative case violates exactly the targeted "
    "condition while all other stated preconditions, types, ranges and "
    "membership requirements are satisfied and non-masking",
    "branch isolation: for each stated condition group or outcome branch "
    "(accept/reject, true/false, error/success) test the branch with the "
    "other stated conditions inert so no other branch masks it",
    "boundary neighborhoods: below/exact/above and immediate neighbors around "
    "each stated range, size, or count bound, including outside values",
    "type/class partitions: zero/one/multiple occurrences plus each stated "
    "allowed or excluded category, symbol, or type",
    "transformation boundaries: inputs at the edges of any stated parsing, "
    "formatting, or normalization rule and the resulting output value",
    "sequential operations: repeat operations within the same state and "
    "interleave different operations to exercise state transitions and "
    "detect state reset or missing persistence",
    "partition grid: derive independent dimensions from the stated rules "
    "(valid/invalid, present/absent, empty/non-empty, boundary classes) and "
    "cover at least one row per relevant cell with parametrization",
)

PARTITION_LENS_INSTRUCTIONS = (
    " Partition/isolation lens (apply within this same verification pass; do "
    "not request another pass): check one-fault negative cases whose target "
    "condition can fail while another precondition also fails; stated "
    "condition branches masked by another branch; boundary neighborhoods "
    "missing values below/exact/above or just outside a stated range, size, "
    "or count limit; type/class partitions missing required occurrences or a "
    "stated allowed/excluded category; transformation edges missing inputs at "
    "the boundary of a stated parsing, formatting, or normalization rule and "
    "the resulting output value; sequential operations missing repeats within "
    "a state or interleaved calls that expose state reset; and partition grids "
    "missing a relevant cell or parametrization. Report only objective gaps "
    "with exact verbatim public spec_quote, existing test_names, concrete "
    "counterexample, problem and minimal fix; ambiguous public text yields no "
    "finding."
)

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "when", "then",
    "does", "not", "test", "tests", "assert", "asserts", "should", "must",
    "return", "returns", "raise", "raises", "case", "cases", "input", "inputs",
    "behavior", "behaviour", "existing", "missing", "add", "value", "values",
    "result", "results", "function", "method", "public", "spec", "contract",
})
_UNCONDITIONAL_RE = re.compile(
    r"\b(?:always|unconditional(?:ly)?|constant(?:ly)?|constant\s+return|"
    r"for\s+all|for\s+every|every\s+input|all\s+inputs|regardless|"
    r"in\s+every\s+case|at\s+all\s+times)\b", re.I)
_CONDITIONAL_RE = re.compile(
    r"\b(?:if|when|whenever|unless|while|otherwise|only\s+if|only\s+when|"
    r"in\s+case|on\s+error|on\s+failure|after|before|for\s+an?\s+empty|"
    r"empty\s+input|when\s+empty|is\s+empty|is\s+none|no\s+items|"
    r"zero\s+length|length\s+0)\b", re.I)
_EMPTY_STATE_RE = re.compile(
    r"\b(?:empty|no\s+(?:items|elements|entries|values|characters)|"
    r"zero\s+length|length\s+0|is\s+none|none\s+when)\b", re.I)
_CLAIM_CONDITIONED_RE = re.compile(
    r"\b(?:when|if|unless|only|for\s+\w+|empty|none|invalid|reject|rejected|"
    r"duplicate|after|before|present|absent|missing|state|window)\b", re.I)
_MISSING_CLAIM_RE = re.compile(
    r"\b(?:missing|not\s+tested|untested|no\s+test|does\s+not\s+(?:test|assert|"
    r"check|cover)|lacks?|add\s+(?:a\s+)?(?:test|assert|case|check)|"
    r"never\s+(?:tests?|asserts?|checks?))\b", re.I)
_NEGATIVE_CLAIM_RE = re.compile(
    r"\b(?:raise|raises|error|exception|reject|rejects|invalid|fail|fails)\b",
    re.I)
_VALUE_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError,
                 RecursionError, OverflowError)
_SANDBOX_SAFE_ERRORS = tuple(_pure_eval.SANDBOX_ERRORS) + (
    KeyError, IndexError, AttributeError, SyntaxError, MemoryError,
    OverflowError)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()\n]{0,140})\)")


def _text(value: object) -> str:
    return str(value or "").strip()


def _norm(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _tokens(value: object) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", str(value or "").lower())
            if len(t) >= 3}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def partition_checklist_text(*, max_chars: int = 1800) -> str:
    """Render the generic partition/disjunct/boundary checklist as text."""
    try:
        budget = max(120, int(max_chars))
    except (TypeError, ValueError):
        budget = 1800
    lines = [
        "PARTITION/ISOLATION CHECKLIST (generic; public rules only):"]
    for idx, item in enumerate(PARTITION_CHECKLIST_ITEMS, 1):
        line = f"{idx}. {item}"
        if sum(len(x) + 1 for x in lines) + len(line) > budget:
            lines.append("... (additional checklist items omitted for length)")
            break
        lines.append(line)
    return "\n".join(lines) + "\n"


def _finding_names(finding: dict) -> list[str]:
    raw = finding.get("test_names")
    if raw is None:
        raw = finding.get("test_name")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw:
        name = _text(item)
        if name and name not in out:
            out.append(name)
    return out


def _finding_claim_text(finding: dict) -> str:
    return " ".join(_text(finding.get(key)) for key in (
        "counterexample", "problem", "fix") if _text(finding.get(key)))


def _primary_public_text(spec: object, contract: object,
                         invariants: object, public_text: str = "") -> str:
    if public_text.strip():
        return public_text
    parts: list[str] = []
    if spec is not None:
        if isinstance(spec, (list, tuple)):
            parts.extend(str(x) for x in spec)
        else:
            parts.append(str(spec))
    if contract is not None:
        try:
            import json
            parts.append(json.dumps(contract, ensure_ascii=False))
        except (TypeError, ValueError):
            parts.append(str(contract))
    if isinstance(invariants, (list, tuple)):
        for inv in invariants:
            if isinstance(inv, dict):
                parts.append(_text(inv.get("statement")))
    elif isinstance(invariants, dict):
        parts.append(_text(invariants.get("statement")))
    return "\n".join(p for p in parts if p)


def _parse_tests(tests: object) -> list[dict]:
    out: list[dict] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        code = str(entry.get("code") or "")
        try:
            tree = ast.parse(code) if code.strip() else None
        except (SyntaxError, ValueError, TypeError, MemoryError,
                RecursionError):
            tree = None
        out.append({
            "name": _text(entry.get("name")) or "test",
            "code": code,
            "tree": tree,
            "covers": list(entry.get("covers") or [])
            if isinstance(entry.get("covers"), (list, tuple)) else [],
            "intent": _text(entry.get("intent")),
            "group": _text(entry.get("group")),
        })
    return out


def _test_has_check(tree: ast.Module | None) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in ("raises", "assertRaises", "assertRaisesRegex",
                        "warns", "assertWarns", "fail"):
                return True
    return False


def _test_has_negative_evidence(tree: ast.Module | None,
                                exception_names: set[str]) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in ("raises", "assertRaises", "assertRaisesRegex"):
                if not exception_names:
                    return True
                for arg in node.args:
                    src = ast.unparse(arg) if hasattr(ast, "unparse") else ""
                    if any(exc in src for exc in exception_names):
                        return True
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.Try):
            if node.handlers:
                return True
    return False


def verify_missing_test_claim(finding: object, tests: object, *,
                              target_names: object = ()) -> dict:
    """Verify a 'missing test/assertion' finding against supplied test code.

    Distinguishes a metadata gap (behavior exists in code but the test lacks
    linkage metadata) from genuinely absent behavior.  Ambiguous or
    non-missing findings fail closed as ``uncertain``/``not_applicable``.
    """
    if not isinstance(finding, dict):
        return {"ok": False, "classification": "uncertain",
                "recommendation": "review",
                "reason": "finding is not an object"}
    lens = _text(finding.get("lens"))
    claim_text = _finding_claim_text(finding)
    looks_missing = lens == "spec_violating_passes_tests" or bool(
        _MISSING_CLAIM_RE.search(claim_text))
    if not looks_missing:
        return {"ok": True, "classification": "not_applicable",
                "recommendation": "keep", "candidate_tests": [],
                "reason": "finding is not a missing-test claim"}
    parsed = _parse_tests(tests)
    names = _finding_names(finding)
    targets: set[str] = set()
    raw_targets = target_names if isinstance(target_names, (list, tuple)) \
        else ([target_names] if isinstance(target_names, str) else [])
    for value in list(raw_targets) + names:
        text = _text(value)
        if text:
            targets.add(text)
            leaf = text.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
            if leaf:
                targets.add(leaf)
    for ident in _IDENT_RE.findall(claim_text):
        if len(ident) >= 3 and ident.lower() not in _STOPWORDS:
            targets.add(ident)
    if not targets or not parsed:
        return {"ok": False, "classification": "uncertain",
                "recommendation": "review", "candidate_tests": [],
                "reason": "insufficient test code or target names"}
    exception_names = {n for n in re.findall(
        r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning))\b", claim_text)}
    negative = bool(_NEGATIVE_CLAIM_RE.search(claim_text))
    candidates: list[dict] = []
    for test in parsed:
        if test["tree"] is None:
            continue
        code = test["code"]
        name_tokens = set(_IDENT_RE.findall(test["name"]))
        code_tokens = set(_IDENT_RE.findall(code))
        matched = sorted(
            t for t in targets
            if t in name_tokens or t in code_tokens)
        if not matched:
            continue
        has_check = _test_has_check(test["tree"])
        has_neg = _test_has_negative_evidence(
            test["tree"], exception_names)
        if negative:
            evidence = has_neg
        else:
            evidence = has_check
        has_meta = bool(test["covers"] or test["intent"] or test["group"])
        candidates.append({
            "name": test["name"],
            "matched_targets": matched[:8],
            "behavior_evidence": bool(evidence),
            "has_metadata": has_meta,
        })
    if not candidates:
        return {"ok": True, "classification": "absent_behavior",
                "recommendation": "add_test", "candidate_tests": [],
                "reason": "no supplied test code exercises the target"}
    strong = [c for c in candidates if c["behavior_evidence"]]
    if strong:
        no_meta = [c for c in strong if not c["has_metadata"]]
        if no_meta:
            return {
                "ok": False, "classification": "metadata_gap",
                "recommendation": "link_metadata",
                "candidate_tests": [c["name"] for c in no_meta],
                "reason": ("existing test code already exercises the claimed "
                           "behavior but lacks coverage metadata; recommend "
                           "linking metadata instead of adding a new test"),
            }
        return {
            "ok": False, "classification": "behavior_present",
            "recommendation": "review_existing_test",
            "candidate_tests": [c["name"] for c in strong],
            "reason": ("supplied test code already contains the claimed "
                       "behavior; treat finding as stale or metadata-only"),
        }
    return {
        "ok": True, "classification": "absent_behavior",
        "recommendation": "add_test",
        "candidate_tests": [c["name"] for c in candidates],
        "reason": ("candidate tests reference the target but do not exercise "
                   "the claimed missing behavior"),
    }


def _finding_signature(finding: dict) -> dict:
    names = tuple(sorted(_finding_names(finding)))
    quote = _norm(finding.get("spec_quote") or finding.get("quote"))
    problem = _tokens(finding.get("problem"))
    counter = _tokens(finding.get("counterexample"))
    fix = _tokens(finding.get("fix"))
    return {
        "lens": _text(finding.get("lens")),
        "names": names,
        "quote": quote,
        "problem": problem,
        "counterexample": counter,
        "fix": fix,
    }


def _near_duplicate(a: dict, b: dict, *, threshold: float = 0.82) -> bool:
    sig_a, sig_b = _finding_signature(a), _finding_signature(b)
    if sig_a["lens"] != sig_b["lens"]:
        return False
    if not sig_a["names"] or not sig_b["names"]:
        return False
    if set(sig_a["names"]) != set(sig_b["names"]):
        return False
    quote_same = bool(sig_a["quote"]) and sig_a["quote"] == sig_b["quote"]
    quote_sim = _jaccard(sig_a["quote"] and
                         _tokens(sig_a["quote"]), _tokens(sig_b["quote"]))
    text_sim = _jaccard(
        sig_a["problem"] | sig_a["counterexample"] | sig_a["fix"],
        sig_b["problem"] | sig_b["counterexample"] | sig_b["fix"])
    fix_sim = _jaccard(sig_a["fix"], sig_b["fix"])
    if quote_same and (text_sim >= threshold or fix_sim >= threshold):
        return True
    if quote_sim >= threshold and text_sim >= threshold:
        return True
    return False


def dedupe_findings(findings: object, *, threshold: float = 0.82) -> dict:
    """Conservatively dedupe near-identical findings (pure, no mutation)."""
    raw = findings if isinstance(findings, (list, tuple)) else []
    kept: list[dict] = []
    dropped: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            dropped.append({"finding": item, "reason": "not an object"})
            continue
        duplicate_of = None
        for prev in kept:
            if _near_duplicate(prev, item, threshold=threshold):
                duplicate_of = _text(prev.get("id")) or _text(
                    prev.get("problem"))[:80]
                break
        if duplicate_of is not None:
            dropped.append({
                "finding": dict(item), "duplicate_of": duplicate_of,
                "reason": "near-identical finding duplicate"})
            continue
        kept.append(dict(item))
    return {"kept": kept, "dropped": dropped,
            "dropped_count": len(dropped)}


def _strict_equal(a: object, b: object) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def _literal_value(node: ast.AST) -> tuple[bool, object]:
    try:
        value = ast.literal_eval(node)
    except _VALUE_ERRORS:
        return False, None
    if isinstance(value, (int, float, str, bytes, bool, type(None), list,
                          tuple, dict)):
        return True, value
    return False, None


def _tests_evaluators(parsed_tests: list[dict]) -> list[dict]:
    out: list[dict] = []
    for test in parsed_tests:
        tree = test.get("tree")
        if tree is None:
            continue
        try:
            evaluator = _pure_eval.evaluator_for_tree(tree)
        except _SANDBOX_SAFE_ERRORS:
            continue
        funcs = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) \
                    and not stmt.name.startswith("test_"):
                funcs[stmt.name] = stmt
        if not funcs:
            continue
        # Map target-call arguments to a paired pure helper in assertions.
        pairs: dict[tuple, str] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert) or not isinstance(
                    node.test, ast.Compare):
                continue
            cmp_node = node.test
            sides = [cmp_node.left] + list(cmp_node.comparators)
            for left, right in zip(sides, sides[1:]):
                for call_a, call_b in ((left, right), (right, left)):
                    if not isinstance(call_a, ast.Call) or not isinstance(
                            call_b, ast.Call):
                        continue
                    b_name = call_b.func.id if isinstance(
                        call_b.func, ast.Name) else ""
                    if b_name not in funcs:
                        continue
                    vals = []
                    ok = True
                    for arg in call_b.args:
                        good, val = _literal_value(arg)
                        if not good:
                            ok = False
                            break
                        vals.append(val)
                    if ok:
                        pairs[tuple(vals)] = b_name
        out.append({
            "name": test["name"], "tree": tree, "evaluator": evaluator,
            "funcs": funcs, "pairs": pairs})
    return out


def _arity_ok(fn_node: ast.FunctionDef, count: int) -> bool:
    args = fn_node.args
    positional = list(args.posonlyargs) + list(args.args)
    defaults = len(args.defaults)
    if args.vararg is not None:
        return count >= len(positional) - defaults
    return len(positional) - defaults <= count <= len(positional)


def _call_helper(evaluator, fn, args: list) -> tuple[bool, object]:
    try:
        result = evaluator.call_function(fn, list(args), {})
    except _SANDBOX_SAFE_ERRORS:
        return False, None
    if result is _pure_runtime.UNKNOWN:
        return False, None
    try:
        if _pure_runtime.contains_instance(result):
            return False, None
    except (ValueError, TypeError, RecursionError):
        return False, None
    return True, result


def _eval_expression(text: str, env: dict) -> tuple[bool, object]:
    try:
        expr = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, TypeError):
        return False, None
    allowed = set(env)
    for node in ast.walk(expr):
        if isinstance(node, ast.Name) and node.id not in allowed:
            return False, None
        if isinstance(node, (ast.Call, ast.Attribute, ast.Lambda,
                             ast.ListComp, ast.DictComp, ast.SetComp,
                             ast.GeneratorExp, ast.Await, ast.Yield)):
            return False, None
    try:
        evaluator = _pure_eval.PureEvaluator(env)
        value = evaluator.eval_expr(expr, dict(env))
    except _SANDBOX_SAFE_ERRORS:
        return False, None
    if value is _pure_runtime.UNKNOWN:
        return False, None
    return True, value


def _extract_assert_claims(text: str) -> list[dict]:
    claims: list[dict] = []
    for match in re.finditer(r"assert\s+([^\n;]{3,180})", text):
        snippet = match.group(1).strip().rstrip(".,")
        try:
            expr = ast.parse(snippet, mode="eval").body
        except (SyntaxError, ValueError, TypeError):
            continue
        if not isinstance(expr, ast.Compare) or len(expr.ops) != 1 \
                or len(expr.comparators) != 1:
            continue
        op = expr.ops[0]
        if not isinstance(op, (ast.Eq, ast.NotEq)):
            continue
        left, right = expr.left, expr.comparators[0]
        for call_node, lit_node in ((left, right), (right, left)):
            if not isinstance(call_node, ast.Call) or not isinstance(
                    call_node.func, ast.Name):
                continue
            args: list = []
            ok = True
            for arg in call_node.args:
                good, val = _literal_value(arg)
                if not good:
                    ok = False
                    break
                args.append(val)
            if not ok:
                continue
            good, expected = _literal_value(lit_node)
            if not good:
                continue
            claims.append({
                "call": ast.unparse(call_node), "name": call_node.func.id,
                "args": args, "expected": expected,
                "operator": "==" if isinstance(op, ast.Eq) else "!=",
                "source": "assertion"})
    return claims


def _extract_prose_claims(text: str) -> list[dict]:
    claims: list[dict] = []
    pattern = re.compile(
        r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()\n]{0,120})\)\s*"
        r"(?:returns?|gives?|yields?|must\s+return|should\s+return|"
        r"equals?|==|->)\s*([^\n;.]{1,60})", re.I)
    for match in pattern.finditer(text):
        name = match.group(1)
        if name in ("assert", "if", "for", "while", "return"):
            continue
        raw_args = match.group(2)
        raw_expected = match.group(3).strip()
        try:
            arg_expr = ast.parse("[" + raw_args + "]", mode="eval").body
            if not isinstance(arg_expr, (ast.List, ast.Tuple)):
                continue
            args: list = []
            ok = True
            for elt in arg_expr.elts:
                good, val = _literal_value(elt)
                if not good:
                    ok = False
                    break
                args.append(val)
            if not ok:
                continue
        except (SyntaxError, ValueError, TypeError):
            continue
        cut = re.split(r"\s+(?:for|when|if|where|only|and|otherwise)\b",
                       raw_expected, maxsplit=1)[0].strip().rstrip(".,")
        if not cut:
            continue
        try:
            lit_node = ast.parse(cut, mode="eval").body
        except (SyntaxError, ValueError, TypeError):
            continue
        good, expected = _literal_value(lit_node)
        if not good:
            continue
        claims.append({
            "call": f"{name}(" + ", ".join(
                repr(a) for a in args) + ")",
            "name": name, "args": args, "expected": expected,
            "operator": "==", "source": "prose"})
    return claims


def _extract_expected_claims(finding: dict) -> list[dict]:
    text = _finding_claim_text(finding)
    claims = _extract_assert_claims(text) + _extract_prose_claims(text)
    seen: set[tuple] = set()
    out: list[dict] = []
    for claim in claims:
        try:
            key = (claim["name"], repr(claim["args"]),
                   repr(claim["expected"]), claim["operator"])
        except (TypeError, ValueError):
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(claim)
    return out


def _public_rule_oracle(public_text: str, claim: dict) -> tuple[bool, object, bool]:
    """Return (has_oracle, value, ambiguous) from simple public rule text."""
    name = claim["name"]
    args = list(claim["args"])
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])" + re.escape(name) + r"\s*\(([^()\n]{0,120})\)\s*"
        r"(?:returns?|gives?|yields?|must\s+return|should\s+return|==|->)\s*"
        r"([^\n;.]{1,160})", re.I)
    found: list[object] = []
    for match in pattern.finditer(public_text or ""):
        raw_params = match.group(1)
        raw_body = match.group(2).strip()
        try:
            param_expr = ast.parse("[" + raw_params + "]", mode="eval").body
            if isinstance(param_expr, ast.List):
                param_nodes = list(param_expr.elts)
            else:
                continue
        except (SyntaxError, ValueError, TypeError):
            continue
        params: list[str] = []
        literal_params: list[object] = []
        valid_params = True
        for node in param_nodes:
            if isinstance(node, ast.Name):
                params.append(node.id)
            elif isinstance(node, ast.Constant):
                good, val = _literal_value(node)
                if not good:
                    valid_params = False
                    break
                literal_params.append(val)
            else:
                valid_params = False
                break
        if not valid_params:
            continue
        body = re.split(
            r"\s+(?:for|when|if|where|only|otherwise|and)\b",
            raw_body, maxsplit=1)[0].strip().rstrip(".,")
        if not body:
            continue
        try:
            expr = ast.parse(body, mode="eval").body
        except (SyntaxError, ValueError, TypeError):
            continue
        if params:
            if len(params) != len(args):
                continue
            env = {p: a for p, a in zip(params, args)}
        else:
            if len(literal_params) != len(args) or not all(
                    _strict_equal(a, b)
                    for a, b in zip(literal_params, args)):
                continue
            env = {}
        names = {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
        if not names.issubset(set(params)):
            continue
        ok, value = _eval_expression(body, env)
        if ok:
            found.append(value)
    if not found:
        return False, None, False
    first = found[0]
    if all(_strict_equal(first, v) for v in found[1:]):
        return True, first, False
    return True, None, True


def _helper_oracle(parsed_tests: list[dict], claim: dict
                   ) -> tuple[bool, object, list[str], bool]:
    name = claim["name"]
    args = list(claim["args"])
    values: list[tuple[str, object]] = []
    ambiguous = False
    for test_info in _tests_evaluators(parsed_tests):
        evaluator = test_info["evaluator"]
        funcs = test_info["funcs"]
        if name in funcs and name in evaluator.functions:
            if not _arity_ok(funcs[name], len(args)):
                continue
            ok, value = _call_helper(
                evaluator, evaluator.functions[name], args)
            if ok:
                values.append((f"{test_info['name']}:{name}", value))
            continue
        paired = test_info["pairs"].get(tuple(args))
        if paired and paired in funcs \
                and paired in evaluator.functions:
            ok, value = _call_helper(
                evaluator, evaluator.functions[paired], args)
            if ok:
                values.append((f"{test_info['name']}:{paired}", value))
            continue
        for fname, node in funcs.items():
            if fname not in evaluator.functions:
                continue
            if not _arity_ok(node, len(args)):
                continue
            ok, value = _call_helper(
                evaluator, evaluator.functions[fname], args)
            if ok:
                values.append((f"{test_info['name']}:{fname}", value))
    if not values:
        return False, None, [], False
    distinct = [v for _src, v in values]
    first = distinct[0]
    if all(_strict_equal(first, v) for v in distinct[1:]):
        return True, first, [src for src, _v in values], False
    ambiguous = True
    return True, None, [src for src, _v in values], ambiguous


def validate_finding_expected_values(
        finding: object, *, tests: object = None, public_text: str = "",
        spec: object = None, contract: object = None,
        invariants: object = None) -> dict:
    """Validate proposed expected values against helpers/public rules.

    Returns ``status`` in ``no_claims|verified|contradiction|unverifiable``
    and ``ok`` false on conflicts or ambiguous claims (fail closed).
    """
    if not isinstance(finding, dict):
        return {"ok": False, "status": "unverifiable", "claims": [],
                "issues": [{"kind": "invalid_finding"}]}
    claims = _extract_expected_claims(finding)
    corpus = _primary_public_text(
        spec, contract, invariants, public_text=public_text)
    quote = _text(finding.get("spec_quote") or finding.get("quote"))
    if quote:
        corpus = (corpus + "\n" + quote).strip()
    parsed_tests = _parse_tests(tests)
    results: list[dict] = []
    issues: list[dict] = []
    for claim in claims:
        helper_ok, helper_val, helper_srcs, helper_amb = _helper_oracle(
            parsed_tests, claim)
        public_ok, public_val, public_amb = _public_rule_oracle(
            corpus, claim)
        oracle_kind = ""
        oracle_val: object = None
        if helper_ok and helper_amb:
            issues.append({
                "kind": "oracle_conflict", "claim": claim["call"],
                "reason": "test-local helpers disagree on the expected value",
                "sources": helper_srcs})
            results.append({**claim, "status": "contradiction",
                            "oracle": "test_local_helper", "actual": None})
            continue
        if public_ok and public_amb:
            issues.append({
                "kind": "oracle_conflict", "claim": claim["call"],
                "reason": "quoted public rules disagree on the expected value"})
            results.append({**claim, "status": "contradiction",
                            "oracle": "public_rule", "actual": None})
            continue
        if helper_ok:
            oracle_kind, oracle_val = "test_local_helper", helper_val
        elif public_ok:
            oracle_kind, oracle_val = "public_rule", public_val
        if not oracle_kind:
            results.append({**claim, "status": "unverifiable",
                            "oracle": "", "actual": None})
            issues.append({
                "kind": "unverifiable_expected_value",
                "claim": claim["call"],
                "reason": "no safely evaluable helper or public rule"})
            continue
        matches = _strict_equal(oracle_val, claim["expected"])
        if claim["operator"] == "!=":
            matches = not matches
        if not matches:
            issues.append({
                "kind": "expected_value_conflict",
                "claim": claim["call"],
                "expected": claim["expected"], "actual": oracle_val,
                "oracle": oracle_kind})
            results.append({
                **claim, "status": "contradiction",
                "oracle": oracle_kind, "actual": oracle_val})
        else:
            results.append({
                **claim, "status": "verified",
                "oracle": oracle_kind, "actual": oracle_val})
    # Unsupported exception names claimed by the finding.
    claim_text = _finding_claim_text(finding)
    for exc_name in sorted(set(re.findall(
            r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning))\b",
            claim_text))):
        if exc_name not in corpus and corpus.strip():
            issues.append({
                "kind": "unsupported_exception",
                "exception": exc_name,
                "reason": "claimed exception is not named in public text"})
    if any(row["status"] == "contradiction" for row in results) or any(
            issue["kind"] == "unsupported_exception" for issue in issues):
        status = "contradiction"
    elif results and all(row["status"] == "verified" for row in results):
        status = "verified"
    elif results:
        status = "unverifiable"
    elif issues:
        status = "contradiction"
    else:
        status = "no_claims"
    return {
        "ok": status in ("verified", "no_claims"),
        "status": status,
        "claims": results,
        "issues": issues,
    }


def detect_conditional_misread(finding: object, *,
                               public_text: str = "") -> dict:
    """Detect a conditional/empty-state clause read as an unconditional rule."""
    if not isinstance(finding, dict):
        return {"ok": False, "misread": False, "ambiguous": True,
                "reason": "finding is not an object"}
    quote = _text(finding.get("spec_quote") or finding.get("quote"))
    if not quote and public_text.strip():
        # Bind by content overlap to the most similar public sentence.
        claim_tokens = _tokens(_finding_claim_text(finding))
        sentences = [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+",
                                                 public_text)
                     if s.strip()]
        best, best_score = "", 0.0
        for sentence in sentences:
            score = _jaccard(claim_tokens, _tokens(sentence))
            if score > best_score:
                best, best_score = sentence, score
        if best_score >= 0.5:
            quote = best
    if not quote:
        return {"ok": True, "misread": False, "ambiguous": False,
                "conditional_clause": False, "empty_state_clause": False,
                "precondition_bound": False,
                "reason": "no public clause bound to the finding"}
    conditional = bool(_CONDITIONAL_RE.search(quote))
    empty_state = bool(_EMPTY_STATE_RE.search(quote))
    claim = _finding_claim_text(finding)
    unconditional = bool(_UNCONDITIONAL_RE.search(claim))
    conditioned = bool(_CLAIM_CONDITIONED_RE.search(claim))
    misread = False
    bound = bool(conditional and conditioned)
    if (conditional or empty_state) and unconditional and not conditioned:
        misread = True
    if unconditional and (conditional or empty_state) and conditioned:
        # The finding mentions a condition but still asserts a constant rule
        # for every input; treat explicit "always/constant/for all" as misread
        # unless the constant phrase itself is scoped by the condition.
        if re.search(r"\b(?:always|for\s+all|every\s+input|all\s+inputs|"
                     r"regardless)\b", claim, re.I):
            misread = True
    ambiguous = bool((conditional or empty_state) and not claim.strip())
    if misread:
        reason = ("finding treats a conditional/empty-state clause as an "
                  "unconditional constant rule")
    elif bound:
        reason = "finding is bound to the quoted precondition/state"
    elif conditional or empty_state:
        reason = "quoted clause is conditional; finding does not assert a constant rule"
    else:
        reason = "quoted clause is unconditional"
    return {
        "ok": not misread and not ambiguous,
        "misread": misread,
        "ambiguous": ambiguous,
        "conditional_clause": conditional,
        "empty_state_clause": empty_state,
        "precondition_bound": bound,
        "reason": reason,
    }


def ground_findings(findings: object, tests: object, *, spec: object = None,
                    contract: object = None, invariants: object = None,
                    public_text: str = "", target_names: object = (),
                    dedupe: bool = True, fail_closed: bool = True) -> dict:
    """Composite pure grounding/dedupe pass for audit or semantic findings.

    Returns ``kept``/``dropped`` lists plus per-finding ``assessments``.  The
    caller decides how to surface drop reasons; no model call is made.
    """
    raw = findings if isinstance(findings, (list, tuple)) else []
    deduped = dedupe_findings(raw) if dedupe else {
        "kept": [dict(x) for x in raw if isinstance(x, dict)],
        "dropped": [{"finding": x, "reason": "not an object"}
                    for x in raw if not isinstance(x, dict)],
    }
    full_public = _primary_public_text(
        spec, contract, invariants, public_text=public_text)
    kept: list[dict] = []
    dropped: list[dict] = [dict(x) for x in deduped["dropped"]]
    assessments: list[dict] = []
    for item in deduped["kept"]:
        name_assessment = {
            "test_names": _finding_names(item),
            "lens": _text(item.get("lens")),
        }
        missing = verify_missing_test_claim(
            item, tests, target_names=target_names)
        name_assessment["missing_test_check"] = missing
        if missing["classification"] in ("metadata_gap", "behavior_present"):
            dropped.append({
                "finding": item, "reason": missing["classification"],
                "recommendation": missing["recommendation"],
                "candidate_tests": missing.get("candidate_tests") or [],
                "detail": missing["reason"]})
            name_assessment["action"] = "dropped"
            assessments.append(name_assessment)
            continue
        if missing["classification"] == "uncertain" and fail_closed:
            dropped.append({
                "finding": item, "reason": "uncertain_missing_test_claim",
                "recommendation": "review", "detail": missing["reason"]})
            name_assessment["action"] = "dropped"
            assessments.append(name_assessment)
            continue
        misread = detect_conditional_misread(item, public_text=full_public)
        name_assessment["conditional_check"] = misread
        if misread["misread"] or (misread.get("ambiguous") and fail_closed):
            dropped.append({
                "finding": item, "reason": "false_constant_rule",
                "detail": misread["reason"]})
            name_assessment["action"] = "dropped"
            assessments.append(name_assessment)
            continue
        expected = validate_finding_expected_values(
            item, tests=tests, public_text=full_public,
            spec=spec, contract=contract, invariants=invariants)
        name_assessment["expected_check"] = expected
        if not expected["ok"] and fail_closed:
            reason = ("expected_value_contradiction"
                      if expected["status"] == "contradiction"
                      else "unverifiable_expected_value")
            dropped.append({
                "finding": item, "reason": reason,
                "issues": expected.get("issues") or []})
            name_assessment["action"] = "dropped"
            assessments.append(name_assessment)
            continue
        kept.append(item)
        name_assessment["action"] = "kept"
        assessments.append(name_assessment)
    return {
        "kept": kept,
        "dropped": dropped,
        "assessments": assessments,
        "kept_count": len(kept),
        "dropped_count": len(dropped),
    }


__all__ = [
    "PARTITION_CHECKLIST_ITEMS",
    "PARTITION_LENS_INSTRUCTIONS",
    "dedupe_findings",
    "detect_conditional_misread",
    "ground_findings",
    "partition_checklist_text",
    "validate_finding_expected_values",
    "verify_missing_test_claim",
]
