"""Site-aware assertion coverage and audit confidence helpers.

The existing audit speedups module tracks coverage as integer counts.  This
module adds a deterministic, bounded static inventory of assertion/raises/
helper-assertion sites per test and reconciles model-reported checked
assertion texts against those concrete sites.  A site can be verified at most
once, repeated or over-reported assertions cannot satisfy another site or
test, and unmatched reports are surfaced explicitly.

The returned summary keeps the legacy speedup coverage keys
(``assertions_checked``, ``assertions_expected``, ``unverified_tests``,
``unresolved_high_risk``, ``assertion_count_gaps``, ``status_noise_tests``)
alongside site-aware fields and an ``audit_status`` confidence value.
"""
from __future__ import annotations

import ast
import difflib
import re

from . import audit_speedups as _speedups

MAX_SITES_PER_TEST = 200
MAX_REPORTS_PER_TEST = 200
MAX_NORMALIZED_LEN = 240
MAX_TARGETED_TESTS = 50
MIN_FALLBACK_LEN = 6
FALLBACK_CONTAINMENT_SCORE = 0.95
FALLBACK_REVERSE_SCORE = 0.85
FALLBACK_SIMILARITY = 0.9
DEFAULT_COVERAGE_THRESHOLD = 1.0
AUDIT_STATUSES = ("clean", "findings", "inconclusive", "not_run")
VERIFIED_REPORT_STATUSES = frozenset({
    "consistent", "contradiction", "verified", "ok", "pass", "passed",
    "checked",
})
_RAISES_NAMES = frozenset({
    "raises", "assertRaises", "assertRaisesRegex", "warns", "assertWarns",
    "assertWarnsRegex",
})
_PARSE_ERRORS = (SyntaxError, ValueError, TypeError, RecursionError,
                 MemoryError)
_UNPARSE_ERRORS = (ValueError, TypeError, RecursionError, MemoryError)


def _is_raises_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in _RAISES_NAMES
    if isinstance(func, ast.Attribute):
        return func.attr in _RAISES_NAMES
    return False


def _call_name(node: ast.AST | None) -> str:
    if not isinstance(node, ast.Call):
        return ""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_assert_helper_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = _call_name(node)
    return bool(name) and name.startswith("assert") \
        and name not in _RAISES_NAMES


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except _UNPARSE_ERRORS:
        return ""


def _canonical_expression(text: str) -> str | None:
    try:
        parsed = ast.parse(text, mode="eval")
    except _PARSE_ERRORS:
        return None
    try:
        return ast.unparse(parsed.body)
    except _UNPARSE_ERRORS:
        return None


def normalize_expression(value: object, *,
                         max_len: int = MAX_NORMALIZED_LEN) -> str:
    """Bounded normalization for static site and report expressions."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    if not text:
        return ""
    if len(text) >= 2 and text[0] == "`" and text[-1] == "`":
        text = text.strip("`").strip()
    text = re.sub(r"\s+", " ", text)
    for _ in range(4):
        stripped = re.sub(r"^(?:assert|with)\b\s*", "", text,
                          flags=re.IGNORECASE).strip()
        if stripped == text:
            break
        text = stripped
    while text.endswith((":", ";")):
        text = text[:-1].rstrip()
    canonical = _canonical_expression(text)
    if canonical is not None:
        text = canonical
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        text = text[:max_len].rstrip()
    return text


def _sites_from_tree(tree: ast.AST, test_name: str) -> list[dict]:
    raw: list[dict] = []

    def add(node: ast.AST, kind: str, expression: str,
            in_helper: bool, function: str) -> None:
        raw.append({
            "test": test_name,
            "line": int(getattr(node, "lineno", 0) or 0),
            "col": int(getattr(node, "col_offset", 0) or 0),
            "kind": kind,
            "expression": expression,
            "in_helper": bool(in_helper),
            "function": function,
        })

    stack: list[tuple[ast.AST, bool, str]] = [(tree, False, "")]
    while stack:
        node, in_helper, function = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            child_helper = in_helper or not node.name.startswith("test_")
            children: list[tuple[ast.AST, bool, str]] = []
            for decorator in node.decorator_list:
                children.append((decorator, in_helper, function))
            for stmt in node.body:
                children.append((stmt, child_helper, node.name))
            stack.extend(reversed(children))
            continue
        if isinstance(node, ast.ClassDef):
            children = [(stmt, in_helper, function) for stmt in node.body]
            stack.extend(reversed(children))
            continue
        if isinstance(node, (ast.With, ast.AsyncWith)):
            raises_exprs: list[ast.AST] = []
            children = []
            for item in node.items:
                if _is_raises_call(item.context_expr):
                    raises_exprs.append(item.context_expr)
                else:
                    children.append((item.context_expr, in_helper, function))
            if raises_exprs:
                expression = "; ".join(
                    _safe_unparse(expr) for expr in raises_exprs)
                add(node, "raises", expression, in_helper, function)
            children.extend(
                (stmt, in_helper, function) for stmt in node.body)
            stack.extend(reversed(children))
            continue
        if isinstance(node, ast.Assert):
            kind = "helper_assert" if in_helper else "assert"
            add(node, kind, _safe_unparse(node.test), in_helper, function)
            stack.append((node.test, in_helper, function))
            continue
        if isinstance(node, ast.Call):
            if _is_raises_call(node):
                add(node, "raises", _safe_unparse(node), in_helper, function)
            elif _is_assert_helper_call(node):
                add(node, "helper_assert", _safe_unparse(node),
                    in_helper, function)
        children = [
            (child, in_helper, function)
            for child in ast.iter_child_nodes(node)
        ]
        stack.extend(reversed(children))
    return raw


def build_site_inventory(
        tests: object, *,
        max_sites_per_test: int = MAX_SITES_PER_TEST) -> dict:
    """Build a deterministic per-test assertion/raises/helper site map."""
    items = [t for t in (tests or []) if isinstance(t, dict)] \
        if isinstance(tests, (list, tuple)) else []
    try:
        site_cap = max(1, int(max_sites_per_test))
    except (TypeError, ValueError, OverflowError):
        site_cap = MAX_SITES_PER_TEST
    site_map: dict[str, list[dict]] = {}
    order: list[str] = []
    parse_errors: dict[str, str] = {}
    counts: dict[str, int] = {}
    truncated: list[str] = []
    for test in items:
        name = str(test.get("name") or "test")
        if name not in site_map:
            order.append(name)
        code = test.get("code")
        code = code if isinstance(code, str) else str(code or "")
        try:
            tree = ast.parse(code)
        except _PARSE_ERRORS as exc:
            parse_errors[name] = f"{type(exc).__name__}: {exc}"
            site_map[name] = []
            counts[name] = 0
            continue
        sites = []
        for raw_site in _sites_from_tree(tree, name):
            sites.append({
                "test": name,
                "line": int(raw_site["line"]),
                "col": int(raw_site["col"]),
                "kind": str(raw_site["kind"]),
                "expression": normalize_expression(
                    raw_site["expression"]),
                "in_helper": bool(raw_site["in_helper"]),
                "function": str(raw_site["function"]),
            })
        sites.sort(key=lambda s: (s["line"], s["col"], s["kind"],
                                  s["expression"]))
        if len(sites) > site_cap:
            sites = sites[:site_cap]
            truncated.append(name)
        seen_ids: dict[str, int] = {}
        for site in sites:
            base = (f"{name}:{site['line']}:{site['col']}:"
                    f"{site['kind']}")
            ordinal = seen_ids.get(base, 0) + 1
            seen_ids[base] = ordinal
            site_id = base if ordinal == 1 else f"{base}#{ordinal}"
            site["site_id"] = site_id
        site_map[name] = sites
        counts[name] = len(sites)
    legacy_raw = _speedups.assertion_inventory(items)
    legacy = {name: int(legacy_raw.get(name, 0) or 0) for name in order}
    aliases = _speedups.test_name_aliases(items)
    return {
        "schema_version": 1,
        "tests": site_map,
        "site_counts": counts,
        "legacy_counts": legacy,
        "expected": sum(counts.values()),
        "test_order": order,
        "parse_ok": not parse_errors,
        "parse_errors": parse_errors,
        "truncated_tests": truncated,
        "aliases": aliases,
        "max_sites_per_test": site_cap,
        "sites_by_id": {
            site["site_id"]: site
            for name in order for site in site_map[name]
        },
    }


def legacy_assertion_inventory(tests: object) -> dict[str, int]:
    """Compatibility wrapper for the count-based speedup inventory."""
    items = [t for t in (tests or []) if isinstance(t, dict)] \
        if isinstance(tests, (list, tuple)) else []
    return _speedups.assertion_inventory(items)


def _report_record(item: object) -> dict | None:
    if isinstance(item, str):
        return {"text": item, "status": None}
    if not isinstance(item, dict):
        return None
    text_value: str | None = None
    for key in ("assertion", "text", "expression", "checked", "expr",
                "claim"):
        value = item.get(key)
        if isinstance(value, str):
            text_value = value
            break
        if value is not None and not isinstance(value, (dict, list, tuple)):
            text_value = str(value)
            break
    if text_value is None:
        return None
    status_raw = item.get("status")
    status = None if status_raw is None \
        else str(status_raw).strip().lower()
    return {"text": text_value, "status": status}


def _extract_reports(reports: object, inventory: dict,
                     max_per_test: int) -> tuple[dict[str, list[dict]],
                                                 list[str]]:
    out: dict[str, list[dict]] = {}
    truncated: set[str] = set()
    aliases = inventory.get("aliases") if isinstance(inventory, dict) else {}
    aliases = aliases if isinstance(aliases, dict) else {}

    def add(test_name: object, records: object) -> None:
        name = str(test_name if test_name is not None else "").strip()
        mapped = aliases.get(name, name) if name else ""
        name = str(mapped)
        if not isinstance(records, (list, tuple)):
            records = [records]
        bucket = out.setdefault(name, [])
        for item in records:
            record = _report_record(item)
            if record is None:
                continue
            if len(bucket) >= max_per_test:
                truncated.add(name)
                continue
            record["index"] = len(bucket)
            bucket.append(record)

    def add_value(test_name: object, value: object) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("assertions"), list):
                add(test_name, value["assertions"])
            elif isinstance(value.get("checked_assertions"), list):
                add(test_name, value["checked_assertions"])
            elif any(k in value for k in
                     ("assertion", "text", "expression")):
                add(test_name, [value])
        elif isinstance(value, (list, tuple)):
            add(test_name, list(value))
        elif isinstance(value, str):
            add(test_name, [value])

    if isinstance(reports, dict):
        if isinstance(reports.get("tests"), list) \
                and "assertions" not in reports:
            reports = reports["tests"]
        else:
            for test_name, value in reports.items():
                add_value(test_name, value)
            return out, sorted(truncated)
    if isinstance(reports, (list, tuple)):
        for entry in reports:
            if not isinstance(entry, dict):
                add("", [entry])
                continue
            tname = entry.get("test", entry.get("test_name",
                    entry.get("name", entry.get("entry"))))
            if isinstance(entry.get("assertions"), list):
                add(tname, entry["assertions"])
            elif isinstance(entry.get("checked_assertions"), list):
                add(tname, entry["checked_assertions"])
            elif tname is not None and any(
                    k in entry for k in ("assertion", "text", "expression")):
                add(tname, [entry])
            elif tname is None and any(
                    k in entry for k in ("assertion", "text", "expression")):
                add("", [entry])
    return out, sorted(truncated)


def _match_score(report_norm: str, site_norm: str) -> float:
    if not report_norm or not site_norm:
        return 0.0
    if report_norm == site_norm:
        return 1.0
    report_l = report_norm.casefold()
    site_l = site_norm.casefold()
    if report_l == site_l:
        return 1.0
    if len(site_norm) >= MIN_FALLBACK_LEN and site_l in report_l:
        return FALLBACK_CONTAINMENT_SCORE
    if len(report_norm) >= MIN_FALLBACK_LEN and report_l in site_l \
            and len(report_l) / max(len(site_l), 1) >= 0.6:
        return FALLBACK_REVERSE_SCORE
    longer = max(len(report_l), len(site_l))
    if longer and abs(len(report_l) - len(site_l)) <= max(4, longer // 4):
        ratio = difflib.SequenceMatcher(
            None, report_l, site_l).ratio()
        if ratio >= FALLBACK_SIMILARITY:
            return ratio
    return 0.0


def reconcile_reports(
        inventory: object, reports: object = None, *,
        max_reports_per_test: int = MAX_REPORTS_PER_TEST) -> dict:
    """Reconcile model-reported checked assertion texts with sites."""
    inv = inventory if isinstance(inventory, dict) else {}
    if isinstance(inv.get("tests"), dict):
        site_map = inv["tests"]
        order = [str(name) for name in (inv.get("test_order") or
                                        list(site_map.keys()))]
        parse_errors = inv.get("parse_errors")
        parse_errors = parse_errors if isinstance(parse_errors, dict) else {}
        inv_parse_ok = bool(inv.get("parse_ok", True))
        aliases = inv.get("aliases") if isinstance(
            inv.get("aliases"), dict) else {}
    else:
        site_map = inv
        order = [str(name) for name in site_map.keys()]
        parse_errors = {}
        inv_parse_ok = True
        aliases = {}
    try:
        report_cap = max(1, int(max_reports_per_test))
    except (TypeError, ValueError, OverflowError):
        report_cap = MAX_REPORTS_PER_TEST
    extracted, truncated_reports = _extract_reports(
        reports, {"aliases": aliases}, report_cap)
    results: dict[str, dict] = {}
    flat_unmatched: list[dict] = []
    flat_duplicates: list[dict] = []
    flat_uncertain: list[dict] = []
    verified_total = 0
    expected_total = 0
    for name in order:
        raw_sites = site_map.get(name)
        sites = [dict(site) for site in (raw_sites or [])
                 if isinstance(site, dict)]
        for site in sites:
            site["verified"] = False
            site["matched_report"] = None
            site["matched_report_index"] = None
        records = extracted.get(name, [])
        seen_texts: set[str] = set()
        duplicates: list[dict] = []
        unmatched: list[dict] = []
        uncertain: list[dict] = []
        for record in records:
            raw_text = str(record.get("text") or "")
            norm = normalize_expression(raw_text)
            status = record.get("status")
            base = {
                "test": name,
                "index": int(record.get("index") or 0),
                "text": raw_text[:MAX_NORMALIZED_LEN],
                "normalized": norm,
                "status": status,
            }
            if not norm:
                unmatched.append(dict(base, reason="empty_report"))
                continue
            if status is not None and status not in VERIFIED_REPORT_STATUSES:
                entry = dict(base, reason="uncertain_status")
                uncertain.append(entry)
                unmatched.append(entry)
                continue
            if norm in seen_texts:
                entry = dict(base, reason="duplicate_report")
                duplicates.append(entry)
                unmatched.append(entry)
                continue
            seen_texts.add(norm)
            best_index: int | None = None
            best_score = 0.0
            for idx, site in enumerate(sites):
                if site.get("verified"):
                    continue
                score = _match_score(
                    norm, str(site.get("expression") or ""))
                if score > best_score:
                    best_score = score
                    best_index = idx
                    if score >= 1.0:
                        break
            if best_index is not None and best_score > 0.0:
                site = sites[best_index]
                site["verified"] = True
                site["matched_report"] = raw_text[:MAX_NORMALIZED_LEN]
                site["matched_report_index"] = int(
                    record.get("index") or 0)
                continue
            already = any(
                _match_score(norm, str(site.get("expression") or "")) > 0.0
                for site in sites if site.get("verified"))
            reason = ("site_already_verified" if already
                      else "no_matching_site")
            unmatched.append(dict(base, reason=reason))
        expected = len(sites)
        verified = sum(1 for site in sites if site.get("verified"))
        parsed_error = name in parse_errors
        ratio = (round(verified / expected, 6) if expected
                 else (0.0 if parsed_error else 1.0))
        results[name] = {
            "expected": expected,
            "verified": verified,
            "unverified": expected - verified,
            "ratio": ratio,
            "sites": sites,
            "reports_total": len(records),
            "reports_matched": verified,
            "unmatched_reports": unmatched,
            "duplicate_reports": duplicates,
            "uncertain_reports": uncertain,
            "parse_ok": not parsed_error,
            "parse_error": str(parse_errors.get(name) or ""),
            "truncated_reports": False,
        }
        verified_total += verified
        expected_total += expected
        flat_unmatched.extend(unmatched)
        flat_duplicates.extend(duplicates)
        flat_uncertain.extend(uncertain)
    known = set(order)
    for name in sorted(k for k in extracted if k not in known):
        for record in extracted[name]:
            raw_text = str(record.get("text") or "")
            base = {
                "test": name,
                "index": int(record.get("index") or 0),
                "text": raw_text[:MAX_NORMALIZED_LEN],
                "normalized": normalize_expression(raw_text),
                "status": record.get("status"),
                "reason": "unknown_test",
            }
            flat_unmatched.append(base)
    for name in truncated_reports:
        if name in results:
            results[name]["truncated_reports"] = True
    parse_ok = bool(inv_parse_ok) and not parse_errors
    ratio = (round(verified_total / expected_total, 6)
             if expected_total else (1.0 if parse_ok else 0.0))
    unverified_tests = [
        name for name in order
        if (not results[name]["parse_ok"]
            or (results[name]["expected"] > 0
                and results[name]["verified"]
                < results[name]["expected"]))
    ]
    fully_verified = [
        name for name in order
        if (results[name]["parse_ok"]
            and results[name]["expected"] > 0
            and results[name]["unverified"] == 0)
    ]
    return {
        "schema_version": 1,
        "tests": results,
        "test_order": order,
        "verified": verified_total,
        "expected": expected_total,
        "assertion_coverage_ratio": ratio,
        "per_test_ratio": {
            name: results[name]["ratio"] for name in order
        },
        "unverified_tests": unverified_tests,
        "fully_verified_tests": fully_verified,
        "unmatched_reports": flat_unmatched,
        "duplicate_reports": flat_duplicates,
        "uncertain_reports": flat_uncertain,
        "parse_ok": parse_ok,
        "parse_errors": dict(parse_errors),
        "truncated_reports": truncated_reports,
    }


def semantic_reply_reports(semantic_obj: object) -> list[dict]:
    """Extract the semantic-verifier ``tests`` coverage entries."""
    if isinstance(semantic_obj, dict):
        tests = semantic_obj.get("tests")
        if isinstance(tests, list):
            return [entry for entry in tests if isinstance(entry, dict)]
        return []
    if isinstance(semantic_obj, (list, tuple)):
        return [entry for entry in semantic_obj if isinstance(entry, dict)]
    return []


def reconcile_semantic_reply(
        inventory: object, semantic_obj: object, *,
        max_reports_per_test: int = MAX_REPORTS_PER_TEST) -> dict:
    """Convenience hook for future test_audit semantic-reply wiring."""
    return reconcile_reports(
        inventory, semantic_reply_reports(semantic_obj),
        max_reports_per_test=max_reports_per_test)


def audit_status(
        *, run: bool = True, findings: object = 0,
        coverage: object = None,
        assertion_coverage_ratio: object = None,
        threshold: object = DEFAULT_COVERAGE_THRESHOLD,
        parse_ok: object = None,
        unresolved_high_risk: object = ()) -> str:
    """Input-driven audit confidence status.

    Precedence: ``not_run`` -> ``findings`` -> ``inconclusive`` -> ``clean``.
    """
    if not run:
        return "not_run"
    if isinstance(findings, (list, tuple, set, dict)):
        finding_count = len(findings)
    else:
        try:
            finding_count = int(findings or 0)
        except (TypeError, ValueError, OverflowError):
            finding_count = 1 if findings else 0
    if finding_count > 0:
        return "findings"
    cov = coverage if isinstance(coverage, dict) else {}
    raw_ratio = assertion_coverage_ratio
    if raw_ratio is None:
        raw_ratio = cov.get("assertion_coverage_ratio",
                            cov.get("ratio", 0.0))
    try:
        ratio = float(raw_ratio)
    except (TypeError, ValueError, OverflowError):
        ratio = 0.0
    try:
        gate = float(threshold)
    except (TypeError, ValueError, OverflowError):
        gate = DEFAULT_COVERAGE_THRESHOLD
    if parse_ok is None:
        parse_ok = cov.get("parse_ok", True)
    high = list(unresolved_high_risk or ()) \
        if isinstance(unresolved_high_risk, (list, tuple, set)) \
        else [unresolved_high_risk] if unresolved_high_risk else []
    if not high:
        cov_high = cov.get("unresolved_high_risk") or ()
        high = list(cov_high) if isinstance(
            cov_high, (list, tuple, set)) else []
    if not bool(parse_ok) or ratio < gate or high:
        return "inconclusive"
    return "clean"


def evaluate_audit_coverage(
        tests: object, reports: object = None, *,
        high_risk: object = (),
        threshold: float = DEFAULT_COVERAGE_THRESHOLD,
        findings: object = 0, run: bool = True,
        max_sites_per_test: int = MAX_SITES_PER_TEST,
        max_reports_per_test: int = MAX_REPORTS_PER_TEST) -> dict:
    """Build sites, reconcile reports, and compute suite coverage status."""
    inventory = build_site_inventory(
        tests, max_sites_per_test=max_sites_per_test)
    reconciled = reconcile_reports(
        inventory, reports, max_reports_per_test=max_reports_per_test)
    order = list(reconciled.get("test_order") or [])
    by_test = reconciled.get("tests") or {}
    aliases = inventory.get("aliases") or {}
    aliases = aliases if isinstance(aliases, dict) else {}
    high_names: list[str] = []
    for raw in (high_risk or ()):
        name = str(raw or "").strip()
        if not name:
            continue
        canonical = str(aliases.get(name, name))
        if canonical not in high_names:
            high_names.append(canonical)
    unresolved: list[str] = []
    for name in high_names:
        info = by_test.get(name)
        if not isinstance(info, dict) or not info.get("parse_ok") \
                or int(info.get("expected") or 0) <= 0 \
                or int(info.get("unverified") or 0) > 0:
            unresolved.append(name)
    unresolved.sort()
    count_gaps = [
        name for name in order
        if (not by_test[name].get("parse_ok")
            or (int(by_test[name].get("expected") or 0) > 0
                and int(by_test[name].get("verified") or 0)
                < int(by_test[name].get("expected") or 0)))
    ]
    status_noise = [
        name for name in order
        if name not in count_gaps
        and bool(by_test[name].get("uncertain_reports"))
    ]
    unverified = [
        name for name in order
        if name in count_gaps or name in status_noise
    ]
    parse_ok = bool(reconciled.get("parse_ok", True))
    ratio = float(reconciled.get("assertion_coverage_ratio") or 0.0)
    status = audit_status(
        run=run, findings=findings,
        assertion_coverage_ratio=ratio, threshold=threshold,
        parse_ok=parse_ok, unresolved_high_risk=unresolved)
    summary = {
        "schema_version": 1,
        "assertions_checked": int(reconciled.get("verified") or 0),
        "assertions_expected": int(reconciled.get("expected") or 0),
        "assertion_coverage_ratio": ratio,
        "per_test_ratio": dict(reconciled.get("per_test_ratio") or {}),
        "unverified_tests": unverified,
        "fully_verified_tests": list(
            reconciled.get("fully_verified_tests") or []),
        "unresolved_high_risk": unresolved,
        "assertion_count_gaps": count_gaps,
        "status_noise_tests": status_noise,
        "unmatched_reports": list(
            reconciled.get("unmatched_reports") or []),
        "duplicate_reports": list(
            reconciled.get("duplicate_reports") or []),
        "uncertain_reports": list(
            reconciled.get("uncertain_reports") or []),
        "parse_ok": parse_ok,
        "parse_errors": dict(reconciled.get("parse_errors") or {}),
        "threshold": float(threshold),
        "audit_status": status,
        "confidence": {
            "status": status,
            "ratio": ratio,
            "threshold": float(threshold),
            "parse_ok": parse_ok,
            "unverified_tests": list(unverified),
            "unresolved_high_risk": list(unresolved),
        },
        "inventory": inventory,
        "reconciliation": reconciled,
    }
    return summary


def evaluate_pass_coverage_compat(
        coverage_map: dict, inventory: dict,
        high_risk: object = ()) -> dict:
    """Preserve the legacy speedup coverage evaluator contract."""
    return _speedups.evaluate_pass_coverage(
        coverage_map, inventory, high_risk)


def select_targeted_completion_tests(
        tests: object, coverage: object, *,
        high_risk: object = (),
        completion_passes_used: object = 0,
        max_completion_passes: object = 1,
        max_tests: object = MAX_TARGETED_TESTS) -> dict:
    """Select only unverified tests for one bounded completion pass.

    ``coverage`` may be the summary from :func:`evaluate_audit_coverage`, a
    reconciliation result, or the legacy speedup coverage dict.  Fully
    verified tests and unknown names are never selected.
    """
    test_items = [t for t in (tests or []) if isinstance(t, dict)] \
        if isinstance(tests, (list, tuple)) else []
    cov = coverage if isinstance(coverage, dict) else {}
    try:
        used = max(0, int(completion_passes_used or 0))
    except (TypeError, ValueError, OverflowError):
        used = 1
    try:
        max_passes = max(1, int(max_completion_passes or 1))
    except (TypeError, ValueError, OverflowError):
        max_passes = 1
    try:
        limit = max(1, int(max_tests or MAX_TARGETED_TESTS))
    except (TypeError, ValueError, OverflowError):
        limit = MAX_TARGETED_TESTS
    base = {
        "allowed": False,
        "targeted": False,
        "selected": [],
        "selected_tests": [],
        "completion_passes_used": used,
        "max_completion_passes": max_passes,
        "truncated": False,
        "reason": "",
    }
    if used >= max_passes:
        base["reason"] = "completion_pass_limit_reached"
        return base
    aliases = _speedups.test_name_aliases(test_items)
    known = {str(t.get("name") or "test") for t in test_items}
    cov_tests = cov.get("tests")
    cov_tests = cov_tests if isinstance(cov_tests, dict) else {}
    fully: set[str] = set()
    for raw in cov.get("fully_verified_tests") or ():
        name = str(raw or "").strip()
        if name:
            fully.add(str(aliases.get(name, name)))
    for tname, rec in cov_tests.items():
        if isinstance(rec, dict) and rec.get("parse_ok", True) \
                and int(rec.get("expected") or 0) > 0 \
                and int(rec.get("unverified") or 0) == 0:
            fully.add(str(aliases.get(str(tname), str(tname))))
    explicit_unverified: set[str] = set()
    for key in ("unverified_tests", "unresolved_high_risk"):
        raw_list = cov.get(key) or ()
        if not isinstance(raw_list, (list, tuple, set)):
            continue
        for raw in raw_list:
            name = str(raw or "").strip()
            if name:
                explicit_unverified.add(
                    str(aliases.get(name, name)))
    for tname, rec in cov_tests.items():
        if not isinstance(rec, dict):
            continue
        if not rec.get("parse_ok", True) \
                or int(rec.get("unverified") or 0) > 0:
            explicit_unverified.add(str(aliases.get(str(tname),
                                                    str(tname))))

    def is_unverified(raw: object) -> bool:
        name = str(raw or "").strip()
        if not name:
            return False
        target = str(aliases.get(name, name))
        if target not in known or target in fully:
            return False
        if target in explicit_unverified:
            return True
        rec = cov_tests.get(target, cov_tests.get(name))
        return isinstance(rec, dict) and (
            not rec.get("parse_ok", True)
            or int(rec.get("unverified") or 0) > 0)

    wanted: list[str] = []
    for raw in cov.get("unverified_tests") or ():
        name = str(raw or "").strip()
        if name and is_unverified(name):
            target = str(aliases.get(name, name))
            if target not in wanted:
                wanted.append(target)
    for raw in cov.get("unresolved_high_risk") or ():
        name = str(raw or "").strip()
        if name and is_unverified(name):
            target = str(aliases.get(name, name))
            if target not in wanted:
                wanted.append(target)
    high_iter = high_risk if isinstance(
        high_risk, (list, tuple, set)) else [high_risk]
    for raw in high_iter:
        if is_unverified(raw):
            target = str(aliases.get(str(raw).strip(), str(raw).strip()))
            if target not in wanted:
                wanted.append(target)
    if not wanted:
        base["reason"] = "no_unverified_tests"
        return base
    selected = [t for t in test_items
                if str(t.get("name") or "test") in wanted]
    selected_names = [str(t.get("name") or "test") for t in selected]
    truncated = False
    if len(selected) > limit:
        selected = selected[:limit]
        selected_names = selected_names[:limit]
        truncated = True
    if not selected:
        base["reason"] = "no_unverified_tests"
        return base
    base.update({
        "allowed": True,
        "targeted": True,
        "selected": selected,
        "selected_tests": selected_names,
        "truncated": truncated,
        "reason": "unverified_tests_selected",
    })
    return base


def plan_targeted_completion_pass(
        tests: object, coverage: object, *,
        threshold: object = DEFAULT_COVERAGE_THRESHOLD,
        completion_passes_used: object = 0,
        max_completion_passes: object = 1,
        high_risk: object = (),
        max_tests: object = MAX_TARGETED_TESTS) -> dict:
    """Plan at most one targeted completion pass when below the gate."""
    cov = coverage if isinstance(coverage, dict) else {}
    try:
        ratio = float(cov.get("assertion_coverage_ratio",
                              cov.get("ratio", 0.0)))
    except (TypeError, ValueError, OverflowError):
        ratio = 0.0
    try:
        gate = float(threshold)
    except (TypeError, ValueError, OverflowError):
        gate = DEFAULT_COVERAGE_THRESHOLD
    below = ratio < gate
    parse_ok = bool(cov.get("parse_ok", True))
    unresolved = cov.get("unresolved_high_risk") or ()
    unverified = cov.get("unverified_tests") or ()
    needs = below or not parse_ok or bool(unresolved) or bool(unverified)
    if not needs:
        return {
            "allowed": False, "targeted": False, "selected": [],
            "selected_tests": [], "truncated": False,
            "needed": False, "below_gate": False, "reason":
            "coverage_above_gate", "coverage_ratio": ratio,
            "threshold": gate,
        }
    selection = select_targeted_completion_tests(
        tests, cov, high_risk=high_risk,
        completion_passes_used=completion_passes_used,
        max_completion_passes=max_completion_passes,
        max_tests=max_tests)
    result = dict(selection)
    result["needed"] = bool(selection.get("allowed"))
    result["below_gate"] = below
    result["coverage_ratio"] = ratio
    result["threshold"] = gate
    return result


def audit_metadata_fields(coverage: object) -> dict:
    """Additive metadata fields a parent audit pipeline may merge."""
    cov = coverage if isinstance(coverage, dict) else {}
    status = str(cov.get("audit_status") or "inconclusive")
    return {
        "audit_assertion_coverage_ratio": float(
            cov.get("assertion_coverage_ratio") or 0.0),
        "audit_assertion_sites_verified": int(
            cov.get("assertions_checked") or 0),
        "audit_assertion_sites_expected": int(
            cov.get("assertions_expected") or 0),
        "audit_assertion_status": status,
        "audit_unverified_tests": list(cov.get("unverified_tests") or ()),
        "audit_unmatched_assertion_reports": list(
            cov.get("unmatched_reports") or ()),
        "audit_site_coverage": {
            "per_test_ratio": dict(cov.get("per_test_ratio") or {}),
            "unverified_tests": list(cov.get("unverified_tests") or ()),
            "unresolved_high_risk": list(
                cov.get("unresolved_high_risk") or ()),
            "threshold": float(cov.get("threshold",
                                       DEFAULT_COVERAGE_THRESHOLD)),
            "parse_ok": bool(cov.get("parse_ok", True)),
        },
    }
