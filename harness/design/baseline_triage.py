"""Sanitized deterministic triage for baseline-failing invariant tests.

The triage layer classifies baseline failures using only test-local material
(generated test source, the test's own traceback frame line, failure kind) and
explicit public evidence (contract/invariant/spec quotes already recorded by a
public finding).  Target implementation source, observed return values, and
assertion actuals are never read into the sanitized report.

Routing:
* ``structural_local``: test-local syntax/collection/parametrize/guard/helper
  crash that can be repaired from test-local information.
* ``public_lens``: an existing explicit public finding with a quote for this
  test identifies the defect.
* ``no_public_evidence``: assertion/exception mismatch without a public quote;
  report only, never rewrite expected values from observed results.
* ``retry_later``: timeouts or flaky baseline runs.

The repair-candidate helper returns a sanitized envelope and enforces one
repair round plus one re-evaluation; patches that change assertions/expected
values require explicit public evidence, and observed-result fitting is denied.
"""
from __future__ import annotations

import ast
import json
import re

SCHEMA_VERSION = 1
ROUTES = ("structural_local", "public_lens", "no_public_evidence", "retry_later")
MAX_CLASSIFIED = 64
MAX_INPUT_ENTRIES = 1000
MAX_TAIL_CHARS = 12000
MAX_FRAME_SCAN = 160
MAX_EXCERPT_CHARS = 180
MAX_QUOTE_CHARS = 280
MAX_ERROR_CLASS = 80
MAX_NAME_CHARS = 200
MAX_REPAIR_ROUNDS = 1
MAX_REEVALUATIONS = 1

STRUCTURAL_PATCH_KINDS = frozenset({
    "parametrize_schema", "syntax", "local_helper", "local_constructor",
    "guard_fix", "import_fix",
})
NON_STRUCTURAL_PATCH_KINDS = frozenset({
    "expected_value", "assertion_change", "remove_assertion",
    "add_assertion", "coverage_add",
})
FORBIDDEN_PATCH_KINDS = frozenset({
    "observed_result", "fit_actual", "match_output", "implementation_actual",
    "observed_actual", "match_observed",
})
_FORBIDDEN_PATCH_SOURCES = frozenset({
    "observed", "implementation", "actual", "mutation", "baseline_output",
})

_FRAME_INLINE = re.compile(
    r"^\s*((?:[A-Za-z]:)?[^:\n]+?\.py):(\d+):(?:\s+in\s+([A-Za-z0-9_<>.]+))?")
_FRAME_FILE = re.compile(r'^\s*File "([^"]+\.py)", line (\d+)')
_ERROR_TOKEN = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\b")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]*$")
_TRUTHY_FALSE = frozenset({"", "0", "false", "no", "off"})
_BAD_EVIDENCE_STATUS = frozenset({
    "rejected", "ungrounded", "uncertain", "invalid", "not_applicable",
    "stale",
})
_QUOTE_KEYS = (
    "public_quote", "spec_quote", "quote", "source_quote",
    "contradiction_quote", "clause_quote", "public_contradiction",
    "spec_excerpt", "public_text", "clause_text", "public_evidence",
)
_EVIDENCE_LIST_KEYS = (
    "findings", "public_findings", "audit_findings", "deterministic_findings",
    "contradictions", "public_evidence", "evidence", "issues", "preflight",
    "blocking", "warnings",
)
_MAPPING_KEYS = ("quotes", "public_quotes", "evidence_by_test")


def _collapse(value: object, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if limit > 0 and len(text) > limit:
        return text[: max(0, limit - 3)].rstrip() + "..."
    return text


def _clean_name(value: object) -> str:
    return _collapse(value, MAX_NAME_CHARS)


def _identifier(value: object, limit: int = MAX_ERROR_CLASS) -> str:
    text = str(value or "").strip()
    if text and _IDENTIFIER.match(text):
        return text[:limit]
    return ""


def _int_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() not in _TRUTHY_FALSE


def _test_code_map(tests: object) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(tests, (list, tuple)):
        return out
    for item in tests:
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name") or item.get("test_name"))
        code = item.get("code")
        if name and isinstance(code, str) and name not in out:
            out[name] = code
    return out


def _code_line(code: str, lineno: object) -> tuple[int | None, str]:
    if not isinstance(code, str) or not code:
        return None, ""
    lines = code.splitlines()
    if not isinstance(lineno, int) or isinstance(lineno, bool):
        return None, ""
    if lineno < 1 or lineno > len(lines):
        return None, ""
    return lineno, _collapse(lines[lineno - 1], MAX_EXCERPT_CHARS)


def _parse_frames(tail: str) -> list[dict]:
    frames: list[dict] = []
    text = str(tail or "")[-MAX_TAIL_CHARS:]
    lines = text.splitlines()[-MAX_FRAME_SCAN:]
    for raw in lines:
        m = _FRAME_FILE.match(raw)
        if not m:
            m = _FRAME_INLINE.match(raw)
        if not m:
            continue
        path = str(m.group(1) or "").replace("\\", "/").strip()
        try:
            lineno = int(m.group(2))
        except (TypeError, ValueError):
            continue
        func = ""
        if m.lastindex and m.lastindex >= 3:
            func = str(m.group(3) or "")
        if lineno > 0:
            frames.append({"path": path, "line": lineno, "func": func})
    return frames


def _is_test_local_frame(frame: dict, entry_path: str = "") -> bool:
    path = str(frame.get("path") or "").replace("\\", "/")
    base = path.rsplit("/", 1)[-1]
    if entry_path:
        ep = str(entry_path).replace("\\", "/").rsplit("/", 1)[-1]
        if ep and base == ep:
            return True
    if base.startswith("test_") and base.endswith(".py"):
        return True
    return "/tests/" in path or "/test/" in path or path.startswith("tests/")


def _local_frame_info(frames: list[dict], entry_path: str = "") -> dict:
    """Return test-local frame facts without exposing target frame text."""
    if not frames:
        return {"any_local": False, "deepest_local": False, "line": None}
    local = [f for f in frames if _is_test_local_frame(f, entry_path)]
    if not local:
        return {"any_local": False, "deepest_local": False, "line": None}
    deepest_local = _is_test_local_frame(frames[-1], entry_path)
    helper = [f for f in local if f.get("func")
              and not str(f.get("func")).startswith("test_")]
    line = (helper[-1] if helper else local[-1]).get("line")
    return {
        "any_local": True,
        "deepest_local": deepest_local,
        "line": line,
    }


def _extract_error_class(tail: str) -> str:
    text = str(tail or "")[-MAX_TAIL_CHARS:]
    lines = text.splitlines()[-MAX_FRAME_SCAN:]
    candidates: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("E"):
            rest = stripped[1:].strip()
            m = _ERROR_TOKEN.match(rest)
            if m:
                token = m.group(1)
                if token.lower() == "assert":
                    candidates.append("AssertionError")
                elif token.lower() not in {"where", "and", "or", "in", "for"}:
                    candidates.append(token)
            continue
        m = _ERROR_TOKEN.match(stripped)
        if m and re.search(
                r"(?:Error|Exception|Warning|Failed|Exit|Interrupt)$",
                m.group(1)):
            candidates.append(m.group(1))
    if not candidates:
        if re.search(r"(?m)^E\s+assert\b|\bAssertionError\b", text):
            return "AssertionError"
        return ""
    token = re.sub(r"[^A-Za-z0-9_.]", "", candidates[-1])
    return token[:MAX_ERROR_CLASS]


def _failure_kind(entry: dict) -> str:
    kind = str(entry.get("baseline_failure_kind") or "").strip().lower()
    if entry.get("guards"):
        return "guard"
    if entry.get("flaky"):
        return "flaky"
    baseline = entry.get("baseline")
    if not isinstance(baseline, dict):
        return kind or "other"
    if baseline.get("ok"):
        return ""
    if kind in ("timeout", "flaky", "guard"):
        return kind
    tail = str(baseline.get("tail") or "")
    lower = tail.lower()
    if baseline.get("rc") is None and (
            "timeout" in lower or "timed out" in lower):
        return "timeout"
    if "error collecting" in lower or "errors during collection" in lower:
        return "collection"
    if "syntaxerror" in lower or "indentationerror" in lower:
        return "syntax"
    if ("modulenotfounderror" in lower or "importerror" in lower
            or "cannot import name" in lower):
        return "import"
    if ("assertionerror" in lower or "e   assert" in lower
            or "\nassert " in lower or "did not raise" in lower):
        return "assertion"
    if "parametrize" in lower and any(
            marker in lower for marker in (
                "error", "invalid", "duplicate", "argname", "ids")):
        return "collection"
    if "traceback" in tail or "error" in lower or "exception" in lower:
        return "exception"
    return kind or "other"


def _syntax_error_line(code: str) -> int | None:
    if not isinstance(code, str) or not code.strip():
        return None
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, TypeError) as exc:
        lineno = getattr(exc, "lineno", None)
        return lineno if isinstance(lineno, int) and lineno > 0 else None
    except (MemoryError, RecursionError):
        return None
    return None


def _guard_line(entry: dict) -> int | None:
    guards = entry.get("guards")
    if not isinstance(guards, (list, tuple)):
        return None
    for item in guards:
        if not isinstance(item, str):
            continue
        m = re.search(r"(?:line|lineno)\s*[:=]?\s*(\d+)", item, re.I)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    return None


def _record_names(item: dict) -> list[str]:
    raw = item.get("test_names")
    if raw is None:
        raw = item.get("tests")
    if raw is None:
        raw = item.get("test_name")
    if raw is None:
        raw = item.get("test")
    names: list[str] = []
    if isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, (list, tuple, set)):
        values = list(raw)
    else:
        values = []
    for value in values:
        if isinstance(value, dict):
            name = _clean_name(value.get("name") or value.get("test_name"))
        else:
            name = _clean_name(value)
        if name:
            names.append(name)
    return names


def _extract_quote(item: dict) -> str:
    for key in _QUOTE_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return _collapse(value, MAX_QUOTE_CHARS)
    evidence = item.get("evidence")
    if isinstance(evidence, str) and evidence.strip():
        return _collapse(evidence, MAX_QUOTE_CHARS)
    if isinstance(evidence, dict):
        for key in _QUOTE_KEYS + ("evidence", "text"):
            value = evidence.get(key)
            if isinstance(value, str) and value.strip():
                return _collapse(value, MAX_QUOTE_CHARS)
    return ""


def _evidence_rejected(item: dict) -> bool:
    if item.get("grounded") is False or item.get("verified") is False:
        return True
    if item.get("ungrounded") is True:
        return True
    status = str(item.get("status") or "").strip().lower()
    return status in _BAD_EVIDENCE_STATUS


def _record_kind(item: dict) -> str:
    for key in ("rule", "lens", "kind", "code", "finding_type"):
        value = _identifier(item.get(key))
        if value:
            return value
    return "public_evidence"


def _collect_evidence_records(source: object, depth: int = 0) -> list[dict]:
    if depth > 4 or source is None:
        return []
    records: list[dict] = []
    if isinstance(source, (list, tuple)):
        for item in list(source)[:256]:
            if isinstance(item, dict):
                records.extend(_collect_evidence_records(item, depth + 1))
        return records
    if not isinstance(source, dict):
        return records
    if _record_names(source) and not _evidence_rejected(source):
        quote = _extract_quote(source)
        if quote:
            records.append({
                "test_names": _record_names(source),
                "quote": quote,
                "kind": _record_kind(source),
            })
    for key in _EVIDENCE_LIST_KEYS:
        value = source.get(key)
        if isinstance(value, (list, tuple, dict)):
            records.extend(_collect_evidence_records(value, depth + 1))
    for key in _MAPPING_KEYS:
        mapping = source.get(key)
        if not isinstance(mapping, dict):
            continue
        for test_name, value in list(mapping.items())[:256]:
            name = _clean_name(test_name)
            if not name:
                continue
            if isinstance(value, str) and value.strip():
                records.append({
                    "test_names": [name],
                    "quote": _collapse(value, MAX_QUOTE_CHARS),
                    "kind": "public_evidence",
                })
            elif isinstance(value, dict) and not _evidence_rejected(value):
                quote = _extract_quote(value)
                if quote:
                    records.append({
                        "test_names": [name],
                        "quote": quote,
                        "kind": _record_kind(value),
                    })
            elif isinstance(value, (list, tuple)):
                for item in list(value)[:16]:
                    if not isinstance(item, dict) or _evidence_rejected(item):
                        continue
                    quote = _extract_quote(item)
                    if quote:
                        records.append({
                            "test_names": [name],
                            "quote": quote,
                            "kind": _record_kind(item),
                        })
    return records


def _public_evidence_index(*sources: object) -> dict[str, list[dict]]:
    index: dict[str, list[dict]] = {}
    seen: set[tuple] = set()
    for source in sources:
        for record in _collect_evidence_records(source):
            quote = record.get("quote") or ""
            kind = record.get("kind") or ""
            if not quote:
                continue
            for name in record.get("test_names") or []:
                key = (name, quote, kind)
                if key in seen:
                    continue
                seen.add(key)
                index.setdefault(name, []).append({
                    "quote": quote, "kind": kind})
    for name in list(index):
        index[name].sort(key=lambda r: (r.get("quote") or "",
                                        r.get("kind") or ""))
    return index


def _prior_round(audit_meta: object) -> int:
    if not isinstance(audit_meta, dict):
        return 0
    raw = audit_meta.get("baseline_triage_round")
    if raw is None:
        raw = audit_meta.get("repair_round")
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return max(0, min(MAX_REPAIR_ROUNDS, raw))
    try:
        return max(0, min(MAX_REPAIR_ROUNDS, int(str(raw))))
    except (TypeError, ValueError):
        return 0


def _default_error_class(kind: str, extracted: str) -> str:
    if extracted:
        return extracted
    defaults = {
        "guard": "GuardError",
        "timeout": "TimeoutError",
        "flaky": "FlakyTest",
        "collection": "CollectionError",
        "syntax": "SyntaxError",
        "import": "ImportError",
        "assertion": "AssertionError",
    }
    return defaults.get(kind, "")


def _classify_entry(entry: dict, code_map: dict[str, str],
                    evidence_index: dict[str, list[dict]],
                    prior_round: int) -> dict:
    name = _clean_name(entry.get("name") or entry.get("test_name")
                       or entry_name_fallback(entry))
    kind = _failure_kind(entry)
    baseline = entry.get("baseline") if isinstance(entry.get("baseline"),
                                                   dict) else {}
    tail = str(baseline.get("tail") or "")
    code = code_map.get(name, "")
    guards = entry.get("guards")
    syntax_line = _syntax_error_line(code)
    if syntax_line and kind not in ("guard", "flaky", "timeout"):
        kind = "syntax"
    frames = _parse_frames(tail)
    local = _local_frame_info(frames, str(entry.get("path") or ""))
    explicit_class = _identifier(
        baseline.get("error_class") or baseline.get("exception")
        or entry.get("error_class"))
    error_class = _default_error_class(
        kind, explicit_class or _extract_error_class(tail))
    if kind == "guard" and not error_class:
        error_class = "GuardError"

    local_line: int | None = None
    local_excerpt = ""
    if syntax_line:
        local_line, local_excerpt = _code_line(code, syntax_line)
    if local_line is None:
        guard_ln = _guard_line(entry)
        if guard_ln is not None:
            local_line, local_excerpt = _code_line(code, guard_ln)
    if local_line is None:
        explicit_line = baseline.get("local_line")
        if explicit_line is None:
            explicit_line = baseline.get("line")
        if explicit_line is None:
            explicit_line = entry.get("local_line")
        if explicit_line is not None:
            local_line, local_excerpt = _code_line(code, explicit_line)
    if local_line is None and local.get("any_local"):
        local_line, local_excerpt = _code_line(code, local.get("line"))

    evidence = evidence_index.get(name) or []
    quote = evidence[0]["quote"] if evidence else ""
    evidence_kind = evidence[0]["kind"] if evidence else ""

    structural_local = (
        kind in ("guard", "syntax", "collection", "import")
        or (kind == "exception" and bool(local.get("deepest_local")))
    )
    if kind in ("flaky", "timeout"):
        route = "retry_later"
        reason = "flaky_or_timeout"
    elif structural_local:
        route = "structural_local"
        reason = "test_local_structural_error"
    elif quote:
        route = "public_lens"
        reason = "explicit_public_contradiction"
    else:
        route = "no_public_evidence"
        reason = "assertion_or_exception_mismatch_without_public_evidence"

    repairable = (
        prior_round < MAX_REPAIR_ROUNDS
        and route in ("structural_local", "public_lens")
        and (route != "public_lens" or bool(quote))
    )
    return {
        "test": name,
        "failure_kind": kind,
        "route": route,
        "error_class": error_class,
        "local_line": local_line,
        "local_excerpt": local_excerpt,
        "public_quote": quote if route == "public_lens" else "",
        "public_evidence_kind": evidence_kind if route == "public_lens" else "",
        "reason": reason,
        "repairable": bool(repairable),
    }


def entry_name_fallback(entry: dict) -> str:
    """Best-effort test name when only an id/path-like key is present."""
    raw = entry.get("test") or entry.get("id") or entry.get("path")
    if isinstance(raw, str):
        return raw.rsplit("/", 1)[-1]
    return "test"


def _empty_result(prior_round: int, total: int = 0) -> dict:
    provenance = {
        "source": "baseline_triage",
        "schema_version": SCHEMA_VERSION,
        "round_index": prior_round,
        "max_repair_rounds": MAX_REPAIR_ROUNDS,
        "max_reevaluations": MAX_REEVALUATIONS,
        "repair_rounds_used": 0,
        "reevaluations_used": 0,
        "repair_allowed": prior_round < MAX_REPAIR_ROUNDS,
        "observed_actuals_used": False,
        "implementation_source_used": False,
        "public_evidence_only": True,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "enabled": True,
        "total_entries": total,
        "failing_tests": 0,
        "classified": 0,
        "truncated": False,
        "route_counts": {route: 0 for route in ROUTES},
        "entries": [],
        "provenance": provenance,
    }


def triage_baseline_failures(tests, test_entries, *, contract=None,
                             invariants=None, audit_meta=None, spec=None
                             ) -> dict:
    """Classify baseline-failing tests into sanitized triage routes.

    ``tests`` is the generated-test list (for test-local source excerpts) and
    ``test_entries`` is the execution result ``tests`` list.  The return value
    is bounded, deterministic, JSON-safe, and never includes implementation
    source, traceback text, or observed/assertion actual values.
    """
    prior_round = _prior_round(audit_meta)
    entries = test_entries if isinstance(test_entries, (list, tuple)) else []
    entries = list(entries)[:MAX_INPUT_ENTRIES]
    if not entries:
        return _empty_result(prior_round)
    code_map = _test_code_map(tests)
    evidence_index = _public_evidence_index(
        audit_meta, spec, contract, invariants)
    classified: list[dict] = []
    total_failing = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if not _failure_kind(entry):
            continue
        total_failing += 1
        classified.append(_classify_entry(
            entry, code_map, evidence_index, prior_round))
    classified.sort(key=lambda item: (
        item.get("test") or "", item.get("failure_kind") or "",
        item.get("route") or "", item.get("local_line") or 0))
    route_counts = {route: 0 for route in ROUTES}
    for item in classified:
        route = item.get("route")
        if route in route_counts:
            route_counts[route] += 1
    truncated = len(classified) > MAX_CLASSIFIED
    result = _empty_result(prior_round, total=len(entries))
    result["failing_tests"] = total_failing
    result["classified"] = min(len(classified), MAX_CLASSIFIED)
    result["truncated"] = bool(truncated)
    result["route_counts"] = route_counts
    result["entries"] = classified[:MAX_CLASSIFIED]
    return result


def _find_entry(triage: object, test_name: object) -> dict:
    if not isinstance(triage, dict):
        return {}
    name = _clean_name(test_name)
    entries = triage.get("entries")
    if not isinstance(entries, (list, tuple)):
        # Allow passing a single triage entry directly.
        entries = [triage]
    for entry in entries:
        if isinstance(entry, dict) and _clean_name(
                entry.get("test") or entry.get("name")) == name:
            return entry
    return {}


def _explicit_quote(public_quote: object, public_evidence: object,
                    test_name: str) -> str:
    if isinstance(public_quote, str) and public_quote.strip():
        return _collapse(public_quote, MAX_QUOTE_CHARS)
    if isinstance(public_evidence, str) and public_evidence.strip():
        return _collapse(public_evidence, MAX_QUOTE_CHARS)
    if isinstance(public_evidence, dict):
        if _evidence_rejected(public_evidence):
            return ""
        names = _record_names(public_evidence)
        if names and _clean_name(test_name) not in names:
            return ""
        return _extract_quote(public_evidence)
    if isinstance(public_evidence, (list, tuple)):
        for item in list(public_evidence)[:16]:
            quote = _explicit_quote("", item, test_name)
            if quote:
                return quote
    return ""


def _sanitize_patch_kind(value: object) -> tuple[str, bool]:
    raw = str(value or "").strip().lower()
    if not raw:
        return "", False
    if raw in FORBIDDEN_PATCH_KINDS:
        return raw[:80], True
    if raw in STRUCTURAL_PATCH_KINDS or raw in NON_STRUCTURAL_PATCH_KINDS:
        return raw, False
    return "other", False


def repair_candidate(triage, test_name, *, patch=None, patch_kind=None,
                     public_quote=None, public_evidence=None,
                     round_index=None) -> dict:
    """Return the allowed sanitized repair envelope for one triaged test.

    Only whitelisted sanitized fields are returned.  A patch changing
    assertions/expected values requires explicit public evidence; any patch
    derived from observed results is refused.  Only one repair round and one
    re-evaluation are authorized.
    """
    entry = _find_entry(triage, test_name)
    name = _clean_name(entry.get("test") or test_name)
    patch_data = patch if isinstance(patch, dict) else {}
    raw_kind = patch_kind
    if raw_kind is None and patch_data:
        raw_kind = patch_data.get("kind") or patch_data.get("patch_kind")
    kind, forbidden_kind = _sanitize_patch_kind(raw_kind)
    forbidden_source = any(
        str(patch_data.get(key) or "").strip().lower()
        in _FORBIDDEN_PATCH_SOURCES
        for key in ("source", "origin", "derived_from")
    ) or patch_data.get("from_observed") is True
    forbidden = forbidden_kind or forbidden_source

    quote = _explicit_quote(public_quote, public_evidence, name)
    if not quote:
        quote = _collapse(entry.get("public_quote"), MAX_QUOTE_CHARS)
    route = str(entry.get("route") or "")
    if round_index is None:
        provenance = triage.get("provenance") if isinstance(triage, dict) \
            else {}
        raw_round = (provenance or {}).get("round_index", 0) \
            if isinstance(provenance, dict) else 0
    else:
        raw_round = round_index
    try:
        current_round = max(0, min(
            MAX_REPAIR_ROUNDS, int(raw_round)))
    except (TypeError, ValueError):
        current_round = 0
    round_available = current_round < MAX_REPAIR_ROUNDS

    structural_patch = kind in STRUCTURAL_PATCH_KINDS
    requires_public_evidence = True
    if route == "structural_local" and (not kind or structural_patch):
        requires_public_evidence = False
    has_quote = bool(quote)
    allowed = bool(
        round_available and not forbidden
        and (route == "structural_local"
             or (route == "public_lens" and has_quote))
    )
    patch_authorized = bool(
        allowed and (not requires_public_evidence or has_quote)
    )
    missing_evidence = bool(requires_public_evidence and not has_quote)
    one_round = {
        "round_index": current_round,
        "max_repair_rounds": MAX_REPAIR_ROUNDS,
        "max_reevaluations": MAX_REEVALUATIONS,
        "rounds_remaining": max(0, MAX_REPAIR_ROUNDS - current_round),
        "repair_allowed": round_available,
        "reevaluation_allowed": round_available,
        "exhausted": not round_available,
    }
    provenance = {
        "source": "baseline_triage",
        "schema_version": SCHEMA_VERSION,
        "one_round": True,
        "observed_actuals_used": False,
        "implementation_source_used": False,
        "forbidden_patch": bool(forbidden),
        **one_round,
    }
    return {
        "test": name,
        "failure_kind": str(entry.get("failure_kind") or ""),
        "route": route,
        "error_class": str(entry.get("error_class") or ""),
        "local_line": entry.get("local_line"),
        "local_excerpt": str(entry.get("local_excerpt") or ""),
        "public_quote": quote,
        "patch_kind": kind,
        "allowed": allowed,
        "patch_authorized": patch_authorized,
        "requires_public_evidence": requires_public_evidence,
        "missing_evidence": missing_evidence,
        "one_round": one_round,
        "provenance": provenance,
    }


safe_repair_candidate = repair_candidate
build_repair_candidate = repair_candidate
baseline_repair_candidate = repair_candidate


def sanitized_json(result: object) -> str:
    """Canonical JSON dump helper for downstream report/provenance use."""
    return json.dumps(result, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
