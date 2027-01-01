"""Held-out design-mode benchmark with end-to-end invariant verification.

This benchmark exercises the planning agent's contract+invariant co-design on
held-out design tasks, then turns the *planner-created invariants* into
executable tests and runs those tests against a held-out implementation and
held-out mutants.  It therefore checks that created invariants:

1. are paired with a complete, accurate public API contract;
2. cover the held-out behavioral clauses;
3. actually hold on the implementation (baseline pass);
4. are non-vacuous (catch held-out mutants via the mutation matrix);
5. can be recovered after clarification / contract-spec stops through the
   standard answered-question lookup path;
6. do not leak held-out gold source/tests/mutants into planner or test prompts.

Usage (CPU, no model):
  python buildchain/design_heldout_bench.py --discover
  python buildchain/design_heldout_bench.py --selftest
  python buildchain/design_heldout_bench.py --dry-run

Live run against an existing local OpenAI-compatible server port (via gpuq):
  python buildchain/design_heldout_bench.py --run --port 8090 \
      --model local-model --answers-dir answers/
"""
from __future__ import annotations

import argparse
import ast
import copy
import fnmatch
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
TOOLS = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design  # noqa: E402
import design_contract as dc  # noqa: E402
import design_heldout_cases as hc  # noqa: E402
import invariant_tests as it  # noqa: E402
from harness.design import baseline_triage as baseline_triage_mod  # noqa: E402
from harness.design import contract_eval as ce  # noqa: E402
from harness.design import semantic_lookup as sem  # noqa: E402
from harness.design import test_audit as test_audit_mod  # noqa: E402
from harness.invariant.support import contract_card as contract_card_mod  # noqa: E402
from harness.invariant.support import execution_quality as _execution_quality  # noqa: E402
from harness.invariant.support import contract_conformance as conformance_mod  # noqa: E402
from harness.invariant.support import gate_policy as gate_policy_mod  # noqa: E402
from harness.invariant.support import invariant_contract as ic_mod  # noqa: E402
from harness.invariant.support import public_validator as pv_mod  # noqa: E402
from harness.invariant.support import static_recovery as static_recovery_mod  # noqa: E402
from harness.invariant.support import test_sizing as sizing_mod  # noqa: E402

INVARIANT_FEATURE_ALIASES = {
    "fix1": "prompt",
    "fix2": "card",
    "fix3": "conformance",
    "fix4": "obligations",
    "fix5": "sizing",
    "contract_card": "card",
    "contract-card": "card",
    "test_sizing": "sizing",
    "test-sizing": "sizing",
    "obligation_card": "obligations",
    "obligation-card": "obligations",
}
INVARIANT_FEATURE_NAMES = (
    "prompt", "card", "obligations", "conformance", "sizing",
)


def invariant_features(raw: object = None) -> dict[str, bool]:
    """Resolve blind invariant-generator feature flags for A/B experiments.

    Unset/empty defaults to all features on.  ``none``/``baseline``/``off``
    disables all; ``all`` enables all; otherwise a comma/space-separated token
    list enables only the listed feature names (``fix1``..``fix5`` aliases are
    accepted). Existing CLI/env/result schemas are unchanged; the resolved
    feature map is recorded in each case report.
    """
    value = os.environ.get("DESIGN_HELDOUT_INVARIANT_FEATURES") if raw is None \
        else raw
    if value is None or not str(value).strip():
        return {name: True for name in INVARIANT_FEATURE_NAMES}
    tokens = [t.strip().lower() for t in re.split(r"[,\s]+", str(value))
              if t.strip()]
    if tokens and tokens[0] in ("none", "baseline", "off", "0"):
        return {name: False for name in INVARIANT_FEATURE_NAMES}
    if tokens and tokens[0] in ("all", "on", "1"):
        return {name: True for name in INVARIANT_FEATURE_NAMES}
    enabled: dict[str, bool] = {name: False for name in INVARIANT_FEATURE_NAMES}
    for token in tokens:
        token = INVARIANT_FEATURE_ALIASES.get(token, token)
        if token in enabled:
            enabled[token] = True
    return enabled

def evaluate_exhausted_recovery(raw: object = None) -> bool:
    """Whether exhausted static recovery artifacts may be evaluated diagnostically."""
    value = os.environ.get("DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY") \
        if raw is None else raw
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def invariant_recovery_mode(raw: object = None) -> str:
    """Resolve blind static recovery mode (``none`` or ``static``)."""
    value = os.environ.get("DESIGN_HELDOUT_INVARIANT_RECOVERY") if raw is None \
        else raw
    if value is None or not str(value).strip():
        return "none"
    token = str(value).strip().lower()
    if token in ("none", "off", "0", "false", "no"):
        return "none"
    if token in ("static", "on", "1", "true", "yes"):
        return "static"
    raise ValueError(
        f"unknown invariant recovery mode {value!r}; use none or static")


DEFAULT_MIN_MUTATION_SCORE = float(
    os.environ.get("DESIGN_HELDOUT_MIN_MUTATION_SCORE", "0.5"))
DEFAULT_MIN_VALID_MUTANTS = int(
    os.environ.get("DESIGN_HELDOUT_MIN_VALID_MUTANTS", "3"))
DEFAULT_EVALUATION_MODE = os.environ.get(
    "DESIGN_HELDOUT_EVALUATION_MODE", "blind").strip().lower()
DEFAULT_MAX_PARALLEL_STREAMS = 7
DEFAULT_STREAM_TOKEN_RESERVE = 16384


def resolve_parallel_streams(requested: int, *, server_np: int | None,
                             ctx: int | None = None,
                             unified_kv: bool | None = None,
                             reserve_tokens: int | None = None,
                             max_safe: int | None = None) -> dict:
    """Clamp concurrent request streams to safe server/VRAM/context limits.

    The default 7-stream ceiling is the validated safe concurrency band for the
    16 GB card with MTP enabled; ``BENCH_MAX_STREAMS`` can override it explicitly.
    Each concurrent stream is also assumed to need ``reserve_tokens`` of KV
    context, so the unified KV pool cannot be oversubscribed by batching.
    """
    try:
        requested = max(1, int(requested))
    except (TypeError, ValueError):
        requested = 1
    try:
        np = max(1, int(server_np or 1))
    except (TypeError, ValueError):
        np = 1
    if max_safe is None:
        try:
            max_safe = int(os.environ.get(
                "BENCH_MAX_STREAMS", DEFAULT_MAX_PARALLEL_STREAMS))
        except (TypeError, ValueError):
            max_safe = DEFAULT_MAX_PARALLEL_STREAMS
    max_safe = max(1, int(max_safe))
    if unified_kv is None:
        unified_kv = os.environ.get("HARNESS_KV_UNIFIED", "1") != "0"
    out = {
        "requested": requested,
        "server_np": np,
        "max_safe": max_safe,
        "unified_kv": bool(unified_kv),
    }
    limits = [requested, np, max_safe]
    if ctx is not None:
        if reserve_tokens is None:
            try:
                reserve_tokens = int(os.environ.get(
                    "BENCH_STREAM_TOKEN_RESERVE",
                    DEFAULT_STREAM_TOKEN_RESERVE))
            except (TypeError, ValueError):
                reserve_tokens = DEFAULT_STREAM_TOKEN_RESERVE
        reserve_tokens = max(1, int(reserve_tokens))
        context_cap = max(1, int(ctx) // reserve_tokens)
        out["ctx"] = int(ctx)
        out["stream_token_reserve"] = reserve_tokens
        out["context_cap"] = context_cap
        limits.append(context_cap)
    effective = max(1, min(limits))
    out["effective"] = effective
    out["capped"] = effective < requested
    return out


def _evaluation_mode(value: object) -> str:
    mode = str(value or DEFAULT_EVALUATION_MODE).strip().lower()
    if mode not in ("blind", "test_aware"):
        raise ValueError(
            f"unknown evaluation mode {mode!r}; use blind or test_aware")
    return mode


def discover_cases() -> list[dict]:
    return hc.discover_cases()


def _visible_test_names(case: dict) -> list[str]:
    names: list[str] = []
    for vt in case.get("visible_tests") or []:
        try:
            tree = ast.parse(vt.get("code") or "")
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and node.name.startswith("test_"):
                names.append(node.name)
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and sub.name.startswith("test_"):
                        names.append(f"{node.name}.{sub.name}")
    return names


# ---------------------------------------------------------------------------
# reference design (used by CPU selftest and to sanity-check gate fixtures)
# ---------------------------------------------------------------------------

def reference_requirements(case: dict) -> list[dict]:
    reqs = []
    for i, line in enumerate(case.get("spec") or []):
        reqs.append({"id": f"R{i + 1}", "text": str(line)[:240],
                     "source": f"spec:{i}",
                     "oracle": "relation" if i % 2 == 0 else "contract"})
    return reqs


def reference_contract(case: dict) -> dict:
    contract = dc.normalize_contract(copy.deepcopy(case["gold_contract"]))
    reqs = reference_requirements(case)
    req_ids = [r["id"] for r in reqs]
    exports = contract.get("exports") or []
    if req_ids and exports:
        for i, exp in enumerate(exports):
            exp["contract_refs"] = [req_ids[i % len(req_ids)]]
        for rid in req_ids:
            if not any(rid in (e.get("contract_refs") or []) for e in exports):
                exports[0]["contract_refs"].append(rid)
    return contract


def reference_invariants(case: dict) -> list[dict]:
    out = []
    for inv in case.get("reference_invariants") or []:
        item = copy.deepcopy(inv) if isinstance(inv, dict) else {
            "statement": str(inv), "contract_refs": [], "covers": []}
        item.setdefault("target", case.get("target") or "")
        item.setdefault("oracle", "relation")
        out.append(item)
    return out


def reference_tests(case: dict,
                    include_visible_tests: bool = True) -> list[dict]:
    contract = reference_contract(case)
    reqs = reference_requirements(case)
    vis = _visible_test_names(case) if include_visible_tests else []
    exports = contract.get("exports") or []
    if not reqs or not exports:
        return []
    n = max(len(exports), len(reqs))
    tests: list[dict] = []
    for idx in range(n):
        req = reqs[idx % len(reqs)]
        exp = exports[idx % len(exports)]
        kind = "white" if idx % 2 == 0 else "black"
        tid = f"{'W' if kind == 'white' else 'B'}{idx + 1}"
        tests.append({
            "id": tid,
            "kind": kind,
            "requirement": req["id"],
            "target": f"{exp.get('module')}:{exp.get('symbol')}",
            "oracle": "contract",
            "assertion": f"Contract behavior for {exp.get('symbol')}: {req['text']}",
            "covers": list(vis) if kind == "black" else [],
        })
    if not any(t["kind"] == "white" for t in tests):
        tests.append({"id": "W1", "kind": "white",
                      "requirement": reqs[0]["id"],
                      "target": f"{exports[0].get('module')}:{exports[0].get('symbol')}",
                      "oracle": "contract", "assertion": "white contract check",
                      "covers": []})
    if not any(t["kind"] == "black" for t in tests):
        tests.append({"id": "B1", "kind": "black",
                      "requirement": reqs[0]["id"],
                      "target": f"{exports[0].get('module')}:{exports[0].get('symbol')}",
                      "oracle": "contract", "assertion": "black contract check",
                      "covers": list(vis)})
    return tests


def reference_phases(case: dict, reqs: list[dict] | None = None,
                     tests: list[dict] | None = None) -> list[dict]:
    reqs = reqs if reqs is not None else reference_requirements(case)
    tests = tests if tests is not None else reference_tests(case)
    req_ids = [r["id"] for r in reqs]
    test_ids = [t["id"] for t in tests]
    files = list(case.get("required_files") or [])
    phases: list[dict] = []
    for p in range(1, 4):
        clauses = req_ids[p - 1::3] or [req_ids[(p - 1) % len(req_ids)]]
        tids = test_ids[p - 1::3] or [test_ids[(p - 1) % len(test_ids)]]
        phases.append({
            "id": p,
            "goal": f"implement and verify part {p}",
            "files": files,
            "clauses": clauses,
            "tests": tids,
            "depends_on": [p - 1] if p > 1 else [],
        })
    return phases


def reference_design(case: dict,
                     include_visible_tests: bool = True) -> dict:
    reqs = reference_requirements(case)
    tests = reference_tests(case, include_visible_tests)
    return {
        "requirements": reqs,
        "api_contract": reference_contract(case),
        "invariants": reference_invariants(case),
        "tests": tests,
        "phases": reference_phases(case, reqs, tests),
    }


# ---------------------------------------------------------------------------
# materialisation
# ---------------------------------------------------------------------------

def materialise_planner(case: dict, root: Path | str,
                        *, include_visible_tests: bool = True) -> Path:
    ws = Path(root)
    ws.mkdir(parents=True, exist_ok=True)
    if include_visible_tests:
        for vt in case.get("visible_tests") or []:
            rel = str(vt["rel"]).replace("\\", "/").lstrip("/")
            p = ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(vt["code"]), encoding="utf-8")
    return ws


def materialise_implementation(case: dict, root: Path | str,
                              files: dict[str, str] | None = None) -> Path:
    ws = Path(root)
    ws.mkdir(parents=True, exist_ok=True)
    src = files if files is not None else case.get("gold_files") or {}
    for rel, text in src.items():
        p = ws / str(rel).replace("\\", "/").lstrip("/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(text), encoding="utf-8")
    return ws


# ---------------------------------------------------------------------------
# grading
# ---------------------------------------------------------------------------

def _norm_exc_name(value: object) -> str:
    s = str(value or "").split(":", 1)[0].strip()
    return s.rsplit(".", 1)[-1].strip()


def _is_builtin_exception_export(entry: object) -> bool:
    """Built-in exceptions documented as extras are raises, not module API."""
    return ce.is_builtin_exception_export(entry)


def _json_value(value: object) -> object:
    try:
        return json.loads(json.dumps(value, sort_keys=True))
    except (TypeError, ValueError):
        return value


def _contract_text(contract: object) -> str:
    norm = dc.normalize_contract(contract)
    parts: list[str] = []
    for e in norm.get("exports") or []:
        if not isinstance(e, dict):
            continue
        for key in ("symbol", "signature", "returns"):
            parts.append(str(e.get(key) or ""))
        for k, v in (e.get("parameters") or {}).items():
            parts.append(str(k))
            parts.append(str(v))
        for key in ("behavior", "raises", "bases"):
            vals = e.get(key)
            if isinstance(vals, (list, tuple)):
                parts.extend(str(x) for x in vals)
            elif vals is not None:
                parts.append(str(vals))
        if "when" in e:
            parts.append(str(e.get("when") or ""))
        if "value" in e:
            parts.append(json.dumps(e.get("value"), default=str))
    return "\n".join(parts).lower()


def _obligation_contract_text(norm: dict, ob: dict) -> str:
    """Field-scoped contract text for one structured obligation.

    API-surface and constant obligations may inspect signatures/values, input
    validation may inspect parameter/raises metadata, while behavior/return
    obligations are checked against stated behavior/returns/when fields so a
    module or parameter name cannot satisfy a behavioral clause by accident.
    """
    domain = str(ob.get("domain") or "").strip().lower()
    parts: list[str] = []
    for exp in norm.get("exports") or []:
        if not isinstance(exp, dict):
            continue
        parts.append(str(exp.get("symbol") or ""))
        if domain in ("api_surface", "constant_value"):
            fields = ("signature", "value", "behavior", "returns", "when")
        elif domain == "invalid_input":
            fields = ("parameters", "raises", "behavior", "returns", "when")
        else:
            fields = ("behavior", "returns", "when")
        for key in fields:
            if key == "parameters":
                params = exp.get("parameters")
                if isinstance(params, dict):
                    parts.extend(f"{k} {v}" for k, v in params.items())
            elif key == "value":
                if "value" in exp:
                    parts.append(json.dumps(exp.get("value"), default=str))
            else:
                val = exp.get(key)
                if isinstance(val, (list, tuple)):
                    parts.extend(str(x) for x in val)
                elif val is not None:
                    parts.append(str(val))
    return "\n".join(parts).lower()


def _phrase_in_text(term: object, low: str) -> bool:
    t = str(term or "").strip().lower().replace("==", "=")
    if not t:
        return False
    # Match on token/phrase boundaries so short terms such as "int", "str",
    # "0" or "none" cannot satisfy unrelated words by substring accident.
    toks = t.split()
    body = r"\s+".join(re.escape(tok) for tok in toks)
    if re.match(r"[a-z0-9_]|[^\x00-\x7f]", t):
        body = r"(?<![a-z0-9_])" + body
    if re.search(r"[a-z0-9_]|[^\x00-\x7f]$", t):
        body = body + r"(?![a-z0-9_])"
    try:
        return re.search(body, low) is not None
    except re.error:
        return False


_SEMANTIC_LITERAL = r"(?:-?\d+(?:\.\d+)?|true|false|none|['\"][^'\"]*['\"])"


def _rubric_expand_text(text: object) -> str:
    """Benchmark-rubric token normalization.

    Semantic synonyms belong in the fixture clause/obligation alternatives;
    this function performs only generic textual normalization plus the
    general omitted-parameter default equivalence.
    """
    low = ce.normalize_semantic_text(text)
    if not low:
        return low
    extras: list[str] = []
    if re.search(r"\bdefaults?\b", low):
        extras.extend(["default", "defaults"])
    omitted_context = re.search(
        r"\b(?:omit|omits|omitted|omitting|missing|not supplied)\b",
        low) is not None
    if omitted_context and re.search(
            r"(?:\b(?:it is|equals?|defaults?\s+to|uses?|has value|is)\b|"
            r"equivalent to passing)"
            r"[^.]{0,80}(?:[a-z_][a-z0-9_]*\s*=\s*)?"
            + _SEMANTIC_LITERAL, low):
        extras.extend(["default", "defaults"])
    return low + (" " + " ".join(dict.fromkeys(extras)) if extras else "")


def match_clauses(clauses: list[dict], text: str) -> dict:
    low = _rubric_expand_text(text)
    rows = []
    for clause in clauses or []:
        missing = []
        for group in clause.get("all_of") or []:
            if not any(_phrase_in_text(a, low) for a in group):
                missing.append(list(group))
        rows.append({"id": clause.get("id"), "ok": not missing,
                     "missing": missing})
    n = len(rows)
    matched = sum(1 for r in rows if r["ok"])
    return {"ok": n > 0 and matched == n, "matched": matched,
            "total": n, "ratio": round(matched / n, 3) if n else 0.0,
            "clauses": rows}


def _obligation_results(obligations: list[dict], *, field: str,
                        text: str | object, contract: object | None) -> dict:
    rows: list[dict] = []
    for ob in obligations or []:
        if not isinstance(ob, dict):
            continue
        oid = ob.get("id")
        groups = ob.get(field) or []
        clause_text = text(ob) if callable(text) else text
        if groups:
            clause = match_clauses([{"id": oid, "all_of": groups}], clause_text)
            clause_ok = clause["ok"]
            missing = clause["clauses"][0]["missing"]
        else:
            clause_ok = True
            missing = []
        fact_res = ce.grade_obligation_facts(ob, contract) if contract is not None \
            else {"ok": True, "items": []}
        rows.append({
            "id": oid,
            "domain": ob.get("domain"),
            "clause_ok": clause_ok,
            "missing": missing,
            "facts_ok": bool(fact_res.get("ok")),
            "facts": fact_res.get("items") or [],
            "ok": bool(clause_ok and fact_res.get("ok")),
        })
    return {"ok": bool(rows) and all(r["ok"] for r in rows),
            "matched": sum(1 for r in rows if r["ok"]),
            "total": len(rows), "items": rows}


def _signature_key(sig: object) -> tuple | None:
    try:
        info = dc.signature_info(sig)
    except ValueError:
        return None
    return (tuple((p["name"], p["kind"], p.get("default"))
                  for p in info["params"]),
            info["has_varargs"], info["has_kwargs"])


def grade_contract(case: dict, contract: object) -> dict:
    norm = dc.normalize_contract(contract)
    expected = dc.normalize_contract(case.get("gold_contract"))
    actual_by = {(str(e.get("module") or ""), str(e.get("symbol") or "")): e
                 for e in norm.get("exports") or []}
    exp_by = {(str(e.get("module") or ""), str(e.get("symbol") or "")): e
              for e in expected.get("exports") or []}
    surface = ce.required_exports_match(
        norm, expected, "documented_builtin_exceptions")
    missing: list[str] = list(surface.get("missing") or [])
    items: list[dict] = []
    total_checks = 0
    passed_checks = 0
    for key, exp in exp_by.items():
        act = actual_by.get(key)
        label = f"{key[0]}:{key[1]}"
        if act is None:
            total_checks += 1
            continue
        checks: dict[str, bool] = {}
        checks["kind"] = _norm_exc_name(exp.get("kind")) == _norm_exc_name(
            act.get("kind")) if isinstance(exp.get("kind"), str) else True
        exp_sig = str(exp.get("signature") or "").strip()
        act_sig = act.get("signature")
        kind_act = str(act.get("kind") or "").split(":", 1)[0].strip().lower()
        if exp_sig:
            checks["signature"] = ce.signature_matches(act_sig, exp_sig)
        elif kind_act in ("function", "method", "class", "protocol", "property"):
            checks["signature"] = True
        else:
            checks["signature"] = not ce.non_callable_signature_problem(
                kind_act, act.get("symbol"), act_sig)
        exp_params = exp.get("parameters") or {}
        act_params = act.get("parameters") or {}
        if exp_params:
            checks["parameters"] = (
                set(act_params) == set(exp_params)
                and all(isinstance(v, str) and v.strip()
                        for v in act_params.values()))
        elif _norm_exc_name(exp.get("kind")) == "exception":
            # Exception constructors may legitimately document *args while the
            # reference contract leaves parameters empty.
            checks["parameters"] = True
        else:
            checks["parameters"] = not act_params
        checks["returns"] = (not str(exp.get("returns") or "").strip()
                             or bool(str(act.get("returns") or "").strip()))
        if exp.get("raises") is not None:
            checks["raises"] = ce.raises_match(exp.get("raises"),
                                               act.get("raises"))
        else:
            checks["raises"] = True
        if "value" in exp:
            checks["value"] = ce.constant_values_equal(
                act.get("value"), exp.get("value"), exp.get("value_kind"))
        else:
            checks["value"] = True
        if str(exp.get("when") or "").strip():
            checks["when"] = bool(str(act.get("when") or "").strip())
        else:
            checks["when"] = True
        if exp.get("bases") is not None:
            e_b = sorted({_norm_exc_name(b) for b in exp.get("bases") or []})
            a_b = sorted({_norm_exc_name(b) for b in act.get("bases") or []})
            checks["bases"] = e_b == a_b
        else:
            checks["bases"] = True
        checks["behavior"] = bool(act.get("behavior"))
        total_checks += len(checks)
        passed_checks += sum(1 for v in checks.values() if v)
        items.append({"export": label, "ok": all(checks.values()),
                      "checks": checks})
    extra = list(surface.get("extra") or [])
    testability_ok = ce.derived_testability_ok(norm, expected)
    clauses = match_clauses(
        case.get("contract_clauses") or case.get("clauses") or [],
        _contract_text(norm))
    obligations = _obligation_results(
        case.get("obligations") or [], field="contract_all_of",
        text=lambda ob: _obligation_contract_text(norm, ob), contract=norm)
    obligations_ok = obligations["ok"] if obligations["total"] else clauses["ok"]
    total_checks += 2 + (len(obligations["items"]) if obligations["items"] else 0)
    passed_checks += int(testability_ok) + int(clauses["ok"]) + sum(
        1 for o in obligations["items"] if o.get("ok"))
    extra_ok = not extra
    ok = (not missing and all(i["ok"] for i in items)
          and testability_ok and obligations_ok and extra_ok)
    return {
        "ok": ok,
        "score": round(passed_checks / total_checks, 3) if total_checks else 0.0,
        "expected_exports": len(exp_by),
        "actual_exports": len(actual_by),
        "missing": missing,
        "extra": extra,
        "extra_ok": extra_ok,
        "items": items,
        "testability_ok": testability_ok,
        "clauses": clauses,
        "obligations": obligations,
    }


def grade_invariants(case: dict, design_obj: dict, contract: object) -> dict:
    raw = design_obj.get("invariants") if isinstance(design_obj, dict) else []
    entries = dc.invariant_entries(raw)
    statements = [e["statement"] for e in entries]
    text = " ".join(statements)
    norm_contract = dc.normalize_contract(contract)
    clauses = match_clauses(
        case.get("invariant_clauses") or case.get("clauses") or [], text)
    obligations = _obligation_results(
        case.get("obligations") or [], field="invariant_all_of",
        text=text, contract=norm_contract)
    obligations_ok = obligations["ok"] if obligations["total"] else clauses["ok"]
    missing_refs: list[dict] = []
    without_refs: list[str] = []
    target_problems: list[dict] = []
    refs_ok = True
    targets_ok = True
    for inv in entries:
        refs = list(inv.get("contract_refs") or [])
        if not refs:
            refs = dc._derived_refs(inv["statement"], norm_contract)
        if not refs:
            without_refs.append(inv["id"])
            refs_ok = False
        else:
            for ref in refs:
                if dc._match_export(ref, norm_contract) is None:
                    missing_refs.append({"invariant": inv["id"], "ref": ref})
                    refs_ok = False
        target = str(inv.get("target") or "").strip()
        problem = ce.invariant_target_problem(target, norm_contract)
        if problem:
            target_problems.append({"invariant": inv["id"],
                                    "target": target, "problem": problem})
            targets_ok = False
    ok = (bool(entries) and clauses["ok"] and obligations_ok
          and refs_ok and targets_ok)
    return {
        "ok": ok,
        "invariants": len(entries),
        "statements": statements,
        "clauses": clauses,
        "obligations": obligations,
        "refs_ok": refs_ok,
        "targets_ok": targets_ok,
        "target_problems": target_problems,
        "missing_refs": missing_refs,
        "invariants_without_refs": without_refs,
    }


def _derive_invariant_target(inv: dict, contract: object) -> str:
    """Derive a target from planner contract exports only (never gold data)."""
    norm = dc.normalize_contract(contract)
    candidates: list[tuple[str, str]] = []
    refs = list(inv.get("contract_refs") or []) + list(inv.get("covers") or [])
    for ref in refs:
        exp = dc._match_export(str(ref), norm)
        if isinstance(exp, dict):
            mod = str(exp.get("module") or "").strip()
            sym = str(exp.get("symbol") or "").strip()
            if mod and sym and (mod, sym) not in candidates:
                candidates.append((mod, sym))
    if len(candidates) != 1:
        return ""
    mod, sym = candidates[0]
    return f"{mod}:{sym}"


def _leak_name_present(blob: str, name: str) -> bool:
    """Match a test name as an identifier token, never as a substring of
    a longer generated test name (e.g. ``test_retry`` inside
    ``test_retry_success``)."""
    if not name:
        return False
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])"
    return re.search(pattern, blob) is not None


_DERIVED_PROMPT_MARKERS = (
    "You are a semantic test correctness verifier",
    "You are an adversarial test-suite auditor",
    "You are repairing generated tests",
    "You are a strict pre-freeze test-patch safety reviewer",
    "STATIC CONTRACT/GATE DIAGNOSTICS",
    "COMPLETENESS RETRY",
    "REJECTION RETRY",
    "PUBLIC PATCH REVIEW PAYLOAD",
    "STRUCTURAL PATCH GUARD REJECTED",
)


def _is_derived_prompt(text: str) -> bool:
    return any(marker in text for marker in _DERIVED_PROMPT_MARKERS)


def _generated_payload_tokens(generated_tests: object) -> tuple[list[str], set[str]]:
    codes: list[str] = []
    names: set[str] = set()
    for item in generated_tests or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip()
        name = str(item.get("name") or "").strip()
        if code:
            codes.append(code)
        if not name and code:
            match = re.search(r"def\s+(test_[A-Za-z0-9_]+)", code)
            name = match.group(1) if match else ""
        if name:
            names.add(name)
    return codes, names


def _strip_generated_payload(text: str, generated_tests: object) -> str:
    codes, names = _generated_payload_tokens(generated_tests)
    out = str(text or "")
    for code in sorted(codes, key=len, reverse=True):
        out = out.replace(code, " ")
    for name in sorted(names, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])"
        out = re.sub(pattern, " ", out)
    return out


def audit_leakage(case: dict, prompts: list[str] | None = None,
                  *, test_blind: bool = False,
                  generated_tests: object = None) -> dict:
    public = json.dumps(hc.public_payload(case), sort_keys=True)
    prompt_list = [str(p) for p in (prompts or [])]
    prompt_blob = _strip_generated_payload(
        "\n".join(prompt_list), generated_tests)
    blob = "\n".join([public, prompt_blob])
    vis_names = set(_visible_test_names(case))
    hits: list[str] = []
    if test_blind:
        # In blind evaluation mode even public visible probes are evaluation
        # assets and must never appear in planner/invariant/test prompts.
        for vt in case.get("visible_tests") or []:
            code = str(vt.get("code") or "").strip()
            if code and code in prompt_blob:
                hits.append(f"visible_test_code:{vt.get('rel')}")
        for name in vis_names:
            if _leak_name_present(prompt_blob, name):
                hits.append(f"visible_test_name:{name}")
    for rel, src in (case.get("gold_files") or {}).items():
        text = str(src or "").strip()
        if text and text in blob:
            hits.append(f"gold_source:{rel}")
    for t in case.get("gold_tests") or []:
        code = str(t.get("code") or "").strip()
        if code and code in blob:
            hits.append(f"gold_test_code:{t.get('name')}")
        for name in re.findall(r"def\s+(test_[A-Za-z0-9_]+)", code):
            if name not in vis_names and _leak_name_present(
                    prompt_blob, name):
                hits.append(f"gold_test_name:{name}")
    for mut in case.get("gold_mutations") or []:
        desc = str(mut.get("description") or "").strip()
        if len(desc) >= 8 and desc in blob:
            hits.append(f"mutant_description:{desc[:60]}")
    return {"ok": not hits, "hits": hits[:20]}


# ---------------------------------------------------------------------------
# invariant-test prompt (blind; contract comes from the planner output)
# ---------------------------------------------------------------------------

def _prompt_cards(contract_norm: object, inv: dict,
                  features: dict[str, bool]) -> tuple[str, str]:
    card = ""
    obligation = ""
    if features.get("card"):
        card = contract_card_mod.render_contract_api_card(contract_norm, inv)
    if features.get("obligations"):
        obligation = ic_mod.statement_obligation_card(
            ic_mod.statement_obligations(inv), blind=True)
    return card, obligation


def build_invariant_prompt_fn(contract: object,
                              *, features: dict[str, bool] | None = None):
    feats = dict(features or invariant_features())
    contract_norm = dc.normalize_contract(contract)
    contract_json = json.dumps(contract_norm, separators=(",", ":"),
                               sort_keys=True)

    def prompt_fn(inv: dict, ws: Path, tests_per_invariant: int):
        card, obligation = _prompt_cards(contract_norm, inv, feats)
        if feats.get("prompt"):
            return it.build_blind_generation_prompt(
                inv, tests_per_invariant,
                contract_card=card,
                contract_json=contract_json,
                obligation_card=obligation)
        msgs = it.build_generation_prompt(
            inv, ws, tests_per_invariant, include_source=False,
            include_api_card=False, include_exemplar=False,
            synthetic_source=False)
        user = msgs[1]["content"]
        blocks = [
            "API CONTRACT (binding; use exact module/symbol/signature/"
            "constant/exception/protocol names and defaults from this "
            "planner-created contract):\n" + contract_json,
            "\n\nINVARIANT UNDER TEST:\n" + str(inv.get("statement") or ""),
        ]
        if card:
            blocks.append("\n\n" + card.strip())
        if obligation:
            blocks.append("\n\n" + obligation.strip())
        block = "\n".join(blocks)
        marker = "Reply with the tests"
        if marker in user:
            user = user.replace(marker, block + "\n\n" + marker, 1)
        else:
            user = block + "\n\n" + user
        return [msgs[0], {"role": "user", "content": user}]
    return prompt_fn


def _audit_static_issues(tests: list[dict], contract: object,
                         norm_invs: object, feats: dict) -> list[dict]:
    """Public static issues (with hard/soft classification) after audit."""
    try:
        from harness.invariant.support import pytest_static as ps_mod
        raw_tests = [dict(t) for t in tests]
        out: list[dict] = []
        seen: set[tuple] = set()
        # Check raw code before preprocessing repairs: audit patches are
        # executed from their raw text, so mechanical preprocessing repairs
        # must not mask invalid parametrize metadata introduced by a patch.
        raw_res = ps_mod.pytest_static_problems(raw_tests)
        res = pv_mod.validate_public_tests(
            raw_tests, invariant=None,
            contract=contract, invariants=norm_invs,
            features=dict(feats or {}), require_metadata=False)
        for item in (list(raw_res.get("blocking") or [])
                     + list(res.get("blocking") or [])):
            if not isinstance(item, dict):
                continue
            test = str(item.get("test") or "")
            rule = str(item.get("rule") or "")
            message = str(item.get("message") or "")
            key = (test, rule, message)
            if key in seen:
                continue
            seen.add(key)
            entry = {"test": test, "rule": rule, "message": message}
            severity = str(item.get("severity") or "")
            if severity:
                entry["severity"] = severity
            entry["hard_blocking"] = gate_policy_mod.is_hard_blocker(item)
            out.append(entry)
        return out
    except (TypeError, ValueError, KeyError, AttributeError,
            ImportError):
        return []


def _audit_static_blocking(tests: list[dict], contract: object,
                           norm_invs: object, feats: dict) -> list[tuple]:
    """Public static blockers for post-audit patch validation."""
    return [(item["test"], item["rule"], item["message"])
            for item in _audit_static_issues(
                tests, contract, norm_invs, feats)]


def _resolve_exhausted_gate(public_validation: dict | None,
                            gate_stage: str | None, gate_detail: dict,
                            static_meta: dict) -> tuple[
                                dict | None, str | None, dict, bool]:
    """Downgrade only soft coverage blockers after static exhaustion."""
    blockers = list((public_validation or {}).get("blocking") or [])
    if (gate_stage == "invariant_static_validation_failed"
            and gate_policy_mod.all_soft(blockers)):
        pv = dict(public_validation or {})
        pv["warnings"] = list(pv.get("warnings") or []) + blockers
        pv["blocking"] = []
        pv["ok"] = True
        return pv, None, gate_detail, True
    if gate_stage:
        gate_detail["gate_before_recovery_exhaustion"] = gate_stage
    gate_detail["static_recovery"] = static_meta
    return (public_validation, "invariant_static_recovery_exhausted",
            gate_detail, False)


def _post_audit_postcheck(audit_tests: list[dict],
                          pre_audit_tests: list[dict],
                          pre_static: list[dict], contract: object,
                          norm_invs: object, feats: dict,
                          audit_meta: dict) -> list[dict]:
    """Revert only new hard static blockers; keep soft coverage debt."""
    post_static = _audit_static_issues(
        audit_tests, contract, norm_invs, feats)
    pre_set = {
        (item["test"], item["rule"], item["message"])
        for item in pre_static}
    new_issues = [
        item for item in post_static
        if (item["test"], item["rule"], item["message"]) not in pre_set]
    new_soft = [
        item for item in new_issues
        if not gate_policy_mod.is_hard_blocker(item)]
    new_hard = [
        item for item in new_issues
        if gate_policy_mod.is_hard_blocker(item)]
    if new_soft:
        audit_meta["postcheck_advisory_issues"] = [
            {"test": item["test"], "rule": item["rule"],
             "message": item["message"][:240],
             "severity": item.get("severity", "")}
            for item in new_soft[:10]]
        audit_meta["postcheck_residual_coverage_debt"] = len(new_soft)
    if not new_hard:
        return audit_tests
    pre_by_name = {
        str(t.get("name") or ""): t for t in pre_audit_tests
        if isinstance(t, dict)}
    revert_names = {
        str(item["test"]) for item in new_hard if item["test"]}
    reverted: list[dict] = []
    if revert_names and revert_names <= set(pre_by_name):
        for t in audit_tests:
            name = str(t.get("name") or "")
            if name in revert_names and name in pre_by_name:
                reverted.append(dict(pre_by_name[name]))
            else:
                reverted.append(t)
    else:
        reverted = [dict(t) for t in pre_audit_tests]
    still_new = [
        item for item in _audit_static_issues(
            reverted, contract, norm_invs, feats)
        if (item["test"], item["rule"], item["message"]) not in pre_set
        and gate_policy_mod.is_hard_blocker(item)]
    if still_new:
        reverted = [dict(t) for t in pre_audit_tests]
    original_names = {
        str(t.get("name") or ""): json.dumps(
            t, sort_keys=True, default=str)
        for t in pre_audit_tests}
    changed_names = sorted(
        str(t.get("name") or "")
        for t in audit_tests
        if original_names.get(str(t.get("name") or "")) != json.dumps(
            t, sort_keys=True, default=str))
    audit_meta["postcheck_reverted"] = True
    audit_meta["postcheck_blocking"] = [
        {"test": item["test"], "rule": item["rule"],
         "message": item["message"][:240]}
        for item in new_hard[:10]]
    audit_meta["postcheck_reverted_tests"] = changed_names[:12]
    audit_meta["patches_applied"] = []
    audit_meta["tests_changed"] = []
    return reverted


def _wrap_chat(chat_fn, sink: list[str] | None):
    def wrapped(messages, n):
        if sink is not None:
            # Only system/user prompt content is audited for held-out
            # leakage; assistant turns are prior model output, not leaks.
            sink.append("\n".join(str(m.get("content") or "")
                                  for m in (messages or [])
                                  if str(m.get("role") or "") != "assistant"))
        return chat_fn(messages, n)
    continue_fn = getattr(chat_fn, "continue_message", None)
    if continue_fn is not None:
        wrapped.continue_message = continue_fn
    phase_fn = getattr(chat_fn, "set_recovery_phase", None)
    if phase_fn is not None:
        wrapped.set_recovery_phase = phase_fn
    reasoning_fn = getattr(chat_fn, "chat_with_reasoning", None)
    if reasoning_fn is not None:
        def wrapped_reasoning(messages, n, **kwargs):
            if sink is not None:
                sink.append("\n".join(
                    str(m.get("content") or "") for m in (messages or [])
                    if str(m.get("role") or "") != "assistant"))
            return reasoning_fn(messages, n, **kwargs)
        wrapped.chat_with_reasoning = wrapped_reasoning
    return wrapped


def _call_planner(planner_fn, ws, task, clarifications):
    try:
        res = planner_fn(ws, task, clarifications)
    except Exception as exc:
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}",
                "design": {}, "questions": []}
    return res if isinstance(res, dict) else {
        "status": "failed", "reason": "planner returned a non-object",
        "design": {}, "questions": []}


def _clarification_list(answers: object) -> list[dict]:
    if answers is None:
        return []
    if isinstance(answers, (str, Path)):
        return design.load_clarifications(answers)
    if isinstance(answers, list) and all(isinstance(a, dict) and "answer" in a
                                         for a in answers):
        return design.load_clarifications(answers)
    return design.load_clarifications(answers)


def run_case(case: dict, *, planner_fn, test_chat_fn=None,
             generated_tests: list[dict] | None = None,
             implementation_files: dict[str, str] | None = None,
             implementation_fn=None, answer_provider=None,
             mode: str = "auto",
             evaluation_mode: str = "test_aware",
             run_partial_clarification: bool = False,
             min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
             min_valid_mutants: int = DEFAULT_MIN_VALID_MUTANTS,
             run_root: Path | str | None = None,
             prompt_sink: list[str] | None = None,
             max_recovery_rounds: int = 2,
             fail_fast: bool = False,
             evaluate_fn=None) -> dict:
    """Run one held-out case end to end and return its grading report.

    ``fail_fast=True`` aborts as soon as a planner stop, rubric failure, or a
    single invariant's generated-test set fails to parse/guard/baseline-pass,
    skipping the mutation matrix and later invariants.
    """
    t0 = time.time()
    if mode not in ("auto", "autonomous", "recovery", "selftest"):
        raise ValueError(f"unknown clarification mode {mode!r}")
    evaluation_mode = _evaluation_mode(evaluation_mode)
    test_blind = evaluation_mode == "blind"
    feats = invariant_features() if test_blind else {
        name: False for name in INVARIANT_FEATURE_NAMES}
    recovery_mode = invariant_recovery_mode() if test_blind else "none"
    diagnostic_only_enabled = evaluate_exhausted_recovery() if test_blind else False
    own_root = run_root is None
    root = Path(run_root) if run_root is not None else Path(
        tempfile.mkdtemp(prefix="design_heldout_"))
    root.mkdir(parents=True, exist_ok=True)
    sink = prompt_sink if prompt_sink is not None else []
    report: dict = {"id": case["id"], "title": case["title"],
                    "scoring_mode": mode,
                    "evaluation_mode": evaluation_mode,
                    "planner_source": getattr(
                        planner_fn, "planner_source", "provided_planner"),
                    "invariant_features": dict(feats),
                    "invariant_recovery_mode": recovery_mode,
                    "evaluate_exhausted_recovery": diagnostic_only_enabled,
                    "diagnostic_only": False,
                    "static_recovery_feedback_used": False,
                    "static_recovery_exhausted": False,
                    "planner_workspace_has_tests": False,
                    "generation_feedback_used": False,
                    "salvaged_tests": 0,
                    "target_recovery": {"count": 0, "items": []}}
    try:
        ws = root / "planner_ws"
        materialise_planner(case, ws,
                            include_visible_tests=not test_blind)
        report["planner_workspace_has_tests"] = any(
            p.name.startswith("test_") for p in ws.rglob("*.py"))
        task = hc.public_task(case, include_visible_tests=not test_blind)
        if test_blind:
            task["test_blind"] = True
        task_dir = root / "task"
        task_dir.mkdir(parents=True, exist_ok=True)
        task["_task_dir"] = str(task_dir)

        recovery = {"attempts": [], "answered": False,
                    "clarification_rounds": []}
        clarifications: list[dict] | None = None
        result = _call_planner(planner_fn, ws, task, clarifications)
        for _ in range(max_recovery_rounds + 1):
            status = result.get("status") if isinstance(result, dict) else None
            recovery["attempts"].append({
                "status": status,
                "questions": len(result.get("questions") or [])
                if isinstance(result, dict) else 0,
                "contract_gaps": len(result.get("contract_gaps") or [])
                if isinstance(result, dict) else 0,
            })
            if status not in ("needs_clarification", "needs_contract_spec"):
                break
            if answer_provider is None:
                break
            if mode == "autonomous":
                recovery["answer_provider_disabled_by_mode"] = True
                break
            try:
                answers = answer_provider(case, status, result)
            except Exception as exc:
                recovery["answer_error"] = f"{type(exc).__name__}: {exc}"
                break
            clar_list = _clarification_list(answers)
            if not clar_list:
                break
            qs = result.get("questions") or []
            prev_clar = list(clarifications or [])
            merged = design.merge_clarifications(prev_clar, clar_list, qs)
            def _unmatched(merged_list):
                out = []
                for q in qs:
                    if not isinstance(q, dict):
                        continue
                    qt = str(q.get("text") or q.get("question")
                             or q.get("id") or "").strip()
                    qk = design._question_key(qt)
                    if not qk:
                        continue
                    if not any(c.get("answer")
                               and design._question_key(c.get("question")) == qk
                               for c in merged_list if isinstance(c, dict)):
                        out.append((q, qt))
                return out
            unmatched_raw = _unmatched(merged)
            if unmatched_raw:
                cutoff = sem.configured_max_distance()
                recovery["semantic_lookup_cutoff"] = cutoff
                recovery["semantic_lookup_attempts"] = (
                    int(recovery.get("semantic_lookup_attempts") or 0) + 1)
                try:
                    sem_matches = sem.match_questions(
                        [q for q, _ in unmatched_raw], clar_list,
                        max_distance=cutoff)
                except Exception as exc:
                    recovery["semantic_lookup_error"] = (
                        f"{type(exc).__name__}: {exc}")
                    sem_matches = []
                if sem_matches:
                    sem_answers = [{"id": m["id"], "question": m["text"],
                                    "answer": m["answer"]}
                                   for m in sem_matches]
                    merged = design.merge_clarifications(
                        merged, sem_answers, qs)
                    recovery.setdefault("semantic_matches", []).extend(
                        [{k: m[k] for k in (
                            "id", "text", "matched_id", "matched_question",
                            "distance", "match_method", "model", "cutoff")}
                         for m in sem_matches])
            unmatched = [{"id": q.get("id"), "text": qt}
                         for q, qt in _unmatched(merged)]
            if unmatched:
                recovery["unmatched_questions"] = unmatched
                break
            if not merged or merged == prev_clar:
                break
            dc.persist_standard_answers(
                ws=ws, clarifications=merged, task=task, task_dir=task_dir)
            clarifications = merged
            recovery["answered"] = True
            recovery["clarification_rounds"].append({
                "questions": qs, "answers": clar_list})
            result = _call_planner(planner_fn, ws, task, clarifications)
        ans_file = task_dir / dc.STANDARD_ANSWERS_FILENAME
        if ans_file.is_file():
            recovery["standard_answers_file"] = str(ans_file)
        report["recovery"] = recovery

        status = result.get("status") if isinstance(result, dict) else None
        report["planner_status"] = status
        report["planner_reason"] = (result.get("reason")
                                    if isinstance(result, dict) else None)
        report["planner_rounds"] = (result.get("rounds")
                                    if isinstance(result, dict) else None)
        report["planner_failures"] = (result.get("failures")
                                      if isinstance(result, dict) else [])
        report["planner_supervisor"] = (result.get("supervisor")
                                        if isinstance(result, dict) else {})
        try:
            (root / "planner_result.json").write_text(
                json.dumps(result, indent=1, default=str), encoding="utf-8")
            report["planner_result_file"] = str(root / "planner_result.json")
        except OSError:
            pass
        design_obj = (result.get("design")
                      if isinstance(result, dict)
                      and isinstance(result.get("design"), dict) else {})
        report["planner_created_invariants"] = len(
            design_obj.get("invariants") or []) if design_obj else 0

        det = (design.design_check(design_obj, task, ws)
               if design_obj else [{"id": "missing_design", "ok": False,
                                    "item": "design",
                                    "evidence": "planner produced no design"}])
        det_fails = [f for f in det if isinstance(f, dict)
                     and f.get("ok") is False]
        report["design_check_failures"] = det_fails

        contract = design_obj.get("api_contract") if design_obj else {}
        report["contract"] = grade_contract(case, contract)
        report["invariants"] = grade_invariants(case, design_obj, contract)

        def _early_execution(verdict: str, detail: dict | None = None) -> dict:
            out = {
                "ok": False, "verdict": verdict,
                "mutation_score": None, "strict": False,
                "valid_mutants": 0, "caught_mutants": 0,
                "baseline_ok": False,
                "suite_baseline_pass": False,
                "baseline_tests": {"total": 0, "passed": 0, "failed": 0,
                                   "flaky_excluded": 0, "pass_ratio": 0.0,
                                   "failure_kinds": {}},
                "baseline_failing_tests": [],
                "baseline_failure_origin": None,
                "audit_introduced_baseline_failure": False,
                "audit_changed_failing_tests": [],
                "audit_added_baseline_failing_tests": [],
                "pre_audit_baseline_ok": None,
                "pre_audit_baseline_failing_tests": [],
                "mutation_score_basis": "baseline_passing_tests_only",
                "mutation_scored_test_count": 0,
                "conformance_ok": None,
                "rejected_tests": [],
                "static_recovery_exhausted": bool(
                    report.get("static_recovery_exhausted")),
                "static_recovery_feedback_used": bool(
                    report.get("static_recovery_feedback_used")),
                "all_invariants_tested": False,
                "coverage": None, "problems": [verdict],
            }
            if detail:
                out["early_failure"] = detail
            return out

        def _record_outcome(rep: dict) -> None:
            expected_auto = str(
                case.get("expected_autonomous_status") or "satisfied")
            rep["expected_autonomous_status"] = expected_auto
            auto = (rep.get("clarification_mode") == "autonomous"
                    and rep.get("scoring_mode") != "selftest")
            status = rep.get("planner_status")
            rep["clarification_note"] = None
            if auto:
                # Clarification is preferred even when the frozen case was
                # expected to be clear; treat both planned outcomes as
                # acceptable and keep only a small note for expectation drift.
                rep["autonomous_outcome_matches"] = status in (
                    "satisfied", "needs_clarification")
                if status == "needs_clarification" and expected_auto == "satisfied":
                    rep["clarification_note"] = (
                        "clarification requested on expected-clear case "
                        "(acceptable preference)")
                elif status == "satisfied" and expected_auto == "needs_clarification":
                    rep["clarification_note"] = (
                        "clarification expected but planner satisfied "
                        "autonomously")
            else:
                rep["autonomous_outcome_matches"] = None
            if rep.get("pass"):
                outcome = ("pass_strict" if rep.get("execution", {}).get("strict")
                           else "pass_nonstrict")
            elif rep.get("recovery", {}).get("unmatched_questions"):
                outcome = "unmatched_question"
            elif auto and status == "needs_clarification":
                outcome = ("expected_clarification_stop"
                           if expected_auto == "needs_clarification"
                           else "clarification_stop")
            else:
                outcome = "fail"
            rep["outcome"] = outcome

        combined_tests: list[dict] = []

        def _finish_early(stage: str, detail: dict | None = None) -> dict:
            report["execution"] = _early_execution(stage, detail)
            if stage == "invariant_conformance_failed":
                report["execution"]["conformance_ok"] = False
                entry_detail = (detail or {}).get("entry") if isinstance(
                    detail, dict) else None
                if isinstance(entry_detail, dict):
                    report["execution"]["rejected_tests"] = list(
                        entry_detail.get("rejected_tests") or [])
            report["leakage"] = audit_leakage(
                case, sink, test_blind=test_blind,
                generated_tests=combined_tests)
            report["clarification_mode"] = (
                "clarification_assisted"
                if report.get("recovery", {}).get("answered") else "autonomous")
            report["pass"] = False
            report["strict_pass"] = False
            _record_outcome(report)
            report["early_abort"] = stage
            report["early_failure"] = detail or {}
            report["elapsed_s"] = round(time.time() - t0, 2)
            _attach_report_quality(report, tests=combined_tests)
            return report

        if test_blind and status != "satisfied" and not run_partial_clarification:
            report["clarification_downstream_skipped"] = True
            return _finish_early("planner_not_satisfied", {
                "status": status, "reason": report.get("planner_reason"),
                "failures": report.get("planner_failures"),
                "skipped_downstream": True})
        if fail_fast and status != "satisfied":
            return _finish_early("planner_not_satisfied", {
                "status": status, "reason": report.get("planner_reason"),
                "failures": report.get("planner_failures")})
        if fail_fast and (not report["contract"].get("ok")
                          or not report["invariants"].get("ok")):
            return _finish_early("contract_or_invariant_rubric_failed", {
                "contract_ok": report["contract"].get("ok"),
                "invariants_ok": report["invariants"].get("ok"),
                "invariant_clauses": report["invariants"].get("clauses"),
                "missing_refs": report["invariants"].get("missing_refs")})

        # End-to-end implementation: held-out gold by default, or a supplied
        # generated implementation callback/files for live implementation tests.
        impl_files = implementation_files
        if implementation_fn is not None:
            try:
                impl_files = implementation_fn(case, design_obj, task)
            except Exception as exc:
                report["implementation_error"] = f"{type(exc).__name__}: {exc}"
                impl_files = {}
        if impl_files is None:
            impl_files = case.get("gold_files") or {}
            report["implementation_source"] = "heldout_reference"
        else:
            report["implementation_source"] = "provided"
        impl_ws = root / "impl_ws"
        materialise_implementation(case, impl_ws, impl_files)
        report["implementation_files"] = sorted(impl_files)

        norm_invs = []
        if isinstance(design_obj, dict):
            norm_invs = it.normalize_invariants(design_obj.get("invariants") or [])
        target_recoveries: list[dict] = []
        for inv in norm_invs:
            target = str(inv.get("target") or "").strip()
            if not target:
                derived = _derive_invariant_target(inv, contract)
                if derived:
                    inv["target"] = derived
                    target_recoveries.append({
                        "invariant": inv.get("id"),
                        "target": derived,
                        "source": "planner_contract_export",
                    })
        report["target_recovery"] = {
            "count": len(target_recoveries),
            "items": target_recoveries,
        }
        contract_norm = dc.normalize_contract(contract)
        generated_meta = {"source": "none", "per_invariant": []}
        combined_tests: list[dict] = []
        if norm_invs and test_chat_fn is not None:
            generated_meta["source"] = "model_chat"
            prompt_fn = build_invariant_prompt_fn(contract_norm, features=feats)
            wrapped_chat = _wrap_chat(test_chat_fn, sink)
            repair_rounds = 0 if test_blind else int(
                os.environ.get("DESIGN_HELDOUT_REPAIR_ROUNDS", "1"))
            generated_meta["repair_rounds"] = repair_rounds
            generated_meta["feedback_used"] = bool(
                (not test_blind) and repair_rounds > 0)
            generated_meta["recovery_mode"] = recovery_mode if test_blind else "none"
            generated_meta["mode"] = (
                "test_aware" if not test_blind else (
                    "blind_static_recovery" if recovery_mode == "static"
                    else "blind_one_shot"))
            n_predict = int(os.environ.get(
                "DESIGN_HELDOUT_INVARIANT_N_PREDICT", "2400"))
            max_n_predict = int(os.environ.get(
                "DESIGN_HELDOUT_INVARIANT_MAX_PREDICT", "6400"))
            gen_work = root / "gen_work"
            gen_work.mkdir(parents=True, exist_ok=True)
            blind_ws = root / "blind_gen_ws"
            if test_blind:
                blind_ws.mkdir(parents=True, exist_ok=True)
            gen_details: dict = {}
            enforce_blind_gates = bool(test_blind and mode != "selftest")
            recovery_enabled = bool(enforce_blind_gates
                                    and recovery_mode == "static")
            recovery_rounds = int(os.environ.get(
                "DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS", "2"))
            fresh_fallback = os.environ.get(
                "DESIGN_HELDOUT_RECOVERY_FRESH_FALLBACK", "1").strip().lower() \
                not in ("0", "false", "no", "off")
            requested_tests = int(os.environ.get(
                "INVARIANT_TESTS", getattr(it, "DEFAULT_TESTS_PER_INVARIANT", 2)))

            def _validate_public_static(tests_candidate, inv_obj):
                return pv_mod.validate_public_tests(
                    tests_candidate, invariant=inv_obj,
                    contract=contract_norm, invariants=norm_invs,
                    features=feats,
                    require_metadata=bool(feats.get("prompt")))

            for inv in norm_invs:
                if test_blind and recovery_enabled:
                    rec = static_recovery_mod.generate_with_static_recovery(
                        wrapped_chat, inv, blind_ws, prompt_fn,
                        lambda tests, _inv=inv: _validate_public_static(
                            tests, _inv),
                        tests_per_invariant=requested_tests,
                        max_rounds=recovery_rounds,
                        n_predict=n_predict,
                        max_n_predict=max_n_predict,
                        fresh_fallback=fresh_fallback,
                        retries=int(os.environ.get(
                            "DESIGN_HELDOUT_GENERATION_RETRIES", "0")))
                    static_meta = rec.get("static_recovery") or {}
                    if static_meta.get("extra_attempts"):
                        report["static_recovery_feedback_used"] = True
                    if static_meta.get("exhausted"):
                        report["static_recovery_exhausted"] = True
                elif test_blind:
                    gen_map = it.generate_once(
                        wrapped_chat, [inv], blind_ws, prompt_fn=prompt_fn,
                        fanout=1, n_predict=n_predict,
                        max_n_predict=max_n_predict,
                        retries=int(os.environ.get(
                            "DESIGN_HELDOUT_GENERATION_RETRIES", "0")))
                    rec = gen_map.get(inv["id"]) or {}
                    static_meta = {}
                else:
                    gen = it.generate_validated(
                        wrapped_chat, [inv], impl_ws, prompt_fn=prompt_fn,
                        fanout=1, n_predict=n_predict,
                        max_n_predict=max_n_predict,
                        repair_rounds=repair_rounds, repair_partial=True,
                        work_root=gen_work)
                    rec = gen.get(inv["id"]) or {}
                    static_meta = {}
                gen_details[inv["id"]] = rec
                raw_tests = list((rec.get("generation") or {}).get("tests") or [])
                raw_test_count = len(raw_tests)
                guard_errors: list[dict] = []
                public_validation: dict | None = None
                sizing_result: dict | None = None
                conformance_result: dict | None = None
                if test_blind:
                    validation_features = feats if enforce_blind_gates else {
                        name: False for name in INVARIANT_FEATURE_NAMES}
                    public_validation = pv_mod.validate_public_tests(
                        raw_tests, invariant=inv, contract=contract_norm,
                        invariants=norm_invs, features=validation_features,
                        require_metadata=bool(feats.get("prompt")))
                    tests = list(public_validation.get("processed_tests") or [])
                    guard_errors = list(public_validation.get("guard_errors") or [])
                    sizing_result = public_validation.get("sizing")
                    conformance_result = public_validation.get("conformance")
                    normalized_tests = [dict(t, code=str(t.get("code") or ""))
                                        for t in tests if isinstance(t, dict)]
                    accepted_tests = list(public_validation.get(
                        "processed_tests") or normalized_tests)
                else:
                    tests = list(raw_tests)
                    normalized_tests = []
                    for t in tests:
                        code = it.normalize_test_imports(
                            str(t.get("code") or ""), inv, impl_ws)
                        probs = it.ast_problems(code)
                        if probs:
                            guard_errors.append({"name": t.get("name"),
                                                 "guards": probs})
                        normalized_tests.append(dict(t, code=code))
                    accepted_tests = list(normalized_tests)
                gate_stage: str | None = None
                gate_detail: dict = {}
                if test_blind and public_validation is not None \
                        and not public_validation.get("ok"):
                    blocking_all = public_validation.get("blocking") or []
                    coverage_only = gate_policy_mod.all_soft(blocking_all)
                    if conformance_result is not None \
                            and not conformance_result.get("ok"):
                        gate_stage = "invariant_conformance_failed"
                        gate_detail["conformance"] = conformance_result
                    elif sizing_result is not None \
                            and not sizing_result.get("ok") and not coverage_only:
                        gate_stage = "invariant_sizing_failed"
                        gate_detail["test_sizing"] = sizing_result
                    else:
                        gate_stage = "invariant_static_validation_failed"
                        gate_detail["public_validation"] = {
                            "blocking": blocking_all,
                            "warnings": public_validation.get("warnings") or [],
                        }
                elif enforce_blind_gates and public_validation is None:
                    # Legacy fallback for callers that pass validation features
                    # off while still requesting explicit gates.
                    if feats.get("sizing"):
                        sizing_result = sizing_mod.check_test_sizing(
                            accepted_tests, [inv],
                            require_metadata=bool(feats.get("prompt")),
                            contract=contract_norm)
                        accepted_tests = list(sizing_result.get("tests") or [])
                        if not sizing_result.get("ok"):
                            gate_stage = "invariant_sizing_failed"
                            gate_detail["test_sizing"] = sizing_result
                    if feats.get("conformance"):
                        conformance_result = conformance_mod.check_test_conformance(
                            accepted_tests, contract_norm, norm_invs)
                        if not conformance_result.get("ok") and not gate_stage:
                            gate_stage = "invariant_conformance_failed"
                            gate_detail["conformance"] = conformance_result
                if static_meta.get("exhausted"):
                    # If bounded static recovery only failed to satisfy
                    # advisory case-coverage guidance, keep the best parsed
                    # tests as warnings instead of aborting the whole case.
                    # Hard contract-grounded obligations must never downgrade.
                    (public_validation, gate_stage, gate_detail,
                     soft_fallback) = _resolve_exhausted_gate(
                         public_validation, gate_stage, gate_detail,
                         static_meta)
                    if soft_fallback:
                        report["static_recovery_obligation_fallback"] = True
                    else:
                        report["static_recovery_exhausted"] = True
                baseline_ok = None
                baseline_tails: list[str] = []
                if (not test_blind and fail_fast and tests
                        and not guard_errors):
                    chk = it._baseline_pass(
                        impl_ws, inv, normalized_tests, gen_work)
                    baseline_ok = bool(chk.get("ok")) and all(chk.get("ok") or [])
                    if not baseline_ok:
                        baseline_tails = [
                            str(tail)[-600:] for tail in (chk.get("tails") or [])
                            if tail][:4]
                accepted_names = {
                    str(t.get("name") or "") for t in accepted_tests}
                raw_names = {str(t.get("name") or "") for t in normalized_tests}
                blocked_names = {
                    str(item.get("test") or "")
                    for item in ((sizing_result or {}).get("blocking") or [])
                    if isinstance(item, dict) and item.get("test")}
                blocked_names.update({
                    str(item.get("test") or "")
                    for item in ((conformance_result or {}).get("blocking") or [])
                    if isinstance(item, dict) and item.get("test")})
                blocked_names.update({
                    str(item.get("test") or "")
                    for item in ((public_validation or {}).get("blocking") or [])
                    if isinstance(item, dict) and item.get("test")})
                blocked_names.discard("")
                rejected_names = sorted(
                    n for n in ((raw_names - accepted_names) | blocked_names) if n)
                accepted_count = len([
                    t for t in accepted_tests
                    if str(t.get("name") or "") not in blocked_names])
                entry = {
                    "id": inv["id"], "n_tests": len(tests),
                    "n_requested": requested_tests,
                    "n_parsed": len(tests),
                    "n_accepted": accepted_count,
                    "n_rejected": len(rejected_names),
                    "error": rec.get("error"),
                    "repairs": rec.get("repairs") or [],
                    "continuation_turns": int(rec.get("continuation_turns") or 0),
                    "continuations": rec.get("continuations") or [],
                    "budget_extensions": rec.get("budget_extensions") or [],
                    "reasoning_chars": int(rec.get("reasoning_chars") or 0),
                    "reasoning_budget_tokens": rec.get(
                        "reasoning_budget_tokens"),
                    "salvaged_tests": (0 if test_blind else
                                       int(rec.get("salvaged_tests") or 0)),
                    "guards": guard_errors,
                    "baseline_ok": baseline_ok,
                }
                if sizing_result is not None:
                    entry["deduped_tests"] = int(
                        sizing_result.get("deduped_count") or 0)
                    entry["merged_intents"] = int(
                        sizing_result.get("merged_intents") or 0)
                    entry["test_sizing"] = {
                        "ok": bool(sizing_result.get("ok")),
                        "blocking": sizing_result.get("blocking") or [],
                        "warnings": sizing_result.get("warnings") or [],
                        "stats": sizing_result.get("stats") or {},
                        "deduped": sizing_result.get("deduped") or [],
                    }
                if conformance_result is not None:
                    blocking_conv = conformance_result.get("blocking") or []
                    entry["conformance_ok"] = bool(
                        conformance_result.get("ok"))
                    entry["conformance_blocking_count"] = len(blocking_conv)
                    entry["conformance_warning_count"] = len(
                        conformance_result.get("warnings") or [])
                    entry["conformance"] = conformance_result
                    if blocking_conv:
                        entry["conformance_rejected_tests"] = sorted({
                            str(item.get("test") or "")
                            for item in blocking_conv
                            if isinstance(item, dict) and item.get("test")})
                if blocked_names:
                    entry["rejected_tests"] = sorted(blocked_names)
                if public_validation is not None:
                    entry["public_validator"] = {
                        "ok": bool(public_validation.get("ok")),
                        "blocking_rules": sorted({
                            str(x.get("rule") or "")
                            for x in (public_validation.get("blocking") or [])
                            if isinstance(x, dict)}),
                        "blocking_count": len(
                            public_validation.get("blocking") or []),
                        "warning_count": len(
                            public_validation.get("warnings") or []),
                        "changed": public_validation.get("changed") or [],
                        "import_normalizations": public_validation.get(
                            "import_normalizations") or [],
                        "pytest_static": {
                            "ok": bool((public_validation.get("pytest_static")
                                        or {}).get("ok")),
                            "blocking": (public_validation.get("pytest_static")
                                         or {}).get("blocking") or []},
                        "runtime_guards": public_validation.get("runtime_guards"),
                        "test_quality": public_validation.get("test_quality"),
                        "public_rules": public_validation.get("public_rules"),
                        "assertion_quality": public_validation.get(
                            "assertion_quality"),
                        "static_quality": (
                            _execution_quality.public_validation_static_stats(
                                public_validation)),
                    }
                if static_meta:
                    entry["static_recovery"] = static_meta
                    entry["static_recovery_rounds"] = int(
                        static_meta.get("extra_attempts") or 0)
                    entry["static_recovery_recovered"] = bool(
                        static_meta.get("recovered"))
                    entry["static_recovery_exhausted"] = bool(
                        static_meta.get("exhausted"))
                if gate_detail:
                    entry["gate_failure"] = gate_detail
                if baseline_tails:
                    entry["baseline_tails"] = baseline_tails
                generated_meta["per_invariant"].append(entry)
                diagnostic_only_eval = bool(
                    gate_stage and diagnostic_only_enabled
                    and static_meta.get("exhausted"))
                if gate_stage and not diagnostic_only_eval:
                    try:
                        (root / "generated_tests.json").write_text(
                            json.dumps({"combined": combined_tests,
                                        "generated": gen_details,
                                        "per_invariant": generated_meta["per_invariant"],
                                        "gate_failure": gate_detail},
                                       indent=1, default=str), encoding="utf-8")
                    except OSError:
                        pass
                    report["generated_tests"] = generated_meta
                    report["generation_feedback_used"] = bool(
                        generated_meta.get("feedback_used"))
                    return _finish_early(gate_stage, {
                        "invariant": inv["id"], "entry": entry,
                        **gate_detail})
                if diagnostic_only_eval:
                    report["diagnostic_only"] = True
                    report["diagnostic_only_failure"] = gate_stage
                    report["generated_tests"] = generated_meta
                combined_tests.extend(accepted_tests)
                try:
                    (root / "generated_tests.json").write_text(
                        json.dumps({"combined": combined_tests,
                                    "generated": gen_details,
                                    "per_invariant": generated_meta["per_invariant"]},
                                   indent=1, default=str), encoding="utf-8")
                except OSError:
                    pass
                if fail_fast and (not tests or guard_errors
                                  or baseline_ok is False) \
                        and not report.get("diagnostic_only"):
                    report["generated_tests"] = generated_meta
                    report["generation_feedback_used"] = bool(
                        generated_meta.get("feedback_used"))
                    return _finish_early("invariant_generation_failed", {
                        "invariant": inv["id"],
                        "entry": entry,
                        "test_prompt_has_contract": "API CONTRACT (binding"
                        in (sink[-1] if sink else ""),
                    })
            report["generation_feedback_used"] = bool(
                generated_meta.get("feedback_used"))
            if test_blind and feats.get("sizing") and combined_tests:
                cross = sizing_mod.deduplicate_tests(combined_tests)
                combined_tests = list(cross.get("tests") or [])
                generated_meta["cross_invariant_dedupe"] = {
                    "deduped_count": int(cross.get("deduped_count") or 0),
                    "merged_intents": int(cross.get("merged_intents") or 0),
                    "deduped": cross.get("deduped") or [],
                }
                report["generated_tests"] = generated_meta
            audit_mode = test_audit_mod.mode()
            audit_reasons: list[str] = []
            pre_audit_tests: list[dict] | None = None
            if combined_tests and audit_mode == "selective":
                audit_reasons = test_audit_mod.selective_reasons(
                    list(case.get("spec") or []),
                    dc.normalize_contract(contract), norm_invs,
                    combined_tests, generated_meta)
            elif combined_tests and audit_mode == "always":
                audit_reasons = ["forced"]
            if combined_tests and audit_mode != "off":
                if audit_reasons:
                    pre_audit_tests = [dict(t) for t in combined_tests]
                    pre_static = _audit_static_issues(
                        pre_audit_tests, contract_norm, norm_invs, feats)
                    audit_tests, audit_meta = test_audit_mod.run_test_audit(
                        wrapped_chat, list(case.get("spec") or []),
                        dc.normalize_contract(contract), norm_invs,
                        combined_tests, it.json_obj_lenient, it.ast_problems)
                    audit_meta["mode"] = audit_mode
                    audit_meta["selection_reasons"] = audit_reasons
                    combined_tests = audit_tests
                    if test_blind and audit_tests != pre_audit_tests:
                        combined_tests = _post_audit_postcheck(
                            audit_tests, pre_audit_tests, pre_static,
                            contract_norm, norm_invs, feats, audit_meta)
                    generated_meta["test_audit"] = audit_meta
                    try:
                        (root / "audited_tests.json").write_text(
                            json.dumps({"combined": combined_tests,
                                        "test_audit": audit_meta},
                                       indent=1, default=str), encoding="utf-8")
                    except OSError:
                        pass
                    try:
                        (root / "generated_tests.json").write_text(
                            json.dumps({"combined": combined_tests,
                                        "generated": gen_details,
                                        "per_invariant": generated_meta["per_invariant"],
                                        "test_audit": audit_meta},
                                       indent=1, default=str), encoding="utf-8")
                    except OSError:
                        pass
                else:
                    generated_meta["test_audit"] = {
                        "mode": audit_mode, "enabled": True, "called": False,
                        "selection_reasons": [], "findings_total": 0,
                        "tests_changed": [],
                    }
        elif norm_invs and generated_tests is not None:
            generated_meta["source"] = "supplied"
            combined_tests = list(generated_tests)
            for inv in norm_invs:
                generated_meta["per_invariant"].append({
                    "id": inv["id"], "n_tests": len(combined_tests),
                    "error": None})
        elif norm_invs:
            generated_meta["source"] = "gold_reference"
            combined_tests = list(case.get("gold_tests") or [])
            for inv in norm_invs:
                generated_meta["per_invariant"].append({
                    "id": inv["id"], "n_tests": len(combined_tests),
                    "error": None})
        report["generated_tests"] = generated_meta
        report["salvaged_tests"] = sum(
            int(x.get("salvaged_tests") or 0)
            for x in generated_meta.get("per_invariant") or []
            if isinstance(x, dict))

        all_invariants_tested = bool(generated_meta["per_invariant"]) and all(
            x["n_tests"] > 0 for x in generated_meta["per_invariant"])
        if not norm_invs or not combined_tests:
            report["execution"] = _early_execution(
                "no_test", {"all_invariants_tested": all_invariants_tested})
        else:
            combined_inv = {
                "id": case["id"],
                "statement": "; ".join(i["statement"] for i in norm_invs)[:2000],
                "target": norm_invs[0].get("target") or case.get("target") or "",
                "covers": sorted({str(c) for i in norm_invs
                                  for c in (i.get("covers") or [])}),
                "oracle": "relation",
            }
            rec = {"invariant": combined_inv,
                   "generation": {"tests": combined_tests,
                                  "mutations": case.get("gold_mutations") or []},
                   "coverage_targets": _execution_quality.collect_relative_targets(
                       impl_ws, contract=contract_norm, invariants=norm_invs)}
            work_root = root / "work"
            work_root.mkdir(parents=True, exist_ok=True)
            validator = evaluate_fn or it.validate_one
            vres = validator(
                rec, impl_ws, work_root,
                min_mutation_score=min_mutation_score,
                min_valid_mutants=min_valid_mutants,
                coverage=True)
            test_entries = vres.get("tests") or []
            baseline_ok = (
                len(test_entries) == len(combined_tests)
                and bool(test_entries)
                and all(not t.get("guards")
                        and isinstance(t.get("baseline"), dict)
                        and t["baseline"].get("ok")
                        and not t.get("flaky")
                        for t in test_entries))
            score = vres.get("mutation_score")
            strict = isinstance(score, (int, float)) and score == 1.0
            threshold_ok = (
                isinstance(score, (int, float))
                and score >= float(min_mutation_score)
                and int(vres.get("valid_mutants") or 0) >= int(min_valid_mutants))
            coverage_ok = bool((vres.get("coverage") or {}).get("target_reached"))
            execution_ok = (
                baseline_ok and all_invariants_tested and threshold_ok
                and coverage_ok and vres.get("verdict") == "enforced")
            baseline_failing = [{
                "name": t.get("name"),
                "failure_kind": t.get("baseline_failure_kind")
                or it.baseline_failure_kind(t),
            } for t in test_entries
                if not bool((t.get("baseline") or {}).get("ok")
                            ) and not t.get("flaky")]
            baseline_summary = (
                dict(vres.get("baseline") or {})
                if isinstance(vres.get("baseline"), dict)
                else {})
            if "total" not in baseline_summary:
                baseline_summary = it._baseline_summary(test_entries)
            audit_used = generated_meta.get("test_audit") or {}
            baseline_triage = baseline_triage_mod.triage_baseline_failures(
                combined_tests, test_entries,
                contract=contract_norm, invariants=norm_invs,
                audit_meta=audit_used, spec=case.get("spec"))
            audit_changed = [
                str(n) for n in (audit_used.get("tests_changed") or [])
                if str(n)
            ]
            failing_names = [
                str(f.get("name")) for f in baseline_failing
                if f.get("name")
            ]
            changed_failing = sorted(set(failing_names) & set(audit_changed))
            pre_failing: list[str] = []
            pre_baseline_ok = None
            audit_added_failing: list[str] = []
            baseline_origin = None
            if baseline_failing:
                baseline_origin = "generation"
                if changed_failing and pre_audit_tests is not None:
                    try:
                        origin_work = root / "audit_origin_work"
                        origin_work.mkdir(parents=True, exist_ok=True)
                        pre_chk = it._baseline_pass(
                            impl_ws, combined_inv, pre_audit_tests,
                            origin_work)
                        pre_flags = list(pre_chk.get("ok") or [])
                        pre_failing = [
                            str(t.get("name")) for t, ok in
                            zip(pre_audit_tests, pre_flags) if not ok
                        ]
                        pre_baseline_ok = bool(pre_flags) and all(
                            bool(x) for x in pre_flags)
                        audit_added_failing = sorted(
                            set(failing_names) - set(pre_failing))
                        if pre_baseline_ok:
                            baseline_origin = "audit_introduced"
                        elif set(changed_failing) & set(
                                audit_added_failing):
                            baseline_origin = "audit_added_failing_test"
                        else:
                            baseline_origin = "generation"
                    except (OSError, RuntimeError, ValueError, TypeError,
                            KeyError):
                        baseline_origin = "unknown"
                elif changed_failing:
                    baseline_origin = "audit_changed_unknown"
            conformance_entries = [
                x for x in (report.get("generated_tests", {}).get("per_invariant")
                            or [])
                if isinstance(x, dict) and "conformance_ok" in x]
            conformance_ok = (
                all(bool(x.get("conformance_ok")) for x in conformance_entries)
                if conformance_entries else None)
            rejected_tests = sorted({
                str(name) for x in conformance_entries
                for name in (x.get("rejected_tests") or []) if name})
            report["execution"] = {
                "ok": execution_ok,
                "verdict": vres.get("verdict"),
                "mutation_score": score,
                "strict": strict,
                "valid_mutants": vres.get("valid_mutants"),
                "caught_mutants": vres.get("caught_mutants"),
                "baseline_ok": baseline_ok,
                "suite_baseline_pass": baseline_ok,
                "baseline_tests": baseline_summary,
                "baseline_failing_tests": baseline_failing,
                "baseline_triage": baseline_triage,
                "baseline_failure_origin": baseline_origin,
                "audit_introduced_baseline_failure": (
                    baseline_origin == "audit_introduced"),
                "audit_changed_failing_tests": changed_failing,
                "audit_added_baseline_failing_tests": audit_added_failing,
                "pre_audit_baseline_ok": pre_baseline_ok,
                "pre_audit_baseline_failing_tests": pre_failing,
                "mutation_score_basis": "baseline_passing_tests_only",
                "mutation_scored_test_count": sum(
                    1 for t in test_entries
                    if bool((t.get("baseline") or {}).get("ok"))
                    and not t.get("flaky")),
                "conformance_ok": conformance_ok,
                "rejected_tests": rejected_tests,
                "static_recovery_exhausted": bool(
                    report.get("static_recovery_exhausted")),
                "static_recovery_feedback_used": bool(
                    report.get("static_recovery_feedback_used")),
                "all_invariants_tested": all_invariants_tested,
                "coverage": vres.get("coverage"),
                "problems": vres.get("problems") or [],
                "mutations": [{
                    "description": str(m.get("description") or ""),
                    "applied": bool(m.get("applied")),
                    "valid": bool(m.get("valid")),
                    "caught": bool(m.get("caught")),
                } for m in (vres.get("mutations") or [])
                    if isinstance(m, dict)],
                "tests": [{
                    "name": t.get("name"),
                    "guards": len(t.get("guards") or []),
                    "baseline_ok": bool((t.get("baseline") or {}).get("ok")),
                    "baseline_failure_kind": (
                        t.get("baseline_failure_kind")
                        or it.baseline_failure_kind(t)),
                    "flaky": bool(t.get("flaky")),
                } for t in test_entries],
            }
            report["baseline_triage"] = baseline_triage
            _execution_quality.attach_execution_quality_fields(
                report["execution"], vres)
            if report.get("diagnostic_only"):
                report["execution"]["diagnostic_only"] = True
                report["execution"]["diagnostic_execution_ok"] = execution_ok
                report["execution"]["diagnostic_verdict"] = vres.get("verdict")
                report["execution"]["ok"] = False
                report["execution"]["verdict"] = (
                    "invariant_static_recovery_exhausted_diagnostic")
                report["execution"]["diagnostic_only_failure"] = (
                    report.get("diagnostic_only_failure"))

        report["leakage"] = audit_leakage(
            case, sink, test_blind=test_blind,
            generated_tests=combined_tests)
        target_recovery_ok = not report.get("target_recovery", {}).get("count")
        report["target_recovery"]["ok"] = target_recovery_ok
        report["pass"] = bool(
            status == "satisfied"
            and not det_fails
            and report["contract"].get("ok")
            and report["invariants"].get("ok")
            and report["execution"].get("ok")
            and report["leakage"].get("ok")
            and target_recovery_ok)
        report["clarification_mode"] = (
            "clarification_assisted"
            if report.get("recovery", {}).get("answered") else "autonomous")
        report["strict_pass"] = bool(
            report["pass"] and report["execution"].get("strict"))
        _record_outcome(report)
        report["elapsed_s"] = round(time.time() - t0, 2)
        audit_final = generated_meta.get("test_audit") \
            if isinstance(generated_meta, dict) else None
        _attach_report_quality(report, tests=combined_tests,
                               audit_meta=audit_final)
        return report
    finally:
        report["failure_class"] = classify_failure(report)
        if own_root:
            shutil.rmtree(root, ignore_errors=True)


def _report_public_validation_quality(report: dict) -> dict:
    entries: list[dict] = []
    for entry in ((report.get("generated_tests") or {}).get(
            "per_invariant") or []):
        if not isinstance(entry, dict):
            continue
        pv = entry.get("public_validator")
        if isinstance(pv, dict) and isinstance(pv.get("static_quality"), dict):
            entries.append(pv["static_quality"])
    return _execution_quality.aggregate_public_validation_quality(entries)


def _attach_report_quality(report: dict, *, tests: object = None,
                           audit_meta: object = None) -> dict | None:
    """Attach additive quality profiles, scorecard and execution summary."""
    if not isinstance(report, dict):
        return None
    pv_quality = _report_public_validation_quality(report)
    report["public_validation_quality"] = pv_quality
    if not isinstance(report.get("execution"), dict):
        report["execution"] = {}
    scorecard = _execution_quality.report_quality_scorecard(
        report, tests=tests, audit_meta=audit_meta,
        public_validation_quality=pv_quality)
    report["quality_scorecard"] = scorecard
    report["execution"]["quality"] = (
        _execution_quality.execution_quality_summary(
            report.get("execution"), scorecard=scorecard, report=report))
    return scorecard


def classify_failure(report: dict) -> str | None:
    """Primary failure class for triage summaries (None for passing cases)."""
    if not report or report.get("pass"):
        return None
    abort = str(report.get("early_abort") or "")
    ex = report.get("execution") or {}
    if abort == "invariant_static_recovery_exhausted" \
            or ex.get("verdict") == "invariant_static_recovery_exhausted":
        return "static_recovery_exhausted"
    if abort == "invariant_conformance_failed":
        return "conformance_failure"
    if abort == "invariant_sizing_failed":
        return "sizing_failure"
    if abort == "invariant_static_validation_failed":
        return "static_validation_failure"
    if abort == "invariant_generation_failed":
        return "generation_failure"
    if abort == "planner_not_satisfied":
        return "planner_failure"
    if abort == "contract_or_invariant_rubric_failed":
        return "rubric_failure"
    if (report.get("leakage") or {}).get("ok") is False:
        return "leakage_failure"
    status = report.get("planner_status")
    if (status not in (None, "satisfied")
            or (report.get("contract") or {}).get("ok") is False
            or (report.get("invariants") or {}).get("ok") is False
            or report.get("design_check_failures")):
        return "planner_contract_rubric_failure"
    if ex.get("baseline_ok") is False:
        return "baseline_semantic_failure"
    cov = ex.get("coverage") or {}
    problems = " ".join(str(x) for x in (ex.get("problems") or []))
    if isinstance(cov, dict) and cov.get("target_reached") is False:
        return "coverage_failure"
    if "coverage" in problems.lower() and ex.get("ok") is False:
        return "coverage_failure"
    if ex.get("verdict") == "weak" or (
            ex.get("ok") is False and isinstance(ex.get("mutation_score"),
                                                 (int, float))):
        return "mutation_weakness"
    if not ex.get("ok"):
        reason = " ".join(str(x) for x in (
            report.get("planner_reason"), report.get("early_failure"),
            problems)).lower()
        if any(tok in reason for tok in ("transport", "server", "timeout",
                                         "connection", "reasoning")):
            return "server_generation_error"
    return "other"


def summarize_report(cases: list[dict]) -> dict:
    n = len(cases)
    scores = [c["execution"].get("mutation_score") for c in cases
              if isinstance(c["execution"].get("mutation_score"), (int, float))]
    clean_scores = [
        c["execution"].get("mutation_score") for c in cases
        if c.get("execution", {}).get("baseline_ok")
        and isinstance(c["execution"].get("mutation_score"), (int, float))]
    baseline_passed = 0
    baseline_failed = 0
    baseline_flaky = 0
    baseline_kinds: dict[str, int] = {}
    failure_classes: dict[str, int] = {}
    baseline_failure_origins: dict[str, int] = {}
    audit_introduced_baseline_failures = 0
    audit_changed_failing_tests = 0
    sizing_totals: dict[str, int] = {
        "deduped_tests": 0, "merged_intents": 0,
        "parameterized_functions": 0, "parameter_rows": 0,
        "duplicate_intents": 0, "uncovered_obligations": 0,
        "uncovered_hints": 0, "obligation_count": 0,
        "distinct_intent_count": 0, "test_functions": 0,
    }
    static_recovery_cases = 0
    static_recovered_cases = 0
    static_recovery_exhausted_cases = 0
    static_recovery_extra_attempts = 0
    quality_tier_counts = {name: 0 for name in ("Q0", "Q1", "Q2", "Q3")}
    quality_scored_cases = 0
    clean_mutation_scores: list[float] = []
    body_coverage_values: list[float] = []
    branch_coverage_values: list[float] = []
    unique_killer_values: list[int] = []
    mutation_timeout_total = 0
    mutation_infra_error_total = 0
    mutation_import_error_total = 0
    mutation_collection_error_total = 0
    for case in cases:
        failure_class = case.get("failure_class") or classify_failure(case)
        if failure_class:
            failure_classes[failure_class] = failure_classes.get(
                failure_class, 0) + 1
        if (case.get("invariant_recovery_mode") == "static"
                or (case.get("generated_tests") or {}).get("recovery_mode")
                == "static"):
            static_recovery_cases += 1
        recovered_any = False
        exhausted_case = bool(case.get("static_recovery_exhausted"))
        execution = case.get("execution") or {}
        row_quality = _execution_quality.row_quality_metrics(case)
        tier = row_quality.get("quality_tier")
        if tier in quality_tier_counts:
            quality_tier_counts[tier] += 1
        if isinstance(case.get("quality_scorecard"), dict):
            quality_scored_cases += 1
        clean_score = row_quality.get("mutation_score_clean")
        if isinstance(clean_score, (int, float)) and not isinstance(
                clean_score, bool):
            clean_mutation_scores.append(float(clean_score))
        body_value = row_quality.get("coverage_body_ratio")
        if isinstance(body_value, (int, float)) and not isinstance(
                body_value, bool):
            body_coverage_values.append(float(body_value))
        branch_value = row_quality.get("coverage_branch_ratio")
        if isinstance(branch_value, (int, float)) and not isinstance(
                branch_value, bool):
            branch_coverage_values.append(float(branch_value))
        killers = row_quality.get("mutation_unique_killers")
        if isinstance(killers, int) and not isinstance(killers, bool):
            unique_killer_values.append(killers)
        mutation_timeout_total += int(
            row_quality.get("mutation_timeout_count") or 0)
        mutation_infra_error_total += int(
            row_quality.get("mutation_infra_error_count") or 0)
        mutation_import_error_total += int(
            row_quality.get("mutation_import_error_count") or 0)
        mutation_collection_error_total += int(
            row_quality.get("mutation_collection_error_count") or 0)
        origin = execution.get("baseline_failure_origin")
        if origin:
            baseline_failure_origins[str(origin)] = (
                baseline_failure_origins.get(str(origin), 0) + 1)
        if execution.get("audit_introduced_baseline_failure"):
            audit_introduced_baseline_failures += 1
        audit_changed_failing_tests += len(
            execution.get("audit_changed_failing_tests") or [])
        bt = execution.get("baseline_tests") or {}
        if isinstance(bt, dict):
            baseline_passed += int(bt.get("passed") or 0)
            baseline_failed += int(bt.get("failed") or 0)
            baseline_flaky += int(bt.get("flaky_excluded") or 0)
            for kind, count in (bt.get("failure_kinds") or {}).items():
                baseline_kinds[str(kind)] = baseline_kinds.get(str(kind), 0) \
                    + int(count or 0)
        if not bt:
            failing = execution.get("baseline_failing_tests") or []
            baseline_failed += len(failing)
            for item in failing:
                if isinstance(item, dict):
                    kind = str(item.get("failure_kind") or "other")
                    baseline_kinds[kind] = baseline_kinds.get(kind, 0) + 1
            for test in execution.get("tests") or []:
                if isinstance(test, dict) and test.get("baseline_ok"):
                    baseline_passed += 1
        cross = ((case.get("generated_tests") or {}).get(
            "cross_invariant_dedupe") or {})
        if isinstance(cross, dict):
            sizing_totals["deduped_tests"] += int(
                cross.get("deduped_count", 0) or 0)
            sizing_totals["merged_intents"] += int(
                cross.get("merged_intents", 0) or 0)
        for entry in ((case.get("generated_tests") or {}).get("per_invariant")
                      or []):
            if not isinstance(entry, dict):
                continue
            static_meta = entry.get("static_recovery")
            if isinstance(static_meta, dict):
                static_recovery_extra_attempts += int(
                    static_meta.get("extra_attempts") or 0)
                if static_meta.get("recovered"):
                    recovered_any = True
                if static_meta.get("exhausted"):
                    exhausted_case = True
            stats = ((entry.get("test_sizing") or {}).get("stats") or {})
            if not isinstance(stats, dict):
                stats = {}
            sizing_totals["deduped_tests"] += int(
                stats.get("deduped_tests", entry.get("deduped_tests", 0)) or 0)
            sizing_totals["merged_intents"] += int(
                stats.get("merged_intents", entry.get("merged_intents", 0)) or 0)
            sizing_totals["parameterized_functions"] += int(
                stats.get("parameterized_functions", 0) or 0)
            sizing_totals["parameter_rows"] += int(
                stats.get("parameter_rows", 0) or 0)
            sizing_totals["duplicate_intents"] += int(
                stats.get("duplicate_intents", 0) or 0)
            sizing_totals["uncovered_obligations"] += int(
                stats.get("uncovered_clauses", 0) or 0)
            sizing_totals["uncovered_hints"] += int(
                stats.get("uncovered_hints", 0) or 0)
            sizing_totals["obligation_count"] += int(
                stats.get("obligation_count", 0) or 0)
            sizing_totals["distinct_intent_count"] += int(
                stats.get("distinct_intent_count", 0) or 0)
            sizing_totals["test_functions"] += int(
                stats.get("test_functions", 0) or 0)
        if recovered_any:
            static_recovered_cases += 1
        if exhausted_case:
            static_recovery_exhausted_cases += 1
    baseline_total = baseline_passed + baseline_failed
    conformance_failed = sum(
        1 for c in cases
        if c.get("execution", {}).get("verdict")
        == "invariant_conformance_failed"
        or c.get("early_abort") == "invariant_conformance_failed"
        or any(
            isinstance(e, dict) and e.get("conformance_ok") is False
            for e in ((c.get("generated_tests") or {}).get("per_invariant")
                      or [])))
    sizing_failed = sum(
        1 for c in cases
        if c.get("execution", {}).get("verdict") == "invariant_sizing_failed"
        or c.get("early_abort") == "invariant_sizing_failed")
    static_validation_failed = sum(
        1 for c in cases
        if c.get("execution", {}).get("verdict")
        == "invariant_static_validation_failed"
        or c.get("early_abort") == "invariant_static_validation_failed")
    diagnostic_cases = [c for c in cases if c.get("diagnostic_only")]
    return {
        "cases": n,
        "blind_cases": sum(
            1 for c in cases if c.get("evaluation_mode") == "blind"),
        "test_aware_cases": sum(
            1 for c in cases if c.get("evaluation_mode") == "test_aware"),
        "passed": sum(1 for c in cases if c.get("pass")),
        "failed": sum(1 for c in cases if not c.get("pass")),
        "planner_satisfied": sum(
            1 for c in cases if c.get("planner_status") == "satisfied"),
        "contract_ok": sum(1 for c in cases if c["contract"].get("ok")),
        "invariants_ok": sum(1 for c in cases if c["invariants"].get("ok")),
        "execution_enforced": sum(
            1 for c in cases if c["execution"].get("ok")),
        "execution_strict": sum(
            1 for c in cases if c["execution"].get("strict")),
        "baseline_ok": sum(
            1 for c in cases if c["execution"].get("baseline_ok")),
        "recovered": sum(1 for c in cases if c["recovery"].get("answered")),
        "autonomous_passed": sum(
            1 for c in cases if c.get("pass")
            and not c.get("recovery", {}).get("answered")),
        "clarification_assisted_passed": sum(
            1 for c in cases if c.get("pass")
            and c.get("recovery", {}).get("answered")),
        "strict_passed": sum(
            1 for c in cases if c.get("pass")
            and c.get("execution", {}).get("strict")),
        "nonstrict_passed": sum(
            1 for c in cases if c.get("pass")
            and not c.get("execution", {}).get("strict")),
        "clarification_stops": sum(
            1 for c in cases
            if c.get("planner_status") == "needs_clarification"),
        "unmatched_question_stops": sum(
            1 for c in cases
            if c.get("recovery", {}).get("unmatched_questions")),
        "expected_clarification_stops": sum(
            1 for c in cases
            if c.get("outcome") == "expected_clarification_stop"),
        "clarification_notes": sum(
            1 for c in cases if c.get("clarification_note")),
        "unexpected_autonomous_outcomes": sum(
            1 for c in cases
            if c.get("clarification_mode") == "autonomous"
            and c.get("autonomous_outcome_matches") is False),
        "unexpected_failures": sum(
            1 for c in cases
            if (not c.get("pass")
                and c.get("outcome") not in (
                    "expected_clarification_stop", "clarification_stop"))
            or (c.get("clarification_mode") == "autonomous"
                and c.get("autonomous_outcome_matches") is False)),
        "target_recovery_stops": sum(
            1 for c in cases
            if c.get("target_recovery", {}).get("count")),
        "strict_scores": sum(
            1 for c in cases if c.get("strict_pass")),
        "mean_mutation_score": round(sum(scores) / len(scores), 3)
        if scores else None,
        "mean_contract_score": round(
            sum(c["contract"].get("score", 0) for c in cases) / n, 3)
        if n else None,
        "mean_invariant_clause_ratio": round(
            sum(c["invariants"].get("clauses", {}).get("ratio", 0)
                for c in cases) / n, 3) if n else None,
        "generated_cases": sum(
            1 for c in cases
            if (c.get("generated_tests") or {}).get("source") == "model_chat"),
        "conformance_failed_cases": conformance_failed,
        "sizing_failed_cases": sizing_failed,
        "static_recovery_cases": static_recovery_cases,
        "static_recovered_cases": static_recovered_cases,
        "static_recovery_exhausted_cases": static_recovery_exhausted_cases,
        "static_recovery_extra_attempts": static_recovery_extra_attempts,
        "static_validation_failed_cases": static_validation_failed,
        "diagnostic_only_cases": len(diagnostic_cases),
        "diagnostic_only_baseline_pass": sum(
            1 for c in diagnostic_cases
            if c.get("execution", {}).get("baseline_ok")),
        "diagnostic_only_mutation_scores": [
            c.get("execution", {}).get("mutation_score")
            for c in diagnostic_cases
            if isinstance(c.get("execution", {}).get("mutation_score"),
                          (int, float))],
        "baseline_clean_cases": sum(
            1 for c in cases if c.get("execution", {}).get("baseline_ok")),
        "baseline_passing_tests": baseline_passed,
        "baseline_failing_tests": baseline_failed,
        "baseline_flaky_tests": baseline_flaky,
        "baseline_test_pass_ratio": round(
            baseline_passed / baseline_total, 3) if baseline_total else 0.0,
        "baseline_failure_kinds": baseline_kinds,
        "baseline_failure_origins": baseline_failure_origins,
        "audit_introduced_baseline_failures":
            audit_introduced_baseline_failures,
        "audit_changed_failing_tests": audit_changed_failing_tests,
        "failure_classes": failure_classes,
        "mutation_score_basis": "baseline_passing_tests_only",
        "mean_mutation_score_baseline_clean_cases": round(
            sum(clean_scores) / len(clean_scores), 3) if clean_scores else None,
        "quality_tier_counts": quality_tier_counts,
        "quality_scored_cases": quality_scored_cases,
        "mean_mutation_score_clean": round(
            sum(clean_mutation_scores) / len(clean_mutation_scores), 3)
        if clean_mutation_scores else None,
        "clean_mutation_scored_cases": len(clean_mutation_scores),
        "mean_coverage_body_ratio": round(
            sum(body_coverage_values) / len(body_coverage_values), 3)
        if body_coverage_values else None,
        "coverage_body_measured_cases": len(body_coverage_values),
        "mean_coverage_branch_ratio": round(
            sum(branch_coverage_values) / len(branch_coverage_values), 3)
        if branch_coverage_values else None,
        "coverage_branch_measured_cases": len(branch_coverage_values),
        "mean_mutation_unique_killers": round(
            sum(unique_killer_values) / len(unique_killer_values), 3)
        if unique_killer_values else None,
        "mutation_unique_killer_total": sum(unique_killer_values),
        "mutation_timeout_count_total": mutation_timeout_total,
        "mutation_infra_error_count_total": mutation_infra_error_total,
        "mutation_import_error_count_total": mutation_import_error_total,
        "mutation_collection_error_count_total":
            mutation_collection_error_total,
        "invariant_sizing": sizing_totals,
        **sizing_totals,
    }


# ---------------------------------------------------------------------------
# CPU selftest (fake model = held-out reference plan + gold-tests payload)
# ---------------------------------------------------------------------------

def make_fake_planner(case: dict, prompt_sink: list[str] | None = None,
                      *, include_visible_tests: bool = True):
    reqs = reference_requirements(case)
    contract = reference_contract(case)
    invs = reference_invariants(case)
    tests = reference_tests(case, include_visible_tests)
    phases = reference_phases(case, reqs, tests)

    def reply(obj):
        return {"content": json.dumps(obj), "timings": {}}

    def chat(messages, n):
        if prompt_sink is not None:
            prompt_sink.append("\n".join(str(m.get("content") or "")
                                         for m in (messages or [])))
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return reply({"requirements": reqs})
        if "co-designing the PUBLIC API CONTRACT" in system:
            return reply({"api_contract": contract, "invariants": invs})
        if "white-box and black-box" in system:
            return reply({"tests": tests})
        if "planning the phases" in system:
            return reply({"phases": phases, "invariants": invs})
        if "reviewing a design" in system:
            return reply({"verdict": "aligned", "issues": [],
                          "questions": []})
        if "repairing a design" in system:
            return reply({"invariants": invs})
        return reply({})

    def planner(ws, task, clarifications=None):
        return design.run_design_stage(
            ws, task, chat, clarifications=clarifications,
            supervisor=True, max_rounds=1)
    planner.planner_source = "fake_reference"
    return planner


def gold_test_chat(case: dict, prompt_sink: list[str] | None = None):
    invs = it.normalize_invariants(reference_invariants(case))
    clause_ids: list[str] = []
    all_ids: list[str] = []
    for inv in invs:
        for ob in ic_mod.statement_obligations(inv):
            oid = str(ob.get("id") or "").strip()
            if not oid:
                continue
            all_ids.append(oid)
            if ob.get("kind") == "clause":
                clause_ids.append(oid)
    cover_default = clause_ids or all_ids
    gold_tests: list[dict] = []
    for idx, raw_test in enumerate(case.get("gold_tests") or []):
        if not isinstance(raw_test, dict):
            continue
        entry = copy.deepcopy(raw_test)
        if cover_default:
            entry.setdefault("covers", list(cover_default))
        entry.setdefault("intent", f"selftest:{idx + 1}")
        entry.setdefault("group", f"selftest:{idx + 1}")
        gold_tests.append(entry)
    payload = {"tests": gold_tests, "mutations": []}
    content = json.dumps(payload)

    def chat(messages, n):
        if prompt_sink is not None:
            prompt_sink.append("\n".join(str(m.get("content") or "")
                                         for m in (messages or [])))
        return {"content": content, "timings": {"predicted_n": len(content)}}
    return chat


def run_selftest(cases: list[dict] | None = None,
                 run_root: Path | str | None = None,
                 min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
                 min_valid_mutants: int = DEFAULT_MIN_VALID_MUTANTS,
                 evaluation_mode: str = "test_aware") -> dict:
    cases = cases if cases is not None else discover_cases()
    own_root = run_root is None
    root = Path(run_root) if run_root is not None else Path(
        tempfile.mkdtemp(prefix="design_heldout_selftest_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        results = []
        for case in cases:
            sub = root / case["id"]
            sub.mkdir(parents=True, exist_ok=True)
            sink: list[str] = []
            results.append(run_case(
                case, planner_fn=make_fake_planner(
                    case, sink,
                    include_visible_tests=evaluation_mode != "blind"),
                test_chat_fn=gold_test_chat(case, sink),
                run_root=sub, prompt_sink=sink, mode="selftest",
                evaluation_mode=evaluation_mode,
                min_mutation_score=min_mutation_score,
                min_valid_mutants=min_valid_mutants))
        return {"mode": "selftest", "evaluation_mode": evaluation_mode,
                "cases": results,
                "summary": summarize_report(results)}
    finally:
        if own_root:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# live HTTP mode (run the server under gpuq)
# ---------------------------------------------------------------------------

def http_chat(port: int, messages: list[dict], n_predict: int,
              model: str | None = None, timeout: float = 1800.0) -> dict:
    body = {
        "model": model or os.environ.get("HARNESS_CHAT_MODEL", "local-model"),
        "messages": messages,
        "max_tokens": int(n_predict),
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = (data.get("choices") or [{}])[0] if isinstance(data, dict) else {}
    msg = choice.get("message") or {}
    return {"content": msg.get("content") or "",
            "timings": data.get("timings") or {},
            "finish_reason": choice.get("finish_reason"),
            "wall_s": round(time.time() - t0, 3)}


def _live_model_chat(port: int, messages: list[dict], n_predict: int,
                     model: str | None = None, *,
                     enable_thinking: bool | None = None) -> dict:
    import longscope_twoagent as ta
    from harness.runtime.transport import ChatOptions
    if model or enable_thinking is not None:
        opts = ChatOptions(model=model, enable_thinking=enable_thinking)
        return ta.chat_for_design(port, messages, n_predict, timeout=3600,
                                  options=opts)
    return ta.chat_for_design(port, messages, n_predict, timeout=3600)


def make_live_planner(port: int, model: str | None = None,
                      prompt_sink: list[str] | None = None):
    def planner(ws, task, clarifications=None):
        import longscope_twoagent as ta

        def chat(messages, n):
            meta = design.current_stage_metadata()
            role_name = str(meta.get("role") or "planner")
            stage_name = str(meta.get("stage") or "design stage")
            is_supervisor = (role_name == "supervisor"
                             or stage_name.startswith("alignment"))
            think = False if is_supervisor else None

            def call(mm, nnn):
                return _live_model_chat(
                    port, mm, nnn, model, enable_thinking=think)

            return _wrap_chat(
                lambda msgs, nn: ta.chat_messages_with_tools(
                    ws, msgs, nn, call,
                    stage=("alignment review" if is_supervisor
                           else "design stage"),
                    role=("supervisor" if is_supervisor else "designer")),
                prompt_sink)(messages, n)
        return design.run_design_stage(
            ws, task, chat, clarifications=clarifications,
            supervisor=os.environ.get("HARNESS_DESIGN_SUPERVISOR", "1") != "0",
            max_rounds=int(os.environ.get("HARNESS_DESIGN_ROUNDS", "3")),
            fanout=int(os.environ.get("HARNESS_DESIGN_FANOUT", "8")))
    return planner


def _thinking_mode(value: object) -> str:
    """Resolve initial thinking mode: ``on``, ``off``, or ``recovery``."""
    if isinstance(value, bool):
        return "on" if value else "off"
    raw = str(value if value is not None else
              os.environ.get("INVARIANT_THINKING", "0")).strip().lower()
    if raw in ("recovery", "selective", "static-recovery"):
        return "recovery"
    return "off" if raw in ("0", "false", "no", "off", "") else "on"


def make_live_test_chat(port: int, model: str | None = None,
                        prompt_sink: list[str] | None = None, *,
                        thinking: bool | str | None = None,
                        resume: bool | None = None,
                        reasoning_budget: int | None = None,
                        reasoning_budget_message: str | None = None,
                        seed: int | None = None):
    mode = _thinking_mode(thinking)
    thinking_state = {"enabled": mode == "on"}
    try:
        seed_value = int(seed if seed is not None
                         else os.environ.get("INVARIANT_SEED", "0"))
    except (TypeError, ValueError):
        seed_value = 0
    if resume is None:
        resume = os.environ.get("INVARIANT_RESUME", "1") != "0"
    else:
        resume = bool(resume)
    if reasoning_budget is None:
        budget_tokens = it.invariant_reasoning_budget()
    else:
        try:
            budget_tokens = max(0, int(reasoning_budget))
        except (TypeError, ValueError):
            budget_tokens = it.invariant_reasoning_budget()
    if reasoning_budget_message is None:
        budget_message = it.invariant_reasoning_budget_message()
    else:
        budget_message = str(reasoning_budget_message).strip()
    budget_tokens_value = int(budget_tokens)
    budget_message_value = str(budget_message)

    def _thinking_now() -> bool:
        return bool(thinking_state["enabled"])

    def _budget_kwargs():
        if not _thinking_now():
            return {}
        return {"reasoning_budget_tokens": budget_tokens,
                "reasoning_budget_message": budget_message}

    def chat(messages, n):
        return it.http_chat(port, messages, n, temperature=0.3, top_k=20,
                            seed=seed_value, thinking=_thinking_now(),
                            model=model, **_budget_kwargs())

    def continue_message(previous_message_id, n):
        return it.http_chat_continue(
            port, previous_message_id, n, temperature=0.3, top_k=20,
            seed=seed_value, thinking=_thinking_now(), model=model,
            **_budget_kwargs())

    def set_recovery_phase(phase: str):
        phase = str(phase or "").lower()
        if mode == "recovery":
            thinking_state["enabled"] = phase in ("recovery", "fresh")
        elif mode == "on":
            thinking_state["enabled"] = True
        else:
            thinking_state["enabled"] = False

    def chat_with_reasoning(messages, n, budget_tokens=None,
                            budget_message=None):
        try:
            b_tokens = max(0, int(budget_tokens)) if budget_tokens is not None \
                else budget_tokens_value
        except (TypeError, ValueError):
            b_tokens = budget_tokens_value
        msg = (str(budget_message).strip()
               if budget_message is not None else budget_message_value)
        return it.http_chat(
            port, messages, n, temperature=0.3, top_k=20,
            seed=seed_value, thinking=True, model=model,
            reasoning_budget_tokens=b_tokens,
            reasoning_budget_message=msg)

    chat.set_recovery_phase = set_recovery_phase
    chat.chat_with_reasoning = chat_with_reasoning
    if resume:
        chat.continue_message = continue_message
    return _wrap_chat(chat, prompt_sink)


def run_live(cases: list[dict] | None = None, *, port: int,
             model: str | None = None, answers_dir: Path | str | None = None,
             run_root: Path | str | None = None, mode: str = "auto",
             evaluation_mode: str | None = None,
             min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
             min_valid_mutants: int = DEFAULT_MIN_VALID_MUTANTS,
             fail_fast: bool = True, parallel: int = 1) -> dict:
    cases = cases if cases is not None else discover_cases()
    evaluation_mode = _evaluation_mode(
        evaluation_mode if evaluation_mode is not None
        else DEFAULT_EVALUATION_MODE)
    os.environ.setdefault("HARNESS_DESIGN_REASONING_EXTRA", "4096")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    root = Path(run_root) if run_root is not None else (
        BUILDCHAIN / "design_heldout_runs" / stamp)
    root.mkdir(parents=True, exist_ok=True)
    import agent_log as _alog

    def run_case_at(case: dict) -> dict:
        sub = root / case["id"]
        sub.mkdir(parents=True, exist_ok=True)
        sink: list[str] = []
        answer_paths: list[Path] = []
        if answers_dir:
            ad = Path(answers_dir)
            answer_paths = [ad / f"{case['id']}.json",
                            ad / f"{case['id']}.answers.json"]
        provider = None
        if answer_paths:
            def provider(c, status, res, paths=answer_paths):
                for p in paths:
                    if p.is_file():
                        return p
                return None
        _alog.configure(sub / "agent_log")
        try:
            return run_case(
                case, planner_fn=make_live_planner(port, model, sink),
                test_chat_fn=make_live_test_chat(port, model, sink),
                answer_provider=provider, mode=mode,
                evaluation_mode=evaluation_mode, run_root=sub,
                prompt_sink=sink,
                min_mutation_score=min_mutation_score,
                min_valid_mutants=min_valid_mutants, fail_fast=fail_fast)
        finally:
            _alog.reset()

    par = max(1, int(parallel))
    if fail_fast:
        par = 1
    results: list[dict | None] = [None] * len(cases)
    early_stopped = None
    if par <= 1:
        for idx, case in enumerate(cases):
            case_report = run_case_at(case)
            results[idx] = case_report
            if fail_fast and case_report.get("early_abort"):
                early_stopped = case["id"]
                break
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=min(par, len(cases))) as ex:
            futs = {ex.submit(run_case_at, case): idx
                    for idx, case in enumerate(cases)}
            for fut in as_completed(futs):
                results[futs[fut]] = fut.result()
    final_results = [r for r in results if isinstance(r, dict)]
    report = {"mode": "live", "run_root": str(root),
              "evaluation_mode": evaluation_mode, "parallel": par,
              "cases": final_results,
              "summary": summarize_report(final_results)}
    if early_stopped:
        report["early_stopped"] = early_stopped
        report["requested_cases"] = len(cases)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _select_cases(all_cases: list[dict], only: str) -> list[dict]:
    """Select cases by exact id, explicit glob, or unique id prefix.

    Ambiguous prefixes/tokens are rejected instead of silently matching many
    cases; explicit globs (e.g. ``H6*``) remain available for groups.
    """
    wanted = [x.strip() for x in str(only or "").split(",") if x.strip()]
    if not wanted:
        return list(all_cases)
    selected_ids: set[str] = set()
    for token in wanted:
        exact = [c for c in all_cases if c["id"] == token]
        if exact:
            matches = exact
        elif any(ch in token for ch in "*?["):
            matches = [c for c in all_cases
                       if fnmatch.fnmatchcase(c["id"], token)]
            if not matches:
                raise ValueError(f"glob {token!r} matched no held-out cases")
        else:
            matches = [c for c in all_cases if c["id"].startswith(token)]
            if not matches:
                raise ValueError(f"no held-out case matches {token!r}")
            if len(matches) > 1:
                ids = ", ".join(c["id"] for c in matches)
                raise ValueError(
                    f"ambiguous case prefix {token!r} matches: {ids}; "
                    "use an exact id or explicit glob")
        selected_ids.update(c["id"] for c in matches)
    return [c for c in all_cases if c["id"] in selected_ids]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--answers-dir", default=None)
    ap.add_argument("--mode", choices=("auto", "autonomous", "recovery"),
                    default="auto")
    ap.add_argument("--evaluation-mode",
                    choices=("blind", "test_aware"),
                    default=DEFAULT_EVALUATION_MODE,
                    help="blind: no test/gold/evaluation feedback to model; "
                         "test_aware: legacy diagnostic comparison")
    ap.add_argument("--only", default="")
    ap.add_argument("--test-audit", action="store_true",
                    help="enable pre-freeze adversarial test audit/revision")
    ap.add_argument("--invariant-recovery", choices=("none", "static"),
                    default=None,
                    help="blind static-diagnostic invariant test recovery")
    ap.add_argument("--static-recovery-rounds", type=int, default=None,
                    help="max blind static recovery turns")
    ap.add_argument("--evaluate-exhausted-recovery", action="store_true",
                    help="evaluate exhausted recovery artifacts for diagnostics "
                         "only (never counts as a pass)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-mutation-score", type=float,
                    default=DEFAULT_MIN_MUTATION_SCORE)
    ap.add_argument("--min-valid-mutants", type=int,
                    default=DEFAULT_MIN_VALID_MUTANTS)
    args = ap.parse_args(argv)
    if args.test_audit:
        os.environ["DESIGN_HELDOUT_TEST_AUDIT"] = "1"
    if args.invariant_recovery:
        os.environ["DESIGN_HELDOUT_INVARIANT_RECOVERY"] = \
            args.invariant_recovery
    if args.static_recovery_rounds is not None:
        os.environ["DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS"] = \
            str(args.static_recovery_rounds)
    if args.evaluate_exhausted_recovery:
        os.environ["DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY"] = "1"
    try:
        cases = _select_cases(discover_cases(), args.only)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.discover:
        for c in cases:
            print(c["id"], "|", c["title"], "| specs=", len(c["spec"]),
                  "| visible=", len(c["visible_tests"]),
                  "| heldout_mutants=", len(c["gold_mutations"]))
        return 0
    if args.dry_run:
        print(json.dumps([{
            "id": c["id"], "title": c["title"], "spec": c["spec"],
            "required_files": c["required_files"],
            "visible_test_paths": [v["rel"] for v in c["visible_tests"]],
        } for c in cases], indent=1))
        return 0
    if args.selftest:
        report = run_selftest(
            cases, min_mutation_score=args.min_mutation_score,
            min_valid_mutants=args.min_valid_mutants,
            evaluation_mode=args.evaluation_mode)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=1),
                                      encoding="utf-8")
        print(json.dumps(report["summary"], indent=1))
        for c in report["cases"]:
            print(f"{c['id']}: pass={c['pass']} status={c['planner_status']} "
                  f"contract={c['contract']['ok']} invariants={c['invariants']['ok']} "
                  f"execution={c['execution'].get('ok')} "
                  f"score={c['execution'].get('mutation_score')} "
                  f"strict={c['execution'].get('strict')}")
        return 0 if report["summary"]["failed"] == 0 else 1
    if args.run:
        if not args.port:
            print("--run requires --port (use gpuq to start the server)",
                  file=sys.stderr)
            return 2
        report = run_live(
            cases, port=args.port, model=args.model,
            answers_dir=args.answers_dir, mode=args.mode,
            evaluation_mode=args.evaluation_mode,
            min_mutation_score=args.min_mutation_score,
            min_valid_mutants=args.min_valid_mutants)
        out = Path(args.out) if args.out else (
            Path(report["run_root"]) / "report.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report["summary"], indent=1))
        print("WROTE", out)
        unexpected = report["summary"].get(
            "unexpected_failures", report["summary"]["failed"])
        return 0 if unexpected == 0 else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
