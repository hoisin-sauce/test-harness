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
from harness.design import contract_eval as ce  # noqa: E402
from harness.design import semantic_lookup as sem  # noqa: E402
from harness.design import test_audit as test_audit_mod  # noqa: E402

DEFAULT_MIN_MUTATION_SCORE = float(
    os.environ.get("DESIGN_HELDOUT_MIN_MUTATION_SCORE", "0.5"))
DEFAULT_MIN_VALID_MUTANTS = int(
    os.environ.get("DESIGN_HELDOUT_MIN_VALID_MUTANTS", "3"))
DEFAULT_EVALUATION_MODE = os.environ.get(
    "DESIGN_HELDOUT_EVALUATION_MODE", "blind").strip().lower()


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


def match_clauses(clauses: list[dict], text: str) -> dict:
    low = str(text or "").lower().replace("==", "=")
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


def audit_leakage(case: dict, prompts: list[str] | None = None,
                  *, test_blind: bool = False) -> dict:
    public = json.dumps(hc.public_payload(case), sort_keys=True)
    prompt_blob = "\n".join(str(p) for p in (prompts or []))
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
            if name and name in prompt_blob:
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
            if name not in vis_names and name in blob:
                hits.append(f"gold_test_name:{name}")
    for mut in case.get("gold_mutations") or []:
        desc = str(mut.get("description") or "").strip()
        if len(desc) >= 8 and desc in blob:
            hits.append(f"mutant_description:{desc[:60]}")
    return {"ok": not hits, "hits": hits[:20]}


# ---------------------------------------------------------------------------
# invariant-test prompt (blind; contract comes from the planner output)
# ---------------------------------------------------------------------------

def build_invariant_prompt_fn(contract: object):
    contract_json = json.dumps(dc.normalize_contract(contract),
                               separators=(",", ":"), sort_keys=True)

    def prompt_fn(inv: dict, ws: Path, tests_per_invariant: int):
        msgs = it.build_generation_prompt(
            inv, ws, tests_per_invariant, include_source=False,
            include_api_card=False, include_exemplar=False,
            synthetic_source=False)
        user = msgs[1]["content"]
        block = (
            "API CONTRACT (binding; use exact module/symbol/signature/"
            "constant/exception/protocol names and defaults from this "
            "planner-created contract):\n" + contract_json
            + "\n\nINVARIANT UNDER TEST:\n" + str(inv.get("statement") or ""))
        marker = "Reply with the tests"
        if marker in user:
            user = user.replace(marker, block + "\n\n" + marker, 1)
        else:
            user = block + "\n\n" + user
        return [msgs[0], {"role": "user", "content": user}]
    return prompt_fn


def _wrap_chat(chat_fn, sink: list[str] | None):
    def wrapped(messages, n):
        if sink is not None:
            # Only system/user prompt content is audited for held-out
            # leakage; assistant turns are prior model output, not leaks.
            sink.append("\n".join(str(m.get("content") or "")
                                  for m in (messages or [])
                                  if str(m.get("role") or "") != "assistant"))
        return chat_fn(messages, n)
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
             fail_fast: bool = False) -> dict:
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
    own_root = run_root is None
    root = Path(run_root) if run_root is not None else Path(
        tempfile.mkdtemp(prefix="design_heldout_"))
    root.mkdir(parents=True, exist_ok=True)
    sink = prompt_sink if prompt_sink is not None else []
    report: dict = {"id": case["id"], "title": case["title"],
                    "scoring_mode": mode,
                    "evaluation_mode": evaluation_mode,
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

        def _finish_early(stage: str, detail: dict | None = None) -> dict:
            report["execution"] = _early_execution(stage, detail)
            report["leakage"] = audit_leakage(case, sink,
                                              test_blind=test_blind)
            report["clarification_mode"] = (
                "clarification_assisted"
                if report.get("recovery", {}).get("answered") else "autonomous")
            report["pass"] = False
            report["strict_pass"] = False
            _record_outcome(report)
            report["early_abort"] = stage
            report["early_failure"] = detail or {}
            report["elapsed_s"] = round(time.time() - t0, 2)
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
        generated_meta = {"source": "none", "per_invariant": []}
        combined_tests: list[dict] = []
        if norm_invs and test_chat_fn is not None:
            generated_meta["source"] = "model_chat"
            prompt_fn = build_invariant_prompt_fn(contract)
            wrapped_chat = _wrap_chat(test_chat_fn, sink)
            repair_rounds = 0 if test_blind else int(
                os.environ.get("DESIGN_HELDOUT_REPAIR_ROUNDS", "1"))
            generated_meta["repair_rounds"] = repair_rounds
            generated_meta["feedback_used"] = bool(
                (not test_blind) and repair_rounds > 0)
            generated_meta["mode"] = (
                "blind_one_shot" if test_blind else "test_aware")
            n_predict = int(os.environ.get(
                "DESIGN_HELDOUT_INVARIANT_N_PREDICT", "2400"))
            max_n_predict = int(os.environ.get(
                "DESIGN_HELDOUT_INVARIANT_MAX_PREDICT", "4800"))
            gen_work = root / "gen_work"
            gen_work.mkdir(parents=True, exist_ok=True)
            blind_ws = root / "blind_gen_ws"
            if test_blind:
                blind_ws.mkdir(parents=True, exist_ok=True)
            gen_details: dict = {}
            for inv in norm_invs:
                if test_blind:
                    gen_map = it.generate_once(
                        wrapped_chat, [inv], blind_ws, prompt_fn=prompt_fn,
                        fanout=1, n_predict=n_predict,
                        max_n_predict=max_n_predict,
                        retries=int(os.environ.get(
                            "DESIGN_HELDOUT_GENERATION_RETRIES", "0")))
                    rec = gen_map.get(inv["id"]) or {}
                else:
                    gen = it.generate_validated(
                        wrapped_chat, [inv], impl_ws, prompt_fn=prompt_fn,
                        fanout=1, n_predict=n_predict,
                        max_n_predict=max_n_predict,
                        repair_rounds=repair_rounds, repair_partial=True,
                        work_root=gen_work)
                    rec = gen.get(inv["id"]) or {}
                gen_details[inv["id"]] = rec
                tests = list((rec.get("generation") or {}).get("tests") or [])
                normalized_tests: list[dict] = []
                guard_errors: list[dict] = []
                for t in tests:
                    code = (str(t.get("code") or "") if test_blind else
                            it.normalize_test_imports(
                                str(t.get("code") or ""), inv, impl_ws))
                    probs = it.ast_problems(code)
                    if probs:
                        guard_errors.append({"name": t.get("name"),
                                             "guards": probs})
                    normalized_tests.append(dict(t, code=code))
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
                entry = {
                    "id": inv["id"], "n_tests": len(tests),
                    "error": rec.get("error"),
                    "repairs": rec.get("repairs") or [],
                    "salvaged_tests": (0 if test_blind else
                                       int(rec.get("salvaged_tests") or 0)),
                    "guards": guard_errors,
                    "baseline_ok": baseline_ok,
                }
                if baseline_tails:
                    entry["baseline_tails"] = baseline_tails
                generated_meta["per_invariant"].append(entry)
                combined_tests.extend(normalized_tests)
                try:
                    (root / "generated_tests.json").write_text(
                        json.dumps({"combined": combined_tests,
                                    "generated": gen_details,
                                    "per_invariant": generated_meta["per_invariant"]},
                                   indent=1, default=str), encoding="utf-8")
                except OSError:
                    pass
                if fail_fast and (not tests or guard_errors
                                  or baseline_ok is False):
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
            if combined_tests and test_audit_mod.enabled():
                audit_tests, audit_meta = test_audit_mod.run_test_audit(
                    wrapped_chat, list(case.get("spec") or []),
                    dc.normalize_contract(contract), norm_invs,
                    combined_tests, it.json_obj_lenient, it.ast_problems)
                combined_tests = audit_tests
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
                                  "mutations": case.get("gold_mutations") or []}}
            work_root = root / "work"
            work_root.mkdir(parents=True, exist_ok=True)
            vres = it.validate_one(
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
            report["execution"] = {
                "ok": execution_ok,
                "verdict": vres.get("verdict"),
                "mutation_score": score,
                "strict": strict,
                "valid_mutants": vres.get("valid_mutants"),
                "caught_mutants": vres.get("caught_mutants"),
                "baseline_ok": baseline_ok,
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
                    "flaky": bool(t.get("flaky")),
                } for t in test_entries],
            }

        report["leakage"] = audit_leakage(case, sink, test_blind=test_blind)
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
        return report
    finally:
        if own_root:
            shutil.rmtree(root, ignore_errors=True)


def summarize_report(cases: list[dict]) -> dict:
    n = len(cases)
    scores = [c["execution"].get("mutation_score") for c in cases
              if isinstance(c["execution"].get("mutation_score"), (int, float))]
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
    return planner


def gold_test_chat(case: dict, prompt_sink: list[str] | None = None):
    payload = {"tests": list(case.get("gold_tests") or []), "mutations": []}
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


def make_live_test_chat(port: int, model: str | None = None,
                        prompt_sink: list[str] | None = None):
    def chat(messages, n):
        return it.http_chat(port, messages, n, temperature=0.3, top_k=20,
                            seed=0, thinking=False, model=model)
    return _wrap_chat(chat, prompt_sink)


def run_live(cases: list[dict] | None = None, *, port: int,
             model: str | None = None, answers_dir: Path | str | None = None,
             run_root: Path | str | None = None, mode: str = "auto",
             evaluation_mode: str | None = None,
             min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
             min_valid_mutants: int = DEFAULT_MIN_VALID_MUTANTS,
             fail_fast: bool = True) -> dict:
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
    results = []
    early_stopped = None
    for case in cases:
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
            case_report = run_case(
                case, planner_fn=make_live_planner(port, model, sink),
                test_chat_fn=make_live_test_chat(port, model, sink),
                answer_provider=provider, mode=mode,
                evaluation_mode=evaluation_mode, run_root=sub,
                prompt_sink=sink,
                min_mutation_score=min_mutation_score,
                min_valid_mutants=min_valid_mutants, fail_fast=fail_fast)
        finally:
            _alog.reset()
        results.append(case_report)
        if fail_fast and case_report.get("early_abort"):
            early_stopped = case["id"]
            break
    report = {"mode": "live", "run_root": str(root),
              "evaluation_mode": evaluation_mode, "cases": results,
              "summary": summarize_report(results)}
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
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-mutation-score", type=float,
                    default=DEFAULT_MIN_MUTATION_SCORE)
    ap.add_argument("--min-valid-mutants", type=int,
                    default=DEFAULT_MIN_VALID_MUTANTS)
    args = ap.parse_args(argv)
    if args.test_audit:
        os.environ["DESIGN_HELDOUT_TEST_AUDIT"] = "1"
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
