"""Deterministic validation for optional public contract rules/examples."""
from __future__ import annotations

import re

from harness.design import contract_eval as _ce
from harness.invariant.support import public_rules as _pr


def derived_refs(statement: str, contract: dict) -> list[str]:
    refs: list[str] = []
    for e in contract.get("exports") or []:
        sym = str(e.get("symbol") or "").strip()
        if not sym:
            continue
        mod = str(e.get("module") or "").strip()
        patterns = [re.escape(sym)]
        tail = sym.rsplit(".", 1)[-1]
        if tail and tail != sym:
            patterns.append(re.escape(tail))
        if mod:
            patterns.append(re.escape(f"{mod}:{sym}"))
        for pat in patterns:
            if re.search(r"(?<![A-Za-z0-9_])" + pat + r"(?![A-Za-z0-9_])",
                         statement):
                if sym not in refs:
                    refs.append(sym)
                break
    return refs


def api_like_tokens(statement: str) -> list[str]:
    """Extract code-like API references from an invariant statement."""
    tokens: list[str] = []
    dotted = re.findall(
        r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b",
        statement)
    tokens.extend(dotted)
    calls = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", statement)
    tokens.extend(c for c in calls if "_" in c or c.endswith(("Error", "Exception")))
    allcaps = re.findall(r"\b([A-Z][A-Z0-9]*_[A-Z0-9_]+)\b", statement)
    tokens.extend(allcaps)
    camel = re.findall(r"\b([A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+)\b",
                       statement)
    tokens.extend(camel)
    out: list[str] = []
    for t in tokens:
        if t.lower() in ("e.g", "i.e"):
            continue
        if t not in out:
            out.append(t)
    return out


def rules_examples_problems(entry: dict, info: dict | None,
                            label: str) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []

    def add(rule: str, evidence: str) -> None:
        out.append((rule, label, evidence))

    rules = entry.get("rules")
    if rules is not None and not isinstance(rules, dict):
        add("contract_rule_syntax", "rules must be an object")
        rules = None
    rules_map = rules if isinstance(rules, dict) else {}
    formula = rules_map.get("formula", entry.get("formula"))
    if formula is not None and not isinstance(formula, str):
        add("contract_rule_syntax", "formula must be a string")
        formula = None
    param_names: list[str] = []
    if isinstance(info, dict):
        param_names = [str(p.get("name") or "") for p in info.get("params") or []
                       if isinstance(p, dict) and p.get("name")]
    formula_ok = bool(isinstance(formula, str) and formula.strip())
    if formula is not None:
        problems = _pr.formula_problems(formula, param_names)
        formula_ok = not problems
        for problem in problems:
            add("contract_rule_syntax", problem)
    examples = entry.get("examples", rules_map.get("examples"))
    if examples is None:
        return out
    if not isinstance(examples, list):
        add("contract_example_shape", "examples must be a list")
        return out
    if info is not None:
        all_params = {str(p.get("name") or "") for p in info.get("params") or []
                      if isinstance(p, dict) and p.get("name")}
        positional = [str(p.get("name") or "") for p in info.get("params") or []
                      if isinstance(p, dict)
                      and p.get("kind") in ("positional", "positional-only")]
    else:
        all_params = set()
        positional = []
    for ex_idx, ex in enumerate(examples, 1):
        if not isinstance(ex, dict) or "expected" not in ex:
            add("contract_example_shape",
                f"example {ex_idx} must be an object with an expected field")
            continue
        args = ex.get("args", [])
        kwargs = ex.get("kwargs", {})
        if not isinstance(args, list) or not isinstance(kwargs, dict):
            add("contract_example_shape",
                f"example {ex_idx} args must be a list and kwargs an object")
            continue
        if info is not None:
            if len(args) > len(positional):
                add("contract_example_shape",
                    f"example {ex_idx} supplies {len(args)} positional "
                    f"argument(s) but signature accepts {len(positional)}")
            for key in kwargs:
                if key not in all_params:
                    add("contract_example_shape",
                        f"example {ex_idx} uses unknown keyword {key!r}")
            if len(args) > len(positional) or any(
                    k not in all_params for k in kwargs):
                continue
        if formula_ok:
            env = _pr.bind_call_params(entry, list(args), dict(kwargs))
            actual, err = _pr.evaluate_formula(formula, env)
            if not err and not _ce.constant_values_equal(
                    actual, ex.get("expected")):
                add("contract_example_mismatch",
                    f"example {ex_idx} expected {ex.get('expected')!r} but "
                    f"formula {formula!r} evaluates to {actual!r}")
    return out
