"""Composite public-only pre-freeze validator for blind generated tests."""
from __future__ import annotations

from ..prompts import ast_problems
from . import contract_conformance as conformance_mod
from . import assertion_quality, case_coverage, constraint_model
from . import deterministic_semantics
from . import exercised_coverage, negative_isolation, partition_templates
from . import local_attribute_guards
from . import logic_verifier
from . import public_contract_checks
from . import public_rules, pytest_static, runtime_guards
from . import test_preflight, test_quality, test_preprocess, test_sizing


def _disabled_gate(kind: str) -> dict:
    if kind == "partition":
        return {"ok": True, "blocking": [], "warnings": [],
                "stats": {"disabled": True, "obligations": 0,
                          "satisfied": 0, "missing": 0,
                          "blocking": 0, "warnings": 0},
                "obligations": []}
    if kind == "exercised":
        return {"ok": True, "blocking": [], "warnings": [],
                "stats": {"enabled": False, "exports": 0, "clauses": 0},
                "exports": [], "clauses": []}
    stats = {key: 0 for key in (
        "domains", "domains_with_observations", "authoritative_predicates",
        "advisory_predicates", "observations", "positive_observations",
        "negative_observations", "concrete_negatives", "unresolved_negatives",
        "undecided_evaluations", "isolated_predicates", "masked_predicates",
        "missing_predicates", "subsumed_predicates", "witnesses_synthesized",
        "findings_truncated", "warnings_truncated")}
    stats["enabled"] = False
    return {"ok": True, "blocking": [], "warnings": [], "stats": stats,
            "predicates": []}


def _fresh_preflight_blocking(items: list, existing: list) -> list:
    prior: dict[str, list[str]] = {}
    for issue in existing:
        if isinstance(issue, dict) \
                and issue.get("rule") == "contradictory_result_assertions":
            prior.setdefault(str(issue.get("test") or ""), []).append(
                str(issue.get("message") or ""))
    out: list = []
    for item in items:
        if isinstance(item, dict) \
                and item.get("rule") == "contradictory_result_assertions":
            values = [str(v) for v in item.get("conflicting_values") or []]
            messages = prior.get(str(item.get("test") or ""), [])
            if values and any(all(value in message for value in values)
                              for message in messages):
                continue
        out.append(item)
    return out


def validate_public_tests(tests: list[dict], *, invariant: dict | None = None,
                          contract: object = None, invariants: object = None,
                          features: dict[str, bool] | None = None,
                          require_metadata: bool = False,
                          verifier_provider: object = None,
                          verifier_config: object = None,
                          verifier_cache: object = None) -> dict:
    feats = features or {}
    inv_list = (list(invariants) if isinstance(invariants, (list, tuple))
                else [invariants] if isinstance(invariants, dict) else [])
    pre = test_preprocess.preprocess_public_tests(tests, contract)
    processed = list(pre.get("tests") or [])
    blocking: list[dict] = list(pre.get("issues") or [])
    warnings: list[dict] = []

    local_attr_res: list[dict] = []
    local_attr_messages: dict[str, set[str]] = {}
    for test in processed:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name") or "test")
        issues = local_attribute_guards.local_attribute_problems(
            str(test.get("code") or ""), name).get("blocking") or []
        local_attr_res.extend(issues)
        local_attr_messages.setdefault(name, set()).update(
            str(item.get("message") or "") for item in issues)
    blocking.extend(local_attr_res)

    guard_errors: list[dict] = []
    for test in processed:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name") or "test")
        skip = local_attr_messages.get(name, set())
        probs = [p for p in ast_problems(str(test.get("code") or ""))
                 if p not in skip]
        if probs:
            guard_errors.append({"name": name, "guards": probs})
            for problem in probs:
                blocking.append({"test": name, "rule": "ast_guard",
                                 "message": problem})

    ps = pytest_static.pytest_static_problems(processed)
    blocking.extend(ps.get("blocking") or [])
    warnings.extend(ps.get("warnings") or [])

    runtime_blocks: list[dict] = []
    runtime_warnings: list[dict] = []
    for test in processed:
        if not isinstance(test, dict):
            continue
        res = runtime_guards.runtime_guard_problems(
            str(test.get("code") or ""), str(test.get("name") or "test"))
        runtime_blocks.extend(res.get("blocking") or [])
        runtime_warnings.extend(res.get("warnings") or [])
    blocking.extend(runtime_blocks)
    warnings.extend(runtime_warnings)

    quality = test_quality.test_quality_problems(processed)
    blocking.extend(quality.get("blocking") or [])
    warnings.extend(quality.get("warnings") or [])

    rules = public_rules.public_contract_rule_problems(processed, contract)
    blocking.extend(rules.get("blocking") or [])
    warnings.extend(rules.get("warnings") or [])

    assertion_quality_res = assertion_quality.assertion_quality_problems(
        processed, contract, invariant)
    warnings.extend(assertion_quality_res.get("warnings") or [])

    deterministic_res = deterministic_semantics.deterministic_semantic_problems(
        processed, contract, inv_list)
    blocking.extend(deterministic_res.get("blocking") or [])
    warnings.extend(deterministic_res.get("warnings") or [])

    conflict_res = public_contract_checks.public_contract_conflict_problems(
        processed, contract, inv_list)
    blocking.extend(conflict_res.get("blocking") or [])
    warnings.extend(conflict_res.get("warnings") or [])

    preflight_features = dict(feats)
    preflight_features.setdefault("parametrize_schema", False)
    preflight_res = test_preflight.preflight_tests(
        processed, contract=contract, invariants=inv_list,
        invariant=invariant, features=preflight_features)
    blocking.extend(_fresh_preflight_blocking(
        list(preflight_res.get("blocking") or []), blocking))
    warnings.extend(preflight_res.get("warnings") or [])

    sizing_res = None
    conf_res = None
    accepted = list(processed)
    if tests and invariant is not None and feats.get("sizing"):
        sizing_res = test_sizing.check_test_sizing(
            accepted, [invariant], require_metadata=require_metadata,
            contract=contract)
        accepted = list(sizing_res.get("tests") or [])
        blocking.extend(sizing_res.get("blocking") or [])
        warnings.extend(sizing_res.get("warnings") or [])
    if tests and contract is not None and feats.get("conformance"):
        conf_res = conformance_mod.check_test_conformance(
            accepted, contract, inv_list)
        blocking.extend(conf_res.get("blocking") or [])
        warnings.extend(conf_res.get("warnings") or [])

    effective_verifier_config = verifier_config
    if effective_verifier_config is None and verifier_provider is not None:
        effective_verifier_config = logic_verifier.LogicVerifierConfig.from_env()
    logic_res = logic_verifier.verify_tests_public(
        accepted, contract=contract, invariants=inv_list,
        provider=verifier_provider, config=effective_verifier_config,
        cache=verifier_cache,
        skip_tests={str(item.get("test")) for item in blocking
                    if isinstance(item, dict) and item.get("test")})
    if logic_res.get("warnings"):
        warnings.extend(logic_res["warnings"])
    if logic_res.get("blocking"):
        blocking.extend(logic_res["blocking"])

    case_res = None
    has_inv = isinstance(invariant, dict) or bool(inv_list)
    # Phase 2 gates: default on for real contract+invariant contexts; explicit
    # bool feature keys override (False always disables, even with invariant
    # context).  Legacy contract-only calls with no invariant keep the
    # previous behavior unless a feature opts in.  A caller that explicitly
    # disables suite-level case_coverage (single-candidate guard precheck)
    # suppresses suite-wide gates unless a new feature is explicitly enabled.
    candidate_precheck = (
        feats.get("case_coverage") is False
        and feats.get("conformance") is False
        and feats.get("sizing") is False)
    suite_gate_context = has_inv and not candidate_precheck

    def _gate_decision(keys: tuple[str, ...]) -> str:
        vals = [feats.get(k) for k in keys if isinstance(feats.get(k), bool)]
        if any(v is False for v in vals):
            return "off"
        if any(v is True for v in vals):
            return "on"
        return "default"

    negative_dec = _gate_decision(("negative_isolation",))
    partition_dec = _gate_decision((
        "partition_coverage", "partition_templates", "partition"))
    exercised_dec = _gate_decision(("exercised_coverage",))
    negative_on = (suite_gate_context if negative_dec == "default"
                   else negative_dec == "on")
    partition_on = (suite_gate_context if partition_dec == "default"
                    else partition_dec == "on")
    exercised_on = (suite_gate_context if exercised_dec == "default"
                    else exercised_dec == "on")
    coverage_enabled = feats.get("case_coverage", has_inv)
    if tests and contract is not None and coverage_enabled:
        case_features = dict(feats)
        if partition_on:
            # The dedicated partition gate below reports these observations;
            # avoid duplicate/cascade diagnostics in case coverage.
            case_features["case_partition_obligations"] = False
        case_res = case_coverage.case_coverage_problems(
            accepted, contract, invariant=invariant,
            invariants=inv_list, features=case_features)
        blocking.extend(case_res.get("blocking") or [])
        warnings.extend(case_res.get("warnings") or [])

    def _gate_disabled(decision: str) -> bool:
        return (decision == "off" and has_inv and not candidate_precheck)

    negative_isolation_res = None
    if tests and isinstance(contract, dict):
        if negative_on:
            neg_invs = list(inv_list)
            if isinstance(invariant, dict) and invariant not in neg_invs:
                neg_invs.append(invariant)
            negative_isolation_res = \
                negative_isolation.negative_isolation_problems(
                    accepted, contract, neg_invs, features=feats)
            blocking.extend(negative_isolation_res.get("blocking") or [])
            warnings.extend(negative_isolation_res.get("warnings") or [])
        elif _gate_disabled(negative_dec):
            negative_isolation_res = _disabled_gate("negative")

    partition_coverage_res = None
    if tests and isinstance(contract, dict):
        if partition_on:
            partition_coverage_res = \
                partition_templates.partition_coverage_problems(
                    accepted, contract=contract, invariants=inv_list,
                    invariant=invariant, features=feats)
            blocking.extend(partition_coverage_res.get("blocking") or [])
            warnings.extend(partition_coverage_res.get("warnings") or [])
        elif _gate_disabled(partition_dec):
            partition_coverage_res = _disabled_gate("partition")

    exercised_coverage_res = None
    if tests and isinstance(contract, dict):
        if exercised_on:
            exercised_coverage_res = \
                exercised_coverage.exercised_coverage_problems(
                    accepted, contract=contract, invariants=inv_list,
                    invariant=invariant, features=feats)
            blocking.extend(exercised_coverage_res.get("blocking") or [])
            warnings.extend(exercised_coverage_res.get("warnings") or [])
        elif _gate_disabled(exercised_dec):
            exercised_coverage_res = _disabled_gate("exercised")

    if not tests:
        blocking.append({
            "test": "", "rule": "parse_or_empty",
            "message": "no parseable test JSON tests were produced"})
    # Deduplicate blocking issues after combining checks.
    seen: set[tuple] = set()
    unique: list[dict] = []
    for item in blocking:
        if not isinstance(item, dict):
            continue
        key = (item.get("test"), item.get("rule"), item.get("message"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    seen_warnings: set[tuple] = set()
    unique_warnings: list[dict] = []
    for item in warnings:
        if not isinstance(item, dict):
            unique_warnings.append(item)
            continue
        key = (item.get("test"), item.get("rule"), item.get("message"))
        if key in seen_warnings:
            continue
        seen_warnings.add(key)
        unique_warnings.append(item)
    return {
        "ok": not unique,
        "blocking": unique,
        "warnings": unique_warnings,
        "processed_tests": accepted,
        "changed": pre.get("changed") or [],
        "import_normalizations": pre.get("import_normalizations") or [],
        "guard_errors": guard_errors,
        "local_attribute_guards": {
            "ok": not local_attr_res, "blocking": local_attr_res},
        "logic_verifier": logic_res,
        "sizing": sizing_res,
        "conformance": conf_res,
        "pytest_static": ps,
        "runtime_guards": {
            "ok": not runtime_blocks, "blocking": runtime_blocks,
            "warnings": runtime_warnings},
        "test_quality": quality,
        "public_rules": rules,
        "assertion_quality": assertion_quality_res,
        "deterministic_semantics": deterministic_res,
        "public_contract_checks": conflict_res,
        "preflight": preflight_res,
        "case_coverage": case_res,
        "negative_isolation": negative_isolation_res,
        "partition_coverage": partition_coverage_res,
        "exercised_coverage": exercised_coverage_res,
        "public_semantics": constraint_model.describe_public_semantics(
            contract) if isinstance(contract, dict) else {},
    }
