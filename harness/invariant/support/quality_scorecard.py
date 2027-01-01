"""Additive versioned quality scorecard (Q0-Q3) for invariant evaluation.
The scorecard never mutates legacy reports and never changes legacy
``pass``/``strict_pass``/mutation-score fields. It computes an additive
``quality_scorecard`` mapping with explicit measured/unmeasured states:
Q0 legacy report; Q1 credible (baseline, clean outcomes, valid mutants, body
coverage, weak/vacuous assertions, combined suite pass when supplied);
Q2 strong (clean mutation threshold/strict, branch coverage, killer diversity,
source mutation/class coverage, plus optional polarity, obligation, partition,
and order-isolation gates when supplied); Q3 exhaustive (property/metamorphic
evidence, refactor stability, clean semantic audit when supplied).
Default thresholds are global generic constants (not task-specific).
"""
from __future__ import annotations
from . import mutant_outcomes as mo
from . import quality_metrics as qm
SCHEMA_VERSION = 1
TIERS = ("Q0", "Q1", "Q2", "Q3")
DEFAULT_THRESHOLDS = {
    "schema_version": SCHEMA_VERSION,
    "q1": {"require_baseline_ok": True, "require_clean_outcomes": True,
           "max_timeout_count": 0, "max_infra_error_count": 0,
           "min_valid_mutant_ratio": 0.8, "min_body_coverage": 0.5,
           "max_weak_assertion_ratio": 0.2},
    "q2": {"min_clean_mutation_score": 0.8, "require_clean_strict": False,
           "min_branch_coverage": 0.5, "min_unique_killers": 2,
           "min_distinct_kill_vectors": 2,
           "forbid_single_test_kills_all": True,
           "require_source_mutation": True,
           "min_source_mutation_score": 0.5,
           "min_source_mutation_class_ratio": 0.5,
           "min_source_mutation_classes": 1, "min_obligation_ratio": 1.0,
           "min_partition_ratio": 1.0},
    "q3": {"require_property_metamorphic": True,
           "require_refactor_stability": True,
           "require_semantic_audit": True},
}
def _clone(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _clone(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clone(v) for v in value]
    return value
def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}
def _int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
def _num(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except (TypeError, ValueError):
            return None
    return None
def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 3)
def _first_bool(*values: object) -> bool | None:
    for value in values:
        if isinstance(value, bool):
            return value
        if isinstance(value, dict):
            for key in ("ok", "pass", "passed", "baseline_ok"):
                if isinstance(value.get(key), bool):
                    return value[key]
    return None
def _merge_config(config: object) -> dict:
    merged = {"schema_version": SCHEMA_VERSION}
    for section in ("q1", "q2", "q3"):
        merged[section] = dict(DEFAULT_THRESHOLDS[section])
    overrides = _dict(config)
    for section in ("q1", "q2", "q3"):
        for key, value in _dict(overrides.get(section)).items():
            if isinstance(value, (bool, int, float, str)):
                merged[section][key] = value
    return merged
def _gate(level: str, name: str, status: str, value: object = None,
          threshold: object = None, reason: str = "") -> dict:
    return {"level": level, "name": name, "status": status, "value": value, "threshold": threshold, "reason": reason}
def _threshold_gate(level: str, name: str, value: object,
                    threshold: object, *, kind: str = "min",
                    measured: bool = True, unit: str = "") -> dict:
    if not measured or value is None:
        return _gate(level, name, "unmeasured", value, threshold,
                     f"{name} is unmeasured")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return _gate(level, name, "unmeasured", value, threshold,
                     f"{name} has no numeric value")
    limit = float(threshold) if isinstance(threshold, (int, float)) \
        and not isinstance(threshold, bool) else 0.0
    if kind == "max":
        ok = float(value) <= limit
        relation = "<=" if ok else ">"
    else:
        ok = float(value) >= limit
        relation = ">=" if ok else "<"
    reason = "" if ok else (f"{name}={value}{unit} {relation} threshold {threshold}{unit}")
    return _gate(level, name, "pass" if ok else "fail", value, threshold, reason)
# ---------------------------------------------------------------------------
# Input extraction helpers
# ---------------------------------------------------------------------------
def _first_of(sources: tuple, predicate) -> object:
    for source in sources:
        if isinstance(source, dict):
            for key in predicate[0]:
                value = source.get(key)
                if key in source and predicate[1](value):
                    return value
    return None
def _resolve_sources(report: object, execution: object, metrics: object,
                     tests: object, coverage: object,
                     coverage_targets: object, public_validation: object,
                     audit_meta: object) -> dict:
    metrics_in = _dict(metrics)
    report_d = _dict(report)
    execution_d = _dict(execution)
    if not execution_d:
        value = _first_of((metrics_in, report_d),
                          (("execution",), lambda v: isinstance(v, dict)))
        execution_d = _dict(value)
    if tests is None:
        value = _first_of((metrics_in, execution_d, report_d),
                          (("tests",), lambda v: isinstance(v, (list, tuple))))
        tests = value
    if coverage is None:
        value = _first_of((metrics_in, execution_d, report_d),
                          (("coverage",), lambda v: isinstance(v, dict)))
        coverage = value
    if coverage_targets is None:
        for source in (metrics_in, execution_d, report_d):
            for key in ("coverage_targets", "targets"):
                if source.get(key) is not None:
                    coverage_targets = source.get(key)
                    break
            if coverage_targets is not None:
                break
    if public_validation is None:
        value = _first_of(
            (metrics_in, report_d),
            (("public_validation", "public_validator"),
             lambda v: isinstance(v, dict)))
        public_validation = value
    if audit_meta is None:
        generated = _dict(report_d.get("generated_tests"))
        value = _first_of(
            (metrics_in, report_d, generated),
            (("audit_meta", "test_audit"),
             lambda v: isinstance(v, dict)))
        audit_meta = value
    records = None
    for source in (execution_d, metrics_in, report_d):
        if isinstance(source.get("mutations"), (list, tuple)):
            records = source.get("mutations")
            break
    return {"execution": execution_d, "report": report_d,
            "metrics_in": metrics_in, "tests": tests,
            "coverage": coverage, "coverage_targets": coverage_targets,
            "public_validation": public_validation,
            "audit_meta": audit_meta, "mutation_records": records}
def _derive_baseline_ok(execution: dict, report: dict,
                        tests: object) -> bool | None:
    for key in ("baseline_ok", "suite_baseline_pass"):
        for source in (execution, report):
            if isinstance(source.get(key), bool):
                return source[key]
    entries = [t for t in tests if isinstance(t, dict)] \
        if isinstance(tests, (list, tuple)) else []
    if not entries:
        return None
    seen = False
    for entry in entries:
        if entry.get("guards") or entry.get("flaky"):
            return False
        ok = entry.get("baseline_ok")
        if not isinstance(ok, bool) and isinstance(entry.get("baseline"), dict):
            ok = entry["baseline"].get("ok")
        if isinstance(ok, bool):
            seen = True
            if not ok:
                return False
    return True if seen else None
def _derive_combined_suite_pass(execution: dict, report: dict,
                                metrics_in: dict) -> tuple[bool | None, bool]:
    for source in (execution, metrics_in, report):
        if "combined_suite_pass" in source:
            value = source.get("combined_suite_pass")
            if isinstance(value, bool):
                return value, True
            if isinstance(value, dict):
                for key in ("ok", "pass", "passed"):
                    if isinstance(value.get(key), bool):
                        return value[key], True
                if value.get("measured") is False:
                    return None, False
        combined = source.get("combined_suite")
        if isinstance(combined, dict):
            for key in ("ok", "pass", "passed"):
                if isinstance(combined.get(key), bool):
                    return combined[key], True
    return None, False
def _explicit_kill_metrics(execution: dict, metrics_in: dict,
                           report: dict) -> dict | None:
    for source in (metrics_in, execution, report):
        for key in ("mutation_metrics", "mutation_kill_matrix",
                    "kill_matrix_summary"):
            value = source.get(key)
            if isinstance(value, dict) and any(
                    name in value for name in (
                        "mutations_attempted", "kill_count_by_test",
                        "unique_killers", "mutation_score_clean")):
                return _clone(value)  # type: ignore[return-value]
    return None
def _explicit_outcome_summary(execution: dict, metrics_in: dict, report: dict,
                              kill_override: dict | None) -> dict | None:
    for source in (metrics_in, execution, report):
        for key in ("mutation_outcomes", "mutation_outcome_summary",
                    "outcomes"):
            value = source.get(key)
            if isinstance(value, dict) and any(
                    name in value for name in (
                        "outcome_counts", "valid_clean",
                        "mutation_score_clean", "timeout_count")):
                return _clone(value)  # type: ignore[return-value]
    if kill_override and isinstance(kill_override.get("outcome_summary"), dict):
        return _clone(kill_override["outcome_summary"])  # type: ignore[return-value]
    return None
def _class_killed(item: object) -> bool:
    if isinstance(item, bool):
        return item
    if isinstance(item, (int, float)):
        return item > 0
    if isinstance(item, str):
        return bool(item)
    if isinstance(item, dict):
        killed = item.get("killed")
        if isinstance(killed, bool):
            return killed
        for key in ("kills", "total", "score", "ratio"):
            value = _num(item.get(key))
            if value is not None:
                return value > 0
    return False
def _normalize_source_mutation(value: object) -> dict:
    if isinstance(value, bool):
        return {"measured": True, "score": 1.0 if value else 0.0,
                "classes_total": 0, "classes_killed": 0,
                "class_coverage_ratio": None}
    data = _dict(value)
    if not data:
        return {"measured": False, "score": None, "classes_total": 0,
                "classes_killed": 0, "class_coverage_ratio": None,
                "enabled": False}
    score = None
    for key in ("score", "mutation_score", "source_mutation_score",
                "clean_score"):
        score = _num(data.get(key))
        if score is not None:
            break
    evaluated = data.get("enabled") is not False and (
        score is not None or any(k in data for k in (
            "classes", "class_kills", "mutation_classes", "class_coverage")))
    measured = data.get("measured")
    if not isinstance(measured, bool):
        measured = evaluated
    raw_classes = None
    for key in ("classes", "class_kills", "mutation_classes",
                "class_coverage"):
        if key in data:
            raw_classes = data.get(key)
            break
    classes_total = 0
    classes_killed = 0
    if isinstance(raw_classes, dict):
        classes_total = len(raw_classes)
        classes_killed = sum(1 for item in raw_classes.values()
                             if _class_killed(item))
    elif isinstance(raw_classes, (list, tuple)):
        classes_total = len(raw_classes)
        classes_killed = sum(1 for item in raw_classes if _class_killed(item))
    elif isinstance(raw_classes, (int, float)) and not isinstance(
            raw_classes, bool):
        classes_total = int(raw_classes)
    classes_total = _int(data.get("classes_total"), classes_total)
    classes_killed = _int(data.get("classes_killed"), classes_killed)
    ratio = None
    for key in ("class_coverage_ratio", "class_ratio", "class_kill_ratio"):
        ratio = _num(data.get(key))
        if ratio is not None:
            break
    if ratio is None and classes_total > 0:
        ratio = _ratio(classes_killed, classes_total)
    return {"measured": bool(measured),
            "enabled": data.get("enabled") if isinstance(data.get("enabled"), bool) else None,
            "score": score, "classes_total": classes_total,
            "classes_killed": classes_killed, "class_coverage_ratio": ratio,
            "survivors": _int(data.get("survivors"), 0)}
def _normalize_polarity(metrics_in: dict, execution: dict,
                        pv_quality: dict, tests: object) -> dict:
    explicit = metrics_in.get("polarity")
    if isinstance(explicit, dict):
        data = _dict(explicit)
        measured = data.get("measured")
        if not isinstance(measured, bool):
            measured = any(k in data for k in (
                "has_negative", "has_positive", "negative_tests",
                "positive_tests"))
        has_negative = _first_bool(
            data.get("has_negative"), data.get("negative_tests"),
            data.get("negative_test_count"))
        has_positive = _first_bool(
            data.get("has_positive"), data.get("positive_tests"),
            data.get("positive_test_count"))
        if has_negative is None and "negative_tests" in data:
            has_negative = _int(data.get("negative_tests"), 0) > 0
        if has_positive is None and "positive_tests" in data:
            has_positive = _int(data.get("positive_tests"), 0) > 0
        return {"measured": bool(measured), "has_negative": has_negative,
                "has_positive": has_positive, "source": "explicit"}
    negative = _dict(pv_quality.get("negative_profile"))
    if negative.get("measured"):
        return {"measured": True,
                "has_negative": bool(negative.get("has_negative")),
                "has_positive": bool(negative.get("has_positive")),
                "source": "public_validation"}
    entries = [t for t in tests if isinstance(t, dict)] \
        if isinstance(tests, (list, tuple)) else []
    kinds = [str(t.get("kind") or "").strip().lower()
             for t in entries if t.get("kind") is not None]
    if kinds:
        negative_count = sum(1 for kind in kinds if "negative" in kind)
        return {"measured": True, "has_negative": negative_count > 0,
                "has_positive": negative_count < len(kinds),
                "negative_tests": negative_count,
                "positive_tests": len(kinds) - negative_count,
                "source": "test_kind"}
    if isinstance(execution.get("has_negative"), bool):
        return {"measured": True,
                "has_negative": execution["has_negative"],
                "has_positive": execution.get("has_positive"),
                "source": "execution"}
    return {"measured": False, "has_negative": None,
            "has_positive": None, "source": "none"}
def _normalize_order_isolation(metrics_in: dict, execution: dict,
                               report: dict) -> dict:
    value = _first_of((metrics_in, execution, report),
                      (("order_isolation",),
                       lambda v: isinstance(v, (bool, dict))))
    if value is None:
        return {"measured": False, "ok": None, "source": "none"}
    if isinstance(value, bool):
        return {"measured": True, "ok": value, "failures": 0,
                "source": "explicit"}
    data = _dict(value)
    if not data:
        return {"measured": False, "ok": None, "source": "explicit"}
    ok = _first_bool(data.get("ok"), data.get("passed"),
                     data.get("order_independent"),
                     data.get("order_isolation_ok"), data.get("stable"))
    failures = 0
    for key in ("failures", "failed", "order_dependent_tests",
                "broken_tests", "regressions"):
        raw = data.get(key)
        if isinstance(raw, (list, tuple)):
            failures += len(raw)
        elif isinstance(raw, bool):
            failures += 1 if raw else 0
        else:
            failures += _int(raw, 0)
    for key in ("reversed_ok", "reverse_order_ok", "repeat_ok"):
        if isinstance(data.get(key), bool) and not data[key]:
            ok = False
    if failures > 0:
        ok = False
    measured = data.get("measured")
    if not isinstance(measured, bool):
        measured = ok is not None or failures > 0 or any(
            key in data for key in ("ok", "passed", "reversed_ok", "repeat_ok",
                                    "failures"))
    if ok is None and measured:
        ok = failures == 0
    return {"measured": bool(measured), "ok": ok, "failures": failures,
            "reversed_ok": data.get("reversed_ok"),
            "repeat_ok": data.get("repeat_ok"), "source": "explicit"}
def _normalize_property_metamorphic(metrics_in: dict, execution: dict,
                                    report: dict) -> dict:
    value = _first_of(
        (metrics_in, execution, report),
        (("property_metamorphic", "property_metamorphic_evidence",
          "metamorphic"), lambda v: isinstance(v, dict)))
    if value is None:
        return {"measured": False, "ok": None, "property_tests": 0,
                "metamorphic_relations": 0, "source": "none"}
    data = _dict(value)
    property_tests = max(
        [_int(data.get(k), 0) for k in (
            "property_tests", "properties", "property_test_count")] or [0])
    relations = max(
        [_int(data.get(k), 0) for k in (
            "metamorphic_relations", "relations", "metamorphic_tests",
            "relation_count", "metamorphic_relation_count")] or [0])
    explicit_ok = _first_bool(data.get("ok"), data.get("passed"),
                              data.get("evidence"), data.get("has_evidence"),
                              data.get("relations_ok"))
    failures = _int(data.get("failures") or data.get("failed") or 0, 0)
    if explicit_ok is False or failures > 0:
        ok: bool | None = False
    elif explicit_ok is True:
        ok = True
    else:
        ok = property_tests > 0 or relations > 0
    measured = data.get("measured")
    if not isinstance(measured, bool):
        measured = bool(data) and (
            explicit_ok is not None or property_tests > 0 or relations > 0)
    return {"measured": bool(measured), "ok": ok if measured else None,
            "property_tests": property_tests, "metamorphic_relations": relations,
            "failures": failures, "source": "explicit"}
def _normalize_refactor_stability(metrics_in: dict, execution: dict,
                                  report: dict) -> dict:
    value = _first_of(
        (metrics_in, execution, report),
        (("refactor_stability", "refactor_check"),
         lambda v: isinstance(v, dict)))
    if value is None:
        return {"measured": False, "ok": None, "failures": 0,
                "source": "none"}
    data = _dict(value)
    explicit_ok = _first_bool(
        data.get("ok"), data.get("passed"), data.get("stable"),
        data.get("stability_ok"), data.get("passed_after_refactor"))
    failures = 0
    for key in ("failures", "failed_tests", "failed", "regressions",
                "broken_tests"):
        raw = data.get(key)
        if isinstance(raw, (list, tuple)):
            failures += len(raw)
        elif isinstance(raw, bool):
            failures += 1 if raw else 0
        else:
            failures += _int(raw, 0)
    if explicit_ok is False or failures > 0:
        ok: bool | None = False
    elif explicit_ok is True:
        ok = True
    else:
        ok = failures == 0 if data else None
    measured = data.get("measured")
    if not isinstance(measured, bool):
        measured = explicit_ok is not None or failures > 0 or any(
            key in data for key in ("failures", "failed_tests", "regressions",
                                    "refactors_applied"))
    return {"measured": bool(measured), "ok": ok if measured else None,
            "failures": failures, "refactors_applied": _int(data.get("refactors_applied"), 0),
            "source": "explicit"}
def _normalize_obligation_gate(pv_quality: dict, metrics_in: dict) -> dict:
    explicit = metrics_in.get("obligations")
    if isinstance(explicit, dict):
        data = _dict(explicit)
        measured = data.get("measured")
        total = _int(data.get("total"), 0)
        if not isinstance(measured, bool):
            measured = total > 0
        satisfied = _int(data.get("satisfied"), 0)
        missing = _int(data.get("missing"), max(total - satisfied, 0))
        ratio = _num(data.get("ratio"))
        if ratio is None and total > 0:
            ratio = _ratio(satisfied, total)
        return {"measured": bool(measured), "total": total,
                "satisfied": satisfied, "missing": missing, "ratio": ratio}
    data = _dict(pv_quality.get("obligations"))
    return {"measured": bool(data.get("measured")),
            "total": _int(data.get("total"), 0),
            "satisfied": _int(data.get("satisfied"), 0),
            "missing": _int(data.get("missing"), 0),
            "ratio": _num(data.get("ratio"))}
def _normalize_partition_gate(pv_quality: dict, metrics_in: dict) -> dict:
    explicit = metrics_in.get("partition")
    if isinstance(explicit, dict):
        data = _dict(explicit)
        measured = data.get("measured")
        obligations = _int(data.get("obligations"), 0)
        if not isinstance(measured, bool):
            measured = obligations > 0
        satisfied = _int(data.get("satisfied"), 0)
        missing = _int(data.get("missing"), max(obligations - satisfied, 0))
        ratio = _num(data.get("ratio"))
        if ratio is None and obligations > 0:
            ratio = _ratio(satisfied, obligations)
        return {"measured": bool(measured), "total": obligations,
                "satisfied": satisfied, "missing": missing, "ratio": ratio}
    data = _dict(pv_quality.get("partition_profile"))
    return {"measured": bool(data.get("measured")),
            "total": _int(data.get("obligations"), 0),
            "satisfied": _int(data.get("satisfied"), 0),
            "missing": _int(data.get("missing"), 0),
            "ratio": _num(data.get("ratio"))}
# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------
def _evaluate_q1(cfg: dict, legacy: dict, mutation: dict, outcomes: dict,
                 coverage: dict, assertions: dict, combined: tuple) -> list[dict]:
    gates: list[dict] = []
    baseline_ok = legacy.get("baseline_ok")
    if cfg.get("require_baseline_ok", True):
        if not isinstance(baseline_ok, bool):
            gates.append(_gate("Q1", "q1_baseline_ok", "unmeasured",
                               baseline_ok, True,
                               "baseline_ok is unmeasured"))
        else:
            gates.append(_gate(
                "Q1", "q1_baseline_ok", "pass" if baseline_ok else "fail",
                baseline_ok, True,
                "" if baseline_ok else "baseline_ok is false"))
    else:
        gates.append(_gate("Q1", "q1_baseline_ok", "not_applicable",
                           baseline_ok, False, "not required"))
    if cfg.get("require_clean_outcomes", True):
        if outcomes.get("measured") is not True:
            gates.append(_gate("Q1", "q1_clean_outcomes", "unmeasured",
                               None, "measured outcomes",
                               "clean mutation outcomes are unmeasured"))
        else:
            timeout_count = _int(outcomes.get("timeout_count"), 0)
            infra_count = _int(outcomes.get("infra_error_count"), 0)
            max_timeout = _int(cfg.get("max_timeout_count"), 0)
            max_infra = _int(cfg.get("max_infra_error_count"), 0)
            reasons: list[str] = []
            if timeout_count > max_timeout:
                reasons.append(
                    f"timeout_count={timeout_count} > {max_timeout}")
            if infra_count > max_infra:
                reasons.append(
                    f"infra_error_count={infra_count} > {max_infra}")
            gates.append(_gate(
                "Q1", "q1_clean_outcomes",
                "pass" if not reasons else "fail",
                {"timeout_count": timeout_count,
                 "infra_error_count": infra_count},
                {"max_timeout_count": max_timeout,
                 "max_infra_error_count": max_infra}, "; ".join(reasons)))
    else:
        gates.append(_gate("Q1", "q1_clean_outcomes", "not_applicable",
                           None, False, "not required"))
    gates.append(_threshold_gate(
        "Q1", "q1_valid_mutant_ratio", mutation.get("valid_mutant_ratio"),
        cfg.get("min_valid_mutant_ratio"), kind="min",
        measured=mutation.get("valid_mutant_ratio") is not None))
    gates.append(_threshold_gate(
        "Q1", "q1_body_coverage", coverage.get("body_ratio"),
        cfg.get("min_body_coverage"), kind="min",
        measured=bool(coverage.get("body_measured"))))
    gates.append(_threshold_gate(
        "Q1", "q1_weak_vacuous_assertions",
        assertions.get("effective_weak_vacuous_ratio"),
        cfg.get("max_weak_assertion_ratio"), kind="max",
        measured=assertions.get("measured") is True))
    passed, supplied = combined
    if supplied and isinstance(passed, bool):
        gates.append(_gate(
            "Q1", "q1_combined_suite_pass", "pass" if passed else "fail",
            passed, True, "" if passed else "combined suite failed"))
    else:
        gates.append(_gate(
            "Q1", "q1_combined_suite_pass", "not_applicable", None, True,
            "combined suite result not supplied"))
    return gates
def _evaluate_q2(cfg: dict, mutation: dict, outcomes: dict, coverage: dict,
                 source: dict, polarity: dict, obligations: dict,
                 partition: dict, order: dict) -> list[dict]:
    gates: list[dict] = []
    score = outcomes.get("mutation_score_clean")
    if score is None:
        score = mutation.get("mutation_score_clean")
    score_measured = bool(outcomes.get("measured")) or score is not None
    gate = _threshold_gate(
        "Q2", "q2_clean_mutation_threshold", score,
        cfg.get("min_clean_mutation_score"), kind="min",
        measured=score_measured)
    if gate["status"] == "pass" and cfg.get("require_clean_strict") is True \
            and not (isinstance(score, (int, float)) and float(score) >= 1.0):
        gate = _gate("Q2", "q2_clean_mutation_threshold", "fail", score, 1.0,
                     f"clean mutation strict requires 1.0, got {score}")
    gates.append(gate)
    gates.append(_threshold_gate(
        "Q2", "q2_branch_coverage", coverage.get("branch_ratio"),
        cfg.get("min_branch_coverage"), kind="min",
        measured=bool(coverage.get("branch_measured"))))
    attempted = _int(mutation.get("mutations_attempted"), 0)
    if not (attempted > 0 or mutation.get("unique_killers") is not None):
        gates.append(_gate(
            "Q2", "q2_unique_killers_diversity", "unmeasured", None,
            {"min_unique_killers": cfg.get("min_unique_killers"),
             "min_distinct_kill_vectors":
                 cfg.get("min_distinct_kill_vectors")},
            "kill matrix is unmeasured"))
    else:
        unique = _int(mutation.get("unique_killers"), 0)
        vectors = _int(mutation.get("distinct_kill_vectors"), 0)
        min_unique = _int(cfg.get("min_unique_killers"), 1)
        min_vectors = _int(cfg.get("min_distinct_kill_vectors"), 1)
        reasons: list[str] = []
        if unique < min_unique:
            reasons.append(f"unique_killers={unique} < {min_unique}")
        if vectors < min_vectors:
            reasons.append(
                f"distinct_kill_vectors={vectors} < {min_vectors}")
        if cfg.get("forbid_single_test_kills_all", True) \
                and mutation.get("single_test_kills_all") is True:
            reasons.append("single_test_kills_all=true")
        gates.append(_gate(
            "Q2", "q2_unique_killers_diversity",
            "pass" if not reasons else "fail",
            {"unique_killers": unique, "distinct_kill_vectors": vectors,
             "max_kills_by_single_test":
                 _int(mutation.get("max_kills_by_single_test"), 0),
             "single_test_kills_all":
                 bool(mutation.get("single_test_kills_all"))},
            {"min_unique_killers": min_unique,
             "min_distinct_kill_vectors": min_vectors}, "; ".join(reasons)))
    require_source = cfg.get("require_source_mutation", True)
    if not source.get("measured"):
        gates.append(_gate(
            "Q2", "q2_source_mutation_classes",
            "unmeasured" if require_source else "not_applicable", None,
            cfg.get("min_source_mutation_score"),
            "source mutation metrics are unmeasured"))
    else:
        reasons = []
        src_score = source.get("score")
        if src_score is None:
            reasons.append("source mutation score is unmeasured")
        elif float(src_score) < float(
                cfg.get("min_source_mutation_score", 0.0)):
            reasons.append(
                f"source score {src_score} < "
                f"{cfg.get('min_source_mutation_score')}")
        class_ratio = source.get("class_coverage_ratio")
        if class_ratio is None:
            reasons.append("source mutation class coverage is unmeasured")
        elif float(class_ratio) < float(
                cfg.get("min_source_mutation_class_ratio", 0.0)):
            reasons.append(
                f"class coverage {class_ratio} < "
                f"{cfg.get('min_source_mutation_class_ratio')}")
        if _int(source.get("classes_total"), 0) < _int(
                cfg.get("min_source_mutation_classes"), 0):
            reasons.append(
                f"classes_total={source.get('classes_total')} < "
                f"{cfg.get('min_source_mutation_classes')}")
        gates.append(_gate(
            "Q2", "q2_source_mutation_classes",
            "pass" if not reasons else "fail", source,
            {"min_source_mutation_score":
                 cfg.get("min_source_mutation_score"),
             "min_source_mutation_class_ratio":
                 cfg.get("min_source_mutation_class_ratio")},
            "; ".join(reasons)))
    if polarity.get("measured"):
        reasons = []
        if polarity.get("has_negative") is not True:
            reasons.append("has_negative is not true")
        if polarity.get("has_positive") is False:
            reasons.append("has_positive is false")
        gates.append(_gate(
            "Q2", "q2_polarity", "pass" if not reasons else "fail", polarity,
            {"has_negative": True, "has_positive": True}, "; ".join(reasons)))
    else:
        gates.append(_gate("Q2", "q2_polarity", "not_applicable", polarity,
                           None, "polarity metrics not supplied"))
    for name, data, key, label, missing_msg in (
            ("q2_obligations", obligations, "min_obligation_ratio",
             "obligations", "obligation metrics unmeasured"),
            ("q2_partition", partition, "min_partition_ratio",
             "partition", "partition metrics unmeasured")):
        if not data.get("measured"):
            gates.append(_gate(
                "Q2", name, "not_applicable", data, None,
                f"{label} metrics unmeasured (zero/unmeasured)"))
            continue
        ratio = data.get("ratio")
        missing = _int(data.get("missing"), 0)
        min_ratio = float(cfg.get(key, 1.0))
        ok = ratio is not None and float(ratio) >= min_ratio and missing == 0
        gates.append(_gate(
            "Q2", name, "pass" if ok else "fail", data,
            {key: min_ratio}, "" if ok else
            f"{label} ratio={ratio} missing={missing} < {min_ratio}"))
    if order.get("measured"):
        ok = order.get("ok") is True
        gates.append(_gate(
            "Q2", "q2_order_isolation", "pass" if ok else "fail", order,
            {"ok": True}, "" if ok else "order isolation failed"))
    else:
        gates.append(_gate("Q2", "q2_order_isolation", "not_applicable",
                           order, None,
                           "order-isolation metrics not supplied"))
    return gates
def _evaluate_q3(cfg: dict, property_metrics: dict, refactor: dict,
                 audit: dict) -> list[dict]:
    gates: list[dict] = []
    for name, data, cfg_key, label in (
            ("q3_property_metamorphic", property_metrics,
             "require_property_metamorphic", "property/metamorphic evidence"),
            ("q3_refactor_stability", refactor, "require_refactor_stability",
             "refactor stability"),
            ("q3_semantic_audit", audit, "require_semantic_audit",
             "semantic audit")):
        if not cfg.get(cfg_key, True):
            gates.append(_gate("Q3", name, "not_applicable", data, False,
                               "not required"))
            continue
        if not data.get("measured"):
            gates.append(_gate("Q3", name, "unmeasured", data, True,
                               f"{label} is unmeasured"))
            continue
        ok = data.get("clean") is True if name == "q3_semantic_audit" \
            else data.get("ok") is True
        gates.append(_gate(
            "Q3", name, "pass" if ok else "fail", data, True,
            "" if ok else f"{label} failed" if name != "q3_semantic_audit"
            else "semantic audit is not clean"))
    return gates
def _level_passed(gates: list[dict]) -> bool:
    return all(g.get("status") in ("pass", "not_applicable")
               for g in gates)
# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def _build_mutation_section(execution_d: dict, metrics_in: dict, report_d: dict,
                            records: object, tests_d: object,
                            mutation_metrics: object) -> tuple[dict, dict]:
    kill_override = _explicit_kill_metrics(execution_d, metrics_in, report_d)
    if isinstance(mutation_metrics, dict):
        kill_override = _clone(mutation_metrics)
    computed = qm.mutation_kill_matrix(records or [], tests_d)
    kill = dict(computed)
    if kill_override:
        kill.update(kill_override)
    explicit = _explicit_outcome_summary(
        execution_d, metrics_in, report_d, kill_override)
    if explicit is not None:
        outcomes = explicit
        if "measured" not in outcomes:
            outcomes["measured"] = bool(
                outcomes.get("outcomes_rich") or outcomes.get("outcome_counts")
                or outcomes.get("timeout_count") is not None)
    elif records is not None:
        outcomes = mo.mutation_outcome_summary(records)
    else:
        outcomes = mo.mutation_outcome_summary([])
    if not outcomes.get("measured"):
        explicit_measured = any(
            source.get(key) is True
            for source in (kill_override or {}, execution_d, metrics_in)
            for key in ("outcome_measured", "outcomes_measured"))
        if explicit_measured:
            outcomes = dict(outcomes)
            outcomes["measured"] = True
    section = dict(kill)
    section["outcomes"] = outcomes
    field_map = (
        ("timeout_count", "timeout_count"),
        ("infra_error_count", "infra_error_count"),
        ("import_error_count", "import_error_count"),
        ("collection_error_count", "collection_error_count"),
        ("assertion_fail_count", "assertion_fail_count"),
        ("behavioral_error_count", "behavioral_error_count"),
        ("pass_count", "pass_count"),
        ("fixture_error_count", "fixture_error_count"),
        ("outcomes_rich", "outcomes_rich"),
        ("valid_clean", "valid_clean"), ("caught_clean", "caught_clean"),
        ("mutation_score_clean", "mutation_score_clean"),
    )
    for out_key, target_key in field_map:
        if outcomes.get("measured") or target_key not in section:
            section[target_key] = outcomes.get(out_key)
    if outcomes.get("measured") or "valid_mutant_ratio" not in section:
        clean_ratio = outcomes.get("valid_mutant_ratio_clean")
        if clean_ratio is not None:
            section["valid_mutant_ratio"] = clean_ratio
    if section.get("timeout_count") is None:
        section["timeout_count"] = _int(outcomes.get("timeout_count"), 0)
    if section.get("infra_error_count") is None:
        section["infra_error_count"] = _int(outcomes.get("infra_error_count"),
                                             0)
    if outcomes.get("measured") and \
            outcomes.get("mutation_score_clean") is not None:
        section["mutation_score_clean"] = outcomes.get(
            "mutation_score_clean")
    if section.get("valid_mutant_ratio") is None \
            and section.get("mutations_attempted"):
        section["valid_mutant_ratio"] = _ratio(
            _int(section.get("mutations_valid"), 0),
            _int(section.get("mutations_attempted"), 0))
    return section, outcomes
def _build_assertion_section(metrics_in: dict, coverage_d: dict,
                             pv_quality: dict, tests_d: object) -> dict:
    executed_lines = None
    for source in (metrics_in, coverage_d):
        if isinstance(source, dict) \
                and source.get("executed_lines") is not None:
            executed_lines = source.get("executed_lines")
            break
    executed = qm.executed_assertion_metrics(tests_d or [], executed_lines)
    if isinstance(metrics_in.get("executed_assertion_metrics"), dict):
        executed.update(_clone(metrics_in["executed_assertion_metrics"]))
    candidates: list[float] = []
    sources: list[str] = []
    if executed.get("measured"):
        for key in ("vacuous_assertion_ratio",
                    "weak_assertion_ratio_executed"):
            value = executed.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                candidates.append(float(value))
                sources.append("executed")
    static_weak = pv_quality.get("weak_assertion_ratio")
    if isinstance(static_weak, (int, float)) and not isinstance(static_weak,
                                                                bool):
        candidates.append(float(static_weak))
        sources.append("static")
    effective = max(candidates) if candidates else None
    section = {
        "schema_version": SCHEMA_VERSION,
        "measured": effective is not None,
        "effective_weak_vacuous_ratio": effective,
        "sources": sorted(set(sources)),
        "static": {
            "measured": bool(_dict(pv_quality.get("assertion_profile"))
                             .get("measured")),
            "weak_assertion_ratio": static_weak,
            "vacuous_ratio": executed.get("vacuous_assertion_ratio")
            if executed.get("measured") else None,
        },
        "executed": executed,
    }
    explicit = metrics_in.get("weak_vacuity")
    if isinstance(explicit, dict):
        if isinstance(explicit.get("ratio"), (int, float)):
            section["effective_weak_vacuous_ratio"] = float(explicit["ratio"])
        if isinstance(explicit.get("measured"), bool):
            section["measured"] = explicit["measured"]
        section["explicit"] = _clone(explicit)
    return section
def compute_quality_scorecard(
        report: object = None, *,
        execution: object = None,
        metrics: object = None,
        mutation_metrics: object = None,
        coverage: object = None,
        coverage_targets: object = None,
        public_validation: object = None,
        tests: object = None,
        audit_meta: object = None,
        config: object = None) -> dict:
    """Compute an additive versioned quality scorecard (inputs not mutated)."""
    metrics_in = _dict(metrics)
    execution_param = execution if isinstance(execution, dict) else None
    if execution_param is None and isinstance(metrics_in.get("execution"),
                                              dict):
        execution_param = metrics_in.get("execution")
    sources = _resolve_sources(
        report, execution_param, metrics_in, tests, coverage,
        coverage_targets, public_validation, audit_meta)
    execution_d = sources["execution"]
    report_d = sources["report"]
    tests_d = sources["tests"]
    coverage_d = sources["coverage"]
    pv_d = sources["public_validation"]
    audit_d = sources["audit_meta"]
    records = sources["mutation_records"]
    cfg = _merge_config(config)
    legacy = {
        "mutation_score": execution_d.get("mutation_score"),
        "mutation_score_clean": execution_d.get("mutation_score_clean"),
        "strict": execution_d.get("strict"),
        "verdict": execution_d.get("verdict"),
        "valid_mutants": execution_d.get("valid_mutants"),
        "caught_mutants": execution_d.get("caught_mutants"),
        "ok": execution_d.get("ok"),
        "pass": report_d.get("pass"),
        "strict_pass": report_d.get("strict_pass"),
        "all_invariants_tested": execution_d.get("all_invariants_tested"),
        "baseline_ok": _derive_baseline_ok(execution_d, report_d, tests_d),
    }
    if isinstance(metrics_in.get("legacy"), dict):
        legacy.update(_clone(metrics_in["legacy"]))
    mutation_section, outcomes = _build_mutation_section(
        execution_d, metrics_in, report_d, records, tests_d, mutation_metrics)
    coverage_section = qm.coverage_quality_summary(
        coverage_d, sources["coverage_targets"])
    if isinstance(metrics_in.get("coverage_summary"), dict):
        coverage_section.update(_clone(metrics_in["coverage_summary"]))
    pv_quality = qm.public_validation_quality(
        pv_d if isinstance(pv_d, dict) else None)
    if isinstance(metrics_in.get("public_validation_quality"), dict):
        pv_quality.update(_clone(metrics_in["public_validation_quality"]))
    assertions_section = _build_assertion_section(
        metrics_in, coverage_d, pv_quality, tests_d)
    audit_section = qm.audit_quality_summary(audit_d)
    if isinstance(metrics_in.get("audit_quality"), dict):
        audit_section.update(_clone(metrics_in["audit_quality"]))
    invariants_input = metrics_in.get("invariants")
    if invariants_input is None:
        invariants_input = execution_d.get("invariants")
    attribution = qm.per_invariant_attribution(
        tests_d or [], invariants=invariants_input, mutations=records or [],
        kill_matrix=mutation_section.get("kill_count_by_test") or {})
    if isinstance(metrics_in.get("attribution"), dict):
        attribution.update(_clone(metrics_in["attribution"]))
    source_value = _first_of(
        (metrics_in, execution_d, report_d),
        (("source_mutation", "source_mutation_smoke"),
         lambda v: isinstance(v, dict)))
    source_section = _normalize_source_mutation(source_value)
    if isinstance(metrics_in.get("source_mutation_metrics"), dict):
        source_section.update(_clone(metrics_in["source_mutation_metrics"]))
    polarity_section = _normalize_polarity(metrics_in, execution_d,
                                           pv_quality, tests_d)
    obligations_section = _normalize_obligation_gate(pv_quality, metrics_in)
    partition_section = _normalize_partition_gate(pv_quality, metrics_in)
    order_section = _normalize_order_isolation(metrics_in, execution_d,
                                               report_d)
    combined = _derive_combined_suite_pass(execution_d, report_d, metrics_in)
    property_section = _normalize_property_metamorphic(
        metrics_in, execution_d, report_d)
    refactor_section = _normalize_refactor_stability(
        metrics_in, execution_d, report_d)
    q1_gates = _evaluate_q1(cfg["q1"], legacy, mutation_section, outcomes,
                            coverage_section, assertions_section, combined)
    q2_gates = _evaluate_q2(cfg["q2"], mutation_section, outcomes,
                            coverage_section, source_section,
                            polarity_section, obligations_section,
                            partition_section, order_section)
    q3_gates = _evaluate_q3(cfg["q3"], property_section, refactor_section,
                            audit_section)
    all_gates = q1_gates + q2_gates + q3_gates
    gates = {gate["name"]: gate for gate in all_gates}
    reasons: list[str] = []
    for gate in all_gates:
        if gate["status"] in ("fail", "unmeasured"):
            detail = gate.get("reason") or gate["status"]
            reasons.append(
                f"{gate['level']} {gate['name']} {gate['status']}: {detail}")
    tier = "Q0"
    if _level_passed(q1_gates):
        tier = "Q1"
        if _level_passed(q2_gates):
            tier = "Q2"
            if _level_passed(q3_gates):
                tier = "Q3"
    metrics_out = {
        "schema_version": SCHEMA_VERSION,
        "legacy": legacy,
        "mutation": mutation_section,
        "coverage": coverage_section,
        "assertions": assertions_section,
        "public_validation": pv_quality,
        "attribution": attribution,
        "audit": audit_section,
        "source_mutation": source_section,
        "polarity": polarity_section,
        "obligations": obligations_section,
        "partition": partition_section,
        "order_isolation": order_section,
        "combined_suite": {"supplied": bool(combined[1]),
                           "passed": combined[0]},
        "property_metamorphic": property_section,
        "refactor_stability": refactor_section,
    }
    known_input_keys = {
        "execution", "tests", "coverage", "coverage_targets",
        "coverage_summary", "public_validation", "public_validator",
        "public_validation_quality", "audit_meta", "audit_quality",
        "mutations", "mutation_outcomes", "mutation_outcome_summary",
        "mutation_metrics", "mutation_kill_matrix", "kill_matrix_summary",
        "executed_lines", "executed_assertion_metrics", "weak_vacuity",
        "invariants", "attribution", "source_mutation",
        "source_mutation_metrics", "polarity", "obligations", "partition",
        "order_isolation", "combined_suite_pass", "combined_suite",
        "property_metamorphic", "property_metamorphic_evidence",
        "metamorphic", "refactor_stability", "refactor_check", "legacy",
        "outcome_measured", "outcomes_measured",
    }
    for key, value in metrics_in.items():
        if key not in known_input_keys and key not in metrics_out:
            metrics_out[key] = _clone(value)
    return {"schema_version": SCHEMA_VERSION, "tier": tier,
            "metrics": metrics_out, "gates": gates, "reasons": reasons,
            "config": cfg}
