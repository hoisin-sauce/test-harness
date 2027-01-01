#!/usr/bin/env python3
"""Run the required model-free CPU check suite for the longscope harness.

Usage (from the whack-arch root, using the task venv Python):
    python tools/run_cpu_checks.py
    python tools/run_cpu_checks.py -k twoagent
    python tools/run_cpu_checks.py --with-invariants
    python tools/run_cpu_checks.py --invariants-only
    python tools/run_cpu_checks.py --all-cpu

The default suite is the fast release gate referenced by the harness refactor plan
and review-agent instructions. It never starts a model server or
touches the GPU.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent

CORE_TESTS = [
    "test_harness_purity.py",
    "test_harness_generality.py",
    "test_fair_stream_limiter.py",
    "test_oracle_free_hygiene.py",
    "test_no_gold_leakage.py",
    "test_generality_validator_plan.py",
    "test_hardening_contracts.py",
    "test_edit_guards.py",
    "test_harness_gates.py",
    "test_failure_replay.py",
    "test_oracle.py",
    "test_contract_repair.py",
    "test_task_runner_extra.py",
    "test_harness_repairs.py",
    "test_harness.py",
    "test_harness_core_extra.py",
    "test_support_modules.py",
    "test_cli_scripts.py",
    "test_harness_refactor.py",
    "test_repair_reasoning.py",
    "test_task_run_cli.py",
    "test_onboarding_docs.py",
]

INVARIANT_TESTS = [
    "test_invariant_tests.py",
    "test_invariant_obligations.py",
    "test_invariant_contract.py",
    "test_invariant_api_card_schema.py",
    "test_invariant_selection.py",
    "test_invariant_synthetic_reference.py",
    "test_invariant_blind_prompt.py",
    "test_invariant_contract_card.py",
    "test_invariant_contract_conformance.py",
    "test_invariant_test_sizing.py",
    "test_invariant_static_recovery.py",
    "test_invariant_pytest_static.py",
    "test_invariant_runtime_guards.py",
    "test_invariant_local_attribute_guards.py",
    "test_invariant_pure_local_helpers.py",
    "test_invariant_callback_taint.py",
    "test_invariant_secondary_assertions.py",
    "test_invariant_guard_fallback.py",
    "test_invariant_logic_verifier.py",
    "test_invariant_semantic_defect_guidance.py",
    "test_invariant_test_quality.py",
    "test_invariant_protocol_fake_checks.py",
    "test_invariant_public_rules.py",
    "test_invariant_assertion_quality.py",
    "test_invariant_test_preprocess.py",
    "test_invariant_diagnostic_eval.py",
    "test_invariant_deterministic_semantics.py",
    "test_invariant_case_coverage.py",
    "test_invariant_branch_isolation.py",
    "test_invariant_obligation_visibility.py",
    "test_invariant_partition_audit_grounding.py",
    "test_invariant_revision_guard.py",
    "test_invariant_source_mutants.py",
    "test_public_validation_false_positive_regressions.py",
    "test_contract_rubric_semantics.py",
    "test_test_audit.py",
    "test_invariant_audit_speedups.py",
    "test_invariant_audit_coverage.py",
    "test_invariant_audit_coverage_wiring.py",
    "test_invariant_baseline_triage.py",
    "test_invariant_coverage_false_positives.py",
    "test_invariant_coverage_arcs.py",
    "test_invariant_coverage_integration.py",
    "test_invariant_evaluation_quality_integration.py",
    "test_invariant_exercised_coverage.py",
    "test_invariant_gold_fixture_audit.py",
    "test_invariant_quality_scorecard.py",
    "test_invariant_suite_checks.py",
    "test_invariant_gate_policy.py",
    "test_invariant_generic_guidance.py",
    "test_invariant_guard_row_analysis.py",
    "test_invariant_mutation_diagnostics.py",
    "test_invariant_negative_isolation.py",
    "test_invariant_partition_templates.py",
    "test_invariant_preflight_assertions.py",
    "test_invariant_preflight_grounding.py",
    "test_invariant_preflight_integration.py",
    "test_invariant_preflight_oracle.py",
    "test_invariant_preflight_schema.py",
    "test_cpu_checks_manifest.py",
]

OPTIONAL_TESTS: frozenset[str] = frozenset()

ALL_CPU_EXCLUDE = (
    "test_gui.py",
    "test_gui_flows.py",
    "test_docs_gui_extra.py",
    "test_design_oracle_gui_extra.py",
    "test_audit_design_gui.py",
)


def missing_listed_test_files(names: list[str], *,
                              optional: frozenset[str] = OPTIONAL_TESTS
                              ) -> list[str]:
    return [str(name) for name in names
            if str(name) not in optional
            and not (TOOLS / str(name)).is_file()]


def _existing(names: list[str]) -> list[str]:
    missing = missing_listed_test_files(names)
    if missing:
        raise FileNotFoundError(
            "listed CPU test files missing: " + ", ".join(missing))
    return [str(TOOLS / n) for n in names if (TOOLS / n).is_file()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-k", default="", help="pytest -k expression")
    ap.add_argument("--with-invariants", action="store_true",
                    help="also run the selected invariant generator tests")
    ap.add_argument("--invariants-only", action="store_true",
                    help="run only the invariant generator tests")
    ap.add_argument("--all-cpu", action="store_true",
                    help="discover tools/test_*.py (excluding GUI-only files)")
    ap.add_argument("--collect-only", action="store_true")
    args, extra = ap.parse_known_args(argv)

    if args.all_cpu:
        files = sorted(
            str(p) for p in TOOLS.glob("test_*.py")
            if p.name not in ALL_CPU_EXCLUDE)
    elif args.invariants_only:
        files = _existing(INVARIANT_TESTS)
    else:
        names = list(CORE_TESTS)
        if args.with_invariants:
            names += INVARIANT_TESTS
        files = _existing(names)

    cmd = [sys.executable, "-m", "pytest", *files, "-q",
           "--no-header", "-p", "no:cacheprovider"]
    if args.collect_only:
        cmd.append("--collect-only")
    if args.k:
        cmd += ["-k", args.k]
    cmd += extra

    t0 = time.time()
    print("RUN:", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT))
    print(f"CPU checks finished in {time.time() - t0:.1f}s rc={rc}")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
