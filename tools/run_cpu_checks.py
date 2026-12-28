#!/usr/bin/env python3
"""Run the required model-free CPU check suite for the longscope harness.

Usage (from the whack-arch root, using the task venv Python):
    python tools/run_cpu_checks.py
    python tools/run_cpu_checks.py -k twoagent
    python tools/run_cpu_checks.py --with-invariants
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
]

ALL_CPU_EXCLUDE = (
    "test_gui.py",
    "test_gui_flows.py",
    "test_docs_gui_extra.py",
    "test_design_oracle_gui_extra.py",
    "test_audit_design_gui.py",
)


def _existing(names: list[str]) -> list[str]:
    return [str(TOOLS / n) for n in names if (TOOLS / n).is_file()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-k", default="", help="pytest -k expression")
    ap.add_argument("--with-invariants", action="store_true",
                    help="also run the selected invariant generator tests")
    ap.add_argument("--all-cpu", action="store_true",
                    help="discover tools/test_*.py (excluding GUI-only files)")
    ap.add_argument("--collect-only", action="store_true")
    args, extra = ap.parse_known_args(argv)

    if args.all_cpu:
        files = sorted(
            str(p) for p in TOOLS.glob("test_*.py")
            if p.name not in ALL_CPU_EXCLUDE)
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
