"""Long-scope planning task runner.

Modes (model-free):
    --mode red        run the gates on the pristine tree (must FAIL)
    --mode reference  overlay the task's reference files, then run the gates (must PASS)
    --mode agent      ask a local llama-server for a phased plan, validate it,
                      then execute the phases and gate each one
                      (--protocol design instead designs requirements, tests and
                      phases and validates them before any code is written)

Tasks live in buildchain/longscope/<id>/:
    task.json      {id, title, required_files, phases, visible, hidden, reference,
                    relations, corpus}
    visible/       tests copied into <ws>/tests/ (available to the model)
    hidden/        tests copied in only at the final gate (cross-file invariants)
    reference/     files copied over the tree for --mode reference
    relations.py   metamorphic relations, classified against the pristine tree
    corpus.json    normalised captures at the boundary a change touches

The upstream task repository tree is never modified: every mode works on a copy under
agent/runs/ls<id>-<stamp>.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
for _path in (_ROOT, _TOOLS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import agent_log as _agent_log
import design_contract as _dc
import events as _events
import generated_tests as _gtests
import harness_paths as _hp
import outcome as _outcome
import run_journal as _journal
import workspace_guard as _wg
from integrity import Integrity
from prompt_context import read_planned_changes
from harness.config import HarnessConfig, default_harness_root

ROOT = default_harness_root()
VISIBLE_TESTS: set[str] = set()
HIDDEN_TESTS: set[str] = set()
DEFAULT_REPO = _hp.default_repo_root()
DEFAULT_PY = DEFAULT_REPO / ".venv" / "Scripts" / "python.exe"
REPO = DEFAULT_REPO
TASKS = ROOT / "buildchain" / "longscope"
RUNS = ROOT / "agent" / "runs"
PY = DEFAULT_PY
EXCLUDE = {".venv", "__pycache__", ".pytest_cache", ".hypothesis", "cache"}




















_GPU_YIELD_STATE: dict = {"yielded": False, "reason": ""}












_XDIST_CACHE: dict[str, bool] = {}














_GATE_LOCAL = threading.local()














_GATE_CACHE: "OrderedDict[tuple[str, str], tuple[str, dict]]" = OrderedDict()
_GATE_CACHE_MAX = 64
_GATE_CACHE_LOCK = threading.Lock()
_GATE_CACHE_VERSION = "2"
_FINGERPRINT_SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "__pycache__",
                          ".pytest_cache", ".hypothesis", ".harness"}




















_ACTIVE_PHASE = threading.local()


































# --- Phase 6 compatibility facades: implementation lives in harness.runner ---
from harness.runner import task_loader as _task_loader


def load_task(tid: str) -> dict:
    return _task_loader.load_task(tid, tasks_dir=TASKS)


def _copy_ignore(repo: Path):
    return _task_loader.copy_ignore(repo)


def seed_workspace(tid: str, suffix: str = "", *, repo: Path | None = None,
                   runs_dir: Path | None = None) -> Path:
    return _task_loader.seed_workspace(
        tid, runs_dir=(runs_dir if runs_dir is not None else RUNS),
        repo=(repo if repo is not None else REPO), suffix=suffix)


def verify_task_seed(task: dict | None, ws: Path, repo: Path | None = None) -> list[str]:
    return _task_loader.verify_task_seed(task, ws, repo)


def copy_tests(src: Path, ws: Path) -> int:
    return _task_loader.copy_tests(src, ws)


def overlay_reference(task_dir: Path, ws: Path, *, py: Path | str | None = None) -> int:
    return _task_loader.overlay_reference(
        task_dir, ws, py=(py if py is not None else PY))


def build_reference_tree(task_dir: Path, task: dict, *, repo: Path | None = None,
                         py: Path | str | None = None) -> tuple[Path | None, Path | None]:
    _py = py if py is not None else PY
    return _task_loader.build_reference_tree(
        task_dir, task, repo=(repo if repo is not None else REPO),
        overlay_fn=lambda td, w: overlay_reference(td, w, py=_py))


def _load_corpus_for_run(corpus_path: str | Path) -> tuple[dict | None, str | None]:
    return _task_loader.load_corpus_for_run(corpus_path)

# --- Phase 6 compatibility facades: runner submodules ---
from harness import compat as _compat
from harness.runner import process as _rproc, gates as _rgates, attempts as _rattempts, cli as _rcli

def _lt_facade(name, target):
    impl = getattr(target, 'impl', target)
    def _facade(*args, **kwargs):
        return impl(*args, **kwargs)
    _facade.__name__ = name
    _facade.__qualname__ = name
    _facade.__doc__ = getattr(impl, '__doc__', None)
    _facade.__wrapped__ = impl
    _facade.__harness_impl__ = target
    return _facade

_env_float = _lt_facade('_env_float', _rproc._env_float)
_env_timeout = _lt_facade('_env_timeout', _rproc._env_timeout)
_env_bool = _lt_facade('_env_bool', _rproc._env_bool)
_gpuq_exe = _lt_facade('_gpuq_exe', _rproc._gpuq_exe)
_local_llama_alive = _lt_facade('_local_llama_alive', _rproc._local_llama_alive)
_gpuq_yield_if_idle = _lt_facade('_gpuq_yield_if_idle', _rproc._gpuq_yield_if_idle)
_gpuq_acquire = _lt_facade('_gpuq_acquire', _rproc._gpuq_acquire)
_format_timeout_tail = _lt_facade('_format_timeout_tail', _rproc._format_timeout_tail)
_xdist_available = _lt_facade('_xdist_available', _rproc._xdist_available)
_xdist_workers = _lt_facade('_xdist_workers', _rproc._xdist_workers)
_is_full_suite = _lt_facade('_is_full_suite', _rproc._is_full_suite)
_pytest_args = _lt_facade('_pytest_args', _rproc._pytest_args)
_kill_process_tree = _lt_facade('_kill_process_tree', _rproc._kill_process_tree)
_run_to_file = _lt_facade('_run_to_file', _rproc._run_to_file)
run_pytest = _lt_facade('run_pytest', _rproc.run_pytest)

check_plan = _lt_facade('check_plan', _rgates.check_plan)
oracle_failed_relation_sources = _lt_facade('oracle_failed_relation_sources', _rgates.oracle_failed_relation_sources)
hidden_failure_summary = _lt_facade('hidden_failure_summary', _rgates.hidden_failure_summary)
visible_gate_failure_text = _lt_facade('visible_gate_failure_text', _rgates.visible_gate_failure_text)
failing_test_source = _lt_facade('failing_test_source', _rgates.failing_test_source)
_ws_fingerprint = _lt_facade('_ws_fingerprint', _rgates._ws_fingerprint)
_is_generated_test_rel = _lt_facade('_is_generated_test_rel', _rgates._is_generated_test_rel)
_generated_test_paths = _lt_facade('_generated_test_paths', _rgates._generated_test_paths)
auto_targets = _lt_facade('auto_targets', _rgates.auto_targets)
_phase_gate_targets = _lt_facade('_phase_gate_targets', _rgates._phase_gate_targets)
_focus_node_valid = _lt_facade('_focus_node_valid', _rgates._focus_node_valid)
run_phase_gate = _lt_facade('run_phase_gate', _rgates.run_phase_gate)
phase_gate_full_results = _lt_facade('phase_gate_full_results', _rgates.phase_gate_full_results)
_gate_with_state = _lt_facade('_gate_with_state', _rgates._gate_with_state)
run_phase_hidden_gate = _lt_facade('run_phase_hidden_gate', _rgates.run_phase_hidden_gate)
set_active_phase = _lt_facade('set_active_phase', _rgates.set_active_phase)
get_active_phase = _lt_facade('get_active_phase', _rgates.get_active_phase)
run_task_phase_gate = _lt_facade('run_task_phase_gate', _rgates.run_task_phase_gate)
run_gates = _lt_facade('run_gates', _rgates.run_gates)

_phase_unresolved_reason = _lt_facade('_phase_unresolved_reason', _rattempts._phase_unresolved_reason)
_describe_unresolved_phase = _lt_facade('_describe_unresolved_phase', _rattempts._describe_unresolved_phase)
_unresolved_phase_info = _lt_facade('_unresolved_phase_info', _rattempts._unresolved_phase_info)
_unresolved_phase_from_result = _lt_facade('_unresolved_phase_from_result', _rattempts._unresolved_phase_from_result)
_agent_deadline_exceeded = _lt_facade('_agent_deadline_exceeded', _rattempts._agent_deadline_exceeded)
_attempt_out_path = _lt_facade('_attempt_out_path', _rattempts._attempt_out_path)
_run_attempt_impl = _lt_facade('_run_attempt_impl', _rattempts._run_attempt_impl)
_call_attempt_sync_done = _lt_facade('_call_attempt_sync_done', _rattempts._call_attempt_sync_done)
_run_attempt = _lt_facade('_run_attempt', _rattempts._run_attempt)

main = _lt_facade('main', _rcli.main)

if __name__ == "__main__":
    # Direct script execution imports this file as __main__; register the
    # canonical module name so legacy facade sync resolves the same globals.
    sys.modules.setdefault("longscope_task", sys.modules[__name__])
    raise SystemExit(main())
