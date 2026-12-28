"""Task-runner process/pytest execution helpers (Phase 6)."""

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

from harness.compat import CallProxy

LEGACY_MODULE = "longscope_task"


def _sync_lt_globals() -> None:
    """Refresh module globals from tools/longscope_task (monkeypatch compat)."""
    legacy = sys.modules.get("longscope_task")
    if legacy is None:
        return
    g = globals()
    for k, v in vars(legacy).items():
        if k.startswith("__") or k == "_sync_lt_globals":
            continue
        g[k] = v


def _env_float(name: str, default: float = 0.0) -> float:
    _sync_lt_globals()
    try:
        raw = os.environ.get(name)
        if raw is None or not str(raw).strip():
            return float(default)
        return float(raw)
    except (TypeError, ValueError):
        return float(default)


def _env_timeout(name: str, default: float) -> int | float:
    _sync_lt_globals()
    value = _env_float(name, default)
    if value <= 0:
        value = float(default)
    return int(value) if float(value).is_integer() else value


def _env_bool(name: str, default: bool = False) -> bool:
    _sync_lt_globals()
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() not in ("", "0", "false", "no", "off")


def _gpuq_exe() -> str | None:
    _sync_lt_globals()
    if not os.environ.get("GPUQ_JOB_ID"):
        return None
    cand = Path(r"Z:\gpu-schedule\bin\gpuq.cmd")
    if cand.exists():
        return str(cand)
    return shutil.which("gpuq")


def _local_llama_alive() -> bool:
    """True when a llama-server still answers on the executor port."""
    _sync_lt_globals()
    import urllib.error
    import urllib.request
    port = int(os.environ.get("HARNESS_EXEC_PORT", "8091"))
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5).close()
        return True
    except urllib.error.HTTPError:
        return True
    except Exception:
        return False


def _gpuq_yield_if_idle(runtime=None, reason: str = "") -> bool:
    """Release the gpuq reservation during CPU-only work if VRAM is free.

    A yielded job keeps running (and keeps its timeout) but holds no GPU
    reservation.  Yielding is only safe once the llama-server has exited;
    gpuq cannot verify driver-level VRAM use, so this refuses to yield while
    ``runtime.exec_proc`` is alive or the executor port still answers.
    """
    _sync_lt_globals()
    if not _env_bool("HARNESS_GPU_YIELD", True):
        return False
    if not os.environ.get("GPUQ_JOB_ID"):
        return False
    if runtime is not None and getattr(runtime, "exec_proc", None) is not None:
        return False
    if _local_llama_alive():
        return False
    gpuq = _gpuq_exe()
    if not gpuq:
        return False
    try:
        r = subprocess.run([gpuq, "yield"], capture_output=True, text=True,
                           timeout=30)
    except Exception:
        return False
    if r.returncode != 0:
        return False
    _GPU_YIELD_STATE["yielded"] = True
    _GPU_YIELD_STATE["reason"] = reason
    try:
        _agent_log.log_action("validator", "GPU yielded for CPU-only phase",
                              text=reason or "CPU-only phase")
    except Exception:
        pass
    return True


def _gpuq_acquire(reason: str = "", timeout: int = 1800) -> bool:
    """Reacquire the gpuq reservation after a yield before GPU work resumes."""
    _sync_lt_globals()
    if not os.environ.get("GPUQ_JOB_ID"):
        return True
    if not _GPU_YIELD_STATE.get("yielded"):
        return True
    gpuq = _gpuq_exe()
    if not gpuq:
        return False
    try:
        r = subprocess.run([gpuq, "acquire", "--timeout", str(int(timeout))],
                           capture_output=True, text=True,
                           timeout=int(timeout) + 60)
    except Exception:
        return False
    if r.returncode != 0:
        return False
    _GPU_YIELD_STATE["yielded"] = False
    _GPU_YIELD_STATE["reason"] = ""
    try:
        _agent_log.log_action("validator", "GPU reacquired", text=reason or "")
    except Exception:
        pass
    return True


def _format_timeout_tail(timeout, lines: list[str], keep: list[str] | None = None,
                         limit: int = 24) -> list[str]:
    _sync_lt_globals()
    diag = f"GATE TIMEOUT after {timeout}s"
    nonempty = [line for line in (lines or []) if line.strip()]
    if keep:
        middle = list(keep[-(limit - 6):])
        tail = [diag] + middle + [
            line for line in nonempty[-(limit - 1 - len(middle)):]
            if line not in middle]
    else:
        tail = [diag] + nonempty[-(limit - 1):]
    return tail[:limit]


def _xdist_available() -> bool:
    """True when pytest-xdist can be imported by the task venv's Python."""
    _sync_lt_globals()
    key = str(PY)
    hit = _XDIST_CACHE.get(key)
    if hit is not None:
        return hit
    ok = False
    try:
        proc = subprocess.run([str(PY), "-c", "import xdist"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=30)
        ok = getattr(proc, "returncode", 1) == 0
    except Exception:
        ok = False
    _XDIST_CACHE[key] = ok
    return ok


def _xdist_workers() -> str | None:
    """Return the -n worker argument for final full-suite runs, or None.

    HARNESS_PYTEST_XDIST defaults to "auto" (use -n auto when xdist is
    importable in the task venv).  "0"/"off"/"false" disables it; a number
    > 1 pins -n N.
    """
    _sync_lt_globals()
    raw = os.environ.get("HARNESS_PYTEST_XDIST", "auto").strip().lower()
    if raw in ("", "0", "off", "false", "no", "disable", "disabled"):
        return None
    if raw in ("auto", "1", "on", "true", "yes", "enable", "enabled"):
        workers = "auto"
    elif raw.isdigit() and int(raw) > 1:
        workers = raw
    else:
        return None
    return workers if _xdist_available() else None


def _is_full_suite(target: str | None) -> bool:
    _sync_lt_globals()
    if not target:
        return True
    norm = str(target).replace("\\", "/").strip().rstrip("/")
    return norm in ("", ".", "tests")


def _pytest_args(target, xdist_workers: str | None = None,
                 ignore: list[str] | None = None) -> list[str]:
    _sync_lt_globals()
    args = [str(PY), "-m", "pytest", "-q", "-x", "--no-header"]
    targets = [target] if isinstance(target, str) else list(target or [])
    if (xdist_workers and isinstance(target, str)
            and _is_full_suite(target) and not ignore):
        args += ["-n", xdist_workers]
    args.extend(str(t) for t in targets)
    for rel in ignore or []:
        rel = str(rel).replace("\\", "/").lstrip("/")
        if rel:
            args.append(f"--ignore={rel}")
    return args


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a subprocess and any descendants (pytest-xdist workers)."""
    _sync_lt_globals()
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=30)
        else:
            import signal
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def _run_to_file(cmd: list[str], cwd: Path, timeout: int, log: Path) -> tuple[int, list[str], float]:
    """Run a command with stdout redirected to a file, never a pipe.

    capture_output uses pipes; a grandchild that inherits the pipe keeps it open
    after the direct child exits, so subprocess.run blocks until the grandchild
    dies (observed hanging a full harness run for 10+ minutes at 0 % CPU).
    """
    _sync_lt_globals()
    t0 = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT,
            text=True, start_new_session=(os.name != "nt"))
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            rc = -9
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        lines = []
    return rc, lines, time.time() - t0


def run_pytest(ws: Path, target, timeout: int | float | None = None,
               ignore: list[str] | None = None) -> dict:
    _sync_lt_globals()
    if timeout is None:
        timeout = _env_timeout("HARNESS_FINAL_GATE_TIMEOUT_S", 900)
    workers = None if getattr(_GATE_LOCAL, "no_xdist", False) else (
        _xdist_workers() if isinstance(target, str) and _is_full_suite(target) else None)
    cmd = _pytest_args(target, workers, ignore=ignore)
    rc, lines, dt = _run_to_file(cmd, ws, timeout, ws / ".gate-final.log")
    timed_out = rc == -9
    if timed_out:
        tail = _format_timeout_tail(timeout, lines, keep=None, limit=8)
    else:
        tail = (lines or [""])[-6:]
    return {"exit": rc, "s": round(dt, 1), "tail": tail, "timed_out": timed_out}

# --- late-bound compatibility proxies (honour lt.* monkeypatches) ---
__env_float_impl = _env_float
_env_float = CallProxy('_env_float', __env_float_impl, legacy_name=LEGACY_MODULE)
__env_timeout_impl = _env_timeout
_env_timeout = CallProxy('_env_timeout', __env_timeout_impl, legacy_name=LEGACY_MODULE)
__env_bool_impl = _env_bool
_env_bool = CallProxy('_env_bool', __env_bool_impl, legacy_name=LEGACY_MODULE)
__gpuq_exe_impl = _gpuq_exe
_gpuq_exe = CallProxy('_gpuq_exe', __gpuq_exe_impl, legacy_name=LEGACY_MODULE)
__local_llama_alive_impl = _local_llama_alive
_local_llama_alive = CallProxy('_local_llama_alive', __local_llama_alive_impl, legacy_name=LEGACY_MODULE)
__gpuq_yield_if_idle_impl = _gpuq_yield_if_idle
_gpuq_yield_if_idle = CallProxy('_gpuq_yield_if_idle', __gpuq_yield_if_idle_impl, legacy_name=LEGACY_MODULE)
__gpuq_acquire_impl = _gpuq_acquire
_gpuq_acquire = CallProxy('_gpuq_acquire', __gpuq_acquire_impl, legacy_name=LEGACY_MODULE)
__format_timeout_tail_impl = _format_timeout_tail
_format_timeout_tail = CallProxy('_format_timeout_tail', __format_timeout_tail_impl, legacy_name=LEGACY_MODULE)
__xdist_available_impl = _xdist_available
_xdist_available = CallProxy('_xdist_available', __xdist_available_impl, legacy_name=LEGACY_MODULE)
__xdist_workers_impl = _xdist_workers
_xdist_workers = CallProxy('_xdist_workers', __xdist_workers_impl, legacy_name=LEGACY_MODULE)
__is_full_suite_impl = _is_full_suite
_is_full_suite = CallProxy('_is_full_suite', __is_full_suite_impl, legacy_name=LEGACY_MODULE)
__pytest_args_impl = _pytest_args
_pytest_args = CallProxy('_pytest_args', __pytest_args_impl, legacy_name=LEGACY_MODULE)
__kill_process_tree_impl = _kill_process_tree
_kill_process_tree = CallProxy('_kill_process_tree', __kill_process_tree_impl, legacy_name=LEGACY_MODULE)
__run_to_file_impl = _run_to_file
_run_to_file = CallProxy('_run_to_file', __run_to_file_impl, legacy_name=LEGACY_MODULE)
_run_pytest_impl = run_pytest
run_pytest = CallProxy('run_pytest', _run_pytest_impl, legacy_name=LEGACY_MODULE)
