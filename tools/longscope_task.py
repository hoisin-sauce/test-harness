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


def load_task(tid: str) -> dict:
    p = TASKS / tid / "task.json"
    return json.loads(p.read_text(encoding="utf-8"))


def attach_task_plugin(task: dict, task_dir: Path) -> None:
    """Attach an optional task-owned harness hook module path to *task*."""
    raw = str((task or {}).get("harness_plugin") or "").strip()
    if not raw:
        return
    p = Path(raw)
    if not p.is_absolute():
        p = Path(task_dir) / p
    try:
        p = p.resolve()
    except OSError:
        pass
    task["_task_dir"] = str(Path(task_dir).resolve())
    if p.is_file():
        task["_task_plugin"] = str(p)


def _copy_ignore(repo: Path):
    """Ignore build/runtime junk without dropping source packages named cache."""
    repo_res = Path(repo).resolve()

    def _ignore(dirpath: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        try:
            is_root = Path(dirpath).resolve() == repo_res
        except OSError:
            is_root = False
        for name in names:
            if name in {".venv", "__pycache__", ".pytest_cache", ".hypothesis"}:
                ignored.add(name)
            elif name == "cache" and is_root:
                ignored.add(name)
        return ignored
    return _ignore


def seed_workspace(tid: str, suffix: str = "") -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    ws = RUNS / f"ls{tid}-{stamp}{suffix}"
    n = 1
    while ws.exists():
        n += 1
        ws = RUNS / f"ls{tid}-{stamp}{suffix}-{n}"
    shutil.copytree(REPO, ws, ignore=_copy_ignore(REPO))
    return ws


def copy_tests(src: Path, ws: Path) -> int:
    """Copy task tests under ``ws/tests/test_ls_<dir>_...`` names.

    Nested/flat flattening collisions (``sub/test_h.py`` vs
    ``sub_test_h.py``) are disambiguated with a deterministic suffix so no
    test file is silently overwritten.
    """
    n = 0
    if not src.exists():
        return 0
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(src.rglob("*.py")) if f.is_file()]
    rels = [f.relative_to(src).as_posix() for f in files]
    names = _wg.map_test_names(src.name, rels)
    for f, rel in zip(files, rels):
        shutil.copy2(f, ws / "tests" / names[rel])
        n += 1
    return n


def overlay_reference(task_dir: Path, ws: Path) -> int:
    """Overlay reference files, then run the top-level ``apply.py`` last.

    Regular reference files are copied first so ``apply.py`` sees the complete
    reference tree and its edits are final.  Only the top-level
    ``reference/apply.py`` is executed; nested files named ``apply.py`` are
    ordinary reference files and are preserved.  If ``apply.py`` fails, any
    static overlays applied by this call are rolled back before re-raising.
    """
    ref = task_dir / "reference"
    n = 0
    if not ref.exists():
        return 0
    apply_py = ref / "apply.py"
    backups: list[tuple[Path, bool, bytes | None]] = []

    def _backup(dst: Path) -> None:
        if any(b[0] == dst for b in backups):
            return
        try:
            existed = dst.is_file()
            data = dst.read_bytes() if existed else None
        except OSError:
            existed, data = False, None
        backups.append((dst, existed, data))

    def _rollback() -> None:
        for dst, existed, data in reversed(backups):
            try:
                if existed and data is not None:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(data)
                elif not existed and dst.exists():
                    dst.unlink()
            except OSError:
                pass

    try:
        for f in sorted(ref.rglob("*")):
            if f.is_dir() or f == apply_py:
                continue
            rel = f.relative_to(ref)
            dst = ws / rel
            _backup(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            n += 1
        if apply_py.is_file():
            subprocess.run([str(PY), str(apply_py)], cwd=str(ws),
                           check=True, timeout=300)
            n += 1
    except BaseException:
        _rollback()
        raise
    return n


def _env_float(name: str, default: float = 0.0) -> float:
    try:
        raw = os.environ.get(name)
        if raw is None or not str(raw).strip():
            return float(default)
        return float(raw)
    except (TypeError, ValueError):
        return float(default)


def _env_timeout(name: str, default: float) -> int | float:
    value = _env_float(name, default)
    if value <= 0:
        value = float(default)
    return int(value) if float(value).is_integer() else value


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() not in ("", "0", "false", "no", "off")


_GPU_YIELD_STATE: dict = {"yielded": False, "reason": ""}


def _gpuq_exe() -> str | None:
    if not os.environ.get("GPUQ_JOB_ID"):
        return None
    cand = Path(r"Z:\gpu-schedule\bin\gpuq.cmd")
    if cand.exists():
        return str(cand)
    return shutil.which("gpuq")


def _local_llama_alive() -> bool:
    """True when a llama-server still answers on the executor port."""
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


_XDIST_CACHE: dict[str, bool] = {}


def _xdist_available() -> bool:
    """True when pytest-xdist can be imported by the task venv's Python."""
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
    if not target:
        return True
    norm = str(target).replace("\\", "/").strip().rstrip("/")
    return norm in ("", ".", "tests")


def _pytest_args(target, xdist_workers: str | None = None,
                 ignore: list[str] | None = None) -> list[str]:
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


_GATE_LOCAL = threading.local()


def run_pytest(ws: Path, target, timeout: int | float | None = None,
               ignore: list[str] | None = None) -> dict:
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


def check_plan(plan: dict, task: dict, ws: Path) -> list[str]:
    if not isinstance(plan, dict):
        return ["plan must be a JSON object"]
    if not isinstance(task, dict):
        task = {}
    errs: list[str] = []
    raw_phases = plan.get("phases")
    if raw_phases is None:
        phases = []
    elif isinstance(raw_phases, list):
        phases = raw_phases
    else:
        errs.append("plan phases must be a list")
        phases = []
    if len(phases) < 3:
        errs.append(f"plan has {len(phases)} phases, need >= 3")
    ids = set()
    id_types = set()
    for p in phases:
        if not isinstance(p, dict):
            errs.append("phase entry must be an object")
            continue
        pid = p.get("id")
        if pid is None or isinstance(pid, bool) or not isinstance(pid, (int, str)):
            errs.append(f"phase id must be int or string: {pid!r}")
        elif pid in ids:
            errs.append(f"duplicate phase id: {pid}")
        else:
            ids.add(pid)
            id_types.add(type(pid).__name__)
    if len(id_types) > 1:
        errs.append("phase ids must all be int or all be string")
    for p in phases:
        if not isinstance(p, dict):
            continue
        raw_files = p.get("files")
        if raw_files is None:
            files = []
        elif isinstance(raw_files, list) and all(isinstance(f, str) for f in raw_files):
            files = raw_files
        else:
            errs.append(f"phase {p.get('id')}: files must be a list of strings")
            files = []
        for f in files:
            if _wg.resolve_workspace_path(ws, str(f), allow_tests=True) is None:
                errs.append(f"phase {p.get('id')}: unsafe file path: {f}")
            elif not (ws / f).exists() and f not in task.get("required_files", []):
                errs.append(f"phase {p.get('id')}: file does not exist: {f}")
        raw_deps = p.get("depends_on")
        if raw_deps is None:
            deps = []
        elif isinstance(raw_deps, list):
            deps = raw_deps
        else:
            errs.append(f"phase {p.get('id')}: depends_on must be a list")
            deps = []
        for dep in deps:
            if isinstance(dep, bool) or not isinstance(dep, (int, str)):
                errs.append(f"phase {p.get('id')}: invalid dependency {dep!r}")
            elif dep not in ids:
                errs.append(f"phase {p.get('id')}: unknown dependency {dep}")
    # acyclic + coverage
    seen, stack = set(), set()

    def visit(i, path):
        if i in path:
            errs.append(f"dependency cycle: {path + [i]}")
            return
        if i in seen:
            return
        for p in phases:
            if not isinstance(p, dict) or p.get("id") != i:
                continue
            raw_deps = p.get("depends_on")
            if not isinstance(raw_deps, list):
                continue
            for d in raw_deps:
                if isinstance(d, bool) or not isinstance(d, (int, str)):
                    continue
                visit(d, path + [i])
        seen.add(i)

    for i in ids:
        visit(i, [])
    raw_required = task.get("required_files", [])
    required_files = ([f for f in raw_required if isinstance(f, str)]
                      if isinstance(raw_required, list) else [])
    declared: set = set()
    for p in phases:
        if not isinstance(p, dict):
            continue
        raw_files = p.get("files")
        if isinstance(raw_files, list) and all(isinstance(f, str) for f in raw_files):
            declared.update(raw_files)
    for f in required_files:
        if f not in declared:
            errs.append(f"plan does not touch required file: {f}")
    if not plan.get("invariants"):
        errs.append("plan has no invariants")
    return errs


def oracle_failed_relation_sources(oracle: dict | None, verdict: dict | None,
                                   max_chars: int = 3000) -> str:
    """Return source excerpts of failed oracle relations (production contract)."""
    if not isinstance(oracle, dict) or not oracle.get("file") or not isinstance(verdict, dict):
        return ""
    failed_ids = []
    for key in ("invariant_failures", "delta_failures"):
        for f in verdict.get(key) or []:
            if isinstance(f, dict) and f.get("id"):
                failed_ids.append(str(f["id"]))
    if not failed_ids:
        return ""
    try:
        src = Path(oracle["file"]).read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except Exception:
        return ""
    chunks = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in failed_ids:
            seg = ast.get_source_segment(src, node) or ""
            if seg:
                chunks.append(seg)
    if not chunks:
        return ""
    joined = "\n\n".join(chunks)
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n# ... truncated ..."
    return "\n\nFAILED ORACLE RELATION SOURCE (must pass):\n" + joined


def hidden_failure_summary(gate: dict | None) -> str:
    """Non-leaking summary of a hidden gate failure for repair prompts."""
    if not isinstance(gate, dict):
        return ""
    tail = gate.get("tail") or []
    failures = sum(1 for line in tail if str(line).strip().startswith("FAILED "))
    state = gate.get("state") or "fail"
    return (f"hidden gate {state} (exit={gate.get('exit')}; "
            f"{failures} failure line(s) reported)")


def visible_gate_failure_text(ws: Path, gates: dict | None) -> str:
    """Visible/repository gate failure details safe to quote in final repair."""
    vg = (gates or {}).get("visible") or {}
    if not isinstance(vg, dict) or vg.get("exit", 0) == 0:
        return ""
    tail = [str(x) for x in (vg.get("tail") or [])]
    parts: list[str] = []
    if tail:
        parts.append("\n\nVISIBLE GATE FAILURE:\n" + "\n".join(tail[-16:]))
    src = failing_test_source(ws, tail, allow_repo_tests=True)
    if src:
        parts.append(src)
    return "".join(parts)


def failing_test_source(ws: Path, tail: list[str] | str, max_lines: int = 80,
                        *, allow_repo_tests: bool = False) -> str:
    """Return the source of the first FAILED test named in the tail.

    Visible tests and (when ``allow_repo_tests`` is set, for gates that run in
    the main workspace) ordinary repository tests may be quoted; hidden tests
    are never quoted (allowlist/prefix check).
    """
    text = tail if isinstance(tail, str) else "\n".join(tail or [])
    for m in re.finditer(r"(tests/[A-Za-z0-9_./-]+\.py)::([A-Za-z0-9_]+)", text):
        rel, name = m.group(1), m.group(2)
        fname = Path(rel).name
        if (fname.startswith("test_ls_hidden_") or fname.startswith("test_agent_")
                or fname in HIDDEN_TESTS):
            continue
        is_visible = fname in VISIBLE_TESTS
        if not is_visible and not allow_repo_tests:
            continue
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True)
        if p is None:
            continue
        try:
            src_text = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src_text)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                src = ast.get_source_segment(src_text, node) or ""
                lines = src.splitlines()
                if len(lines) > max_lines:
                    lines = lines[:max_lines] + ["# ... truncated ..."]
                label = ("the failing visible test" if is_visible
                         else "the failing repository test")
                return f"\n\n{rel}::{name} ({label}):\n" + "\n".join(lines) + "\n"
    return ""


_GATE_CACHE: "OrderedDict[tuple[str, str], tuple[str, dict]]" = OrderedDict()
_GATE_CACHE_MAX = 64
_GATE_CACHE_LOCK = threading.Lock()
_GATE_CACHE_VERSION = "2"
_FINGERPRINT_SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "__pycache__",
                          ".pytest_cache", ".hypothesis", ".harness"}


def _ws_fingerprint(ws: Path) -> str:
    """Content hash of files a gate can observe (all file types, bounded cache)."""
    h = hashlib.sha256()
    for p in sorted(ws.rglob("*")):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        parts = rel.parts
        if any(part in _FINGERPRINT_SKIP_DIRS for part in parts):
            continue
        if parts and parts[0] == "cache":
            continue
        if not p.is_file():
            continue
        name = p.name
        if (name.endswith((".pyc", ".pyo", ".log")) or name.startswith(".gate")
                or name in (".coverage",)):
            continue
        try:
            st = p.stat()
            if st.st_size > 5 * 1024 * 1024:
                digest = f"size:{st.st_size}:mtime:{st.st_mtime_ns}"
            else:
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
        h.update(f"{rel.as_posix()}:{st.st_size}:{digest}\n".encode())
    return h.hexdigest()


def _is_generated_test_rel(rel: str) -> bool:
    """True for harness/model-generated tests under ``tests/``."""
    norm = _wg.normalize_rel_path(str(rel or ""))
    parts = norm.split("/")
    if len(parts) < 2 or not parts[0].casefold() == "tests":
        return False
    return parts[-1].casefold().startswith("test_agent_")


def _generated_test_paths(ws: Path) -> list[str]:
    """All existing generated test files (active, discarded or untracked)."""
    ws = Path(ws)
    out: set[str] = set()
    tests_dir = ws / "tests"
    try:
        if tests_dir.is_dir():
            for p in tests_dir.rglob("test_agent_*.py"):
                if p.is_file():
                    rel = _wg.relative_to_workspace(p, ws)
                    if rel and _is_generated_test_rel(rel):
                        out.add(rel)
    except OSError:
        pass
    return sorted(out)


def auto_targets(ws: Path, task: dict) -> list[str]:
    """Test files likely to cover the task's modules, for tasks without phase_tests.

    A module imported by almost everything (e.g. base) is skipped: running the
    whole suite for it defeats the purpose. The final gate still runs everything.
    Generated ``tests/test_agent_*.py`` files are never authoritative targets.
    """
    if not isinstance(task, dict):
        task = {}
    picked: list[str] = []
    raw_visible = task.get("visible_test_paths")
    for f in (raw_visible if isinstance(raw_visible, (list, tuple)) else []):
        if not isinstance(f, str) or _is_generated_test_rel(f):
            continue
        if _wg.resolve_workspace_path(ws, f, allow_tests=True,
                                      must_exist=True) is not None:
            picked.append(f)
    raw_required = task.get("required_files")
    for f in (raw_required if isinstance(raw_required, (list, tuple)) else []):
        if not isinstance(f, str) or not f.strip():
            continue
        m = Path(f).stem
        hits = []
        direct = []
        for t in sorted((ws / "tests").glob("test_*.py")):
            rel = "tests/" + t.name
            if _is_generated_test_rel(rel):
                continue
            if rel in picked:
                continue
            if m in set(t.stem.split("_")):
                direct.append(rel)
            try:
                src = t.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if re.search(rf"\b{re.escape(m)}\b", src):
                hits.append(rel)
        if 0 < len(hits) <= 8:
            picked.extend(h for h in hits if h not in picked)
        elif 0 < len(direct) <= 8:
            # Common module names (e.g. adapter, core) match many test bodies;
            # still include the test files named after the module so their
            # module-level imports run during the phase gate.
            picked.extend(h for h in direct if h not in picked)
    picked = [p for p in picked if not _is_generated_test_rel(p)]
    return picked or ["tests/"]


def _phase_gate_targets(ws: Path, task: dict,
                        active_phase=None) -> list[str]:
    """Targets for a phase gate: explicit per-phase/phase_tests, else auto.

    ``phase_tests_by_phase`` (keyed by declared phase id) lets task metadata
    supply phase-specific visible acceptance tests; fall back to global
    ``phase_tests`` then auto targets.
    """
    if not isinstance(task, dict):
        task = {}
    mapping = task.get("phase_tests_by_phase")
    if isinstance(mapping, dict) and active_phase is not None:
        pt = None
        found = False
        for key, val in mapping.items():
            if str(key) == str(active_phase):
                pt = val
                found = True
                break
        if not found:
            pt = task.get("phase_tests")
    else:
        pt = task.get("phase_tests")
    candidates: list[str] = []
    if isinstance(pt, str):
        s = pt.strip()
        if s:
            candidates = [s]
    elif isinstance(pt, (list, tuple)):
        candidates = [x.strip() for x in pt
                      if isinstance(x, str) and x.strip()]
    candidates = [c for c in candidates if not _is_generated_test_rel(c)]
    if candidates:
        return candidates
    return auto_targets(ws, task)


def _focus_node_valid(ws: Path, node: str) -> bool:
    """Validate a pytest node id: safe workspace path + AST-defined names."""
    node = str(node).strip()
    if not node:
        return False
    rel = node.split("::", 1)[0].strip()
    if not rel:
        return False
    p = _wg.resolve_workspace_path(ws, rel, allow_tests=True,
                                   allow_hidden=True, must_exist=True)
    if p is None or not p.is_file():
        return False
    norm_rel = _wg.relative_to_workspace(p, ws) or rel
    if _is_generated_test_rel(norm_rel):
        return False
    if "::" not in node:
        return True
    raw_parts = node.split("::")[1:]
    names: list[str] = []
    for raw in raw_parts:
        name = raw.split("[", 1)[0].strip()
        if not name:
            return False
        names.append(name)
    try:
        src = p.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError, ValueError):
        return False
    body: list[ast.stmt] = list(tree.body)
    for idx, name in enumerate(names):
        matches = [n for n in body
                   if isinstance(n, (ast.ClassDef, ast.FunctionDef,
                                     ast.AsyncFunctionDef))
                   and n.name == name]
        if not matches:
            return False
        found = matches[-1]
        if idx < len(names) - 1:
            if not isinstance(found, ast.ClassDef):
                return False
            body = list(found.body)
    return True


def run_phase_gate(ws: Path, targets: list[str] | None = None,
                   focus: list[str] | None = None) -> dict:
    """Per-phase gate: the task's visible tests plus the existing tests that the
    task's files can plausibly break, so a regression is caught in the phase that
    caused it rather than only at the end.

    ``focus`` narrows the run to explicit pytest node ids when those node ids
    exist in the workspace; otherwise the regular ``targets`` selection is used.
    """
    targets_list = [str(t).strip() for t in (targets or [])
                    if isinstance(t, str) and str(t).strip()
                    and not _is_generated_test_rel(str(t))]
    if isinstance(focus, str):
        focus = [focus]
    focus_list = [str(f).strip() for f in (focus or []) if str(f).strip()]
    focus_ids = [f for f in focus_list if _focus_node_valid(ws, f)]
    if focus_ids:
        selected = focus_ids
        key = (str(ws), ",".join(targets_list) + "|focus:" + ",".join(focus_ids))
    else:
        selected = []
        for p in (targets_list or ["tests/"]):
            if _is_generated_test_rel(p):
                continue
            if _wg.resolve_workspace_path(ws, p, allow_tests=True,
                                          allow_hidden=True) is None:
                continue
            if (ws / p).exists():
                selected.append(p)
        if not selected:
            selected = ["tests/"]
        key = (str(ws), ",".join(targets_list))
    fp = _GATE_CACHE_VERSION + ":" + _ws_fingerprint(ws)
    with _GATE_CACHE_LOCK:
        hit = _GATE_CACHE.get(key)
    if hit and hit[0] == fp:
        return {**hit[1], "cached": True}
    timeout = _env_timeout("HARNESS_GATE_TIMEOUT_S", 600)
    args = [str(PY), "-m", "pytest", "-q", "-x", "--no-header"] + selected
    ignores = _generated_test_paths(ws)
    directories = [p for p in selected
                   if (ws / p).is_dir() or p.replace("\\", "/").rstrip("/")
                   in ("tests", "tests/")]
    if ignores and (directories or any(_is_generated_test_rel(p)
                                       for p in selected)):
        args += [f"--ignore={g}" for g in ignores]
    try:
        rc, lines, dt = _run_to_file(args, ws, timeout, ws / ".gate-phase.log")
        run_error = False
    except Exception as exc:
        rc, lines, dt = 1, [f"phase gate execution error: {type(exc).__name__}: {exc}"], 0.0
        run_error = True
    # keep the assertion and the traceback location so the executor can act on them
    keep = [l for l in lines
            if l.startswith(("E ", ">", "FAILED", "assert"))
            or re.match(r"^[A-Za-z0-9_./\\-]+\.py:\d+:", l)
            or re.match(r"^_{3,}.*_{3,}$", l)]
    timed_out = rc == -9
    if timed_out:
        tail = _format_timeout_tail(timeout, lines, keep=keep, limit=24)
    else:
        tail = (keep[-24:] if keep else lines[-6:])
    out = {"exit": rc, "s": round(dt, 2), "tail": tail,
           "last": lines[-1] if lines else "", "timed_out": timed_out}
    if rc != 0 and not run_error:
        out["failed_test_src"] = failing_test_source(ws, lines, allow_repo_tests=True)
    if run_error:
        out["state"] = "error"
    with _GATE_CACHE_LOCK:
        _GATE_CACHE[key] = (fp, out)
        _GATE_CACHE.move_to_end(key)
        while len(_GATE_CACHE) > _GATE_CACHE_MAX:
            _GATE_CACHE.popitem(last=False)
    return out


def _gate_with_state(res: dict, *, required: int = 0, copied: int = 0) -> dict:
    out = dict(res or {})
    if out.get("state") not in ("missing", "error"):
        if out.get("timed_out"):
            out["state"] = "error"
        else:
            out["state"] = "pass" if out.get("exit") == 0 else "fail"
    out["required_files"] = int(out.get("required_files", required))
    out["copied_files"] = int(out.get("copied_files", copied))
    return out


def run_phase_hidden_gate(ws: Path, task: dict | None,
                          phase_id) -> dict | None:
    """Run held-out tests declared for one fixed phase in an isolated copy."""
    if not isinstance(task, dict) or phase_id is None:
        return None
    mapping = task.get("phase_hidden_tests")
    if not isinstance(mapping, dict):
        return None
    rels = mapping.get(str(phase_id))
    if rels is None:
        rels = mapping.get(phase_id)
    if not rels:
        return None
    if isinstance(rels, str):
        rels = [rels]
    tid = str(task.get("id") or "")
    task_dir = TASKS / tid if tid else None
    if task_dir is None or not task_dir.is_dir():
        return None
    chosen = []
    for rel in rels:
        if not isinstance(rel, str) or not rel.strip():
            continue
        p = task_dir / rel.strip()
        try:
            if p.resolve().relative_to(task_dir.resolve()) is None:
                continue
        except ValueError:
            continue
        if p.is_file() and p.suffix == ".py":
            chosen.append(p)
    if not chosen:
        return {"exit": 1, "s": 0.0, "state": "error", "timed_out": False,
                "tail": ["phase hidden tests missing or unreadable"]}
    root = None
    try:
        root = Path(tempfile.mkdtemp(prefix=ws.name + f"-ph{phase_id}-hidden-",
                                     dir=str(ws.parent)))
        snap = root / "ws"
        shutil.copytree(ws, snap,
                        ignore=shutil.ignore_patterns("__pycache__",
                                                      ".pytest_cache"))
        tdir = snap / "tests"
        tdir.mkdir(parents=True, exist_ok=True)
        targets = []
        for i, src in enumerate(chosen):
            name = f"test_ls_hidden_phase{phase_id}_{i}_{src.name}"
            shutil.copy2(src, tdir / name)
            targets.append(f"tests/{name}")
        res = run_phase_gate(snap, targets)
    except Exception as exc:
        return {"exit": 1, "s": 0.0, "state": "error", "timed_out": False,
                "tail": [f"phase hidden gate error: {type(exc).__name__}: {exc}"]}
    finally:
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
    if not isinstance(res, dict):
        return {"exit": 1, "s": 0.0, "state": "error", "timed_out": False,
                "tail": ["phase hidden gate returned non-object"]}
    if res.get("exit", 0) != 0:
        fails = sum(1 for l in (res.get("tail") or [])
                    if str(l).strip().startswith("FAILED "))
        return {"exit": 1, "s": res.get("s", 0.0), "state": "fail",
                "timed_out": bool(res.get("timed_out")),
                "tail": [f"phase {phase_id} held-out gate failed "
                         f"(exit={res.get('exit')}; {fails} failure line(s))"],
                "last": "phase held-out gate failed"}
    return {"exit": 0, "s": res.get("s", 0.0), "state": "pass",
            "timed_out": False, "tail": [], "last": ""}


_ACTIVE_PHASE = threading.local()


def set_active_phase(phase_id) -> None:
    """Record the active phase for the current thread (parallel phases)."""
    _ACTIVE_PHASE.phase_id = phase_id


def get_active_phase() -> object:
    return getattr(_ACTIVE_PHASE, "phase_id", None)


def run_task_phase_gate(ws: Path, task: dict | None) -> dict:
    """Visible/repo phase gate plus any held-out tests for the active phase."""
    task = task if isinstance(task, dict) else {}
    active_phase = get_active_phase()
    if active_phase is None:
        active_phase = task.get("_active_phase")
    res = run_phase_gate(ws, _phase_gate_targets(ws, task, active_phase))
    hidden = run_phase_hidden_gate(ws, task, active_phase)
    if isinstance(hidden, dict) and hidden.get("exit", 0) != 0:
        merged = dict(res)
        merged["exit"] = 1
        merged["state"] = hidden.get("state", "fail")
        merged["timed_out"] = bool(res.get("timed_out")
                                   or hidden.get("timed_out"))
        merged["s"] = round(float(res.get("s") or 0.0)
                            + float(hidden.get("s") or 0.0), 2)
        merged["tail"] = (list(res.get("tail") or [])
                          + list(hidden.get("tail") or []))[-24:]
        merged["last"] = "phase held-out gate failed"
        return merged
    return res


def run_gates(ws: Path, task: dict, tag: str, integrity=None) -> dict:
    out: dict = {"tag": tag, "hidden_files": 0, "complete": True, "errors": []}
    try:
        g_verify = _gtests.verify(ws)
    except Exception as exc:
        g_verify = {"ok": False, "tests": 0,
                    "issues": [{"why": f"manifest verify failed: {exc}"}]}
    gen_active = _gtests.active_paths(ws, existing_only=True)
    if integrity is not None:
        try:
            chk = integrity.verify_and_restore(ws)
        except Exception as exc:
            msg = f"integrity check failed: {type(exc).__name__}: {exc}"
            out["integrity_error"] = msg
            out["complete"] = False
            out["errors"].append(msg)
            chk = {"tampered": []}
        if chk.get("tampered"):
            out["integrity_tampered"] = chk["tampered"]

    tid = str(task.get("id") or "")
    task_dir = TASKS / tid if tid else None

    # --- visible gate completeness -------------------------------------
    visible_declared = bool(task.get("visible"))
    vis_src = (task_dir / "visible") if task_dir is not None else None
    vis_required = (len(list(vis_src.rglob("*.py")))
                    if visible_declared and vis_src is not None and vis_src.exists() else 0)
    vis_copied = 0
    if visible_declared:
        for rel in task.get("visible_test_paths") or []:
            if _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True) is not None:
                vis_copied += 1
    visible_ready = True
    if visible_declared and (vis_required == 0 or vis_copied == 0 or vis_copied < vis_required):
        state = "error" if vis_required == 0 else "missing"
        msg = f"visible tests {state}: copied {vis_copied}/{vis_required}"
        out["visible"] = {"state": state, "exit": 1, "s": 0.0,
                          "tail": [msg], "timed_out": False,
                          "required_files": vis_required, "copied_files": vis_copied}
        out["complete"] = False
        out["errors"].append(msg)
        visible_ready = False

    # --- hidden gate completeness + isolated snapshot ------------------
    hidden_declared = bool(task.get("hidden"))
    hidden_required = 0
    hidden_ws = None
    hidden_snapshot_root = None
    hid = 0
    hidden_ready = False
    if hidden_declared:
        hid_src = (task_dir / "hidden") if task_dir is not None else None
        hidden_required = (len(list(hid_src.rglob("*.py")))
                           if hid_src is not None and hid_src.exists() else 0)
        if hidden_required == 0:
            msg = "hidden tests error: 0 files declared"
            out["hidden"] = {"state": "error", "exit": 1, "s": 0.0,
                             "tail": [msg], "timed_out": False,
                             "required_files": 0, "copied_files": 0}
            out["complete"] = False
            out["errors"].append(msg)
        else:
            try:
                hidden_snapshot_root = Path(tempfile.mkdtemp(
                    prefix=ws.name + "-hidden-", dir=str(ws.parent)))
                hidden_ws = hidden_snapshot_root / "ws"
                shutil.copytree(
                    ws, hidden_ws,
                    ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
                hid = copy_tests(hid_src, hidden_ws)
            except Exception as exc:
                if hidden_snapshot_root is not None:
                    shutil.rmtree(hidden_snapshot_root, ignore_errors=True)
                hidden_snapshot_root = None
                hidden_ws = None
                hid = 0
                msg = f"hidden snapshot failed: {exc}"
                out["hidden"] = {"state": "error", "exit": 1, "s": 0.0,
                                 "tail": [msg], "timed_out": False,
                                 "required_files": hidden_required, "copied_files": 0}
                out["complete"] = False
                out["errors"].append(msg)
            else:
                out["hidden_files"] = hid
                if hid < hidden_required:
                    msg = f"hidden tests missing: copied {hid}/{hidden_required}"
                    out["hidden"] = {"state": "missing", "exit": 1, "s": 0.0,
                                     "tail": [msg], "timed_out": False,
                                     "required_files": hidden_required, "copied_files": hid}
                    out["complete"] = False
                    out["errors"].append(msg)
                    shutil.rmtree(hidden_snapshot_root, ignore_errors=True)
                    hidden_snapshot_root = None
                    hidden_ws = None
                else:
                    if integrity is not None:
                        try:
                            hchk = integrity.verify_hidden(hidden_ws)
                        except Exception as exc:
                            msg = f"hidden verification failed: {type(exc).__name__}: {exc}"
                            shutil.rmtree(hidden_snapshot_root, ignore_errors=True)
                            hidden_snapshot_root = None
                            hidden_ws = None
                            out["hidden"] = {
                                "state": "error", "exit": 1, "s": 0.0,
                                "tail": [msg], "timed_out": False,
                                "required_files": hidden_required,
                                "copied_files": hid}
                            out["complete"] = False
                            out["errors"].append(msg)
                        else:
                            hidden_ready = True
                            if hchk.get("tampered"):
                                out["integrity_tampered"] = (
                                    (out.get("integrity_tampered") or [])
                                    + hchk["tampered"])
                    else:
                        hidden_ready = True

    def _run_gate_pytest(path):
        try:
            p_ignores = _generated_test_paths(Path(path))
            if p_ignores:
                res = run_pytest(path, "tests/", ignore=p_ignores)
            else:
                res = run_pytest(path, "tests/")
            if not isinstance(res, dict):
                raise TypeError("gate runner returned a non-object result")
            return res
        except Exception as exc:
            return {"exit": 1, "s": 0.0,
                    "tail": [f"gate execution error: {type(exc).__name__}: {exc}"],
                    "timed_out": False, "state": "error"}

    def _run_hidden(path):
        _GATE_LOCAL.no_xdist = True
        try:
            return _run_gate_pytest(path)
        finally:
            _GATE_LOCAL.no_xdist = False

    try:
        if visible_ready and hidden_ready and hidden_ws is not None:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fv = ex.submit(_run_gate_pytest, ws)
                fh = ex.submit(_run_hidden, hidden_ws)
                try:
                    v_res = fv.result()
                except Exception as exc:
                    v_res = {"exit": 1, "s": 0.0,
                             "tail": [f"visible gate error: {exc}"],
                             "timed_out": False, "state": "error"}
                try:
                    h_res = fh.result()
                except Exception as exc:
                    h_res = {"exit": 1, "s": 0.0,
                             "tail": [f"hidden gate error: {exc}"],
                             "timed_out": False, "state": "error"}
                out["visible"] = _gate_with_state(v_res, required=vis_required,
                                                   copied=vis_copied)
                out["hidden"] = _gate_with_state(h_res, required=hidden_required,
                                                  copied=hid)
        else:
            if visible_ready:
                out["visible"] = _gate_with_state(
                    _run_gate_pytest(ws),
                    required=vis_required, copied=vis_copied)
            if hidden_ready and hidden_ws is not None:
                out["hidden"] = _gate_with_state(
                    _run_hidden(hidden_ws), required=hidden_required, copied=hid)
    finally:
        if hidden_snapshot_root is not None:
            shutil.rmtree(hidden_snapshot_root, ignore_errors=True)

    # Advisory self-tests from the per-run manifest: run them separately so
    # stale model-authored tests are visible ("double check everything") but
    # never decide the authoritative visible/hidden gate result.
    if gen_active or g_verify.get("tests") or g_verify.get("issues"):
        st = None
        if gen_active:
            try:
                st = run_pytest(ws, gen_active, timeout=_env_timeout(
                    "HARNESS_SELF_TEST_TIMEOUT_S", 180))
                if not isinstance(st, dict):
                    raise TypeError("self-test runner returned a non-object result")
            except Exception as exc:
                st = {"exit": 1, "s": 0.0,
                      "tail": [f"self-test execution error: {exc}"],
                      "timed_out": False}
            _gtests.record_run(ws, st.get("exit", 1), tail=st.get("tail"),
                               elapsed_s=st.get("s"))
        out["self_tests"] = {
            "advisory": True,
            "files": gen_active,
            "exit": None if st is None else st.get("exit"),
            "state": ("none" if st is None else
                      ("pass" if st.get("exit") == 0 else "fail")),
            "s": None if st is None else st.get("s"),
            "tail": [] if st is None else st.get("tail"),
            "manifest_ok": g_verify.get("ok", True),
            "manifest_issues": g_verify.get("issues") or [],
            "note": ("model-authored tests are advisory and excluded from "
                     "authoritative visible/hidden gates"),
        }

    for name in ("visible", "hidden"):
        g = out.get(name)
        if isinstance(g, dict) and (g.get("state") in ("error", "missing")
                                    or g.get("timed_out")):
            out["complete"] = False
            if not out["errors"]:
                out["errors"].append(f"{name} gate {g.get('state')}")
    return out

def _phase_unresolved_reason(rec) -> str | None:
    """Return a reason when a phase record ended unresolved, else None."""
    if not isinstance(rec, dict):
        return None
    gate = rec.get("gate")
    if not isinstance(gate, dict) and ("exit" in rec or "timed_out" in rec):
        gate = rec
    oracle = rec.get("oracle")
    gate_failed = isinstance(gate, dict) and (
        gate.get("timed_out") or gate.get("exit", 0) not in (0, None))
    oracle_failed = isinstance(oracle, dict) and oracle.get("ok") is False
    explicit_unresolved = rec.get("unresolved") is True
    if not gate_failed and not oracle_failed and not explicit_unresolved:
        return None
    explicit_reason = (rec.get("unresolved_reason") or rec.get("reason")
                       or rec.get("why"))
    pid = rec.get("phase", rec.get("id", rec.get("phase_id")))
    bits: list[str] = []
    if gate_failed:
        bits.append(f"gate exit={gate.get('exit')}")
        if gate.get("timed_out"):
            bits.append("phase gate timed out")
    if oracle_failed:
        invs = [str(f.get("id")) for f in (oracle.get("invariant_failures") or [])
                if isinstance(f, dict) and f.get("id") is not None]
        bits.append("oracle ok=False" + (f" ({', '.join(invs[:4])})" if invs else ""))
    if explicit_unresolved:
        rr = str(explicit_reason or "").strip()
        if rr and rr not in bits:
            bits.append(rr)
    if rec.get("repair_aborted"):
        ra = str(rec.get("repair_aborted")).strip()
        if ra and ra not in bits:
            bits.append(ra)
    if not bits:
        bits.append("marked unresolved")
    where = f"phase {pid} " if pid is not None else "a phase "
    return f"{where}unresolved after repair budget: " + "; ".join(bits)


def _describe_unresolved_phase(up) -> dict | None:
    if not up:
        return None
    if isinstance(up, dict):
        pid = up.get("phase", up.get("id", up.get("phase_id")))
        reason = (up.get("reason") or up.get("why") or up.get("detail")
                  or up.get("message"))
        if reason:
            where = f"phase {pid} " if pid is not None else ""
            return {"phase": pid,
                    "reason": f"{where}unresolved after repair budget: {reason}",
                    "raw": up}
        rec = dict(up)
        if pid is not None:
            rec.setdefault("phase", pid)
        reason = _phase_unresolved_reason(rec)
        if reason:
            return {"phase": pid, "reason": reason, "raw": up}
        where = f"phase {pid} " if pid is not None else ""
        return {"phase": pid,
                "reason": f"{where}unresolved after repair budget", "raw": up}
    return {"phase": up, "reason": f"phase {up} unresolved after repair budget",
            "raw": up}


def _unresolved_phase_info(m) -> dict | None:
    """Find an unresolved phase from two-agent output or its phase records."""
    if not isinstance(m, dict):
        return None
    info = _describe_unresolved_phase(m.get("unresolved_phase"))
    if info:
        return info
    phases = m.get("phases") if isinstance(m.get("phases"), list) else []
    for rec in phases:
        reason = _phase_unresolved_reason(rec)
        if reason:
            return {"phase": rec.get("phase", rec.get("id", rec.get("phase_id"))),
                    "reason": reason, "raw": rec}
    return None


def _unresolved_phase_from_result(res: dict) -> dict | None:
    info = _unresolved_phase_info(res.get("two_agent"))
    if info:
        return info
    for rec in res.get("phase_gates") or []:
        reason = _phase_unresolved_reason(rec)
        if reason:
            return {"phase": rec.get("phase", rec.get("id", rec.get("phase_id"))),
                    "reason": reason, "raw": rec}
    return None


def _agent_deadline_exceeded(m) -> bool:
    if not isinstance(m, dict):
        return False
    for key in ("max_wall_exceeded", "deadline_exceeded", "wall_timeout",
                "wall_budget_exceeded"):
        if m.get(key):
            return True
    return False


def _attempt_out_path(out_arg: str | None, idx: int, total: int) -> Path | None:
    if not out_arg:
        return None
    base = Path(out_arg).resolve()
    if total <= 1:
        return base
    return base.with_name(f"{base.stem}.attempt{idx + 1}{base.suffix}")


def _run_attempt_impl(args, base_task: dict, task_dir: Path, planned_text: str,
                      clarifications: list[dict] | None, oracle_base: dict | None,
                      corpus_base: dict | None, attempt_idx: int, total: int,
                      runtime=None, attempt_sync=None) -> dict:
    """Run one isolated attempt (fresh workspace, thread-local logs, slot)."""
    t_attempt_start = time.time()
    raw_max_phases = getattr(args, "max_phases", None)
    try:
        max_phases = (None if raw_max_phases is None
                      else max(0, int(raw_max_phases)))
    except (TypeError, ValueError):
        max_phases = None
    max_wall_s = _env_float("HARNESS_MAX_WALL_S", 0.0)
    deadline = (time.time() + max_wall_s) if max_wall_s > 0 else None
    task = copy.deepcopy(base_task)
    if deadline is not None:
        # Per-attempt deadline is carried on the task copy (and thread-local in
        # twoagent.run); do not write the process-global env var for attempts.
        task["_deadline_ts"] = deadline
    out_path = _attempt_out_path(getattr(args, "out", None), attempt_idx, total)
    if out_path is None:
        out_path = RUNS / (f"ls2a-{task['id']}-{time.strftime('%Y%m%d-%H%M%S')}-"
                           f"a{attempt_idx + 1}-{os.getpid()}.json")
    events_path = out_path.with_suffix(".events.jsonl") if out_path else None
    questions_path = out_path.with_suffix(".questions.json") if out_path else None
    _events.configure(events_path, questions_path)
    _agent_log.configure(out_path)
    _journal.configure(out_path=out_path)
    suffix = f"-a{attempt_idx + 1}" if total > 1 else ""
    ws = seed_workspace(task["id"], suffix=suffix)
    result = {"task": task["id"], "mode": args.mode, "workspace": str(ws),
              "schema_version": _outcome.SCHEMA_VERSION,
              "harness_version": _outcome.TOOL_VERSION,
              "oracle_ok": None, "corpus_ok": None}
    if out_path is not None:
        result["out"] = str(out_path)
    if total > 1:
        result["attempt"] = attempt_idx + 1
    planned_arg = getattr(args, "planned_changes", None)
    if planned_arg:
        result["planned_changes_file"] = str(Path(planned_arg).resolve())
        result["planned_changes_chars"] = len(planned_text)
        try:
            if not Path(planned_arg).is_file():
                result["planned_changes_missing"] = True
        except OSError:
            result["planned_changes_missing"] = True
    _events.emit("run_start", task=task["id"], mode=args.mode, protocol=args.protocol,
                 planner=args.planner, planned_changes_chars=len(planned_text),
                 planned_changes_file=planned_arg or "",
                 attempt=(attempt_idx + 1 if total > 1 else None))
    _agent_log.log_system(
        "Run started",
        text=(f"Task: {task.get('id')} — {task.get('title', '')}\n"
              f"Mode: {args.mode} · Protocol: {args.protocol} · Planner: {args.planner}\n"
              f"Workspace: {ws}\nOutput: {args.out}"),
        data={"task": task["id"], "mode": args.mode, "protocol": args.protocol,
              "planner": args.planner, "workspace": str(ws), "output": args.out,
              "attempt": (attempt_idx + 1 if total > 1 else None),
              "planned_changes_file": planned_arg or "",
              "planned_changes_chars": len(planned_text),
              "required_files": task.get("required_files") or [],
              "extra_context": task.get("extra_context") or [],
              "spec": task.get("spec") or []})
    if planned_text:
        _agent_log.log_system("Human planned changes", text=planned_text)
    _agent_log.log_system(
        "Task specification",
        text="\n".join(f"{i + 1}. {line}" for i, line in enumerate(task.get("spec") or [])),
        data={"required_files": task.get("required_files") or [],
              "visible_tests": task.get("visible_test_paths") or []})

    vis_n = copy_tests(task_dir / "visible", ws) if task.get("visible") else 0
    result["visible_files"] = vis_n
    vis_src = task_dir / "visible"
    if task.get("visible") and vis_src.exists():
        vis_files = [p for p in sorted(vis_src.rglob("*.py")) if p.is_file()]
        vis_rels = [p.relative_to(vis_src).as_posix() for p in vis_files]
        vis_map = _wg.map_test_names(vis_src.name, vis_rels)
        vis_names = [vis_map[rel] for rel in vis_rels]
    else:
        vis_names = []
    task["visible_test_paths"] = [f"tests/{n}" for n in vis_names if (ws / "tests" / n).exists()]
    if args.protocol == "design":
        stored_ws = _dc.load_standard_answers(ws=ws, task=task, task_dir=task_dir)
        base_clar = [c for c in (clarifications or [])
                     if isinstance(c, dict) and c.get("answer")]
        merged_clar = (_dc._merge_lookup(stored_ws, base_clar)
                       if (stored_ws or base_clar) else [])
        clarifications = merged_clar or None
        if merged_clar:
            _dc.persist_standard_answers(ws=ws, clarifications=merged_clar,
                                         task=task, task_dir=task_dir)
            result["standard_answers_file"] = str(
                ws / _dc.STANDARD_ANSWERS_RELPATH)

    integ = Integrity(ws, task_dir, task)
    result["integrity"] = integ.record()
    _journal.start(ws, meta={
        "task": task.get("id"), "mode": args.mode, "protocol": args.protocol,
        "planner": args.planner, "out": str(out_path or ""),
        "attempt": (attempt_idx + 1 if total > 1 else None)})
    bench: dict = result.setdefault("timings", {})
    bench["setup_s"] = round(time.time() - t_attempt_start, 3)

    def _finalize(res: dict) -> dict:
        res["integrity"] = integ.summary()
        _gws = res.get("workspace")
        if _gws:
            try:
                res["generated_tests"] = _gtests.summary(Path(str(_gws)))
            except Exception:
                pass
        oc = _outcome.compute_outcome(res, task)
        if res.get("model_error") and oc["outcome"] in _outcome.SUCCESS_OUTCOMES:
            oc = dict(oc)
            oc["outcome"] = "failed"
            oc["reasons"] = [f"model generation failed: {res['model_error']}"] + list(
                oc.get("reasons") or [])
        red_expected = bool(args.mode == "red" or res.get("red_expected"))
        res["ok"] = _outcome.outcome_allows_ok(oc["outcome"], args.mode,
                                               red_expected=red_expected)
        res["mode_ok"] = _outcome.mode_ok(oc["outcome"], args.mode,
                                           red_expected=red_expected)
        reasons = list(oc.get("reasons") or [])
        if res.get("unresolved_phase_reason"):
            why = str(res["unresolved_phase_reason"])
            if why not in reasons:
                reasons.append(why)
        if res.get("max_wall_exceeded"):
            why = f"max wall-time budget exceeded after {res.get('budget_limit_s', '?')}s"
            if res.get("stopped_at"):
                why += f" ({res.get('stopped_at')})"
            if why not in reasons:
                reasons.append(why)
        oc["reasons"] = reasons
        res["outcome"] = oc["outcome"]
        res["outcome_detail"] = oc
        res["verification"] = _outcome.verification_summary(res)
        _journal.finish({
            "outcome": res["outcome"], "ok": res.get("ok"),
            "reasons": oc.get("reasons") or [],
            "oracle_ok": res.get("oracle_ok"), "corpus_ok": res.get("corpus_ok"),
            "elapsed_s": res.get("elapsed_s")})
        _journal.reset()
        _events.emit("run_end", outcome=res["outcome"], ok=res.get("ok"),
                     elapsed_s=res.get("elapsed_s"),
                     reasons=oc.get("reasons") or [],
                     oracle_ok=res.get("oracle_ok"),
                     corpus_ok=res.get("corpus_ok"),
                     attempt=res.get("attempt"))
        _agent_log.log_system(
            "Run finished",
            text=(f"Outcome: {res['outcome']} · ok={res.get('ok')} · "
                  f"elapsed={res.get('elapsed_s')}s\nReasons: "
                  + ("; ".join(oc.get("reasons") or []) or "none")),
            data={"outcome": res["outcome"], "ok": res.get("ok"),
                  "elapsed_s": res.get("elapsed_s"),
                  "reasons": oc.get("reasons") or [],
                  "oracle_ok": res.get("oracle_ok"),
                  "oracle_counts": res.get("oracle_counts"),
                  "corpus_ok": res.get("corpus_ok"),
                  "gates": res.get("gates"), "verification": res.get("verification"),
                  "design_status": (res.get("two_agent") or {}).get("design", {}).get("status")
                  if isinstance((res.get("two_agent") or {}).get("design"), dict) else None})
        return res

    def _finish_early(res: dict) -> dict:
        _finalize(res)
        text = json.dumps(res, indent=1)
        if out_path:
            out_path.write_text(text, encoding="utf-8")
        return res

    t0_attempt = time.time()
    oracle = copy.deepcopy(oracle_base) if oracle_base is not None else None
    corpus = oracle.get("corpus") if oracle is not None else (
        copy.deepcopy(corpus_base) if corpus_base is not None else None)
    if oracle is not None and isinstance(oracle.get("gate"), dict) \
            and not oracle["gate"].get("ok", True):
        result["oracle"] = {"gate": oracle["gate"],
                             "classification": oracle.get("classification"),
                             "final": {"ok": False}, "results": {}}
        result["oracle_ok"] = False
        result["elapsed_s"] = round(time.time() - t0_attempt, 1)
        bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
        return _finish_early(result)
    _or = None
    if args.oracle and (task.get("relations") or task.get("corpus")):
        import oracle as _or
    if oracle is not None:
        result["oracle_gate"] = oracle["gate"]
    if corpus_base is not None and corpus is not None:
        result["corpus_recorded"] = {"ok": corpus["ok"],
                                     "cases": [c["case"] for c in corpus["cases"]]}

    def _deadline_hit() -> bool:
        return deadline is not None and time.time() >= deadline

    def _wall_stop(where: str) -> dict:
        result["red_expected"] = False
        result["max_wall_exceeded"] = True
        result["exhausted_budget"] = True
        result["budget_limit_s"] = max_wall_s
        result["stopped_at"] = where
        result["skipped_final_gates"] = (result.get("skipped_final_gates")
                                         or where)
        result["elapsed_s"] = round(time.time() - t0_attempt, 1)
        bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
        reason = f"max wall-time budget exceeded after {max_wall_s:g}s ({where})"
        _events.emit("wall_budget_exceeded", where=where, max_wall_s=max_wall_s,
                     elapsed_s=result["elapsed_s"], reason=reason)
        _agent_log.log_action("validator", f"Wall-time budget exceeded ({where})",
                              text=reason,
                              data={"max_wall_s": max_wall_s, "where": where})
        return _finish_early(result)

    def _fail_fast_stop(info: dict) -> dict:
        reason = info.get("reason") or "unresolved phase"
        result["red_expected"] = False
        raw = info.get("raw")
        result["unresolved_phase"] = raw if raw is not None else info.get("phase")
        result["unresolved_phase_reason"] = reason
        result["skipped_final_gates"] = "unresolved_phase"
        result["skipped_final_gates_reason"] = reason
        result["elapsed_s"] = round(time.time() - t0_attempt, 1)
        bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
        _events.emit("fail_fast_phase", phase=info.get("phase"), reason=reason,
                     skipped="final_gates")
        _agent_log.log_action("validator", "Fail-fast: unresolved phase",
                              text=reason,
                              data={"phase": info.get("phase"), "reason": reason,
                                    "skipped_final_gates": True})
        return _finish_early(result)

    if args.mode == "reference":
        _ref_before = _journal.workspace_manifest(ws)
        result["reference_files"] = overlay_reference(task_dir, ws)
        _journal.record_tree_sync(ws, _ref_before, actor="harness",
                                  reason="reference_overlay")

    if args.mode == "agent":
        if _deadline_hit():
            return _wall_stop("before_agent")
        # A scripted planner stands in for the model: it produces the task's
        # phase list (and can be overridden with --plan-file to show rejection).
        if args.plan_file:
            plan = json.loads(Path(args.plan_file).read_text(encoding="utf-8"))
        elif args.planner == "model" and args.protocol in ("two-agent", "design"):
            import longscope_twoagent
            base_gate = lambda w: run_task_phase_gate(w, task)

            def gate(w):
                chk = integ.verify_and_restore(w)
                if chk["tampered"]:
                    result["integrity_tamper"] = (result.get("integrity_tamper") or []) + chk["tampered"]
                    result["integrity"] = integ.summary()
                return base_gate(w)

            log_name = f"ls2a-{task['id']}" + (f"-a{attempt_idx + 1}" if total > 1 else "")
            t_agent = time.time()
            try:
                m = longscope_twoagent.run(
                    ws, task, ROOT / "buildchain" / log_name,
                    gate=gate, max_phases=max_phases,
                    oracle=oracle, protocol=args.protocol,
                    clarifications=(copy.deepcopy(clarifications) if clarifications is not None else None),
                    runtime=runtime, attempt_sync=attempt_sync,
                    attempt_id=(attempt_idx if attempt_sync is not None else None))
            except Exception as exc:
                _call_attempt_sync_done(attempt_sync, attempt_idx)
                m = {"protocol": args.protocol, "plan": None, "calls": [],
                     "error": f"two-agent run failed: {exc}"}
            if not isinstance(m, dict):
                m = {"protocol": args.protocol, "plan": None, "calls": [],
                     "error": "two-agent run returned a non-object result",
                     "raw": repr(m)[:200]}
            bench["agent_run_s"] = round(time.time() - t_agent, 3)
            result["two_agent"] = m
            if m.get("error"):
                result["model_error"] = str(m["error"])
            if _deadline_hit() or _agent_deadline_exceeded(m):
                return _wall_stop("after_agent")
            design_obj = m.get("design") if isinstance(m.get("design"), dict) else {}
            design_clar = design_obj.get("clarifications")
            if args.protocol == "design" and isinstance(design_clar, list) \
                    and design_clar:
                merged_persist = _dc._merge_lookup(
                    _dc.load_standard_answers(ws=ws, task=task), design_clar)
                _dc.persist_standard_answers(ws=ws, clarifications=merged_persist,
                                             task=task, task_dir=task_dir,
                                             out_path=out_path)
                result["standard_answers_file"] = str(
                    ws / _dc.STANDARD_ANSWERS_RELPATH)
            _st = design_obj.get("status") if args.protocol == "design" else "satisfied"
            if args.protocol == "design" and _st != "satisfied":
                # design mode: never start coding from a failed, traded-off,
                # unclarified or contract-incomplete design.  Questions are
                # written beside --out as a template the caller fills and
                # passes back with --answers (or the standard answers file).
                result["design_status"] = _st
                result["needs_clarification"] = _st == "needs_clarification"
                result["needs_contract_spec"] = _st == "needs_contract_spec"
                result["design_failed"] = _st not in (
                    "needs_clarification", "needs_contract_spec")
                result["contract_gaps"] = design_obj.get("contract_gaps") or []
                if _st in ("needs_clarification", "needs_contract_spec"):
                    raw_qs = design_obj.get("questions")
                    qs = ([q for q in raw_qs if isinstance(q, dict)]
                          if isinstance(raw_qs, list) else [])
                    result["clarification_questions"] = qs
                    if out_path and qs:
                        tpl = {"clarifications": [
                            {"id": q.get("id"), "question": q.get("text"),
                             "why": q.get("why", ""), "options": q.get("options") or [],
                             "default": q.get("default"), "answer": ""} for q in qs]}
                        qf = out_path.with_suffix(".questions.json")
                        qf.write_text(json.dumps(tpl, indent=1), encoding="utf-8")
                        result["questions_file"] = str(qf)
                result["red_expected"] = False
                result["elapsed_s"] = round(time.time() - t0_attempt, 1)
                bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
                return _finish_early(result)
            if _env_bool("HARNESS_FAIL_FAST_PHASE", False):
                info = _unresolved_phase_info(m)
                if info:
                    return _fail_fast_stop(info)
            raw_plan = m.get("plan")
            if isinstance(raw_plan, dict):
                plan = raw_plan
            else:
                if raw_plan is not None and not result.get("model_error"):
                    result["model_error"] = "model plan is not an object"
                elif (not result.get("model_error") and not m.get("error")
                      and args.protocol == "design"):
                    result["model_error"] = "model plan is missing"
                plan = {"phases": []}
        elif args.planner == "model":
            import longscope_model
            t_agent = time.time()
            try:
                m = longscope_model.run(
                    ws, task, ROOT / "buildchain" / f"lsmodel-{task['id']}.log",
                    gate=lambda w: run_task_phase_gate(w, task))
            except Exception as exc:
                m = {"error": f"model run failed: {exc}", "plan": None, "calls": []}
            if not isinstance(m, dict):
                m = {"error": "model run returned a non-object result",
                     "plan": None, "calls": [], "raw": repr(m)[:200]}
            bench["agent_run_s"] = round(time.time() - t_agent, 3)
            result["model"] = m
            if m.get("error"):
                result["model_error"] = str(m["error"])
            if _deadline_hit() or _agent_deadline_exceeded(m):
                return _wall_stop("after_agent")
            raw_plan = m.get("plan")
            if isinstance(raw_plan, dict):
                plan = raw_plan
            else:
                if raw_plan is not None and not result.get("model_error"):
                    result["model_error"] = "model plan is not an object"
                elif not result.get("model_error") and not m.get("error"):
                    result["model_error"] = "model plan is missing"
                plan = {"phases": []}
        else:
            plan = {"phases": task["phases"],
                    "invariants": task.get("invariants", ["registry/adapter agreement"]),
                    "risks": []}
        errs = check_plan(plan, task, ws)
        result["plan_valid"] = not errs
        result["plan_errors"] = errs
        if (args.planner == "model" and errs and not result.get("model_error")
                and (args.protocol != "two-agent" or "plan" in m)):
            result["model_error"] = "invalid model plan: " + "; ".join(errs[:4])
        result["phase_gates"] = []
        if not errs:
            plan["phases"] = sorted(plan["phases"], key=lambda p: p.get("id", 0))
            for ph in plan["phases"]:
                chk = integ.verify_and_restore(ws)
                if chk["tampered"]:
                    result["integrity_tamper"] = (result.get("integrity_tamper") or []) + chk["tampered"]
                g = run_task_phase_gate(ws, task)
                result["phase_gates"].append({"phase": ph.get("id"), **g})
            # the scripted planner's execution = the reference implementation
            if args.planner == "scripted":
                _ref_before = _journal.workspace_manifest(ws)
                result["reference_files"] = overlay_reference(task_dir, ws)
                _journal.record_tree_sync(ws, _ref_before, actor="harness",
                                          reason="reference_overlay")

    if _deadline_hit():
        return _wall_stop("before_final_gates")
    if _env_bool("HARNESS_FAIL_FAST_PHASE", False):
        info = _unresolved_phase_from_result(result)
        if info:
            return _fail_fast_stop(info)
    t_gates = time.time()
    _gpuq_yield_if_idle(runtime, reason="final gates / oracle (pre-repair)")
    gates = run_gates(ws, task, args.mode, integrity=integ)
    bench["final_gates_s"] = round(time.time() - t_gates, 3)
    if gates.get("integrity_tampered"):
        result["integrity_tamper"] = (result.get("integrity_tamper") or []) + gates.pop("integrity_tampered")
    result["gates"] = gates
    _agent_log.log_action(
        "validator", "Final gates (pre-repair)",
        text="\n".join(f"{k}: exit={v.get('exit')} tail={v.get('tail')}"
                        for k, v in gates.items() if isinstance(v, dict)),
        data=gates)
    if result.get("phase_gates"):
        _agent_log.log_action("validator", "Scripted phase gates", data=result["phase_gates"])
    final_oracle = None
    if _or is not None and oracle is not None:
        t_eval = time.time()
        final_oracle = _or.evaluate(ws, oracle, py=PY, allow_unimplemented=False)
        bench["final_oracle_eval_s"] = round(time.time() - t_eval, 3)
        result["oracle_pre_repair"] = final_oracle["verdict"]
    final_corpus = None
    if _or is not None and corpus is not None:
        t_corpus = time.time()
        final_corpus = _or.replay_corpus(ws, corpus, py=PY)
        bench["final_corpus_replay_s"] = round(time.time() - t_corpus, 3)
        result["corpus_pre_repair"] = {"ok": final_corpus["ok"],
                                       "regressions": final_corpus["regressions"]}
    gate_failed = (gates.get("hidden", {}).get("exit", 0) != 0
                   or gates.get("visible", {}).get("exit", 0) != 0)
    oracle_failed = final_oracle is not None and not final_oracle["verdict"]["ok"]
    corpus_failed = final_corpus is not None and not final_corpus["ok"]
    if (args.mode == "agent" and args.planner == "model"
            and (gate_failed or oracle_failed or corpus_failed)):
        import longscope_twoagent as _ta_fix
        fix_text = ""
        for _k in ("visible", "hidden"):
            _gk = gates.get(_k) or {}
            fix_text += "\n".join(str(x) for x in (_gk.get("tail") or [])) + "\n"
            if _gk.get("failed_test_src"):
                fix_text += str(_gk.get("failed_test_src")) + "\n"
        if final_oracle is not None:
            _fv = final_oracle.get("verdict") or {}
            fix_text += json.dumps(_fv, default=str)
            fix_text += _ta_fix.oracle_relation_api_hint(ws, oracle, _fv)
        fixed_imp = (list(_ta_fix.fix_missing_local_imports(ws, fix_text) or [])
                     + list(_ta_fix.fix_missing_module_exports(ws, fix_text) or []))
        fixed_imp += list(_ta_fix.task_plugin_gate_fixes(
            task, ws, fix_text, phase="final") or [])
        if final_oracle is not None:
            _fv = final_oracle.get("verdict") or {}
            fixed_imp += list(_ta_fix.task_plugin_oracle_fixes(
                task, ws, fix_text, oracle=oracle, verdict=_fv,
                phase="final") or [])
        if fixed_imp:
            _agent_log.log_action("executor", "Deterministic import/export fix (final)",
                                  text=json.dumps(fixed_imp, default=str))
            gates = run_gates(ws, task, args.mode, integrity=integ)
            result["gates"] = gates
            if _or is not None and oracle is not None:
                final_oracle = _or.evaluate(ws, oracle, py=PY, allow_unimplemented=False)
                result["oracle_pre_repair"] = final_oracle["verdict"]
            if _or is not None and corpus is not None:
                final_corpus = _or.replay_corpus(ws, corpus, py=PY)
                result["corpus_pre_repair"] = {
                    "ok": final_corpus["ok"],
                    "regressions": final_corpus["regressions"]}
            gate_failed = (gates.get("hidden", {}).get("exit", 0) != 0
                           or gates.get("visible", {}).get("exit", 0) != 0)
            oracle_failed = final_oracle is not None and not final_oracle["verdict"]["ok"]
            corpus_failed = final_corpus is not None and not final_corpus["ok"]
    # self-repair: a failed hidden gate, a failed production relation or a golden
    # corpus regression earn one bounded executor pass.  Hidden test source is
    # never quoted; relation and corpus evidence describe behaviour.
    repair_needed = (args.mode == "agent" and args.planner == "model"
                     and (gate_failed or oracle_failed or corpus_failed))
    if repair_needed:
        if _deadline_hit():
            return _wall_stop("before_final_repair")
        if not _gpuq_acquire(reason="final repair"):
            result["repair_skipped"] = "gpuq acquire failed before final repair"
            _agent_log.log_error("validator", "GPU reacquire failed",
                                 text=result["repair_skipped"])
            repair_needed = False
    if repair_needed:
        import longscope_twoagent
        tail = hidden_failure_summary(gates.get("hidden"))
        # a failing *visible* test is part of the contract, so its failure tail
        # and source may be quoted; hidden tests are never quoted.
        if gates.get("visible", {}).get("exit", 0) != 0:
            tail += visible_gate_failure_text(ws, gates)
        try:
            _lost_base = longscope_twoagent.lost_symbols_against_baseline(ws, REPO)
        except Exception:
            _lost_base = []
        if _lost_base:
            tail += ("\n\nLOST EXISTING SYMBOLS (regressions from edits; restore them):\n"
                     + "\n".join(f"- {x['path']}: {', '.join(x['lost'])}"
                                 for x in _lost_base[:12]))
        if oracle_failed:
            v = final_oracle["verdict"]
            rel = [f"- invariant {f['id']} failed: {f.get('evidence', '')}"
                   for f in v.get("invariant_failures") or []]
            rel += [f"- delta {f['id']} failed: {f.get('evidence', '')}"
                    for f in v.get("delta_failures") or []]
            if rel:
                tail += "\n\nPRODUCTION RELATIONS (metamorphic oracle):\n" + "\n".join(rel)
            tail += oracle_failed_relation_sources(oracle, v)
            tail += longscope_twoagent.oracle_relation_api_hint(ws, oracle, v)
        if corpus_failed:
            tail += ("\n\nGOLDEN CORPUS REGRESSIONS (must reproduce the old behaviour):\n"
                     + "\n".join(f"- {c}" for c in final_corpus["regressions"]))
        log_name = f"ls2a-{task['id']}-repair" + (f"-a{attempt_idx + 1}" if total > 1 else "")
        result["gates_pre_repair"] = copy.deepcopy(gates)
        _pre_vis = (gates.get("visible") or {}).get("exit")
        _pre_hid = (gates.get("hidden") or {}).get("exit")
        _pre_oracle_ok = None if final_oracle is None else bool(final_oracle["verdict"].get("ok"))
        _pre_corpus_ok = None if final_corpus is None else bool(final_corpus.get("ok"))
        _backup_root = None
        _backup_ws = None
        try:
            _backup_root = Path(tempfile.mkdtemp(prefix="ls-prerepair-", dir=str(ws.parent)))
            _backup_ws = _backup_root / "ws"
            shutil.copytree(ws, _backup_ws, ignore=shutil.ignore_patterns(
                "__pycache__", ".pytest_cache", ".gate-phase.log", ".gate-final.log"))
        except Exception:
            if _backup_root is not None:
                shutil.rmtree(_backup_root, ignore_errors=True)
            _backup_root = _backup_ws = None
        t_repair = time.time()
        rep = longscope_twoagent.repair_once(ws, task, ROOT / "buildchain" / log_name,
                                             tail, gate=gate, runtime=runtime)
        bench["final_repair_model_s"] = round(time.time() - t_repair, 3)
        result["repair"] = rep
        if _deadline_hit():
            if _backup_root is not None:
                shutil.rmtree(_backup_root, ignore_errors=True)
            return _wall_stop("before_final_gates_after_repair")
        t_gates = time.time()
        _gpuq_yield_if_idle(runtime, reason="final gates / oracle (post-repair)")
        gates = run_gates(ws, task, args.mode, integrity=integ)
        bench["final_gates_after_repair_s"] = round(time.time() - t_gates, 3)
        if gates.get("integrity_tampered"):
            result["integrity_tamper"] = (result.get("integrity_tamper") or []) + gates.pop("integrity_tampered")
        if final_oracle is not None:
            t_eval = time.time()
            final_oracle = _or.evaluate(ws, oracle, py=PY, allow_unimplemented=False)
            bench["final_oracle_eval_s"] = round(
                bench.get("final_oracle_eval_s", 0.0) + time.time() - t_eval, 3)
        if final_corpus is not None:
            t_corpus = time.time()
            final_corpus = _or.replay_corpus(ws, corpus, py=PY)
            bench["final_corpus_replay_s"] = round(
                bench.get("final_corpus_replay_s", 0.0) + time.time() - t_corpus, 3)
        _post_vis = (gates.get("visible") or {}).get("exit")
        _post_hid = (gates.get("hidden") or {}).get("exit")
        _post_oracle_ok = None if final_oracle is None else bool(final_oracle["verdict"].get("ok"))
        _post_corpus_ok = None if final_corpus is None else bool(final_corpus.get("ok"))
        _worse = ((_pre_vis == 0 and _post_vis != 0)
                  or (_pre_hid == 0 and _post_hid != 0)
                  or (_pre_oracle_ok is True and _post_oracle_ok is False)
                  or (_pre_corpus_ok is True and _post_corpus_ok is False))
        if _worse and _backup_ws is not None:
            try:
                _rb_before = _journal.workspace_manifest(ws)
                shutil.rmtree(ws)
                shutil.copytree(_backup_ws, ws, ignore=shutil.ignore_patterns(
                    "__pycache__", ".pytest_cache", ".gate-phase.log", ".gate-final.log"))
                _journal.record_tree_sync(ws, _rb_before, actor="harness",
                                          reason="final_repair_rollback")
                result["repair_rolled_back"] = True
                _agent_log.log_action(
                    "validator", "Final repair rolled back",
                    text="post-repair gates were worse than pre-repair gates; restored workspace")
                gates = run_gates(ws, task, args.mode, integrity=integ)
                result["gates_after_repair"] = gates
                if final_oracle is not None:
                    final_oracle = _or.evaluate(ws, oracle, py=PY, allow_unimplemented=False)
                if final_corpus is not None:
                    final_corpus = _or.replay_corpus(ws, corpus, py=PY)
            except Exception as exc:
                _agent_log.log_error("validator", "Final repair rollback failed",
                                     text=str(exc))
        if _backup_root is not None:
            shutil.rmtree(_backup_root, ignore_errors=True)
        result["gates_after_repair"] = gates
        # The post-repair gates are the authoritative gate state used by
        # compute_outcome(); keep result["gates"] in sync even when a repair
        # fixed (or worsened and rolled back) the pre-repair gates.
        result["gates"] = gates
        _agent_log.log_action(
            "validator", "Final gates (after repair)",
            text="\n".join(f"{k}: exit={v.get('exit')} tail={v.get('tail')}"
                            for k, v in gates.items() if isinstance(v, dict)),
            data=gates)
    if final_oracle is not None:
        result["oracle"] = {"gate": oracle["gate"], "final": final_oracle["verdict"],
                            "classification": oracle["classification"],
                            "results": final_oracle["results"]}
    if final_corpus is not None:
        result["corpus"] = {"ok": final_corpus["ok"],
                            "regressions": final_corpus["regressions"],
                            "deltas": final_corpus["deltas"],
                            "cases": len((corpus or {}).get("cases") or [])}
    oracle_final = (result.get("oracle") or {}).get("final")
    oracle_ok = (oracle_final.get("ok")
                 if isinstance(oracle_final, dict) else None)
    corpus_rec = result.get("corpus")
    corpus_ok = (corpus_rec.get("ok")
                 if isinstance(corpus_rec, dict) else None)
    result["oracle_ok"] = oracle_ok
    result["corpus_ok"] = corpus_ok
    result["red_expected"] = args.mode == "red"
    bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
    result["elapsed_s"] = round(time.time() - t0_attempt, 1)
    _finalize(result)
    if out_path:
        out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def _call_attempt_sync_done(attempt_sync, attempt_idx) -> None:
    if attempt_sync is None:
        return
    try:
        seen = getattr(attempt_sync, "_lt_task_done_ids", None)
        if seen is None:
            seen = set()
            try:
                setattr(attempt_sync, "_lt_task_done_ids", seen)
            except Exception:
                seen = None
        if seen is not None:
            if attempt_idx in seen:
                return
            seen.add(attempt_idx)
    except Exception:
        pass
    try:
        attempt_sync.done(attempt_idx)
    except Exception:
        pass


def _run_attempt(args, base_task: dict, task_dir: Path, planned_text: str,
                 clarifications: list[dict] | None, oracle_base: dict | None,
                 corpus_base: dict | None, attempt_idx: int, total: int,
                 runtime=None, attempt_sync=None) -> dict:
    """Run one attempt and always release its AttemptPhaseSync slot."""
    try:
        return _run_attempt_impl(
            args, base_task, task_dir, planned_text, clarifications,
            oracle_base, corpus_base, attempt_idx, total,
            runtime=runtime, attempt_sync=attempt_sync)
    finally:
        _call_attempt_sync_done(attempt_sync, attempt_idx)


def build_reference_tree(task_dir: Path, task: dict) -> tuple[Path | None, Path | None]:
    """Seed a temporary copy of REPO with the task reference implementation."""
    ref = task_dir / "reference"
    if not ref.exists():
        return None, None
    root = Path(tempfile.mkdtemp(prefix=f"lsref-{task.get('id', 'task')}-"))
    ws = root / "ws"
    try:
        shutil.copytree(REPO, ws, ignore=_copy_ignore(REPO))
        overlay_reference(task_dir, ws)
    except Exception as exc:
        shutil.rmtree(root, ignore_errors=True)
        raise RuntimeError(f"reference workspace build failed: {exc}") from exc
    return ws, root


def _load_corpus_for_run(corpus_path: str | Path) -> tuple[dict | None, str | None]:
    """Load checked-in golden captures; never silently recapture at runtime."""
    p = Path(corpus_path)
    golden = p.with_name("corpus.golden.json")
    if golden.exists():
        try:
            data = json.loads(golden.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"cannot read {golden.name}: {exc}"
        try:
            spec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            spec = None
        if spec is not None and isinstance(data, dict) and data.get("spec") is not None:
            if data.get("spec") != spec:
                return None, f"{golden.name} is stale: spec differs from {p.name}"
        if not isinstance(data, dict) or not data.get("cases"):
            return None, f"{golden.name} has no recorded cases"
        return data, None
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"cannot read {p.name}: {exc}"
        if isinstance(data, dict) and data.get("cases"):
            return data, None
        return None, (f"{golden.name} is missing for spec-only {p.name}; "
                      "run with --record-corpus to capture golden data")
    return None, f"corpus file not found: {p}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--mode", choices=["red", "reference", "agent"], default="red")
    ap.add_argument("--out", default=None)
    ap.add_argument("--plan-file", default=None)
    ap.add_argument("--max-phases", type=int, default=None)
    ap.add_argument("--planner", choices=["scripted", "model"], default="scripted",
                    help="model = Qwen4 two-agent/design planner; scripted = task.json phases")
    ap.add_argument("--protocol", choices=["single", "two-agent", "design"], default="single")
    ap.add_argument("--no-oracle", dest="oracle", action="store_false", default=True)
    ap.add_argument("--oracle-strict", action="store_true",
                    help="deprecated compatibility flag; oracle/corpus failures always fail the outcome")
    ap.add_argument("--record-corpus", action="store_true",
                    help="maintenance: capture checked-in corpus.golden.json for the task corpus spec")
    ap.add_argument("--answers", default=None,
                    help="JSON file with answers to pending design clarification questions")
    ap.add_argument("--extra-context", action="append", default=[],
                    help="extra repo-relative file(s) to pack into the model's cached input")
    ap.add_argument("--planned-changes", default=None,
                    help="text/markdown file with the human's planned changes (injected into prompts)")
    ap.add_argument("--attempts", type=int, default=1,
                    help="run N independent attempts in fresh workspaces (parallel on a shared -np server)")
    ap.add_argument("--parallel", type=int, default=0,
                    help="concurrent attempts: 0/1 = one task at a time (default); "
                         ">1 opts into parallel attempts sharing the slot pool")
    args = ap.parse_args()
    if args.attempts < 1:
        args.attempts = 1
    if args.max_phases is not None and args.max_phases < 0:
        args.max_phases = 0
    t0 = time.time()

    global REPO, PY
    base_task = load_task(args.task)
    task_dir = TASKS / args.task
    base_task["_task_dir"] = str(task_dir.resolve())
    attach_task_plugin(base_task, task_dir)
    raw_repo = str(base_task.get("repo") or "").strip()
    if raw_repo:
        rp = Path(raw_repo)
        if not rp.is_absolute():
            cands = [ROOT / rp, ROOT.parent / rp]
            rp = next((c for c in cands if c.exists()), cands[0])
        REPO = rp.resolve()
        rpy = REPO / ".venv" / "Scripts" / "python.exe"
        PY = rpy if rpy.exists() else DEFAULT_PY
    else:
        REPO = DEFAULT_REPO
        PY = DEFAULT_PY
    base_task["_repo_root"] = str(REPO)
    if base_task.get("relations"):
        base_task["relations"] = str((task_dir / base_task["relations"]).resolve())
    if base_task.get("corpus"):
        base_task["corpus"] = str((task_dir / base_task["corpus"]).resolve())
    if args.extra_context:
        extra = []
        for item in args.extra_context:
            for f in str(item).split(","):
                f = f.strip().replace("\\", "/")
                if f and f not in extra:
                    extra.append(f)
        base_task["extra_context"] = extra
    planned_text = read_planned_changes(args.planned_changes)
    if planned_text:
        base_task["planned_changes"] = planned_text
    elif args.planned_changes:
        try:
            missing = not Path(args.planned_changes).is_file()
        except OSError:
            missing = True
        if missing:
            print(f"warning: planned changes file not found: {args.planned_changes}",
                  file=sys.stderr, flush=True)
    # Generic per-task model/context selection (no task-id table):
    # HARNESS_MODEL_POLICY=auto estimates this task's prompt footprint and picks
    # the small low-VRAM profile at 65K when it fits, else the large 131K one.
    if (args.mode == "agent" and args.planner == "model"
            and os.environ.get("HARNESS_MODEL_POLICY", "").strip().lower()
            in ("auto", "1", "on", "true", "yes")):
        try:
            import model_policy
            _mp = model_policy.apply_policy(REPO, base_task)
            print("MODEL_POLICY " + json.dumps(_mp, sort_keys=True), flush=True)
        except Exception as _exc:
            print(f"MODEL_POLICY skipped: {_exc}", file=sys.stderr, flush=True)
    # Only visible tests may ever be quoted back to the executor; the hidden
    # tests are copied into tests/ at the final gate, so an allowlist is required.
    vis_src = task_dir / "visible"
    if base_task.get("visible") and vis_src.exists():
        vis_files = [p for p in sorted(vis_src.rglob("*.py")) if p.is_file()]
        vis_rels = [p.relative_to(vis_src).as_posix() for p in vis_files]
        VISIBLE_TESTS.update(_wg.map_test_names(vis_src.name, vis_rels).values())
    hid_src = task_dir / "hidden"
    if hid_src.exists():
        hid_files = [p for p in sorted(hid_src.rglob("*.py")) if p.is_file()]
        hid_rels = [p.relative_to(hid_src).as_posix() for p in hid_files]
        HIDDEN_TESTS.update(_wg.map_test_names(hid_src.name, hid_rels).values())

    oracle_base = None
    corpus_base = None
    _or = None
    if args.oracle and (base_task.get("relations") or base_task.get("corpus")):
        import oracle as _or
    if args.record_corpus:
        if not base_task.get("corpus"):
            print("task has no corpus spec to record")
            return 1
        if _or is None:
            import oracle as _or
        rec = _or.record_corpus(REPO, base_task["corpus"], py=PY)
        golden = Path(base_task["corpus"]).with_name("corpus.golden.json")
        golden.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps({"recorded": str(golden), "ok": rec.get("ok"),
                          "cases": len(rec.get("cases") or []),
                          "meta": rec.get("meta")}, indent=1))
        return 0 if rec.get("ok") else 1
    if args.oracle and base_task.get("relations"):
        ref_tree = None
        ref_root = None
        try:
            ref_tree, ref_root = build_reference_tree(task_dir, base_task)
            oracle_base = _or.prepare(
                REPO, base_task["relations"], reference_tree=ref_tree, py=PY,
                allow_error_delta=bool(base_task.get("oracle_allow_error_delta", False)))
        except Exception as exc:
            print(f"oracle reference validation failed: {exc}")
            return 1
        finally:
            if ref_root is not None:
                shutil.rmtree(ref_root, ignore_errors=True)
    if args.oracle and base_task.get("corpus"):
        corpus_base, corpus_err = _load_corpus_for_run(base_task["corpus"])
        if corpus_err:
            raise SystemExit(f"corpus error: {corpus_err}")
        if oracle_base is not None:
            oracle_base["corpus"] = corpus_base

    clarifications = None
    if args.protocol == "design":
        import design as _design
        stored = _dc.load_standard_answers(task=base_task, task_dir=task_dir)
        supplied = (_design.load_clarifications(args.answers)
                    if args.answers else [])
        merged = _dc._merge_lookup(stored, supplied) \
            if (stored or supplied) else []
        clarifications = merged or None
        if args.answers and merged:
            # Persist answers in the standard test-environment lookup file so
            # later runs read them without needing --answers again.
            _dc.persist_standard_answers(clarifications=merged,
                                         task=base_task, task_dir=task_dir)

    total = args.attempts
    can_share = (args.mode == "agent"
                 and args.protocol in ("two-agent", "design")
                 and (args.planner == "model"
                      or os.environ.get("HARNESS_ATTEMPT_PARENT_FORK", "0") == "1"))
    runtime = None
    if can_share and total > 1:
        import longscope_twoagent as _ta
        runtime = _ta.SharedRuntime.from_env(
            log=ROOT / "buildchain" / f"ls2a-{base_task['id']}-shared")
    # Default policy: one longscope task/attempt at a time, with all 8 slots
    # available to that attempt's internal fan-out (design subagents etc.).
    # Parallel attempts are opt-in via --parallel > 1.
    par = args.parallel if args.parallel > 1 else 1
    if not can_share:
        par = 1
    elif runtime is not None:
        par = min(par, runtime.max_workers)
    par = max(1, min(par, total))

    results: list[dict | None] = [None] * total
    attempt_sync = None
    if (runtime is not None and par > 1 and par >= total
            and os.environ.get("HARNESS_ATTEMPT_SYNC", "1") != "0"):
        import longscope_twoagent as _sync_ta
        attempt_sync = _sync_ta.AttemptPhaseSync(
            total, timeout=float(os.environ.get("HARNESS_ATTEMPT_SYNC_TIMEOUT", "600")))
    try:
        if runtime is not None:
            runtime.start()
        if par <= 1:
            for i in range(total):
                results[i] = _run_attempt(args, base_task, task_dir, planned_text,
                                          clarifications, oracle_base, corpus_base,
                                          i, total, runtime=runtime)
        else:
            with ThreadPoolExecutor(max_workers=par) as ex:
                futs = {}
                for i in range(total):
                    fut = ex.submit(_run_attempt, args, base_task, task_dir, planned_text,
                                    clarifications, oracle_base, corpus_base, i, total,
                                    runtime, attempt_sync)
                    futs[fut] = i
                for fut in as_completed(futs):
                    results[futs[fut]] = fut.result()
    finally:
        if runtime is not None:
            runtime.stop()

    final_results = [r for r in results if isinstance(r, dict)]
    if total == 1:
        res = final_results[0]
        text = json.dumps(res, indent=1)
        print(text)
        return 0 if res.get("ok") else 1

    import attempts as _attempts
    agg = _attempts.aggregate_attempts(final_results)
    batch = {
        "task": base_task["id"], "mode": args.mode,
        "attempts": total, "parallel": par,
        "runtime_np": getattr(runtime, "npar", None),
        "aggregate": agg,
        "results": [
            {"attempt": r.get("attempt", i + 1), "outcome": r.get("outcome"),
             "ok": r.get("ok"), "elapsed_s": r.get("elapsed_s"),
             "workspace": r.get("workspace"),
             "out": r.get("out")}
            for i, r in enumerate(final_results)
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    if attempt_sync is not None:
        batch["attempt_sync"] = attempt_sync.summary()
    text = json.dumps(batch, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if agg["passed"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
