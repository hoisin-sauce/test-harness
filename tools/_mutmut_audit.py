"""Run mutmut against harness modules in a small staged workspace.

Why staging is needed:
* tests import harness modules as top-level names (``import outcome``), so
  mutmut must run with the tools directory itself as the source root;
* running from ``tools/`` directly makes mutmut copy the huge ``llama.cpp`` and
  ``llama-b13077-rocm`` directories into every mutant workspace;
* ``python -m mutmut`` hits a Windows spawn pickling bug, so mutmut is invoked
  through ``from mutmut.__main__ import cli; cli()``.

The stage lives next to the real benchmark directories so tests that resolve
``ROOT.parent / "whack-26"`` still find the real repository.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT.parent
MUTMUT_PY = Path(os.environ.get("MUTMUT_PY")
                 or (ROOT / "buildchain" / "mutmut-venv" / "Scripts" / "python.exe"))
MUTMUT_PYTHONPATH = os.environ.get("MUTMUT_PYTHONPATH", "")
STAGE = BENCH / f".mutmut_stage_{os.getpid()}"
MUTANTS_ROOT = BENCH / f".mutmut_mutants_{os.getpid()}"
OUT_DIR = ROOT / "buildchain" / "mutmut_audit"
RESULTS_DIR = OUT_DIR / "results"
PROGRESS_RE = re.compile(
    r"(\d+)/(\d+)\s+🎉\s+(\d+)\s+🫥\s+(\d+)\s+⏰\s+(\d+)\s+🤔\s+(\d+)\s+🙁\s+(\d+)\s+🔇\s+(\d+)\s+🧙\s+(\d+)")


def _copy_stage() -> Path:
    """Create a small source root containing only harness Python files."""
    if STAGE.exists():
        shutil.rmtree(STAGE, ignore_errors=True)
    STAGE.mkdir(parents=True, exist_ok=True)
    for src in sorted((ROOT / "tools").iterdir()):
        if src.is_dir():
            continue
        if src.suffix in (".py", ".md", ".txt", ".json"):
            shutil.copy2(src, STAGE / src.name)
    # tests for design/oracle need the task definitions next to the tools
    task_src = ROOT / "buildchain" / "longscope"
    if task_src.exists():
        shutil.copytree(task_src, STAGE / "buildchain" / "longscope",
                        ignore=shutil.ignore_patterns("__pycache__"))
    return STAGE


def _write_cfg(stage: Path, module: str, tests: list[str], mutants_dir: Path) -> None:
    cfg = [
        "[mutmut]",
        "source_paths = .",
        f"mutants_dir = {os.path.relpath(mutants_dir, stage).replace(os.sep, '/')}",
        "only_mutate =",
        f"    {module}",
        "pytest_add_cli_args = -q",
        "pytest_add_cli_args_test_selection =",
    ]
    cfg.extend(f"    {t}" for t in tests)
    (stage / "setup.cfg").write_text("\n".join(cfg) + "\n", encoding="utf-8")


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    if MUTMUT_PYTHONPATH:
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (MUTMUT_PYTHONPATH + os.pathsep + old) if old else MUTMUT_PYTHONPATH
    return env


def _mutmut(stage: Path, args: list[str], timeout: float) -> tuple[int, str, str, bool]:
    cmd = [str(MUTMUT_PY), "-c", "from mutmut.__main__ import cli; cli()", *args]
    proc = subprocess.Popen(cmd, cwd=str(stage), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", env=_subprocess_env())
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=30)
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            out, err = proc.communicate(timeout=30)
        except Exception:
            out, err = "", ""
        rc = -9
    return rc, out or "", err or "", timed_out


def _generate_mutants(stage: Path, module: str, timeout: float = 120.0) -> list[str]:
    """Generate mutants without running them; return their mutmut keys."""
    code = (
        "from mutmut.__main__ import (config, makedirs, get_mutants_dir, "
        "copy_src_dir, copy_also_copy_files, setup_source_paths, "
        "store_lines_covered_by_tests, create_mutants)\n"
        "config()\n"
        "makedirs(get_mutants_dir(), exist_ok=True)\n"
        "copy_src_dir()\n"
        "copy_also_copy_files()\n"
        "setup_source_paths()\n"
        "store_lines_covered_by_tests()\n"
        "create_mutants(1)\n"
    )
    rc, out, err, to = _run_py(stage, code, timeout)
    meta = MUTANTS_ROOT / Path(module).stem / f"{module}.meta"
    if not meta.exists():
        # mutant files are stored under the configured mutants_dir with the
        # same relative path as the source (source_paths=. -> module.meta)
        meta = MUTANTS_ROOT / Path(module).stem / f"{Path(module).stem}.meta"
    if not meta.exists():
        return []
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
        return sorted((data.get("exit_code_by_key") or {}).keys())
    except Exception:
        return []


def _run_py(stage: Path, code: str, timeout: float) -> tuple[int, str, str, bool]:
    cmd = [str(MUTMUT_PY), "-c", code]
    proc = subprocess.Popen(cmd, cwd=str(stage), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", env=_subprocess_env())
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=30)
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            out, err = proc.communicate(timeout=30)
        except Exception:
            out, err = "", ""
        rc = -9
    return rc, out or "", err or "", timed_out


def run_module(module: str, tests: list[str], timeout: float = 180.0,
               max_children: int = 1, keep_mutants: bool = False,
               sample: int | None = None) -> dict:
    module = Path(module).name
    if not (ROOT / "tools" / module).exists():
        raise FileNotFoundError(module)
    stage = _copy_stage()
    stem = Path(module).stem
    mutants_dir = MUTANTS_ROOT / stem
    if mutants_dir.exists():
        shutil.rmtree(mutants_dir, ignore_errors=True)
    _write_cfg(stage, module, tests, mutants_dir)
    t0 = time.time()
    generated: list[str] = []
    selected: list[str] = []
    try:
        if sample is not None and sample > 0:
            generated = _generate_mutants(stage, module, timeout=min(120.0, timeout))
            if generated:
                if len(generated) <= sample:
                    selected = generated
                elif sample == 1:
                    selected = [generated[0]]
                else:
                    idxs = [round(i * (len(generated) - 1) / (sample - 1))
                            for i in range(sample)]
                    seen = set()
                    selected = []
                    for i in idxs:
                        if i not in seen:
                            seen.add(i)
                            selected.append(generated[i])
            run_args = ["run", "--max-children", str(max_children), *selected]
        else:
            run_args = ["run", "--max-children", str(max_children)]
        rc, out, err, timed_out = _mutmut(stage, run_args, timeout)
        elapsed = round(time.time() - t0, 2)
        progress = PROGRESS_RE.findall(out or "")
        last = None
        if progress:
            done, total, killed, skipped, timeout_n, suspicious, survived, no_tests, failed = (
                int(x) for x in progress[-1])
            last = {"done": done, "total": total, "killed": killed,
                    "skipped": skipped, "timeout": timeout_n,
                    "suspicious": suspicious, "survived": survived,
                    "no_tests": no_tests, "failed": failed}
        if not generated and mutants_dir.exists():
            meta = mutants_dir / f"{module}.meta"
            if meta.exists():
                try:
                    generated = sorted((json.loads(meta.read_text(encoding="utf-8")).get(
                        "exit_code_by_key") or {}).keys())
                except Exception:
                    generated = []
        survivors: list[str] = []
        diffs: dict[str, str] = {}
        if mutants_dir.exists():
            _rc, res_out, _res_err, _to = _mutmut(
                stage, ["results"], min(60.0, max(15.0, timeout)))
            for line in (res_out or "").splitlines():
                line = line.strip()
                if ":" in line and not line.startswith("#"):
                    name, status = line.rsplit(":", 1)
                    name, status = name.strip(), status.strip()
                    if status in ("survived", "timeout", "suspicious", "no tests"):
                        survivors.append(f"{name}: {status}")
                        if len(diffs) < 12 and status == "survived":
                            _s_rc, show_out, _s_err, _s_to = _mutmut(
                                stage, ["show", name], min(30.0, timeout))
                            if show_out:
                                diffs[name] = show_out.strip()[:3000]
        result = {
            "module": module,
            "tests": tests,
            "rc": rc,
            "timed_out": timed_out,
            "elapsed_s": elapsed,
            "mutants_generated": len(generated),
            "sampled": bool(sample and len(generated) > len(selected)),
            "selected_mutants": selected if selected else None,
            "touched": bool(last and last.get("done", 0) > 0),
            "progress": last,
            "survivors": survivors,
            "survivor_diffs": diffs,
            "stdout_tail": (out or "")[-1200:],
            "stderr_tail": (err or "")[-1200:],
            "ts": time.time(),
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / f"{stem}.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8")
        return result
    finally:
        if not keep_mutants and mutants_dir.exists():
            shutil.rmtree(mutants_dir, ignore_errors=True)
        if not keep_mutants and STAGE.exists():
            shutil.rmtree(STAGE, ignore_errors=True)


def run_fallback_module(module: str, tests: list[str], sample: int = 5,
                        timeout: float = 120.0) -> dict:
    """AST mutation fallback for top-level-only scripts mutmut cannot mutate.

    Uses tools/mutation.py.generate_mutants to mutate up to ``sample`` lines
    and runs the selected pytest files in the staged workspace for each mutant.
    """
    module = Path(module).name
    src_path = ROOT / "tools" / module
    if not src_path.exists():
        raise FileNotFoundError(module)
    stage = _copy_stage()
    t0 = time.time()
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import mutation as _mut
        src = src_path.read_text(encoding="utf-8", errors="replace")
        muts = _mut.generate_mutants(src, set(range(1, len(src.splitlines()) + 1)),
                                     cap=max(1, int(sample)))
        env = _subprocess_env()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        test_args = [str(stage / t) if not Path(t).is_absolute() else t for t in tests]
        base = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-x", "--no-header", *test_args],
            cwd=str(stage), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout)
        if base.returncode != 0:
            result = {
                "module": module, "tests": tests, "engine": "ast_fallback",
                "rc": base.returncode, "timed_out": False,
                "elapsed_s": round(time.time() - t0, 2),
                "mutants_generated": len(muts), "sampled": False,
                "selected_mutants": None, "touched": False,
                "progress": None, "survivors": [], "survivor_diffs": {},
                "stdout_tail": (base.stdout or "")[-1200:],
                "stderr_tail": (base.stderr or "")[-1200:],
                "ts": time.time(), "baseline_failed": True,
            }
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            (RESULTS_DIR / f"{Path(module).stem}.json").write_text(
                json.dumps(result, indent=1), encoding="utf-8")
            return result
        killed = survived = timed_out_n = 0
        diffs: dict[str, str] = {}
        survivors: list[str] = []
        for idx, (desc, body) in enumerate(muts, 1):
            target = stage / module
            target.write_text(body, encoding="utf-8")
            try:
                r = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "-x", "--no-header",
                     *test_args],
                    cwd=str(stage), env=env, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=timeout)
                if r.returncode == 0:
                    survived += 1
                    name = f"{Path(module).stem}.{desc}"
                    survivors.append(name + ": survived")
                    if len(diffs) < 8:
                        diffs[name] = f"{name}\n{desc}"
                else:
                    killed += 1
            except subprocess.TimeoutExpired:
                timed_out_n += 1
            finally:
                target.write_text(src, encoding="utf-8")
        result = {
            "module": module,
            "tests": tests,
            "engine": "ast_fallback",
            "rc": 0,
            "timed_out": False,
            "elapsed_s": round(time.time() - t0, 2),
            "mutants_generated": len(muts),
            "sampled": False,
            "selected_mutants": None,
            "touched": bool(muts),
            "progress": {"done": len(muts), "total": len(muts),
                         "killed": killed, "skipped": 0,
                         "timeout": timed_out_n, "suspicious": 0,
                         "survived": survived, "no_tests": 0, "failed": 0},
            "survivors": survivors,
            "survivor_diffs": diffs,
            "stdout_tail": "", "stderr_tail": "",
            "ts": time.time(),
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / f"{Path(module).stem}.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8")
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("--tests", nargs="+", required=True)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--max-children", type=int, default=1)
    ap.add_argument("--keep-mutants", action="store_true")
    ap.add_argument("--sample", type=int, default=None,
                    help="run only an evenly-spaced sample of N generated mutants")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fallback", action="store_true",
                    help="use the AST fallback for top-level-only scripts")
    args = ap.parse_args()
    if args.fallback:
        res = run_fallback_module(args.module, args.tests, sample=args.sample or 5,
                                  timeout=args.timeout)
    else:
        res = run_module(args.module, args.tests, timeout=args.timeout,
                         max_children=args.max_children,
                         keep_mutants=args.keep_mutants, sample=args.sample)
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        print(json.dumps({k: res[k] for k in
                          ("module", "rc", "timed_out", "elapsed_s",
                           "progress", "survivors")}, indent=1))
    return 0 if res["rc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
