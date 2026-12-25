"""Model-driven long-scope execution: plan, then per-phase patches.

Used by `longscope_task.py --mode agent --planner model`. The server is started
here with the production flags (same binary/KV settings as the bench tools), the
repo pack is a stable prefix so the server's prefix cache serves every later
call, and each stage is measured by the server's own prompt-eval counters.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import workspace_guard as _wg

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
EXE = ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"
URL = "http://127.0.0.1:8091"


def start_server(log_path: Path, ctx: int = 40960) -> subprocess.Popen:
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", str(ctx), "-fa", "on", "-ctk", "f16", "-ctv", "f16",
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja",
           "--cache-ram", "0", "--host", "127.0.0.1", "--port", "8091"]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 420:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("server failed to become healthy")


def chat(prompt: str, n_predict: int, timeout: int = 3600) -> dict:
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
            "top_k": 1, "stream": False, "cache_prompt": True}
    req = urllib.request.Request(URL + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _json_obj(text: str):
    if not isinstance(text, str):
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(t[i:j + 1])
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _phase_sort_key(phase: dict):
    pid = phase.get("id", 0)
    if isinstance(pid, bool):
        pid = int(pid)
    if isinstance(pid, (int, float)):
        return (0, pid, "")
    if isinstance(pid, str):
        return (1, 0.0, pid)
    return (2, 0.0, repr(pid))


def _validate_phase_schema(phases: list[dict]) -> list[str]:
    """Structural validation matching longscope_task.check_plan.

    Phase ids must be non-bool ints or strings (uniform type, unique), and
    ``files``/``depends_on`` must have well-typed list values. Semantic checks
    (path existence, coverage, cycles, >=3 phases) stay in check_plan.
    """
    errs: list[str] = []
    ids: set = set()
    id_types: set = set()
    for ph in phases:
        pid = ph.get("id")
        if pid is None or isinstance(pid, bool) or not isinstance(pid, (int, str)):
            errs.append(f"phase id must be int or string: {pid!r}")
        elif pid in ids:
            errs.append(f"duplicate phase id: {pid}")
        else:
            ids.add(pid)
            id_types.add(type(pid).__name__)
        raw_files = ph.get("files")
        if raw_files is not None and not (
                isinstance(raw_files, list)
                and all(isinstance(f, str) for f in raw_files)):
            errs.append(f"phase {pid!r}: files must be a list of strings")
        raw_deps = ph.get("depends_on")
        if raw_deps is not None:
            if not isinstance(raw_deps, list):
                errs.append(f"phase {pid!r}: depends_on must be a list")
            else:
                for dep in raw_deps:
                    if isinstance(dep, bool) or not isinstance(dep, (int, str)):
                        errs.append(f"phase {pid!r}: invalid dependency {dep!r}")
    if len(id_types) > 1:
        errs.append("phase ids must all be int or all be string")
    return errs


def _resolve_patch_path(ws: Path, raw_path) -> Path | None:
    """Resolve a model-supplied relative path safely inside the workspace.

    Accepts any safe repository-relative path (not just package tests), and
    rejects absolute/drive paths, ``..`` traversal, empty paths, control
    directories, and symlink/junction escapes.
    """
    if not isinstance(raw_path, str) or not raw_path:
        return None
    return _wg.resolve_workspace_path(ws, raw_path, allow_tests=True)


def repo_pack(ws: Path, files: list[str], cap: int = 120000) -> str:
    out = []
    for rel in files:
        p = ws / rel
        if not p.exists():
            continue
        try:
            s = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(s) > 20000:
            s = s[:20000] + "\n# ... truncated ...\n"
        out.append(f"\n\n===== FILE: {rel} =====\n{s}")
        if sum(len(x) for x in out) > cap:
            break
    return "".join(out)


PLAN_SYS = """You are a senior engineer planning a multi-file change in a Python repo.
Reply with JSON only, no prose, matching:
{"phases":[{"id":1,"goal":"...","files":["path"],"symbols":["X"],"tests":["-k x"],"depends_on":[]}],
 "invariants":["..."],"risks":["..."]}
Rules: at least 3 phases; every file must exist; declare dependencies; invariants must name the cross-file property that must hold at the end."""

PATCH_SYS = """You are executing one phase of a plan. Reply with JSON only:
{"files":[{"path":"relative/path.py","content":"FULL new file contents"}],"notes":"..."}
Rules: only touch the files for this phase; emit complete file contents; keep existing behaviour and tests working."""


def run(ws: Path, task: dict, log_path: Path, n_plan: int = 900, n_patch: int = 2600,
        max_phases: int | None = None, cap_chars: int = 120000, gate=None) -> dict:
    proc = start_server(log_path)
    out = {"calls": [], "plan": None}
    try:
        pack = repo_pack(ws, task.get("required_files", []), cap_chars)
        spec = "\n".join(task.get("spec", []))
        plan_prompt = f"{PLAN_SYS}\n\nTASK:\n{spec}\n\nREPO:\n{pack}\n\nJSON plan:\n"
        try:
            r = chat(plan_prompt, n_plan)
        except Exception as exc:
            out["error"] = f"plan request failed: {exc}"
            return out
        if not isinstance(r, dict):
            r = {}
        tm = r.get("timings") if isinstance(r.get("timings"), dict) else {}
        out["calls"].append({"stage": "plan", "prompt_n": tm.get("prompt_n"),
                             "predicted_n": tm.get("predicted_n"),
                             "prefill_tok_s": tm.get("prompt_per_second")})
        plan = _json_obj(r.get("content"))
        out["plan"] = plan
        if not plan:
            out["error"] = "plan JSON unparsable"
            return out
        raw_phases = plan.get("phases", [])
        if not isinstance(raw_phases, list):
            out["error"] = "plan phases must be a list"
            return out
        if any(not isinstance(p, dict) for p in raw_phases):
            out["error"] = "plan phase entry must be an object"
            return out
        schema_errs = _validate_phase_schema(raw_phases)
        if schema_errs:
            out["error"] = "invalid plan phases: " + "; ".join(schema_errs)
            return out
        phases = sorted(raw_phases, key=_phase_sort_key)
        if max_phases:
            phases = phases[:max_phases]
        out["phase_results"] = []
        for ph in phases:
            raw_phase_files = ph.get("files")
            phase_files = (list(raw_phase_files)
                           if isinstance(raw_phase_files, list) else [])
            cur = repo_pack(ws, phase_files, 40000)
            prompt = (f"{PATCH_SYS}\n\nTASK:\n{spec}\n\nPLAN:\n{json.dumps(plan)}\n\n"
                      f"PHASE {ph.get('id')}: {ph.get('goal')}\nFILES:\n{cur}\n\nJSON patch:\n")
            stage = f"phase {ph.get('id')}"
            try:
                r2 = chat(prompt, n_patch)
            except Exception as exc:
                out["calls"].append({"stage": stage, "error": str(exc)[:200]})
                out["phase_results"].append({
                    "phase": ph.get("id"), "applied": 0, "files": [],
                    "gate": None, "error": f"patch request failed: {exc}"})
                continue
            if not isinstance(r2, dict):
                r2 = {}
            tm2 = r2.get("timings") if isinstance(r2.get("timings"), dict) else {}
            out["calls"].append({"stage": stage, "prompt_n": tm2.get("prompt_n"),
                                 "predicted_n": tm2.get("predicted_n"),
                                 "prefill_tok_s": tm2.get("prompt_per_second")})
            patch = _json_obj(r2.get("content"))
            if not isinstance(patch, dict):
                patch = {}
            raw_files = patch.get("files")
            if not isinstance(raw_files, list):
                raw_files = []
            applied = 0
            for f in raw_files:
                if not isinstance(f, dict):
                    continue
                raw_path = f.get("path")
                if not isinstance(raw_path, str):
                    continue
                dst = _resolve_patch_path(ws, raw_path)
                if dst is None:
                    continue
                content = f.get("content")
                if not isinstance(content, str) or not content.strip():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
                applied += 1
            g = gate(ws) if gate else None
            out["phase_results"].append({"phase": ph.get("id"), "applied": applied,
                                         "files": [f.get("path") for f in raw_files
                                                   if isinstance(f, dict)],
                                         "gate": g})
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(2)
