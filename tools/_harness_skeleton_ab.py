"""A/B benchmark for HARNESS_SKELETON auto selection.

CPU arm: compares legacy pack vs forced skeleton vs auto on ls1/ls2/ls3 and a
synthetic wide task where legacy packs many required files.
GPU arm (--gpu): prefills the synthetic wide legacy and skeleton contexts on
the Qwen4 server and records prompt_n / prompt_ms / wall time.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402


def set_mode(mode: str):
    old = os.environ.get("HARNESS_SKELETON")
    if mode == "off":
        os.environ["HARNESS_SKELETON"] = "0"
    elif mode == "force":
        os.environ["HARNESS_SKELETON"] = "1"
    elif mode == "auto":
        os.environ["HARNESS_SKELETON"] = "auto"
    return old


def restore_mode(old):
    if old is None:
        os.environ.pop("HARNESS_SKELETON", None)
    else:
        os.environ["HARNESS_SKELETON"] = old


def build_variants(ws: Path, task: dict, planned, phase=None):
    old = os.environ.get("HARNESS_SKELETON")
    out = {}
    try:
        for label, val in (("legacy", "0"), ("force", "1"), ("auto", "auto")):
            os.environ["HARNESS_SKELETON"] = val
            t0 = time.perf_counter()
            ctx = ta.build_common_context(ws, task, "\n".join(task.get("spec") or []),
                                          planned, phase=phase)
            ms = (time.perf_counter() - t0) * 1000.0
            out[label] = {"chars": len(ctx), "ms": round(ms, 1), "context": ctx}
    finally:
        restore_mode(old)
    auto_ctx = out["auto"]["context"]
    out["auto"]["picked"] = ("skeleton" if auto_ctx == out["force"]["context"] else
                             "legacy" if auto_ctx == out["legacy"]["context"] else "other")
    out["legacy"].pop("context"); out["force"].pop("context"); out["auto"].pop("context")
    return out


def seed_ls_ws(tid: str, base: Path) -> tuple[Path, dict]:
    task = lt.load_task(tid)
    ws = base / f"ws_{tid}"
    shutil.copytree(lt.REPO, ws, ignore=shutil.ignore_patterns(
        "__pycache__", ".git", ".venv", ".pytest_cache", "cache", ".hypothesis"))
    task_dir = lt.TASKS / tid
    vis = task_dir / "visible"
    vt = []
    if vis.exists():
        (ws / "tests").mkdir(exist_ok=True)
        for f in sorted(vis.glob("*.py")):
            name = f"test_ls_{vis.name}_{f.name}"
            shutil.copy2(f, ws / "tests" / name)
            vt.append(f"tests/{name}")
    task["visible_test_paths"] = vt
    return ws, task


def make_wide_ws(base: Path) -> tuple[Path, dict]:
    ws = base / "ws_wide"
    pkg = ws / "widepkg"
    tests = ws / "tests"
    pkg.mkdir(parents=True)
    tests.mkdir(parents=True)
    files = []
    for i in range(30):
        rel = f"widepkg/mod{i:02d}.py"
        files.append(rel)
        body = (
            f'"""Module {i:02d}: synthetic wide task module with deterministic contract."""\n\n'
            f"VALUE_{i:02d} = {i}\n\n"
            f"def helper_{i:02d}(x: int, scale: int = 1) -> int:\n"
            f'    """Return x scaled by {i:02d} module contract."""\n'
            f"    return (x + VALUE_{i:02d}) * scale\n\n"
            f"class Widget{i:02d}:\n"
            f'    """Widget contract for module {i:02d}."""\n'
            f"    def __init__(self, name: str) -> None:\n"
            f"        self.name = name\n"
            f"    def render(self, prefix: str = '[') -> str:\n"
            f"        return prefix + self.name + ']'\n"
        )
        (ws / rel).write_text(body, encoding="utf-8")
    (ws / "tests" / "test_wide.py").write_text(
        "from widepkg.mod00 import helper_00\n\n"
        "def test_helper_00():\n    assert helper_00(2) == 2\n", encoding="utf-8")
    task = {
        "required_files": files,
        "visible_test_paths": ["tests/test_wide.py"],
        "extra_context": [],
        "spec": ["update the wide synthetic package consistently"],
        "phases": [{"id": 1, "goal": "update mod00", "files": ["widepkg/mod00.py"]}],
    }
    return ws, task


def gpu_arm(wide_ws: Path, wide_task: dict) -> dict:
    import _parked_context_probe as P
    P.LOG = ROOT / "buildchain" / "harness_skeleton_ab_gpu.log"
    planned = {"phases": wide_task["phases"]}
    old = os.environ.get("HARNESS_SKELETON")
    try:
        os.environ["HARNESS_SKELETON"] = "0"
        legacy = ta.build_common_context(wide_ws, wide_task, wide_task["spec"][0], planned,
                                         phase=wide_task["phases"][0])
        os.environ["HARNESS_SKELETON"] = "1"
        skeleton = ta.build_common_context(wide_ws, wide_task, wide_task["spec"][0], planned,
                                           phase=wide_task["phases"][0])
    finally:
        restore_mode(old)
    proc, log = P.start_server({"LLAMA_KV_BLOCK_TABLE": "0", "HARNESS_MTP": "0"}, spec=False)
    rows = []
    try:
        for label, ctx in (("legacy", legacy), ("skeleton", skeleton)):
            salt = f"SKEL-AB {label} {time.time_ns()}\n"
            c, w, d = P.req("POST", "/completion", {
                "prompt": salt + ctx, "n_predict": 1, "temperature": 0,
                "stream": False, "cache_prompt": False, "id_slot": 0}, timeout=600)
            tim = d.get("timings") or {}
            rows.append({"label": label, "status": c, "chars": len(ctx), "wall_s": w,
                         "prompt_n": tim.get("prompt_n"), "prompt_ms": tim.get("prompt_ms"),
                         "predicted_n": tim.get("predicted_n"), "error": d.get("error")})
            P.req("POST", "/slots/0?action=erase", {"filename": ""})
    finally:
        P.stop_server(proc, log)
    return {"rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "buildchain" / "harness_skeleton_ab.json"))
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="skeleton-ab-", dir=str(ROOT / "agent" / "runs")))
    try:
        results = {"tasks": {}}
        for tid in ("ls1", "ls2", "ls3"):
            ws, task = seed_ls_ws(tid, tmp)
            planned = {"phases": task.get("phases") or []}
            results["tasks"][tid] = build_variants(
                ws, task, planned, phase=(task.get("phases") or [None])[0])
        wide_ws, wide_task = make_wide_ws(tmp)
        results["wide"] = build_variants(
            wide_ws, wide_task, {"phases": wide_task["phases"]}, phase=wide_task["phases"][0])
        if args.gpu:
            results["gpu"] = gpu_arm(wide_ws, wide_task)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2))
        print("WROTE", out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
