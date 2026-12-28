"""Run every longscope task end-to-end with default IQ2_XXS@131K settings.

Compatibility wrapper around the central batch engine in
``harness.runner.batch``. It preserves the historical helper functions and
summary/output layout while sharing execution, gpuq, cleanup, and artifact
logic with ``tools/run_tasks.py``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from harness.runner import batch, profiles

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "buildchain" / "longscope"
PY = ROOT / "buildchain" / "gui-venv" / "Scripts" / "python.exe"
TASK_TIMEOUT_S = 1800
GPUQ = Path(r"Z:\gpu-schedule\bin\gpuq.cmd")


def cleanup_stale_llama_checkpoints(max_age_s: float = 6 * 3600) -> tuple[int, int]:
    return batch.cleanup_stale_llama_checkpoints(max_age_s=max_age_s)


def _gpuq_acquire(timeout: int = 1800) -> bool:
    return batch.gpuq_acquire(timeout, gpuq_path=GPUQ)


def task_order(requested: str | None = None) -> list[str]:
    return batch.order_tasks(TASKS_DIR, requested, ambient=dict(os.environ))


def _cli_tasks(argv: list[str]) -> str | None:
    for i, arg in enumerate(argv):
        if arg == "--tasks" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--tasks="):
            return arg.split("=", 1)[1]
    return None


def base_env() -> dict:
    env, _ = profiles.profile_env(
        ROOT, "e2e", ambient=dict(os.environ), sanitize=False)
    env["HARNESS_EXE"] = str(
        ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")
    return env


def _unique_out_dir(root: Path, stamp: str) -> Path:
    base = root / "buildchain" / f"all_tasks_e2e_test_{stamp}"
    n = 1
    while True:
        cand = base if n == 1 else base.with_name(base.name + f"_{n}")
        try:
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        except FileExistsError:
            n += 1


def _kill_tree(proc) -> None:
    batch.kill_process_tree(proc)


def _run_child(cmd: list[str], cwd: Path, env: dict, stdout_path: Path,
               timeout: int) -> tuple[int, str | None]:
    return batch.run_child(cmd, cwd, env, stdout_path, timeout)


def _copy_artifact(src: Path, dst: Path) -> None:
    batch.copy_artifact(src, dst)


def _copy_task_artifacts(tid: str, out_dir: Path, out_json: Path) -> None:
    batch.copy_task_artifacts(
        tid, out_dir, out_json, root=ROOT, copy_fn=_copy_artifact)


def main() -> int:
    argv = list(sys.argv[1:])
    if "--help" in argv or "-h" in argv:
        print("usage: run_all_e2e_tasks.py [--tasks id1[,id2,...]]")
        return 0
    cli_tasks = _cli_tasks(argv)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = _unique_out_dir(ROOT, stamp)
    tasks = task_order(cli_tasks) if cli_tasks is not None else task_order()
    print(f"ALL_TASKS_START order={tasks} out={out_dir}", flush=True)
    removed, freed = cleanup_stale_llama_checkpoints()
    if removed:
        print(f"CLEANUP stale llama checkpoints removed={removed} "
              f"freed_gb={freed / (1024 ** 3):.2f}", flush=True)

    kernel = {
        "label": "default",
        "exe": str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
    }

    def command_builder(kernel_info: dict, tid: str, kdir: Path) -> dict:
        out_json = kdir / f"{tid}.json"
        stdout_path = kdir / f"{tid}.stdout.log"
        cmd = [
            str(PY), str(ROOT / "tools" / "longscope_task.py"),
            "--task", tid, "--mode", "agent", "--planner", "model",
            "--protocol", "two-agent", "--out", str(out_json),
        ]
        return {
            "cmd": cmd,
            "cwd": ROOT,
            "result_path": out_json,
            "stdout_path": stdout_path,
        }

    def copy_hook(tid: str, kdir: Path, out_json: Path) -> None:
        _copy_task_artifacts(tid, kdir, out_json)

    opts = batch.BatchOptions(
        root=ROOT,
        out_dir=out_dir,
        task_ids=tasks,
        kernels=[kernel],
        env=base_env(),
        python=PY,
        timeout=TASK_TIMEOUT_S,
        fail_fast=True,
        mode="fresh",
        per_kernel_subdirs=False,
        cleanup_stale=True,
        manifest=None,
    )
    _summary, rc = batch.run_batch(
        opts,
        command_builder=command_builder,
        acquire_fn=_gpuq_acquire,
        child_fn=_run_child,
        copy_artifacts_fn=copy_hook,
        cleanup_fn=cleanup_stale_llama_checkpoints,
    )
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
