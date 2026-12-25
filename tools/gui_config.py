"""Configuration model and helpers for the Qt6 harness GUI.

Everything the GUI can control is defined here as metadata (FIELDS), so the
widgets, the command preview, presets and the tests all use the same source of
truth.  No Qt imports live in this module: it is unit-testable with plain
Python.
"""
from __future__ import annotations

import ast
import difflib
import json
import math
import re
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any

from prompt_context import planned_changes_block
import harness_paths as _hp

ROOT = Path(__file__).resolve().parent.parent
REPO = _hp.default_repo_root()
TASKS = ROOT / "buildchain" / "longscope"
TOOLS = ROOT / "tools"
DOCS_DIR = ROOT / "buildchain" / "codebase_docs"
PYTHON_EXE = ROOT.parents[1] / ".venv314" / "Scripts" / "python.exe"
GPUQ = Path(r"Z:\gpu-schedule\bin\gpuq.cmd")
MODEL_DEFAULT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE_DEFAULT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SERVER_DEFAULT = ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"


def available_tasks() -> list[str]:
    return _hp.available_tasks(TASKS)


def default_task_id() -> str:
    tid = _hp.default_task_id(TASKS)
    if tid:
        return tid
    tasks = available_tasks()
    return tasks[0] if tasks else ""


def task_package(task_dir: Path | None = None) -> str:
    td = Path(task_dir) if task_dir is not None else None
    if td is None:
        tid = default_task_id()
        td = TASKS / tid if tid else None
    pkg = _hp.task_package(td) if td is not None else ""
    return pkg or _hp.default_package(TASKS)


def default_package() -> str:
    return task_package(None)


# ---------------------------------------------------------------------------
# Flag metadata
# ---------------------------------------------------------------------------

FIELDS: list[dict[str, Any]] = [
    # --- run / task -----------------------------------------------------
    {"key": "task", "group": "run", "label": "Task", "kind": "choice",
     "default": default_task_id(), "choices": available_tasks(), "tip": "Task under buildchain/longscope/<task>"},
    {"key": "mode", "group": "run", "label": "Mode", "kind": "choice",
     "default": "agent", "choices": ["agent", "reference", "red"],
     "tip": "agent runs local models; reference applies reference/apply.py; red checks the pristine tree fails"},
    {"key": "planner", "group": "run", "label": "Planner", "kind": "choice",
     "default": "model", "choices": ["model", "scripted"],
     "tip": "model uses the Qwen4 planner/protocol; scripted replays task.json phases without a model"},
    {"key": "protocol", "group": "run", "label": "Protocol", "kind": "choice",
     "default": "design", "choices": ["design", "two-agent", "single"],
     "tip": "design = requirements/tests/phases validation; two-agent = cached survey/plan/act protocol"},
    {"key": "output", "group": "run", "label": "Output JSON", "kind": "str",
     "default": "results/gui_run.json", "browse": "save",
     "tip": "Result file; questions are written next to it as <out>.questions.json"},
    {"key": "plan_file", "group": "run", "label": "Plan file (scripted override)", "kind": "str",
     "default": "", "browse": "open", "tip": "Pass --plan-file (used with scripted planner)"},
    {"key": "max_phases", "group": "run", "label": "Max phases", "kind": "int",
     "default": 3, "min": 0, "max": 20, "tip": "0 omits --max-phases (design phase count is not truncated)"},
    {"key": "attempts", "group": "run", "label": "Attempts (--attempts)", "kind": "int",
     "default": 1, "min": 1, "max": 16,
     "tip": "Independent fresh-workspace attempts; parallel attempts share one -np server"},
    {"key": "parallel", "group": "run", "label": "Concurrent attempts (0/1 = one at a time)", "kind": "int",
     "default": 0, "min": 0, "max": 16,
     "tip": "0 or 1 runs one attempt at a time (all slots available to its internal fan-out); >1 opts into parallel attempts"},
    {"key": "oracle", "group": "run", "label": "Oracle relations + corpus", "kind": "bool",
     "default": True, "tip": "Prepare/classify relations and replay the golden corpus"},
    {"key": "oracle_strict", "group": "run", "label": "Oracle strict (fold into ok)", "kind": "bool",
     "default": False, "tip": "Pass --oracle-strict"},
    {"key": "answers", "group": "run", "label": "Answers file", "kind": "str",
     "default": "", "browse": "open",
     "tip": "JSON answers to design clarification questions (--answers)"},
    {"key": "extra_context", "group": "run", "label": "Extra context files", "kind": "str",
     "default": "", "browse": "multi", "tip": "Comma-separated repo-relative paths added to the cached model input"},
    {"key": "use_gpuq", "group": "run", "label": "Route via GPU queue (gpuq)", "kind": "bool",
     "default": True, "tip": "Submit agent runs to the shared GPU scheduler instead of launching directly"},
    {"key": "job_name", "group": "run", "label": "gpuq job name", "kind": "str",
     "default": "gui-harness", "tip": "Display name in gpuq status/dashboard"},
    {"key": "timeout_s", "group": "run", "label": "gpuq timeout (s)", "kind": "int",
     "default": 5400, "min": 30, "max": 86400, "tip": "Wall-clock timeout passed to gpuq --timeout"},
    {"key": "vram_mb", "group": "run", "label": "gpuq VRAM MB (0 = exclusive)", "kind": "int",
     "default": 0, "min": 0, "max": 32768, "tip": "0 omits --vram (exclusive); otherwise passed as --vram MB"},
    {"key": "python_exe", "group": "run", "label": "Runner python", "kind": "str",
     "default": str(PYTHON_EXE), "browse": "open",
     "tip": "Interpreter used to run tools/longscope_task.py"},
    {"key": "gpuq_cmd", "group": "run", "label": "gpuq command", "kind": "str",
     "default": str(GPUQ), "browse": "open", "tip": "Path to gpuq.cmd"},

    # --- executor server ------------------------------------------------
    {"key": "HARNESS_EXE", "group": "server", "label": "Server executable", "kind": "str",
     "default": str(SERVER_DEFAULT), "env": "HARNESS_EXE", "browse": "open",
     "tip": "llama-server.exe (default: build-hip-kvc-opt unified KVC + radix LRU build)"},
    {"key": "HARNESS_MODEL", "group": "server", "label": "Model GGUF", "kind": "str",
     "default": str(MODEL_DEFAULT), "env": "HARNESS_MODEL", "browse": "open"},
    {"key": "HARNESS_PLE", "group": "server", "label": "PLE / shard GGUF", "kind": "str",
     "default": str(PLE_DEFAULT), "env": "HARNESS_PLE", "browse": "open",
     "tip": "Passed as --ple (the model's second shard/PL E table)"},
    {"key": "HARNESS_DEV", "group": "server", "label": "-dev device", "kind": "str",
     "default": "ROCm0", "env": "HARNESS_DEV", "tip": "Primary GPU device"},
    {"key": "HARNESS_MG", "group": "server", "label": "-mg main GPU", "kind": "int",
     "default": 0, "min": 0, "max": 8, "env": "HARNESS_MG"},
    {"key": "HARNESS_NGL", "group": "server", "label": "-ngl GPU layers", "kind": "int",
     "default": 99, "min": 0, "max": 999, "env": "HARNESS_NGL"},
    {"key": "HARNESS_CTX", "group": "server", "label": "-c total context pool", "kind": "int",
     "default": 131072, "min": 512, "max": 1048576, "env": "HARNESS_CTX",
     "tip": "Server-wide context (-c); split across -np slots (131072 avoids the 256K capacity penalty)"},
    {"key": "HARNESS_UB", "group": "server", "label": "-ub microbatch", "kind": "int",
     "default": 256, "min": 1, "max": 8192, "env": "HARNESS_UB"},
    {"key": "HARNESS_B", "group": "server", "label": "-b batch", "kind": "int",
     "default": 8192, "min": 1, "max": 65536, "env": "HARNESS_B"},
    {"key": "HARNESS_FA", "group": "server", "label": "-fa flash attention", "kind": "choice",
     "default": "on", "choices": ["on", "off", "auto"], "env": "HARNESS_FA"},
    {"key": "HARNESS_FIT", "group": "server", "label": "--fit", "kind": "choice",
     "default": "off", "choices": ["off", "on"], "env": "HARNESS_FIT"},
    {"key": "HARNESS_KV", "group": "server", "label": "KV cache base (-ctk/-ctv)", "kind": "choice",
     "default": "q8_0", "choices": ["q8_0", "f16", "bf16", "f32", "q4_0"], "env": "HARNESS_KV"},
    {"key": "HARNESS_CTK", "group": "server", "label": "-ctk override (blank = KV)", "kind": "choice",
     "default": "", "choices": ["", "q8_0", "f16", "bf16", "f32", "q4_0"], "env": "HARNESS_CTK"},
    {"key": "HARNESS_CTV", "group": "server", "label": "-ctv override (blank = KV)", "kind": "choice",
     "default": "", "choices": ["", "q8_0", "f16", "bf16", "f32", "q4_0"], "env": "HARNESS_CTV"},
    {"key": "HARNESS_NP", "group": "server", "label": "-np parallel slots", "kind": "int",
     "default": 8, "min": 1, "max": 16, "env": "HARNESS_NP"},
    {"key": "HARNESS_SPS", "group": "server", "label": "--slot-prompt-similarity", "kind": "float",
     "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "env": "HARNESS_SPS"},
    {"key": "HARNESS_JINJA", "group": "server", "label": "--jinja", "kind": "bool",
     "default": True, "env": "HARNESS_JINJA"},
    {"key": "HARNESS_CACHE_RAM", "group": "server", "label": "--cache-ram (MB)", "kind": "int",
     "default": 0, "min": 0, "max": 100000, "env": "HARNESS_CACHE_RAM"},
    {"key": "HARNESS_MTP", "group": "server", "label": "MTP speculative decoding", "kind": "bool",
     "default": True, "env": "HARNESS_MTP"},
    {"key": "HARNESS_SPEC_TYPE", "group": "server", "label": "--spec-type", "kind": "str",
     "default": "draft-mtp", "env": "HARNESS_SPEC_TYPE"},
    {"key": "HARNESS_DRAFT_N", "group": "server", "label": "--spec-draft-n-max", "kind": "int",
     "default": 8, "min": 1, "max": 32, "env": "HARNESS_DRAFT_N"},
    {"key": "HARNESS_DRAFT_P_MIN", "group": "server", "label": "--spec-draft-p-min (blank = off)", "kind": "str",
     "default": "", "env": "HARNESS_DRAFT_P_MIN"},
    {"key": "HARNESS_JSON_DRAFT_N", "group": "server", "label": "JSON-turn draft depth (0 = off)", "kind": "int",
     "default": 0, "min": 0, "max": 32, "env": "HARNESS_JSON_DRAFT_N"},
    {"key": "HARNESS_SURVEY_N", "group": "server", "label": "Survey token cap", "kind": "int",
     "default": 400, "min": 64, "max": 4000, "env": "HARNESS_SURVEY_N"},
    {"key": "HARNESS_ACT_N", "group": "server", "label": "Executor act token cap", "kind": "int",
     "default": 2500, "min": 512, "max": 8192, "env": "HARNESS_ACT_N",
     "tip": "Output token cap for phase edit turns (multi-edit replies truncate below ~4k on large files)"},
    {"key": "HARNESS_REPAIR_N", "group": "server", "label": "Repair token cap", "kind": "int",
     "default": 2500, "min": 512, "max": 8192, "env": "HARNESS_REPAIR_N",
     "tip": "Output token cap for repair turns (defaults to HARNESS_ACT_N)"},
    {"key": "HARNESS_HOST", "group": "server", "label": "Server host", "kind": "str",
     "default": "127.0.0.1", "env": "HARNESS_HOST"},
    {"key": "HARNESS_EXEC_PORT", "group": "server", "label": "Executor port", "kind": "int",
     "default": 8091, "min": 1024, "max": 65535, "env": "HARNESS_EXEC_PORT"},
    {"key": "HARNESS_PLAN_PORT", "group": "server", "label": "Planner port", "kind": "int",
     "default": 8092, "min": 1024, "max": 65535, "env": "HARNESS_PLAN_PORT"},
    {"key": "HARNESS_PACK_CAP", "group": "server", "label": "Pack cap (chars)", "kind": "int",
     "default": 160000, "min": 2000, "max": 20000000, "env": "HARNESS_PACK_CAP",
     "tip": "Maximum characters packed into the cached model input"},
    {"key": "HARNESS_SERVER_ARGS", "group": "server", "label": "Extra server args", "kind": "str",
     "default": "", "env": "HARNESS_SERVER_ARGS", "tip": "Raw extra llama-server flags appended"},
    {"key": "HARNESS_PROFILE", "group": "server", "label": "Server profile", "kind": "str",
     "default": "", "env": "HARNESS_PROFILE", "tip": "throughput enables --kv-unified and -b 16384"},
    {"key": "HARNESS_BACKEND_SAMPLING", "group": "server", "label": "Backend sampling (-bs)", "kind": "bool",
     "default": False, "env": "HARNESS_BACKEND_SAMPLING",
     "tip": "Opt-in GPU sampling to avoid raw-logits D2H copies"},
    {"key": "HARNESS_REQUEST_QUEUE", "group": "harness", "label": "Coalescing request queue", "kind": "bool",
     "default": True, "env": "HARNESS_REQUEST_QUEUE",
     "tip": "Coalesce wave requests before dispatch to llama-server slots"},
    {"key": "HARNESS_REQUEST_QUEUE_WINDOW_MS", "group": "harness", "label": "Request queue window (ms)", "kind": "int",
     "default": 8, "min": 0, "max": 500, "env": "HARNESS_REQUEST_QUEUE_WINDOW_MS"},
    {"key": "HARNESS_PARALLEL_REPAIR", "group": "harness", "label": "Parallel repair candidates", "kind": "bool",
     "default": True, "env": "HARNESS_PARALLEL_REPAIR",
     "tip": "Generate normal + minimal repair candidates concurrently on spare slots"},
    {"key": "HARNESS_WARMUP", "group": "server", "label": "Warm up server", "kind": "bool",
     "default": False, "env": "HARNESS_WARMUP"},
    {"key": "HARNESS_WARMUP_PROMPT", "group": "server", "label": "Warm-up prompt", "kind": "str",
     "default": "", "env": "HARNESS_WARMUP_PROMPT"},
    {"key": "HARNESS_STAGE_BARRIER", "group": "harness", "label": "Stage barrier", "kind": "bool",
     "default": True, "env": "HARNESS_STAGE_BARRIER",
     "tip": "Group parallel branch survey/plan/act/tests stages"},
    {"key": "HARNESS_STAGE_BARRIER_TIMEOUT", "group": "harness", "label": "Stage barrier timeout (s)", "kind": "int",
     "default": 600, "min": 1, "max": 3600, "env": "HARNESS_STAGE_BARRIER_TIMEOUT"},
    {"key": "HARNESS_ATTEMPT_SYNC", "group": "harness", "label": "Cross-attempt phase sync", "kind": "bool",
     "default": True, "env": "HARNESS_ATTEMPT_SYNC",
     "tip": "Align phase-wave starts across concurrently running attempts"},
    {"key": "HARNESS_ATTEMPT_SYNC_TIMEOUT", "group": "harness", "label": "Attempt sync timeout (s)", "kind": "int",
     "default": 600, "min": 1, "max": 3600, "env": "HARNESS_ATTEMPT_SYNC_TIMEOUT"},
    {"key": "HARNESS_PHASE_SORT", "group": "harness", "label": "Sort phases by prefix", "kind": "bool",
     "default": True, "env": "HARNESS_PHASE_SORT"},
    {"key": "HARNESS_ACT_CONTINUE", "group": "harness", "label": "Continue incomplete multi-file phases", "kind": "bool",
     "default": True, "env": "HARNESS_ACT_CONTINUE"},
    {"key": "HARNESS_ACT_CONTINUE_ROUNDS", "group": "harness", "label": "Max coverage continue rounds", "kind": "int",
     "default": 16, "min": 0, "max": 64, "env": "HARNESS_ACT_CONTINUE_ROUNDS"},
    {"key": "HARNESS_ATTEMPT_PARENT_FORK", "group": "harness", "label": "Attempt parent fork", "kind": "bool",
     "default": False, "env": "HARNESS_ATTEMPT_PARENT_FORK"},
    {"key": "HARNESS_PARENT_SLOT", "group": "harness", "label": "Parent slot", "kind": "str",
     "default": "", "env": "HARNESS_PARENT_SLOT"},
    {"key": "HARNESS_SKELETON", "group": "harness", "label": "Skeleton context mode", "kind": "choice",
     "default": "0", "choices": ["0", "1", "auto"], "env": "HARNESS_SKELETON",
     "tip": "0 legacy pack; 1 force skeleton+retrieval; auto picks the shorter prefix"},
    {"key": "HARNESS_SKELETON_MAX_CHARS", "group": "harness", "label": "Skeleton max chars", "kind": "int",
     "default": 48000, "min": 1000, "max": 2000000, "env": "HARNESS_SKELETON_MAX_CHARS"},
    {"key": "HARNESS_SKELETON_SOURCE_CAP", "group": "harness", "label": "Skeleton source cap", "kind": "int",
     "default": 90000, "min": 1000, "max": 20000000, "env": "HARNESS_SKELETON_SOURCE_CAP"},
    {"key": "HARNESS_BLOCK_TABLE", "group": "server", "label": "KV block table", "kind": "choice",
     "default": "0", "choices": ["0", "1", "2"], "env": "HARNESS_BLOCK_TABLE",
     "tip": "1 COW page table enabled; 2 identity mapping; 0 off"},
    {"key": "HARNESS_LIVE_EVICT_PAGES", "group": "server", "label": "Live evict pages", "kind": "int",
     "default": 0, "min": 0, "max": 4096, "env": "HARNESS_LIVE_EVICT_PAGES",
     "tip": "Resident page cap for live host-backed KV eviction (0 off; needs block table)"},
    {"key": "HARNESS_ARCHIVE_PAGES", "group": "server", "label": "Archive page dedup", "kind": "bool",
     "default": False, "env": "HARNESS_ARCHIVE_PAGES"},
    {"key": "HARNESS_LRU_HIGH_WATER", "group": "server", "label": "KV LRU high-water fraction", "kind": "float",
     "default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05, "env": "HARNESS_LRU_HIGH_WATER",
     "tip": "Evict LRU idle slots when used KV cells exceed this fraction of -c (0 disables)"},
    {"key": "HARNESS_LRU_LOW_WATER", "group": "server", "label": "KV LRU low-water fraction", "kind": "float",
     "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05, "env": "HARNESS_LRU_LOW_WATER",
     "tip": "Evict LRU idle slots until used KV cells fall below this fraction of -c"},

    # --- planner --------------------------------------------------------
    {"key": "HARNESS_PLANNER", "group": "planner", "label": "Planner role", "kind": "choice",
     "default": "self", "choices": ["self"], "env": "HARNESS_PLANNER",
     "tip": "Qwen4 only: planning uses a slot on the same Qwen4 server (no Qwen3.5 planner)"},
    {"key": "HARNESS_PLANNER_CTX", "group": "planner", "label": "Planner -c", "kind": "int",
     "default": 12288, "min": 512, "max": 262144, "env": "HARNESS_PLANNER_CTX"},
    {"key": "HARNESS_PLANNER_UB", "group": "planner", "label": "Planner -ub", "kind": "int",
     "default": 128, "min": 1, "max": 8192, "env": "HARNESS_PLANNER_UB"},
    {"key": "HARNESS_PLANNER_B", "group": "planner", "label": "Planner -b", "kind": "int",
     "default": 2048, "min": 1, "max": 65536, "env": "HARNESS_PLANNER_B"},
    {"key": "HARNESS_PLANNER_KV", "group": "planner", "label": "Planner KV", "kind": "choice",
     "default": "q8_0", "choices": ["q8_0", "f16", "bf16", "f32", "q4_0"], "env": "HARNESS_PLANNER_KV"},
    {"key": "HARNESS_PLANNER_NGL", "group": "planner", "label": "Planner -ngl", "kind": "int",
     "default": 99, "min": 0, "max": 999, "env": "HARNESS_PLANNER_NGL"},
    {"key": "HARNESS_PLANNER_UNLOAD", "group": "planner", "label": "Unload planner between turns", "kind": "bool",
     "default": False, "env": "HARNESS_PLANNER_UNLOAD"},
    {"key": "HARNESS_PLANNER_SERVER_ARGS", "group": "planner", "label": "Planner extra server args", "kind": "str",
     "default": "", "env": "HARNESS_PLANNER_SERVER_ARGS"},

    # --- harness / verification ----------------------------------------
    {"key": "HARNESS_MUTATION", "group": "harness", "label": "Mutation check", "kind": "bool",
     "default": True, "env": "HARNESS_MUTATION"},
    {"key": "HARNESS_MUTMUT", "group": "harness", "label": "Use mutmut engine", "kind": "bool",
     "default": True, "env": "HARNESS_MUTMUT"},
    {"key": "HARNESS_MUTATION_STRICT", "group": "harness", "label": "Strengthen tests on mutation gaps", "kind": "bool",
     "default": True, "env": "HARNESS_MUTATION_STRICT"},
    {"key": "HARNESS_DETERMINISTIC_FIXERS", "group": "harness", "label": "Task-specific deterministic fixers", "kind": "bool",
     "default": False, "env": "HARNESS_DETERMINISTIC_FIXERS"},
    {"key": "HARNESS_MERGE_UNRESOLVED", "group": "harness", "label": "Merge unresolved parallel branches", "kind": "bool",
     "default": False, "env": "HARNESS_MERGE_UNRESOLVED"},
    {"key": "HARNESS_DESIGN_SUPERVISOR", "group": "harness", "label": "Alignment / supervisor turn", "kind": "bool",
     "default": True, "env": "HARNESS_DESIGN_SUPERVISOR"},
    {"key": "HARNESS_DESIGN_ROUNDS", "group": "harness", "label": "Design repair rounds", "kind": "int",
     "default": 3, "min": 0, "max": 10, "env": "HARNESS_DESIGN_ROUNDS"},
    {"key": "HARNESS_DESIGN_REASONING", "group": "harness", "label": "Design-stage native reasoning", "kind": "bool",
     "default": True, "env": "HARNESS_DESIGN_REASONING"},
    {"key": "HARNESS_DESIGN_REASONING_EXTRA", "group": "harness", "label": "Reasoning output headroom (tokens)", "kind": "int",
     "default": 1600, "min": 0, "max": 8192, "env": "HARNESS_DESIGN_REASONING_EXTRA"},
    {"key": "HARNESS_DESIGN_ENABLE_THINKING", "group": "harness", "label": "Enable thinking template kwarg", "kind": "bool",
     "default": True, "env": "HARNESS_DESIGN_ENABLE_THINKING"},
    {"key": "HARNESS_CHAT_MODEL", "group": "harness", "label": "Design chat model alias", "kind": "str",
     "default": "local-model", "env": "HARNESS_CHAT_MODEL"},
    {"key": "HARNESS_DESIGN_FANOUT", "group": "harness", "label": "Design subagents (fan-out)", "kind": "int",
     "default": 8, "min": 1, "max": 8, "env": "HARNESS_DESIGN_FANOUT",
     "tip": "1 disables parallel D2 test subagents and alignment critics; up to 8 fans out on spare slots"},
    {"key": "HARNESS_PLANNER_THINKING", "group": "harness", "label": "Planner thinking (Qwen4)", "kind": "bool",
     "default": True, "env": "HARNESS_PLANNER_THINKING",
     "tip": "Use thinking-enabled chat template for Qwen4 phase plan/directive calls"},
    {"key": "HARNESS_PLANNER_REASONING_EXTRA", "group": "harness", "label": "Planner thinking headroom (tokens)", "kind": "int",
     "default": 1600, "min": 0, "max": 8192, "env": "HARNESS_PLANNER_REASONING_EXTRA"},
    {"key": "HARNESS_IMPL_BRANCHES", "group": "harness", "label": "Implementation branches", "kind": "int",
     "default": 8, "min": 1, "max": 8, "env": "HARNESS_IMPL_BRANCHES",
     "tip": "Max concurrent ready/disjoint implementation phases on separate slots (1 disables branching)"},
    {"key": "HARNESS_KV_UNIFIED", "group": "server", "label": "-kv-unified shared KV pool", "kind": "bool",
     "default": False, "env": "HARNESS_KV_UNIFIED",
     "tip": "Use unified KV cache so forked branches share attention/indexer prefix cells (radix prototype)"},
    {"key": "HARNESS_RADIX_FORK", "group": "harness", "label": "Radix slot fork (unified KV)", "kind": "bool",
     "default": True, "env": "HARNESS_RADIX_FORK",
     "tip": "When HARNESS_KV_UNIFIED=1, fork primed base slot into branch slots instead of save/restore copies"},
    {"key": "HARNESS_FAIL_FAST_PHASE", "group": "harness", "label": "Fail fast on unresolved phase", "kind": "bool",
     "default": False, "env": "HARNESS_FAIL_FAST_PHASE",
     "tip": "Skip expensive final gates when a phase remains unresolved after repair"},
    {"key": "HARNESS_MAX_WALL_S", "group": "harness", "label": "Max wall time (s)", "kind": "int",
     "default": 0, "min": 0, "max": 86400, "env": "HARNESS_MAX_WALL_S",
     "tip": "Overall attempt wall-time budget in seconds (0 = off); stop gracefully and write partial result"},
    {"key": "HARNESS_GPU_YIELD", "group": "harness", "label": "Yield GPU during CPU-only final gates", "kind": "bool",
     "default": True, "env": "HARNESS_GPU_YIELD",
     "tip": "Release the gpuq reservation while final gates/oracle run if llama-server has exited"},
    {"key": "HARNESS_STOP_AT_JSON", "group": "harness", "label": "Stop raw completion at first usable JSON object", "kind": "bool",
     "default": True, "env": "HARNESS_STOP_AT_JSON",
     "tip": "Stream /completion and abort generation after the first complete usable JSON object"},
    {"key": "HARNESS_EXECUTOR_CHAT_TEMPLATE", "group": "harness", "label": "Executor uses native chat template", "kind": "bool",
     "default": True, "env": "HARNESS_EXECUTOR_CHAT_TEMPLATE",
     "tip": "Use /v1/chat/completions with native Qwen template + enable_thinking=false for executor turns"},
    {"key": "HARNESS_WHOLE_FILE_MAX_CHARS", "group": "harness", "label": "Max whole_file edit chars", "kind": "int",
     "default": 8000, "min": 0, "max": 200000, "env": "HARNESS_WHOLE_FILE_MAX_CHARS",
     "tip": "Reject whole_file edits larger than this (0 disables); prefer symbol/find_replace edits"},
    {"key": "HARNESS_PROMPT_FINGERPRINTS", "group": "harness", "label": "Prompt file/repo fingerprints", "kind": "bool",
     "default": True, "env": "HARNESS_PROMPT_FINGERPRINTS",
     "tip": "Include # file-sha256 lines in executor prompts"},
    {"key": "HARNESS_PATH_GRAMMAR", "group": "harness", "label": "Path-restricted edit grammar", "kind": "choice",
     "default": "1", "choices": ["auto", "1", "0"], "env": "HARNESS_PATH_GRAMMAR",
     "tip": "auto = constrain edit paths after a bad-path rejection; 1 = always; 0 = off"},
    {"key": "HARNESS_E2E_TASKS", "group": "harness", "label": "All-tasks e2e subset/order", "kind": "str",
     "default": "", "env": "HARNESS_E2E_TASKS",
     "tip": "Optional comma-separated task ids for run_all_e2e_tasks.py"},
    {"key": "HARNESS_DEFAULT_REPO", "group": "harness", "label": "Default task repository path", "kind": "str",
     "default": "", "env": "HARNESS_DEFAULT_REPO",
     "tip": "Repository used when a task does not specify one (defaults to its task metadata)"},
    {"key": "HARNESS_DEFAULT_TASK", "group": "harness", "label": "Default task id", "kind": "str",
     "default": "", "env": "HARNESS_DEFAULT_TASK",
     "tip": "Task selected by default in the GUI (defaults to task metadata)"},
    {"key": "HARNESS_FALLBACK_PY312", "group": "harness", "label": "Fallback Python 3.12 path", "kind": "str",
     "default": "", "env": "HARNESS_FALLBACK_PY312",
     "tip": "Optional Python 3.12 interpreter used for bundled mypy when needed"},
    {"key": "HARNESS_FIND0_LIMIT_PER_FILE", "group": "harness", "label": "Find0 rejections per file", "kind": "int",
     "default": 1, "min": 1, "max": 20, "env": "HARNESS_FIND0_LIMIT_PER_FILE",
     "tip": "Abort repair when a file exceeds this many find-occur 0 rejections"},
    {"key": "HARNESS_BAD_PATH_LIMIT", "group": "harness", "label": "Invalid-path rejections per phase", "kind": "int",
     "default": 6, "min": 1, "max": 100, "env": "HARNESS_BAD_PATH_LIMIT",
     "tip": "Abort repair after this many invented repository paths in a phase"},
    {"key": "HARNESS_MODEL_REVERT_LIMIT", "group": "harness", "label": "Model revert requests per phase", "kind": "int",
     "default": 4, "min": 0, "max": 50, "env": "HARNESS_MODEL_REVERT_LIMIT",
     "tip": "Maximum model-requested checkpoint reverts before aborting the phase"},
    {"key": "HARNESS_PYTEST_XDIST", "group": "harness", "label": "Pytest xdist workers", "kind": "str",
     "default": "auto", "env": "HARNESS_PYTEST_XDIST",
     "tip": "Final full-suite pytest workers when xdist is available (auto, 0/off, or N)"},
    {"key": "HARNESS_GATE_TIMEOUT_S", "group": "harness", "label": "Phase gate timeout (s)", "kind": "int",
     "default": 600, "min": 1, "max": 3600, "env": "HARNESS_GATE_TIMEOUT_S"},
    {"key": "HARNESS_FINAL_GATE_TIMEOUT_S", "group": "harness", "label": "Final gate timeout (s)", "kind": "int",
     "default": 900, "min": 1, "max": 7200, "env": "HARNESS_FINAL_GATE_TIMEOUT_S"},
    {"key": "HARNESS_START_TIMEOUT", "group": "server", "label": "Server start timeout (s)", "kind": "int",
     "default": 600, "min": 1, "max": 3600, "env": "HARNESS_START_TIMEOUT",
     "tip": "Max seconds to wait for llama-server /health during startup"},
    {"key": "HARNESS_SELF_TEST_TIMEOUT_S", "group": "harness", "label": "Advisory self-test timeout (s)", "kind": "int",
     "default": 180, "min": 1, "max": 3600, "env": "HARNESS_SELF_TEST_TIMEOUT_S"},
    {"key": "HARNESS_REPAIR_PREFETCH", "group": "harness", "label": "Repair prefetch mode", "kind": "choice",
     "default": "fork", "choices": ["fork", "0", "next_phase"], "env": "HARNESS_REPAIR_PREFETCH",
     "tip": "fork = fork KV base into spare slots (fork-only); next_phase = fork+warm next phase; 0 off"},
    {"key": "HARNESS_NEXT_PHASE_PREFETCH", "group": "harness", "label": "Next-phase prefetch alias", "kind": "bool",
     "default": False, "env": "HARNESS_NEXT_PHASE_PREFETCH"},
    {"key": "HARNESS_REPAIR_PREFETCH_FORK", "group": "harness", "label": "Repair prefetch fork", "kind": "bool",
     "default": True, "env": "HARNESS_REPAIR_PREFETCH_FORK",
     "tip": "Allow slot_fork for prefetch/parallel candidates (0 skips them; no full-prefill fallback)"},
    {"key": "HARNESS_PREFETCH_WAIT_S", "group": "harness", "label": "Repair prefetch wait (s)", "kind": "int",
     "default": 120, "min": 0, "max": 3600, "env": "HARNESS_PREFETCH_WAIT_S"},
    {"key": "HARNESS_SELF_REVIEW", "group": "harness", "label": "Self-review turn", "kind": "bool",
     "default": False, "env": "HARNESS_SELF_REVIEW",
     "tip": "One bounded self-review turn before the phase gate"},
    {"key": "HARNESS_SELF_REVIEW_N", "group": "harness", "label": "Self-review token cap", "kind": "int",
     "default": 700, "min": 64, "max": 4096, "env": "HARNESS_SELF_REVIEW_N"},
    {"key": "HARNESS_ERROR_ORIGIN_TURN", "group": "harness", "label": "Error-origin diagnostic turn", "kind": "bool",
     "default": False, "env": "HARNESS_ERROR_ORIGIN_TURN",
     "tip": "One bounded agent turn explaining runtime error origins before repair"},
    {"key": "HARNESS_ERROR_ORIGIN_MAX", "group": "harness", "label": "Error-origin turns per phase", "kind": "int",
     "default": 2, "min": 0, "max": 8, "env": "HARNESS_ERROR_ORIGIN_MAX"},
    {"key": "HARNESS_TYPECHECK", "group": "harness", "label": "Type check mode", "kind": "choice",
     "default": "fast", "choices": ["fast", "mypy", "off"], "env": "HARNESS_TYPECHECK",
     "tip": "fast = built-in annotated-container checker; mypy = bundled mypy on changed lines"},
    {"key": "HARNESS_REQUIRE_TYPED", "group": "harness", "label": "Require typed new/changed functions", "kind": "bool",
     "default": False, "env": "HARNESS_REQUIRE_TYPED",
     "tip": "Reject new or signature-changed defs missing parameter/return annotations"},
    {"key": "HARNESS_MYPY_PY", "group": "harness", "label": "Mypy Python interpreter override", "kind": "str",
     "default": "", "env": "HARNESS_MYPY_PY",
     "tip": "Optional Python 3.12+ interpreter path for bundled mypy (default auto-detects)"},
    {"key": "HARNESS_MODEL_POLICY", "group": "harness", "label": "Auto model/context policy", "kind": "choice",
     "default": "off", "choices": ["off", "auto"], "env": "HARNESS_MODEL_POLICY",
     "tip": "auto estimates task prompt footprint and picks small/large model profile"},
    {"key": "HARNESS_POLICY_CHARS_PER_TOKEN", "group": "harness", "label": "Policy chars per token", "kind": "float",
     "default": 3.0, "min": 1.0, "max": 10.0, "step": 0.1, "env": "HARNESS_POLICY_CHARS_PER_TOKEN"},
    {"key": "HARNESS_POLICY_RESERVE_BASE", "group": "harness", "label": "Policy reserve base tokens", "kind": "int",
     "default": 8000, "min": 0, "max": 200000, "env": "HARNESS_POLICY_RESERVE_BASE"},
    {"key": "HARNESS_POLICY_RESERVE_PER_PHASE", "group": "harness", "label": "Policy reserve per phase", "kind": "int",
     "default": 2000, "min": 0, "max": 100000, "env": "HARNESS_POLICY_RESERVE_PER_PHASE"},
    {"key": "HARNESS_POLICY_SMALL_CTX", "group": "harness", "label": "Policy small ctx", "kind": "int",
     "default": 65536, "min": 4096, "max": 1048576, "env": "HARNESS_POLICY_SMALL_CTX"},
    {"key": "HARNESS_POLICY_LARGE_CTX", "group": "harness", "label": "Policy large ctx", "kind": "int",
     "default": 131072, "min": 4096, "max": 1048576, "env": "HARNESS_POLICY_LARGE_CTX"},
    {"key": "HARNESS_POLICY_SMALL_MAX_FRACTION", "group": "harness", "label": "Policy small max fraction", "kind": "float",
     "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05, "env": "HARNESS_POLICY_SMALL_MAX_FRACTION"},
    {"key": "HARNESS_POLICY_SMALL_MAX_TOKENS", "group": "harness", "label": "Policy small max tokens", "kind": "int",
     "default": 0, "min": 0, "max": 1048576, "env": "HARNESS_POLICY_SMALL_MAX_TOKENS"},
    {"key": "HARNESS_REPAIR_ATTEMPTS", "group": "harness", "label": "Repair attempts per phase", "kind": "int",
     "default": 4, "min": 1, "max": 12, "env": "HARNESS_REPAIR_ATTEMPTS"},
    {"key": "HARNESS_STOP_SEQS", "group": "harness", "label": "Completion stop sequences", "kind": "str",
     "default": "\n```,\n## File:,\n===== CURRENT,\n\nRules:", "env": "HARNESS_STOP_SEQS",
     "tip": "Comma-separated stop strings for /completion (cuts prompt-like trailing sections)"},

    # --- sampling / decoding -------------------------------------------
    {"key": "HARNESS_TEMPERATURE", "group": "sampling", "label": "Temperature", "kind": "float",
     "default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "env": "HARNESS_TEMPERATURE"},
    {"key": "HARNESS_TOP_K", "group": "sampling", "label": "top_k", "kind": "int",
     "default": 1, "min": 0, "max": 200, "env": "HARNESS_TOP_K"},
    {"key": "HARNESS_TOP_P", "group": "sampling", "label": "top_p (blank = server default)", "kind": "str",
     "default": "", "env": "HARNESS_TOP_P"},
    {"key": "HARNESS_SEED", "group": "sampling", "label": "seed (blank = random)", "kind": "str",
     "default": "", "env": "HARNESS_SEED"},
    # --- planned changes / live alignment ------------------------------
    {"key": "planned_changes", "group": "planned", "label": "Planned changes", "kind": "text",
     "default": "", "tip": "Free-form human plan; injected into design and executor prompts as USER PLANNED CHANGES"},
    {"key": "planned_changes_file", "group": "planned", "label": "Planned changes file", "kind": "str",
     "default": "results/planned_changes.md", "browse": "save", "tip": "Saved text passed with --planned-changes"},
    {"key": "live_wait", "group": "align", "label": "Wait for my answers while running", "kind": "bool",
     "default": True, "tip": "Pause design alignment until answers arrive or timeout (HARNESS_ALIGN_WAIT_*)"},
    {"key": "live_wait_timeout", "group": "align", "label": "Live wait timeout (s)", "kind": "int",
     "default": 600, "min": 0, "max": 3600, "tip": "Maximum seconds the run waits for live answers"},

]

FIELDS_BY_KEY = {f["key"]: f for f in FIELDS}
GROUP_TITLES = {
    "run": "Run & Task",
    "server": "Executor Server & Model",
    "planner": "Planner Server",
    "harness": "Harness & Verification",
    "sampling": "Sampling & Decoding",
    "planned": "Planned Changes",
    "align": "Alignment Questions",
}
GROUP_ORDER = ["run", "server", "planner", "harness", "sampling"]
ENV_KEYS = [f["key"] for f in FIELDS if f.get("env")]
# Env vars produced by the GUI/harness plumbing (not standalone flag fields):
# live-wait vars are driven by live_wait / live_wait_timeout; event paths are
# derived from --out by longscope_task.
DERIVED_ENV_KEYS = {
    "HARNESS_ALIGN_WAIT_FILE", "HARNESS_ALIGN_WAIT_SEC",
    "HARNESS_EVENTS_PATH", "HARNESS_QUESTIONS_PATH",
    "HARNESS_AGENT_LOG_PATH", "HARNESS_AGENT_LOG_MD",
    "HARNESS_DEADLINE_TS",
    "HARNESS_ALLOW_DIRECT",
}
BOOL_ENVS = {f["key"] for f in FIELDS if f.get("env") and f["kind"] == "bool"}
OPTIONAL_EMPTY_ENVS = {"HARNESS_CTK", "HARNESS_CTV", "HARNESS_DRAFT_P_MIN",
                       "HARNESS_SERVER_ARGS", "HARNESS_PLANNER_SERVER_ARGS",
                       "HARNESS_MYPY_PY",
                       "HARNESS_TOP_P", "HARNESS_SEED", "HARNESS_PROFILE",
                       "HARNESS_WARMUP_PROMPT", "HARNESS_PARENT_SLOT"}


def default_config() -> dict[str, Any]:
    """Fresh default values for every control."""
    cfg: dict[str, Any] = {}
    for f in FIELDS:
        v = f["default"]
        if isinstance(v, list):
            v = list(v)
        cfg[f["key"]] = v
    return cfg


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _coerce_finite_float(value: Any, default: float) -> float | None:
    if isinstance(value, str) and not value.strip():
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _clamp_field(field: dict[str, Any], value: float | int) -> float | int:
    if "min" in field and value < field["min"]:
        value = field["min"]
    if "max" in field and value > field["max"]:
        value = field["max"]
    return value


def coerce_config(data: dict[str, Any] | None) -> dict[str, Any]:
    """Fill missing keys from defaults and coerce types."""
    cfg = default_config()
    for k, v in (data if isinstance(data, dict) else {}).items():
        if k not in FIELDS_BY_KEY:
            continue
        field = FIELDS_BY_KEY[k]
        kind = field["kind"]
        if kind == "bool":
            v = _coerce_bool(v)
        elif kind == "int":
            f = _coerce_finite_float(v, 0.0)
            if f is None:
                v = field["default"]
            else:
                try:
                    v = int(f)
                except (ValueError, OverflowError):
                    v = field["default"]
                else:
                    v = _clamp_field(field, v)
        elif kind == "float":
            f = _coerce_finite_float(v, 0.0)
            if f is None:
                v = field["default"]
            else:
                v = _clamp_field(field, f)
        elif kind in ("str", "text"):
            v = "" if v is None else str(v)
        cfg[k] = v
    return cfg


# ---------------------------------------------------------------------------
# Command / environment assembly
# ---------------------------------------------------------------------------

def _resolve(cfg: dict[str, Any], value: str | Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (ROOT / p)


def planned_changes_path(cfg: dict[str, Any]) -> Path:
    return _resolve(cfg, cfg.get("planned_changes_file") or "results/planned_changes.md")


def save_planned_changes(cfg: dict[str, Any]) -> Path:
    p = planned_changes_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(cfg.get("planned_changes") or ""), encoding="utf-8")
    return p


def live_answers_path(cfg: dict[str, Any]) -> Path:
    out = _resolve(cfg, cfg.get("output") or "results/gui_run.json")
    return out.with_suffix(".live_answers.json")


def agent_log_path(cfg: dict[str, Any]) -> Path:
    out = _resolve(cfg, cfg.get("output") or "results/gui_run.json")
    return out.with_suffix(".agent_log.jsonl")


def agent_log_md_path(cfg: dict[str, Any]) -> Path:
    out = _resolve(cfg, cfg.get("output") or "results/gui_run.json")
    return out.with_suffix(".agent_log.md")


def env_for(cfg: dict[str, Any]) -> dict[str, str]:
    """Environment variables for every exposed flag (defaults included)."""
    env: dict[str, str] = {}
    policy_auto = str(cfg.get("HARNESS_MODEL_POLICY") or "").strip().lower() in (
        "auto", "1", "on", "true", "yes")
    auto_overridable = {"HARNESS_MODEL", "HARNESS_PLE", "HARNESS_CTX"}
    for key in ENV_KEYS:
        val = cfg.get(key, FIELDS_BY_KEY[key]["default"])
        if key in OPTIONAL_EMPTY_ENVS and str(val).strip() == "":
            continue
        if policy_auto and key in auto_overridable:
            # GUI widgets always carry default values.  Under the auto policy
            # omit untouched defaults so model_policy can choose the profile;
            # non-default user values remain explicit overrides.
            default = FIELDS_BY_KEY[key]["default"]
            if str(val).strip() == str(default).strip():
                continue
        if key in BOOL_ENVS:
            env[key] = "1" if bool(val) else "0"
        else:
            env[key] = str(val)
    if cfg.get("live_wait", True):
        env["HARNESS_ALIGN_WAIT_SEC"] = str(int(cfg.get("live_wait_timeout") or 0))
        env["HARNESS_ALIGN_WAIT_FILE"] = str(live_answers_path(cfg))
    return env


def split_extra_context(value: str | list[str] | None) -> list[str]:
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    out: list[str] = []
    for item in items:
        for part in str(item).replace("\n", ",").split(","):
            f = part.strip().replace("\\", "/")
            if f and f not in out:
                out.append(f)
    return out


def args_for(cfg: dict[str, Any]) -> list[str]:
    """Full command (without gpuq wrapper) for longscope_task.py."""
    args = [
        str(cfg.get("python_exe") or PYTHON_EXE),
        str(TOOLS / "longscope_task.py"),
        "--task", str(cfg.get("task") or default_task_id()),
        "--mode", str(cfg.get("mode", "agent")),
        "--planner", str(cfg.get("planner", "model")),
        "--protocol", str(cfg.get("protocol", "design")),
        "--out", str(_resolve(cfg, cfg.get("output") or "results/gui_run.json")),
    ]
    mp = int(cfg.get("max_phases") or 0)
    if mp > 0:
        args += ["--max-phases", str(mp)]
    attempts = int(cfg.get("attempts") or 1)
    if attempts > 1:
        args += ["--attempts", str(attempts)]
        parallel = int(cfg.get("parallel") or 0)
        if parallel > 0:
            args += ["--parallel", str(parallel)]
    if not cfg.get("oracle", True):
        args += ["--no-oracle"]
    if cfg.get("oracle_strict"):
        args += ["--oracle-strict"]
    answers = str(cfg.get("answers") or "").strip()
    if answers:
        args += ["--answers", str(_resolve(cfg, answers))]
    plan_file = str(cfg.get("plan_file") or "").strip()
    if plan_file:
        args += ["--plan-file", str(_resolve(cfg, plan_file))]
    if str(cfg.get("planned_changes") or "").strip():
        args += ["--planned-changes", str(planned_changes_path(cfg))]
    for f in split_extra_context(cfg.get("extra_context")):
        args += ["--extra-context", f]
    return args


def launch_command(cfg: dict[str, Any]) -> list[str]:
    """Command line to launch a run, wrapped in gpuq when requested."""
    cmd = args_for(cfg)
    if cfg.get("use_gpuq", True):
        gpuq = [str(cfg.get("gpuq_cmd") or GPUQ), "submit",
                "--name", str(cfg.get("job_name") or "gui-harness"),
                "--timeout", str(int(cfg.get("timeout_s") or 5400))]
        vram = int(cfg.get("vram_mb") or 0)
        if vram > 0:
            gpuq += ["--vram", str(vram)]
        for k, v in env_for(cfg).items():
            gpuq += ["--env", f"{k}={v}"]
        return gpuq + ["--"] + cmd
    return cmd


_CMD_SIMPLE_ENV = re.compile(r"^[A-Za-z0-9_./\\:+-]*$")
_CMD_NEEDS_QUOTE = re.compile(r'[\s"&|<>^()]')


def _cmd_quote_arg(arg: str) -> str:
    """Quote one argument for cmd.exe using MS C runtime rules.

    Besides spaces/quotes, cmd metacharacters force quoting so the command
    line remains safe when pasted into a script.  Control characters are
    rendered as visible escapes so the preview stays one line per command.
    """
    arg = str(arg)
    if any(ch in arg for ch in "\n\r\t\x00"):
        out_chars: list[str] = []
        for ch in arg:
            if ch == "\n":
                out_chars.append("\\n")
            elif ch == "\r":
                out_chars.append("\\r")
            elif ch == "\t":
                out_chars.append("\\t")
            elif ch == "\x00":
                out_chars.append("\\0")
            else:
                out_chars.append(ch)
        arg = "".join(out_chars)
    if arg and not _CMD_NEEDS_QUOTE.search(arg):
        return arg
    out = ['"']
    backslashes = 0
    for ch in arg:
        if ch == "\\":
            backslashes += 1
        elif ch == '"':
            out.append("\\" * (backslashes * 2 + 1))
            out.append('"')
            backslashes = 0
        else:
            if backslashes:
                out.append("\\" * backslashes)
                backslashes = 0
            out.append(ch)
    if backslashes:
        out.append("\\" * (backslashes * 2))
    out.append('"')
    return "".join(out)


def _cmd_command_line(argv: list[str]) -> str:
    return " ".join(_cmd_quote_arg(x) for x in argv)


def _cmd_env_value(value: str) -> str:
    """Escape an env value for a single cmd ``set`` line.

    Simple values stay unquoted (``set KEY=value``) so the preview remains
    readable.  Values with cmd metacharacters are caret-escaped, ``%`` is
    doubled for batch files, and control characters are rendered as visible
    escapes on the same line instead of breaking the script into extra lines.
    """
    value = str(value)
    if _CMD_SIMPLE_ENV.fullmatch(value):
        return value
    out: list[str] = []
    for ch in value:
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\x00":
            out.append("\\0")
        elif ch == "%":
            out.append("%%")
        elif ch in '^&|<>()"':
            out.append("^" + ch)
        else:
            out.append(ch)
    return "".join(out)


def preview_command(cfg: dict[str, Any]) -> str:
    """Copy-pasteable Windows script representation of env + launch command."""
    lines = [f"cd /d {subprocess.list2cmdline([str(ROOT)])}"]
    env_items = list(env_for(cfg).items())
    cmd_line = _cmd_command_line(launch_command(cfg)).replace("%", "%%")
    needs_disable_delayed = (
        "!" in cmd_line
        or any("!" in str(k) or "!" in str(v) for k, v in env_items))
    if needs_disable_delayed:
        lines.append("setlocal DisableDelayedExpansion")
    for k, v in env_items:
        lines.append(f"set {k}={_cmd_env_value(v)}")
    lines.append(cmd_line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Input / context preview
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Cheap token estimate used for the context budget display (~4 chars/tok)."""
    return (len(text) + 3) // 4 if text else 0


def list_repo_files(repo: Path | None = None,
                    package: str | None = None) -> list[str]:
    repo = Path(repo or REPO)
    if not repo.exists():
        return []
    pkg = str(package if package is not None else default_package()).strip()
    pattern = f"{pkg}/**/*.py" if pkg else "**/*.py"
    return sorted(p.relative_to(repo).as_posix() for p in repo.glob(pattern))


def _read_capped(path: Path, cap_chars: int = 24000) -> tuple[str, bool]:
    try:
        s = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "", False
    if len(s) > cap_chars:
        return s[:cap_chars] + "\n# ... truncated ...\n", True
    return s, False


def _mapped_visible_sources(task_dir: Path) -> list[tuple[str, Path]]:
    vis = task_dir / "visible"
    try:
        if not vis.is_dir():
            return []
        srcs = [p for p in vis.rglob("*.py") if p.is_file()]
    except OSError:
        return []
    out: list[tuple[str, Path]] = []
    for p in sorted(srcs, key=lambda x: x.relative_to(vis).as_posix()):
        try:
            rel_name = p.relative_to(vis).as_posix().replace("/", "_")
        except ValueError:
            continue
        out.append((f"tests/test_ls_visible_{rel_name}", p))
    return out


def _resolve_repo_rel(repo: Path, rel: object) -> tuple[str, Path] | None:
    """Resolve a repository-relative path safely inside ``repo``.

    Rejects absolute/drive paths, ``..`` traversal, NUL bytes and symlink
    escapes.  Returns ``(canonical_rel, resolved_path)`` or ``None``.
    """
    raw = str(rel or "").strip()
    if not raw or "\x00" in raw:
        return None
    norm = raw.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        return None
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    try:
        base = Path(repo).resolve()
        target = Path(repo).joinpath(*parts).resolve()
    except (OSError, RuntimeError):
        return None
    try:
        target.relative_to(base)
    except ValueError:
        return None
    return "/".join(parts), target


def _preview_highlight_blocks(text: str, view: str, included: list[dict],
                             visible_map: dict[str, Path]) -> list[dict]:
    """Exact 0-based line ranges for syntax highlighting inside a preview."""
    lines = text.splitlines()
    blocks: list[dict] = []
    if view == "design":
        vis_keys = set(visible_map)
        markers: list[tuple[int, str]] = []
        for i, line in enumerate(lines):
            m = re.fullmatch(r"# (\S+)", line)
            if m and m.group(1) in vis_keys:
                markers.append((i, m.group(1)))
        for idx, (i, rel) in enumerate(markers):
            end = markers[idx + 1][0] if idx + 1 < len(markers) else len(lines)
            for j in range(i + 1, end):
                if lines[j].strip() == "REQUIRED FILES:":
                    end = j
                    break
            blocks.append({"path": rel, "header": i, "start": i + 1, "end": end})
        return blocks
    by_path = {f["path"]: f for f in included}
    for i, line in enumerate(lines):
        m = re.fullmatch(r"===== FILE: (.+?) =====", line)
        if m and m.group(1) in by_path:
            f = by_path[m.group(1)]
            blocks.append({"path": m.group(1), "header": i, "start": i + 1,
                           "end": min(len(lines), i + 1 + int(f.get("lines") or 0))})
    for i, line in enumerate(lines):
        if line.startswith("API INDEX"):
            end = len(lines)
            for j in range(i + 1, len(lines)):
                if lines[j].strip() == "TASK:":
                    end = j
                    break
            blocks.append({"lang": "api", "start": i + 1, "end": end})
            break
    return blocks


def build_input_preview(cfg: dict[str, Any], view: str | None = None,
                        repo: Path | None = None, task_dir: Path | None = None) -> dict[str, Any]:
    """Assemble the full model input for the selected task/protocol.

    ``view``: "executor" (cached phase prompt), "design" (D1 requirements
    turn), or "files" (raw inputs).  Nothing is silently truncated in the
    displayed view: files that hit the per-file 24k cap or the total pack cap
    are listed in ``warnings`` / ``truncated_files``.
    """
    repo = Path(repo or REPO)
    task_id = str(cfg.get("task") or default_task_id())
    task_dir = Path(task_dir or (TASKS / task_id))
    task_warning = ""
    try:
        task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        if not isinstance(task, dict):
            raise ValueError("task.json must contain a JSON object")
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        task = {}
        task_warning = (f"Missing or invalid task.json: {task_dir / 'task.json'} "
                        f"({type(exc).__name__})")
    raw_spec = task.get("spec")
    spec_lines = [str(x) for x in raw_spec] if isinstance(raw_spec, list) else []
    spec = "\n".join(spec_lines)
    raw_required = task.get("required_files")
    required_all = ([str(x) for x in raw_required if isinstance(x, str) and x.strip()]
                    if isinstance(raw_required, list) else [])
    required: list[str] = []
    extra = split_extra_context(cfg.get("extra_context"))
    visible_map = dict(_mapped_visible_sources(task_dir))
    vis_paths = list(visible_map)
    extra = [f for f in extra if f not in required_all and f not in visible_map]

    files: list[tuple[str, Path, str]] = []
    rejected: list[str] = []
    for rel in required_all:
        resolved = _resolve_repo_rel(repo, rel)
        if resolved is None:
            rejected.append(rel)
            continue
        required.append(rel)
        files.append((resolved[0], resolved[1], "required"))
    for rel in extra:
        resolved = _resolve_repo_rel(repo, rel)
        if resolved is None:
            rejected.append(rel)
            continue
        files.append((resolved[0], resolved[1], "extra"))
    for rel in vis_paths:
        files.append((rel, visible_map[rel], "visible"))

    raw_cap = cfg.get("HARNESS_PACK_CAP")
    pack_cap = _safe_int(raw_cap) if str(raw_cap if raw_cap is not None else "").strip() else 160000
    if pack_cap <= 0:
        pack_cap = 160000
    packed_chunks: list[str] = []
    included: list[dict[str, Any]] = []
    missing: list[str] = []
    unreadable: list[str] = []
    truncated_files: list[str] = []
    total = 0
    omitted_for_cap = False
    for rel, src, kind in files:
        if not src.exists():
            missing.append(rel)
            continue
        if not src.is_file():
            unreadable.append(rel)
            continue
        text, was_truncated = _read_capped(src)
        chunk = f"\n\n===== FILE: {rel} =====\n{text}"
        if total + len(chunk) > pack_cap:
            omitted_for_cap = True
            break
        packed_chunks.append(chunk)
        total += len(chunk)
        included.append({"path": rel, "chars": len(text), "kind": kind,
                         "lines": len(text.splitlines()), "truncated": was_truncated})
        if was_truncated:
            truncated_files.append(rel)
    packed = "".join(packed_chunks)

    import sys
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import longscope_twoagent as ta
    import design as de
    manifest = ta.module_manifest(repo)
    existing = [f["path"] for f in included if (repo / f["path"]).exists()]
    api_idx = ta.api_index(repo, existing) if existing else ""

    if view is None:
        view = "design" if str(cfg.get("protocol")) == "design" else "executor"

    plan_block = planned_changes_block(cfg.get("planned_changes") or "")
    if view == "design":
        # D1 requirements turn, including any resolved clarifications
        clar_block = ""
        answers_path = str(cfg.get("answers") or "").strip()
        if answers_path:
            clar = de.load_clarifications(_resolve(cfg, answers_path))
            clar_block = de._clar_block(clar)
        vis_src_parts = []
        for rel in vis_paths:
            src = visible_map[rel]
            try:
                if not src.is_file():
                    continue
                s = src.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            vis_src_parts.append(f"# {rel}\n{s}")
        vis_text = "\n\n".join(vis_src_parts)[:6000]
        required_txt = ", ".join(required)
        user = (clar_block + plan_block
                + "SPEC:\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(spec_lines))
                + f"\n\nVISIBLE TESTS:\n{vis_text}"
                + f"\n\nREQUIRED FILES:\n{required_txt}")
        text = de.REQ_SYS.strip() + "\n\n" + user
    elif view == "files":
        parts = ["# TASK SPEC\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(spec_lines))]
        if plan_block:
            parts.append("# USER PLANNED CHANGES\n" + str(cfg.get("planned_changes") or "").strip())
        if packed:
            parts.append(packed.strip())
        text = "\n\n".join(parts) + "\n"
    else:
        raw_phases = task.get("phases") if isinstance(task.get("phases"), list) else []
        phases = [p for p in raw_phases if isinstance(p, dict)]
        if not phases:
            phases = [{"id": 1, "goal": "first phase"}]
        try:
            phases.sort(key=lambda p: p.get("id", 0))
        except TypeError:
            phases.sort(key=lambda p: str(p.get("id", "")))
        first = phases[0]
        user = ("You are working in a Python repository. The context below is the current source.\n"
                f"{manifest}{packed}\n{api_idx}\nTASK:\n{spec}\n\n{plan_block}"
                f"PHASE {first.get('id', 1)}: {first.get('goal', '')}\n")
        text = ta.EXECUTOR_SYS.strip() + "\n\n" + user

    ctx = _safe_int(cfg.get("HARNESS_CTX"))
    if ctx <= 0:
        ctx = 131072
    tokens = estimate_tokens(text)
    warnings = []
    if task_warning:
        warnings.append(task_warning)
    if rejected:
        warnings.append("Rejected unsafe paths: " + ", ".join(rejected))
    if missing:
        warnings.append("Missing files: " + ", ".join(missing))
    if unreadable:
        warnings.append("Unreadable or non-file paths: " + ", ".join(unreadable))
    if truncated_files:
        warnings.append("Per-file 24k cap hit: " + ", ".join(truncated_files))
    if omitted_for_cap:
        warnings.append(f"Remaining files omitted at pack cap {pack_cap} chars")
    highlight_blocks = _preview_highlight_blocks(text, view, included, visible_map)
    usage = (100.0 * tokens / ctx) if ctx > 0 else 0.0
    if usage > 100:
        warnings.append(f"Estimated input ({tokens} tokens) exceeds context window ({ctx})")
    return {
        "view": view,
        "text": text,
        "highlight_blocks": highlight_blocks,
        "chars": len(text),
        "tokens_est": tokens,
        "ctx_tokens": ctx,
        "usage_pct": min(100.0, max(0.0, usage)),
        "raw_usage_pct": usage,
        "files": included,
        "missing": missing,
        "rejected": rejected,
        "unreadable": unreadable,
        "truncated_files": truncated_files,
        "omitted_for_cap": omitted_for_cap,
        "warnings": warnings,
        "spec_lines": len(spec_lines),
        "required_files": required,
    }


# ---------------------------------------------------------------------------
# Workspace changes and diffs
# ---------------------------------------------------------------------------

def _baseline_bytes(rel: str, baseline_repo: Path, task_dir: Path) -> bytes | None:
    if rel.startswith("tests/test_ls_visible_"):
        for mapped_rel, src in _mapped_visible_sources(task_dir):
            if mapped_rel == rel:
                try:
                    return src.read_bytes()
                except OSError:
                    return None
        orig = rel[len("tests/test_ls_visible_"):]
        # Fall back to the direct name for synthetic fixtures that do not
        # list the file under the task's visible directory.
        if orig and "/" not in orig and "\\" not in orig and ".." not in orig:
            p = task_dir / "visible" / orig
            try:
                return p.read_bytes() if p.exists() else None
            except OSError:
                return None
        return None
    p = baseline_repo / rel
    if p.exists():
        try:
            return p.read_bytes()
        except OSError:
            return None
    return None  # agent-written test or new file has no baseline


def _current_bytes(ws: Path, rel: str) -> bytes | None:
    p = ws / rel
    return p.read_bytes() if p.exists() else None


def _line_counts(base: str | None, cur: str | None) -> tuple[int, int]:
    a = (base or "").splitlines()
    b = (cur or "").splitlines()
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag in ("replace", "insert"):
            added += j2 - j1
        if tag in ("replace", "delete"):
            removed += i2 - i1
    return added, removed


def discover_changed_files(ws: Path | None, task_dir: Path,
                           baseline_repo: Path | None = None) -> list[dict[str, Any]]:
    """Files the executor changed relative to the pristine repo / visible tests."""
    if ws is None:
        return []
    ws = Path(ws)
    if not ws.exists():
        return []
    baseline_repo = Path(baseline_repo or REPO)
    pkg = task_package(task_dir) or default_package()
    pattern = f"{pkg}/**/*.py" if pkg else "**/*.py"
    rels: set[str] = set()
    for p in ws.glob(pattern):
        rels.add(p.relative_to(ws).as_posix())
    for p in (ws / "tests").glob("test_agent_*.py") if (ws / "tests").exists() else []:
        rels.add(p.relative_to(ws).as_posix())
    for p in (ws / "tests").glob("test_ls_visible_*.py") if (ws / "tests").exists() else []:
        rels.add(p.relative_to(ws).as_posix())
    for p in baseline_repo.glob(pattern):
        rels.add(p.relative_to(baseline_repo).as_posix())
    for rel, src in _mapped_visible_sources(task_dir):
        if (ws / rel).exists() or src.exists():
            rels.add(rel)
    out: list[dict[str, Any]] = []
    for rel in sorted(rels):
        if rel.startswith("tests/test_ls_hidden_"):
            continue
        b = _baseline_bytes(rel, baseline_repo, task_dir)
        c = _current_bytes(ws, rel)
        if b == c:
            continue
        if b is None:
            status = "A"
        elif c is None:
            status = "D"
        else:
            status = "M"
        added, removed = _line_counts(
            b.decode("utf-8", "replace") if b is not None else None,
            c.decode("utf-8", "replace") if c is not None else None)
        mtime = 0.0
        p = ws / rel
        if p.exists():
            try:
                mtime = p.stat().st_mtime
            except OSError:
                pass
        out.append({"path": rel, "status": status, "added": added,
                    "removed": removed, "mtime": mtime})
    return out


def compute_diff(ws: Path | None, task_dir: Path, rel: str,
                 baseline_repo: Path | None = None) -> dict[str, Any]:
    """Unified diff for one changed file."""
    baseline_repo = Path(baseline_repo or REPO)
    b = _baseline_bytes(rel, baseline_repo, Path(task_dir)) if ws else None
    c = _current_bytes(Path(ws), rel) if ws else None
    base_text = b.decode("utf-8", "replace") if b is not None else None
    cur_text = c.decode("utf-8", "replace") if c is not None else None
    lines = list(difflib.unified_diff(
        (base_text or "").splitlines(), (cur_text or "").splitlines(),
        fromfile=f"baseline/{rel}" if base_text is not None else "/dev/null",
        tofile=f"current/{rel}" if cur_text is not None else "/dev/null",
        lineterm="", n=3))
    added, removed = _line_counts(base_text, cur_text)
    return {"baseline": base_text, "current": cur_text, "diff": "\n".join(lines),
            "added": added, "removed": removed}


# ---------------------------------------------------------------------------
# Run result summary / design answers
# ---------------------------------------------------------------------------

def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _safe_int(value: Any) -> int:
    if isinstance(value, str) and not value.strip():
        return 0
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(f):
        return 0
    try:
        return int(f)
    except (ValueError, OverflowError):
        return 0


def _safe_len(value: Any) -> int:
    return len(value) if isinstance(value, (list, tuple, dict)) else 0


def summarize_run_result(out_path: str | Path) -> dict[str, Any] | None:
    p = Path(out_path)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(d, dict):
        return None
    ta = _as_dict(d.get("two_agent"))
    des = _as_dict(ta.get("design"))
    design_doc = _as_dict(des.get("design"))
    gates = _as_dict(d.get("gates"))
    visible_gate = _as_dict(gates.get("visible"))
    hidden_gate = _as_dict(gates.get("hidden"))
    calls = _as_list(ta.get("calls"))
    phases = []
    for ph in _as_list(ta.get("phases")):
        if not isinstance(ph, dict):
            continue
        gate = _as_dict(ph.get("gate"))
        orc = _as_dict(ph.get("oracle"))
        phases.append({
            "phase": ph.get("phase"),
            "gate_exit": gate.get("exit"),
            "oracle_ok": orc.get("ok"),
            "applied": _safe_len(ph.get("applied")),
            "rejected": _safe_len(ph.get("rejected")),
        })
    oracle = _as_dict(d.get("oracle"))
    corpus = _as_dict(d.get("corpus"))
    integ = _as_dict(d.get("integrity"))
    atests = _as_list(ta.get("agent_tests"))
    muts = [m for m in _as_list(ta.get("mutation")) if isinstance(m, dict)]
    mutation = {"total": sum(_safe_int(m.get("total")) for m in muts),
                "killed": sum(_safe_int(m.get("killed")) for m in muts),
                "survived": sum(_safe_len(m.get("survived")) for m in muts),
                "uncovered": sum(_safe_len(m.get("uncovered")) for m in muts)}
    repairs = [c for c in calls
               if isinstance(c, dict) and "-repair" in str(c.get("stage", ""))]
    out_name = d.get("outcome")
    outcome_detail = _as_dict(d.get("outcome_detail"))
    reasons = _as_list(outcome_detail.get("reasons"))
    if not out_name:
        try:
            if str(TOOLS) not in sys.path:
                sys.path.insert(0, str(TOOLS))
            import outcome as _outcome
            oc = _outcome.compute_outcome(d)
            if isinstance(oc, dict):
                out_name = oc.get("outcome")
                reasons = reasons or _as_list(oc.get("reasons"))
        except Exception:
            pass
    ok_val = d.get("ok")
    if out_name:
        try:
            if str(TOOLS) not in sys.path:
                sys.path.insert(0, str(TOOLS))
            import outcome as _outcome
            ok_val = _outcome.outcome_allows_ok(
                str(out_name), str(d.get("mode") or "agent"),
                red_expected=bool(d.get("red_expected") or d.get("mode") == "red"))
        except Exception:
            pass
    oracle_final = _as_dict(oracle.get("final"))
    oracle_gate = _as_dict(d.get("oracle_gate"))
    questions = _as_list(d.get("clarification_questions")) or _as_list(des.get("questions"))
    return {
        "path": str(p),
        "task": d.get("task"),
        "mode": d.get("mode"),
        "protocol": ta.get("protocol") or d.get("protocol"),
        "ok": ok_val,
        "outcome": out_name,
        "schema_version": d.get("schema_version"),
        "harness_version": d.get("harness_version"),
        "reasons": reasons,
        "elapsed_s": d.get("elapsed_s"),
        "workspace": d.get("workspace"),
        "visible_exit": visible_gate.get("exit"),
        "hidden_exit": hidden_gate.get("exit"),
        "oracle_ok": oracle_final.get("ok") if oracle else d.get("oracle_ok"),
        "oracle_counts": oracle_gate.get("counts"),
        "corpus_ok": corpus.get("ok") if corpus else d.get("corpus_ok"),
        "corpus_regressions": _as_list(corpus.get("regressions")),
        "integrity_ok": integ.get("ok"),
        "integrity_tamper": (_as_list(integ.get("tamper_attempts"))
                             or _as_list(d.get("integrity_tamper"))),
        "design_status": des.get("status") or d.get("design_status"),
        "design_rounds": des.get("rounds"),
        "design_elapsed_s": des.get("elapsed_s"),
        "design_requirements": _safe_len(design_doc.get("requirements")),
        "design_tests": _safe_len(design_doc.get("tests")),
        "design_phases": _safe_len(design_doc.get("phases")),
        "questions": questions,
        "clarifications": _as_list(des.get("clarifications")),
        "questions_file": d.get("questions_file"),
        "phases": phases,
        "repair_calls": len(repairs),
        "repair_applied": sum(_safe_len(c.get("applied")) for c in repairs),
        "repair_rejected": sum(_safe_len(c.get("rejected")) for c in repairs),
        "agent_tests_kept": sum(1 for a in atests if isinstance(a, dict)
                                and a.get("written") and not a.get("discarded")
                                and not a.get("vacuous")),
        "agent_tests": len(atests),
        "mutation": mutation,
        "verification": _as_dict(d.get("verification")),
    }


def answers_template(questions: list[dict[str, Any]]) -> dict[str, Any]:
    return {"clarifications": [
        {"id": q.get("id"), "question": q.get("text") or q.get("question", ""),
         "why": q.get("why", ""), "options": q.get("options") or [],
         "default": q.get("default"), "answer": ""}
        for q in questions]}


def save_answers(path: str | Path, answers: dict[str, str],
                 questions: list[dict[str, Any]]) -> Path:
    tpl = answers_template(questions)
    for entry in tpl["clarifications"]:
        key = entry["id"] if entry["id"] is not None else ""
        entry["answer"] = str(answers.get(key, "") or "")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(tpl, indent=1), encoding="utf-8")
    return p
