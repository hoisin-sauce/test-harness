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


# --- compatibility facades (implementation lives in harness) ---
sys.path[:0] = [str(ROOT), str(TOOLS)]
import harness.gui.config as _new_mod

def _legacy_facade(name, target):
    impl = getattr(target, 'impl', target)
    def _facade(*args, **kwargs):
        return impl(*args, **kwargs)
    _facade.__name__ = name
    _facade.__qualname__ = name
    _facade.__doc__ = getattr(impl, '__doc__', None)
    _facade.__wrapped__ = impl
    _facade.__harness_impl__ = target
    return _facade

_sync_gui_config_globals = _legacy_facade('_sync_gui_config_globals', _new_mod._sync_gui_config_globals)
available_tasks = _legacy_facade('available_tasks', _new_mod.available_tasks)
default_task_id = _legacy_facade('default_task_id', _new_mod.default_task_id)
task_package = _legacy_facade('task_package', _new_mod.task_package)
default_package = _legacy_facade('default_package', _new_mod.default_package)
default_config = _legacy_facade('default_config', _new_mod.default_config)
_coerce_bool = _legacy_facade('_coerce_bool', _new_mod._coerce_bool)
_coerce_finite_float = _legacy_facade('_coerce_finite_float', _new_mod._coerce_finite_float)
_clamp_field = _legacy_facade('_clamp_field', _new_mod._clamp_field)
coerce_config = _legacy_facade('coerce_config', _new_mod.coerce_config)
_resolve = _legacy_facade('_resolve', _new_mod._resolve)
planned_changes_path = _legacy_facade('planned_changes_path', _new_mod.planned_changes_path)
save_planned_changes = _legacy_facade('save_planned_changes', _new_mod.save_planned_changes)
live_answers_path = _legacy_facade('live_answers_path', _new_mod.live_answers_path)
agent_log_path = _legacy_facade('agent_log_path', _new_mod.agent_log_path)
agent_log_md_path = _legacy_facade('agent_log_md_path', _new_mod.agent_log_md_path)
env_for = _legacy_facade('env_for', _new_mod.env_for)
split_extra_context = _legacy_facade('split_extra_context', _new_mod.split_extra_context)
args_for = _legacy_facade('args_for', _new_mod.args_for)
launch_command = _legacy_facade('launch_command', _new_mod.launch_command)
_cmd_quote_arg = _legacy_facade('_cmd_quote_arg', _new_mod._cmd_quote_arg)
_cmd_command_line = _legacy_facade('_cmd_command_line', _new_mod._cmd_command_line)
_cmd_env_value = _legacy_facade('_cmd_env_value', _new_mod._cmd_env_value)
preview_command = _legacy_facade('preview_command', _new_mod.preview_command)
estimate_tokens = _legacy_facade('estimate_tokens', _new_mod.estimate_tokens)
list_repo_files = _legacy_facade('list_repo_files', _new_mod.list_repo_files)
_read_capped = _legacy_facade('_read_capped', _new_mod._read_capped)
_mapped_visible_sources = _legacy_facade('_mapped_visible_sources', _new_mod._mapped_visible_sources)
_resolve_repo_rel = _legacy_facade('_resolve_repo_rel', _new_mod._resolve_repo_rel)
_preview_highlight_blocks = _legacy_facade('_preview_highlight_blocks', _new_mod._preview_highlight_blocks)
build_input_preview = _legacy_facade('build_input_preview', _new_mod.build_input_preview)
_baseline_bytes = _legacy_facade('_baseline_bytes', _new_mod._baseline_bytes)
_current_bytes = _legacy_facade('_current_bytes', _new_mod._current_bytes)
_line_counts = _legacy_facade('_line_counts', _new_mod._line_counts)
discover_changed_files = _legacy_facade('discover_changed_files', _new_mod.discover_changed_files)
compute_diff = _legacy_facade('compute_diff', _new_mod.compute_diff)
_as_dict = _legacy_facade('_as_dict', _new_mod._as_dict)
_as_list = _legacy_facade('_as_list', _new_mod._as_list)
_safe_int = _legacy_facade('_safe_int', _new_mod._safe_int)
_safe_len = _legacy_facade('_safe_len', _new_mod._safe_len)
summarize_run_result = _legacy_facade('summarize_run_result', _new_mod.summarize_run_result)
answers_template = _legacy_facade('answers_template', _new_mod.answers_template)
save_answers = _legacy_facade('save_answers', _new_mod.save_answers)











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
    {"key": "HARNESS_DETERMINISTIC_FIXERS", "group": "harness", "label": "Enable deterministic contract fixers", "kind": "bool",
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












# ---------------------------------------------------------------------------
# Command / environment assembly
# ---------------------------------------------------------------------------





















_CMD_SIMPLE_ENV = re.compile(r"^[A-Za-z0-9_./\\:+-]*$")
_CMD_NEEDS_QUOTE = re.compile(r'[\s"&|<>^()]')










# ---------------------------------------------------------------------------
# Input / context preview
# ---------------------------------------------------------------------------















# ---------------------------------------------------------------------------
# Workspace changes and diffs
# ---------------------------------------------------------------------------











# ---------------------------------------------------------------------------
# Run result summary / design answers
# ---------------------------------------------------------------------------
