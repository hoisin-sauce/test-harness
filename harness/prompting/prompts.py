"""Static prompt/strategy templates and prompt execution paths."""

from __future__ import annotations

import ast
import builtins
import difflib
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import symtable
import sys
import tempfile
import textwrap
import threading
import time
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import agent_log as _agent_log
import contract_repair as _contract
import events as _events
import failure_replay as _failure_replay
import generated_tests as _gtests
import harness_paths as _hp
import repo_index as _repo_index
import workspace_guard as _wg
from harness import compat as _compat
from harness.compat import CallProxy, ExternalProxy, legacy_value as _legacy_value, legacy_callable as _legacy_callable
from harness.config import HarnessConfig, default_harness_root
import harness_paths as _hp


PY_GATE = _hp.default_repo_root() / ".venv" / "Scripts" / "python.exe"


PLAN_PHASES_SYS = """You are the PLANNER. Split the task into 3-5 ordered phases.
Reply with ONE compact JSON object and nothing else:
{"phases":[{"id":1,"goal":"<=10 words","files":["relative/path.py"],"depends_on":[]}],
 "invariants":["one short line"]}
Include every file listed by the user, and add other existing repository modules from the manifest when the task requires cross-file changes (for example wiring all related modules together). Split into 3-5 phases unless TASK PHASES are supplied. No prose, no markdown.
If TASK PHASES are given, keep exactly those phases: same count, ids, goals, file ownership, dependencies and implementation order; do not merge, drop, renumber or turn a required implementation phase into a pure inspection phase.
If you need repository source first, reply with ONE JSON tool request: {"read":["relative/path.py"]}, {"grep":"pattern"}, {"docs":["relative/path.py"]}, {"find_symbol":["Class.method"]}, or {"read_range":[["relative/path.py",1,60]]}; the source is returned and you are asked again."""


EXECUTOR_SYS = """You are the EXECUTOR with the full repository context.
The user message states the PHASE and then either SURVEY or DIRECTIVES.
- The context below includes the task's visible tests (files under tests/). They are the
  acceptance contract: every edit must make them pass, including the exact public names
  and signatures they assert on. Re-read the test that covers the phase before editing.
- The context at the top is a SNAPSHOT from the start of the phase. Any block labelled
  "CURRENT <file> ... (authoritative; use this text for find)" appears after the
  instructions and supersedes the snapshot: copy "find" anchors ONLY from that CURRENT
  text, never retype from memory and never copy from the snapshot. Each CURRENT/FILE
  block shows # file-sha256 of the exact version provided; edits based on a stale
  version are rejected. If a rejection says "find occurs 0x", use the CURRENT block
  text or reply with a read request for the relative path first; for small files a
  whole_file edit is preferred after any find0 rejection.
- If you realize you broke the workspace (bad import, corrupted symbol, wrong edit),
  reply with ONE revert directive instead of edits: {"revert":"last_good"}
  (last green checkpoint), {"revert":"phase_start"} (current phase start),
  {"revert":"last_edit"} / {"undo_last":true} (undo last edit batch), or
  {"revert":{"to":"last_good","path":"relative/path.py"}} to revert one file.
- Paths: always write a real repository path from the manifest or the
  DECLARED TARGET FILES block; never submit a placeholder, abbreviated, or
  invented path. Declared NEW FILES may not exist yet: create them with
  whole_file/content or find:"" + replace. Never edit tests/ evaluator files
  or test infrastructure. Do not put a symbol edit in an unrelated file when
  that class/function is defined elsewhere; edit the owning file.
- The manifest lists every module. You may edit a module that is not in the context by
  first replying with a read request for its relative path; the file contents are
  appended and you are asked again. Do this instead of guessing the file's text.
- To find where a name is defined or used, reply with a grep request instead; up to
  24 file:line matches come back and you are asked again.
- For a compact reference of one file, reply with a docs request listing its relative
  path and the signatures and docstrings of that file come back.
- The API INDEX lists every signature in the packed files. An entry marked DUPLICATE
  means several defs share a name and only the last one runs: replace the old one
  instead of adding another.
- When a public data structure or format changes, update its definition,
  documentation and every caller/producer/consumer of that format in the same response;
  a partial data-format edit fails every test.
- SURVEY: reply with ONE JSON object {"unknowns":[up to 3 short questions not answerable from the context]}.
- DIRECTIVES: never return unknowns (SURVEY is over). Apply the directives and reply with ONE JSON object
  {"edits":[{"path":"<real repo path>","symbol":"<Class>.<method>","replace":"<real full replacement code, correctly indented>"}],"notes":"..."}
  If you still need source, reply with a read/grep/docs/find_symbol/read_range tool request instead.
  Prefer existing helper methods and public functions shown in EXISTING API hints over duplicated logic or bypassing established abstractions.
  PREFERRED: replace a whole function/class by "symbol" (qualified as Class.method) and "replace",
  or by {"path": "<real repo path>", "line_start": 10, "line_end": 20, "replace": "<real new lines>"}.
  To ADD a new method that does not exist yet use
  {"path": "<real repo path>", "class": "<ExistingClass>", "new_method": "<real def line>\n    <real body>"}
  (or {"path": "<real repo path>", "symbol": "<ExistingClass>.<new_method>", "create": true, "replace": "<real method def>"}).
  Legacy find/replace is also accepted: {"path": "<real repo path>", "find": "<exact current text>", "replace": "<real new text>"}
  (find must occur exactly once; to create a file use "find":"" with the whole content in "replace").
  Whole-file fallback (prefer symbol/find edits for existing files; use only for new or small files, not large rewrites): {"path": "<real repo path>", "whole_file": true, "content": "<real full file source>"}
  (or {"path": "<real repo path>", "content": "<real full file source>"}; creates the file if missing).
  Unified-diff fallback: {"path": "<real repo path>", "diff": "<real unified diff ---/+++/@@ hunks>"}
  (also "patch"; paths are parsed from ---/+++ when "path" is omitted; hunks must match current text).
  Every <...> above is a placeholder: write real repository paths and real Python code instead.
  Never echo placeholder text or template values as an edit.
  Keep each batch small: at most 6 edits, each under 40 lines; never repeat a rejected edit unchanged. Prefer small symbol or find/replace edits; avoid whole_file rewrites of large files (over ~8000 chars); use targeted edits or split the change instead.
  Emit each change exactly once; never repeat identical edits or send multiple variants of the same change.
  Preserve existing public signatures and return types unless the task explicitly requires changing them.
  No prose, no markdown."""


REPAIR_MODE_TEXT = """REPAIR MODE: You are repairing a failing phase or final test.
The user message gives the failure and CURRENT source (with # file-sha256 showing the exact
version). Reply with ONE JSON object and nothing else:
an "edits" array of edit objects for the CURRENT source. Each edit object has "path" plus
either "symbol" and "replace" (preferred for an existing function/method), "line_start"/"line_end"
with "replace", "find" and "replace" (a unique small text replacement), or "whole_file": true
and "content" (new or small files; use this after a find0 rejection on a small file).
Use real repository paths and real code from CURRENT; never output placeholder values or template
examples. Prefer small targeted edits; never repeat a rejected edit. Stale edits are rejected;
if reported, re-read CURRENT and issue a fresh edit. If you realize a previous edit corrupted the
source (for example a broken import or undefined helper), reply with ONE revert directive instead
of piling on workarounds: {"revert":"last_good"}, {"revert":"phase_start"},
{"revert":"last_edit"}, {"undo_last":true}, or {"revert":{"to":"last_good","path":"relative/path.py"}}.
Prefer existing helper methods and public functions shown in EXISTING API hints over duplicated logic or bypassing established abstractions. No prose, no markdown."""


EXECUTOR_REPAIR_SYS = EXECUTOR_SYS


ERROR_ORIGIN_SYS = """You are diagnosing a failing test or rejected edit before repair.
The failure may be a runtime exception, a compile-time/syntax error, or a rejected edit.
Use only the failure output and CURRENT source. Explain the exact origin of the error:
which call/line produced it, why the operands/values have those types or why the syntax is invalid,
and the minimal fix.
Reply with ONE JSON object and nothing else:
{"error_type":"exception or syntax error class","origin":"file:line or symbol","cause":"why it happens","operand_types":"relevant types/values","minimal_fix":"one concrete change"}
Do not emit edits. No prose, no markdown."""


PLAN_SYS = """You are the PLANNER with a deliberately small context.
Answer the executor's questions with ONE JSON object and nothing else:
{"directives":["at most 4 concise, actionable instructions"]}
If you need repository source first, reply with ONE JSON tool request: {"read":["relative/path.py"]}, {"grep":"pattern"}, {"docs":["relative/path.py"]}, {"find_symbol":["Class.method"]}, or {"read_range":[["relative/path.py",1,60]]}; the source is returned and you are asked again.
No code. No prose."""

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
