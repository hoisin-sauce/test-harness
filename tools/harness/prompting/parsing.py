"""Prompt reply parsing helpers (safe replies, JSON/edit extraction)."""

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
from harness.runtime.concurrency import RequestCancelled
json_obj = ExternalProxy("json_obj")
salvage_edits = ExternalProxy("salvage_edits")


def _safe_reply(reply) -> dict:
    """Normalize any model/transport reply into the expected dict shape."""
    if not isinstance(reply, dict):
        return {"content": "", "tail": "", "reasoning": "", "timings": {},
                "error": "malformed model reply"}
    out = dict(reply)
    content = out.get("content")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        try:
            content = json.dumps(content, default=str)
        except Exception:
            content = str(content)
    out["content"] = content
    tail = out.get("tail")
    if not isinstance(tail, str):
        out["tail"] = content[1:] if content.startswith("{") else content
    timings = out.get("timings")
    out["timings"] = timings if isinstance(timings, dict) else {}
    reasoning = out.get("reasoning")
    out["reasoning"] = reasoning if isinstance(reasoning, str) else str(reasoning or "")
    return out


def _safe_model_reply(fn, *args, **kwargs) -> dict:
    """Call a model function, turning transport/model errors into a safe reply."""
    try:
        return _safe_reply(fn(*args, **kwargs))
    except RequestCancelled:
        raise
    except Exception as exc:
        return {"content": "", "tail": "", "reasoning": "", "timings": {},
                "error": str(exc)[:200]}


def _json_dict(raw) -> dict:
    obj = json_obj(raw)
    return obj if isinstance(obj, dict) else {}


def _edits_from_reply(raw) -> list:
    """Extract an edits list from a model reply, rejecting malformed schemas."""
    text = raw if isinstance(raw, str) else ("" if raw is None else str(raw))
    obj = json_obj(text)
    if isinstance(obj, dict):
        edits = obj.get("edits")
        if isinstance(edits, (list, tuple)):
            if edits:
                return list(edits)
            return salvage_edits(text)
        if "edits" in obj:
            return []
        if obj:
            return []
        return salvage_edits(text)
    if obj is not None:
        return []
    return salvage_edits(text)


def _looks_truncated_json(raw) -> bool:
    """Heuristic: JSON-looking model text that failed to parse (cut off)."""
    text = raw if isinstance(raw, str) else ("" if raw is None else str(raw))
    if not text.strip():
        return False
    if json_obj(text) is not None:
        return False
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) > 1:
            stripped = "\n".join(lines[1:])
    i = stripped.find("{")
    if i < 0:
        return False
    frag = stripped[i:].strip()
    if frag.endswith("```"):
        frag = frag[:-3].strip()
    if not frag or frag == "{":
        return True
    # An opening brace/bracket that is still unbalanced or a reply that does
    # not close with a JSON terminator is treated as truncated.
    return (frag.count("{") > frag.count("}")
            or frag.count("[") > frag.count("]")
            or not frag.endswith(("}", "]", '"', "true", "false", "null", "0",
                                  "1", "2", "3", "4", "5", "6", "7", "8", "9")))


def _coerce_text_list(value, max_items: int, max_len: int) -> list[str]:
    """Accept only a JSON list of strings/scalars; reject scalar/string/dict."""
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for item in value:
        if item is None or isinstance(item, (dict, list, tuple, set)):
            continue
        s = item if isinstance(item, str) else str(item)
        if not s.strip():
            continue
        out.append(s[:max_len])
        if len(out) >= max_items:
            break
    return out


def _phase_sort_key(ph):
    if not isinstance(ph, dict):
        return (0, 0)
    raw_id = ph.get("id", 0)
    try:
        return (1, int(raw_id))
    except (TypeError, ValueError):
        return (0, 0)


def _phase_ready_sort_key(ph):
    """Order ready phases by declared phase id first, then file prefix."""
    files = sorted(str(f).replace("\\", "/")
                   for f in (ph.get("files") or []) if str(f).strip())
    first = files[0] if files else ""
    dirp = first.rsplit("/", 1)[0] if "/" in first else ""
    return (*_phase_sort_key(ph), dirp, first)


def _reply_unknowns_only(reply: dict | None) -> bool:
    obj = _json_dict((reply or {}).get("content") or "")
    if not isinstance(obj, dict) or not obj.get("unknowns"):
        return False
    if _edits_from_reply((reply or {}).get("content") or ""):
        return False
    if any(k in obj for k in ("read", "docs", "grep", "find_symbol", "read_range")):
        return False
    return True

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
__safe_reply_impl = _safe_reply
_safe_reply = CallProxy('_safe_reply', __safe_reply_impl)
__safe_model_reply_impl = _safe_model_reply
_safe_model_reply = CallProxy('_safe_model_reply', __safe_model_reply_impl)
__json_dict_impl = _json_dict
_json_dict = CallProxy('_json_dict', __json_dict_impl)
__edits_from_reply_impl = _edits_from_reply
_edits_from_reply = CallProxy('_edits_from_reply', __edits_from_reply_impl)
__coerce_text_list_impl = _coerce_text_list
_coerce_text_list = CallProxy('_coerce_text_list', __coerce_text_list_impl)
__phase_sort_key_impl = _phase_sort_key
_phase_sort_key = CallProxy('_phase_sort_key', __phase_sort_key_impl)
__phase_ready_sort_key_impl = _phase_ready_sort_key
_phase_ready_sort_key = CallProxy('_phase_ready_sort_key', __phase_ready_sort_key_impl)
__reply_unknowns_only_impl = _reply_unknowns_only
_reply_unknowns_only = CallProxy('_reply_unknowns_only', __reply_unknowns_only_impl)
