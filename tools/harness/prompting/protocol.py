"""Prompting tool-call protocol and executor/chat turn helpers."""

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
from .parsing import _safe_reply, _safe_model_reply, _json_dict, _edits_from_reply, _phase_sort_key
from .files import _format_tool_blocks, _tool_request_from_text, _tool_request_lines
from .prompts import ERROR_ORIGIN_SYS
from .reasoning import (DEFAULT_REPAIR_JSON_INSTRUCTION,
                        chat_reasoning_budget)
from harness.runtime.concurrency import CancelToken, RequestCancelled
from harness.runtime.transport import _post, _RAW_POST, _native_chat


def explain_error_origin(ws: Path, port: int, ph: dict | None, g: dict | None,
                         hint: str, live_r: str, *, slot: int | None = None,
                         n_predict: int = 450, api_hints: str = "") -> dict:
    """Bounded agent turn that explains where a runtime/compile failure originates."""
    failure = str(hint or "")
    test_src = str((g or {}).get("failed_test_src") or "")
    msg = ("FAILURE:\n" + failure[:3500] + "\n\n"
           + (("FAILED TEST:\n" + test_src[:2500] + "\n\n") if test_src else "")
           + (("EXISTING API HINTS:\n" + api_hints + "\n\n") if api_hints else "")
           + "CURRENT SOURCE:\n" + str(live_r or "")[:7000]
           + "\n\nExplain the error origin. JSON:")
    reply = _safe_model_reply(
        chat_with_reads, ws, port, _legacy_value("ERROR_ORIGIN_SYS", ERROR_ORIGIN_SYS), msg, int(n_predict),
        rounds=1, stage=f"Phase {(ph or {}).get('id')} error origin",
        phase=(ph or {}).get("id"), slot=slot,
        final_instruction="Reply with the error-origin JSON object now.")
    reply = _safe_reply(reply)
    obj = _json_dict(reply.get("content") or "")
    out = {
        "parsed": bool(obj),
        "error_type": str(obj.get("error_type") or "")[:120],
        "origin": str(obj.get("origin") or "")[:240],
        "cause": str(obj.get("cause") or "")[:500],
        "operand_types": str(obj.get("operand_types") or "")[:240],
        "minimal_fix": str(obj.get("minimal_fix") or "")[:500],
        "raw_head": (reply.get("content") or "")[:300],
        "timings": reply.get("timings") or {},
        "error": reply.get("error"),
    }
    _agent_log.log_action(
        "validator", f"Phase {(ph or {}).get('id')} error origin explanation",
        text=(f"error_type={out['error_type']} origin={out['origin']} "
              f"cause={out['cause']} operand_types={out['operand_types']} "
              f"minimal_fix={out['minimal_fix']}"),
        phase=(ph or {}).get("id"), data=out)
    try:
        _events.emit("error_origin", phase=(ph or {}).get("id"),
                     **{k: out[k] for k in ("parsed", "error_type", "origin",
                                            "cause", "operand_types", "minimal_fix")})
    except Exception:
        pass
    return out


def chat_messages_with_tools(ws: Path, messages: list[dict], n_predict: int,
                             call_fn, *, stage: str = "planner",
                             role: str = "planner", phase=None, rounds: int = 2,
                             final_hint: str = "Reply with the final JSON object now.") -> dict:
    """Tool-enabled message chat for planner/designer roles.

    ``call_fn(messages, n_predict)`` returns a reply dict. If the reply is a
    read/grep/docs/find_symbol/read_range request, the live source is appended
    as a user turn and the model is called again (up to ``rounds`` times).
    """
    msgs = [dict(m) for m in (messages or [])]
    live_index_holder: dict = {"index": None}
    reply: dict = {}
    for round_i in range(rounds + 1):
        try:
            reply = call_fn(msgs, n_predict)
        except RequestCancelled:
            raise
        except Exception as exc:
            return {"content": "", "tail": "", "reasoning": "",
                    "timings": {}, "error": str(exc)[:200]}
        reply = _safe_reply(reply)
        req = _tool_request_from_text(reply.get("content") or "")
        if not req:
            return reply
        _agent_log.log_model(
            role, f"{stage} — tool request", reply.get("content") or "",
            reasoning=reply.get("reasoning") or "",
            prompt_chars=sum(len(str(m.get("content") or "")) for m in msgs),
            timings=reply.get("timings") or {}, phase=phase,
            extra={"tool_round": round_i, "n_predict": n_predict})
        _agent_log.log_action(
            role, f"Tool request — {stage}",
            text="\n".join(_tool_request_lines(req)), phase=phase, data=req)
        tool_text = _format_tool_blocks(ws, req, live_index_holder)
        if not tool_text.strip():
            tool_text = ("No matching workspace file or symbol was found for: "
                         + "; ".join(_tool_request_lines(req))
                         + ". The requested path does not exist in this "
                         "workspace; continue from the task information and "
                         "return the required JSON.")
        _agent_log.log_action(
            role, f"Tool result — {stage}", text=tool_text, phase=phase,
            data={"round": round_i + 1, **req})
        msgs.append({"role": "assistant",
                     "content": reply.get("content") or ""})
        msgs.append({"role": "user",
                     "content": "TOOL RESULT:\n" + tool_text.strip()
                                + "\n\n" + final_hint})
    return reply


def executor_native_enabled() -> bool:
    """True when executor turns use the native chat-template endpoint."""
    return (os.environ.get("HARNESS_EXECUTOR_CHAT_TEMPLATE", "1") != "0"
            and _compat.is_original("_post"))


def _grammar_for_mode(grammar, native: bool) -> str | None:
    if not grammar:
        return None
    if isinstance(grammar, dict):
        return grammar.get("full" if native else "tail")
    return str(grammar)


def executor_turn_call(port: int, system: str, msg: str, n_predict: int, *,
                       draft_n: int | None = None, slot: int | None = None,
                       cancel: CancelToken | None = None,
                       grammar=None, reasoning: bool = False) -> dict:
    """Single executor turn using the same prompt format as chat_with_reads.

    Used by parallel repair candidates and prefetch so their KV prefix matches
    the single-turn native chat-template path (or the raw path when disabled).
    """
    if reasoning:
        messages = [
            {"role": "system", "content": system.strip()},
            {"role": "user",
             "content": (msg.strip() + "\n\n" + DEFAULT_REPAIR_JSON_INSTRUCTION).strip()},
        ]
        return _safe_model_reply(
            chat_reasoning_budget, port, messages, n_predict,
            draft_n=draft_n, slot=slot, cancel=cancel)
    if executor_native_enabled():
        messages = [{"role": "system", "content": system.strip()},
                    {"role": "user", "content": msg.strip()}]
        kw = {"draft_n": draft_n, "slot": slot, "cancel": cancel,
              "enable_thinking": False}
        g = _grammar_for_mode(grammar, True)
        if g:
            kw["grammar"] = g
        return _safe_model_reply(_native_chat, port, messages, n_predict, **kw)
    prompt = (system.strip() + "\n\n" + msg.strip() + "\n\n{").strip()
    kw = {"draft_n": draft_n, "slot": slot, "cancel": cancel}
    g = _grammar_for_mode(grammar, False)
    if g and _compat.is_original("_post"):
        kw["grammar"] = g
    return _safe_model_reply(_post, port, prompt, n_predict, **kw)


def chat_with_reads(ws: Path, port: int, system: str, msg: str, n_predict: int,
                    rounds: int = 2, draft_n: int | None = None, *,
                    stage: str = "executor", role: str = "executor",
                    phase=None, slot: int | None = None,
                    cancel: CancelToken | None = None,
                    final_instruction: str | None = None,
                    grammar=None, reasoning: bool = False,
                    reasoning_budget_tokens: int | None = None,
                    reasoning_budget_message: str | None = None) -> dict:
    """Send a turn and honour read / grep / docs / find_symbol / read_range requests.

    The reply becomes part of the prompt (assistant turn), the tool result is the
    next turn, and the model is asked again. Everything before the assistant
    turn is byte-identical to the first prompt, so the cached prefix still hits
    and only the assistant turn and the tool output are new tokens.
    """
    if reasoning:
        follow = (final_instruction if final_instruction is not None
                  else DEFAULT_REPAIR_JSON_INSTRUCTION)
        msgs = [{"role": "system", "content": system.strip()},
                {"role": "user",
                 "content": (msg.strip() + "\n\n" + follow).strip()}]
        live_index_holder: dict = {"index": None}

        def _reason_call(messages):
            return _safe_model_reply(
                chat_reasoning_budget, port, messages, n_predict,
                draft_n=draft_n, slot=slot, cancel=cancel,
                reasoning_budget_tokens=reasoning_budget_tokens,
                reasoning_budget_message=reasoning_budget_message)

        extra_r = {"tool_round": 0, "n_predict": n_predict,
                   "repair_reasoning": True}
        reply = _reason_call(msgs)
        extra_r["reasoning_budget_tokens"] = reply.get("reasoning_budget_tokens")
        _agent_log.log_model(
            role, stage, reply.get("content") or "",
            reasoning=reply.get("reasoning") or "",
            prompt_chars=sum(len(str(m.get("content") or "")) for m in msgs),
            timings=reply.get("timings") or {}, phase=phase, extra=extra_r)
        for round_i in range(rounds):
            req = _tool_request_from_text(reply.get("content") or "")
            if not req:
                break
            _agent_log.log_action(
                role, f"Tool request \u2014 {stage}",
                text="\n".join(_tool_request_lines(req)), phase=phase, data=req)
            tool_text = _format_tool_blocks(ws, req, live_index_holder)
            if not tool_text.strip():
                break
            _agent_log.log_action(
                role, f"Tool result \u2014 {stage}", text=tool_text,
                phase=phase, data={"round": round_i + 1, **req})
            msgs.append({"role": "assistant",
                         "content": reply.get("content") or ""})
            msgs.append({"role": "user",
                         "content": "TOOL RESULT:\n" + tool_text.strip()
                                    + "\n\n" + follow})
            extra_r = {"tool_round": round_i + 1, "n_predict": n_predict,
                       "repair_reasoning": True}
            reply = _reason_call(msgs)
            extra_r["reasoning_budget_tokens"] = reply.get(
                "reasoning_budget_tokens")
            _agent_log.log_model(
                role, f"{stage} \u2014 after tool result {round_i + 1}",
                reply.get("content") or "",
                reasoning=reply.get("reasoning") or "",
                prompt_chars=sum(len(str(m.get("content") or "")) for m in msgs),
                timings=reply.get("timings") or {}, phase=phase,
                extra=extra_r)
        return reply
    use_native = executor_native_enabled()
    native_messages = [{"role": "system", "content": system.strip()},
                       {"role": "user", "content": msg.strip()}]
    follow = final_instruction if final_instruction is not None else (
        "Reply with the JSON edits object now.")

    def _post_turn(prompt: str) -> dict:
        if use_native:
            kw = {"draft_n": draft_n, "slot": slot, "cancel": cancel,
                  "enable_thinking": False}
            g = _grammar_for_mode(grammar, True)
            if g:
                kw["grammar"] = g
            return _safe_model_reply(
                _native_chat, port, native_messages, n_predict, **kw)
        kw = {"draft_n": draft_n}
        g = _grammar_for_mode(grammar, False)
        if g and _compat.is_original("_post"):
            kw["grammar"] = g
        if slot is None and cancel is None:
            return _safe_model_reply(_post, port, prompt, n_predict, **kw)
        kw["slot"] = slot
        kw["cancel"] = cancel
        return _safe_model_reply(_post, port, prompt, n_predict, **kw)

    live_index_holder: dict = {"index": None}
    if final_instruction is None:
        head = (system.strip() + "\n\n" + msg.strip() + "\n\n{").strip()
    else:
        head = (system.strip() + "\n\n" + msg.strip() + "\n\n" + follow).strip()
    reply = _post_turn(head)
    _agent_log.log_model(
        role, stage, reply.get("content") or "",
        reasoning=reply.get("reasoning") or "",
        prompt_chars=len(head), timings=reply.get("timings") or {}, phase=phase,
        extra={"tool_round": 0, "n_predict": n_predict})
    for round_i in range(rounds):
        req = _tool_request_from_text(reply.get("content") or "")
        if not req:
            break
        _agent_log.log_action(
            role, f"Tool request — {stage}",
            text="\n".join(_tool_request_lines(req)), phase=phase, data=req)
        tool_text = _format_tool_blocks(ws, req, live_index_holder)
        if not tool_text.strip():
            break
        _agent_log.log_action(
            role, f"Tool result — {stage}", text=tool_text, phase=phase,
            data={"round": round_i + 1, **req})
        if use_native:
            native_messages.append({"role": "assistant",
                                    "content": reply.get("content") or ""})
            native_messages.append({
                "role": "user",
                "content": "TOOL RESULT:\n" + tool_text.strip()
                           + "\n\n" + follow})
        else:
            transcript = head + (reply.get("tail") or "")
            if final_instruction is None:
                head = (transcript + "\n\nTOOL RESULT:\n" + tool_text.strip()
                        + "\n\nReply with the JSON edits object now: {")
            else:
                head = (transcript + "\n\nTOOL RESULT:\n" + tool_text.strip()
                        + "\n\n" + follow)
        reply = _post_turn(head)
        _agent_log.log_model(
            role, f"{stage} — after tool result {round_i + 1}",
            reply.get("content") or "", reasoning=reply.get("reasoning") or "",
            prompt_chars=len(head), timings=reply.get("timings") or {}, phase=phase,
            extra={"tool_round": round_i + 1, "n_predict": n_predict})
    return reply

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
_chat_messages_with_tools_impl = chat_messages_with_tools
chat_messages_with_tools = CallProxy('chat_messages_with_tools', _chat_messages_with_tools_impl)
_executor_native_enabled_impl = executor_native_enabled
executor_native_enabled = CallProxy('executor_native_enabled', _executor_native_enabled_impl)
__grammar_for_mode_impl = _grammar_for_mode
_grammar_for_mode = CallProxy('_grammar_for_mode', __grammar_for_mode_impl)
_executor_turn_call_impl = executor_turn_call
executor_turn_call = CallProxy('executor_turn_call', _executor_turn_call_impl)
_chat_with_reads_impl = chat_with_reads
chat_with_reads = CallProxy('chat_with_reads', _chat_with_reads_impl)
_explain_error_origin_impl = explain_error_origin
explain_error_origin = CallProxy('explain_error_origin', _explain_error_origin_impl)
