"""Runtime HTTP/chat transport, streaming parsers and JSON reply helpers."""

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

ROOT = default_harness_root()
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
_CFG_SERVER = HarnessConfig.from_env().server
EXEC_MODEL = Path(os.environ.get("HARNESS_MODEL") or _CFG_SERVER.model or (MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"))
EXEC_PLE = Path(os.environ.get("HARNESS_PLE") or _CFG_SERVER.ple or (MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"))
EXEC_EXE = Path(os.environ.get("HARNESS_EXE") or _CFG_SERVER.exe or (ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
EXEC_PORT = _CFG_SERVER.exec_port
PLAN_PORT = _CFG_SERVER.plan_port
DEFAULT_NP = 8
DEFAULT_SLOT_CTX = 32768
DEFAULT_CTX = 131072
from .concurrency import CancelToken, RequestCancelled, request_broker_for
is_template_echo_edit = ExternalProxy("is_template_echo_edit")


def _cancellable_http_json(port: int, path: str, body: dict, timeout: float,
                           cancel: CancelToken) -> dict:
    """POST JSON over http.client with a socket-close cancel hook.

    The HTTP exchange runs in a daemon helper thread; the waiting caller wakes
    on completion or cancellation and raises RequestCancelled immediately.  The
    cancel callback shuts down and closes the underlying socket/connection,
    which makes llama-server notice the closed connection and cancel its task.
    """
    if cancel.is_cancelled():
        raise RequestCancelled("request cancelled before start")
    done = threading.Event()
    box: dict = {}
    conn_holder: dict = {}

    def _abort() -> None:
        sock = conn_holder.get("sock")
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
        conn = conn_holder.get("conn")
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        sock = conn_holder.get("sock")
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    cancel.on_cancel(_abort)

    def _worker() -> None:
        conn = None
        try:
            if cancel.is_cancelled():
                raise RequestCancelled("request cancelled before connect")
            conn = http.client.HTTPConnection("127.0.0.1", int(port),
                                              timeout=float(timeout or 3600))
            conn_holder["conn"] = conn
            payload = json.dumps(body).encode("utf-8")
            conn.connect()
            conn_holder["sock"] = getattr(conn, "sock", None)
            if cancel.is_cancelled():
                raise RequestCancelled("request cancelled before send")
            conn.request("POST", path, body=payload,
                         headers={"Content-Type": "application/json"})
            conn_holder["sock"] = getattr(conn, "sock", None)
            if cancel.is_cancelled():
                raise RequestCancelled("request cancelled before response")
            resp = conn.getresponse()
            data = resp.read()
            status = int(getattr(resp, "status", 200) or 200)
            if status >= 400:
                raise RuntimeError(
                    f"HTTP {status}: {data.decode('utf-8', 'replace')[:200]}")
            if cancel.is_cancelled():
                raise RequestCancelled("request cancelled during response")
            box["result"] = json.loads(data.decode("utf-8", "replace"))
        except BaseException as exc:
            box["error"] = exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            done.set()

    try:
        th = threading.Thread(target=_worker, daemon=True,
                              name=f"http-cancel-{int(port)}")
        th.start()
        while not done.wait(0.02):
            if cancel.is_cancelled():
                raise RequestCancelled("request cancelled")
        if cancel.is_cancelled():
            raise RequestCancelled("request cancelled")
        if "error" in box:
            err = box["error"]
            if cancel.is_cancelled() or isinstance(err, RequestCancelled):
                raise RequestCancelled("request cancelled")
            raise err
        return box["result"]
    finally:
        cancel.remove_callback(_abort)


def chat(port: int, messages: list[dict], n_predict: int, timeout: int = 3600,
         draft_n: int | None = None, slot: int | None = None,
         cancel: CancelToken | None = None) -> dict:
    """Raw /completion with a '{' prefill.

    The chat template applied to a user turn that starts mid-file makes this
    model emit EOS immediately (measured: empty content in v4/v5). Feeding the
    same text through /completion, with the constant system text first and a
    literal '{' prefill, keeps the prefix stable for the cache and forces the
    JSON continuation.

    ``slot`` pins the request to a llama-server slot (``id_slot``) so parallel
    attempts keep their cached prefixes isolated.
    """
    system = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
    user = messages[-1]["content"] if messages else ""
    prompt = (system.strip() + "\n\n" + user.strip() + "\n\n{").strip()
    return _post(port, prompt, n_predict, timeout=timeout, draft_n=draft_n,
                 slot=slot, cancel=cancel)


def _http_json(port: int, path: str, body: dict, timeout: int,
               cancel: CancelToken | None = None) -> dict:
    """POST JSON directly, or through the port's coalescing request broker.

    When a cancel token is supplied use the cancellable http.client transport
    (and bypass the broker) so closing the connection aborts the server task.
    """
    if cancel is not None:
        return _cancellable_http_json(port, path, body, timeout, cancel)

    def do():
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    broker = request_broker_for(port)
    if broker is not None:
        return broker.submit(do)
    return do()


class _FirstJsonObjectScanner:
    """Incrementally scan model text for the first complete usable JSON object.

    The prompt pre-fills ``{``, so the returned content is ``"{" + generated``;
    the scanner tracks the top-level object depth and string state.  A complete
    object is only considered usable when it has real (non-template) edits or
    is a tool/plan answer; template echoes are skipped so the model can keep
    going to a later real object.
    """

    def __init__(self) -> None:
        self.buf = "{"
        self.depth = 1
        self.start = 0
        self.pos = 1
        self.in_str = False
        self.esc = False
        self.found = False
        self.found_obj = None
        self.found_template = False

    def feed(self, chunk: str) -> bool:
        self.buf += chunk
        n = len(self.buf)
        while self.pos < n:
            c = self.buf[self.pos]
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif c == "\\":
                    self.esc = True
                elif c == '"':
                    self.in_str = False
            else:
                if c == '"':
                    self.in_str = True
                elif c == "{":
                    if self.depth == 0:
                        self.start = self.pos
                        self.depth = 1
                    else:
                        self.depth += 1
                elif c == "}" and self.depth > 0:
                    self.depth -= 1
                    if self.depth == 0:
                        frag = self.buf[self.start:self.pos + 1]
                        try:
                            obj = json.loads(frag)
                        except Exception:
                            obj = None
                        if _usable_json_object(obj):
                            self.found = True
                            self.found_obj = obj
                            self.pos += 1
                            return True
                        if _is_template_only_edits(obj):
                            self.found = True
                            self.found_template = True
                            self.found_obj = obj
                            self.pos += 1
                            return True
            self.pos += 1
        return False


def _is_template_only_edits(obj) -> bool:
    """True when an object's edits are all prompt-template placeholder echoes."""
    if not isinstance(obj, dict):
        return False
    edits = obj.get("edits")
    if not isinstance(edits, (list, tuple)) or not edits:
        return False
    has_edit = False
    for e in edits:
        if not isinstance(e, dict):
            continue
        has_edit = True
        try:
            if not is_template_echo_edit(e):
                return False
        except Exception:
            return False
    return has_edit


def _usable_json_object(obj) -> bool:
    """True when a parsed JSON object is a real answer (not a template echo)."""
    if not isinstance(obj, dict):
        return False
    if "edits" in obj:
        edits = obj.get("edits")
        if isinstance(edits, (list, tuple)):
            for e in edits:
                if isinstance(e, dict) and str(e.get("path") or "").strip():
                    try:
                        if not is_template_echo_edit(e):
                            return True
                    except Exception:
                        return True
        return False
    for k in ("read", "docs", "grep", "find_symbol", "read_range"):
        v = obj.get(k)
        if v not in (None, "", [], {}):
            return True
    for k in ("phases", "directives", "unknowns", "requirements", "done"):
        if k in obj:
            return True
    return False


def _post_stream_completion(port: int, body: dict, timeout: float,
                            cancel: CancelToken | None = None) -> dict:
    """POST /completion with stream=true and abort after the first usable JSON.

    Closing the HTTP response makes llama-server notice the disconnected client
    and cancel the rest of the generation, avoiding trailing duplicate edits,
    prompt echoes and template instructions that previously ran to the cap.
    """
    import urllib.request
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    resp_holder: dict = {}

    def _abort() -> None:
        r = resp_holder.get("resp")
        if r is not None:
            try:
                r.close()
            except Exception:
                pass

    if cancel is not None:
        cancel.on_cancel(_abort)
    resp = None
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        resp_holder["resp"] = resp
        if cancel is not None and cancel.is_cancelled():
            raise RequestCancelled("request cancelled before response")
        if not hasattr(resp, "readline"):
            # test/mocked responses may return a plain JSON body
            raw = resp.read()
            text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
            if not text.lstrip().startswith(("data:", ":")):
                d = json.loads(text)
                return d if isinstance(d, dict) else {}
            lines = text.splitlines()
        else:
            lines = None
        scanner = _FirstJsonObjectScanner()
        acc: list[str] = []
        timings: dict = {}
        last_pred = None
        last_eval = None
        error = None

        def _handle_line(line) -> bool:
            nonlocal timings, last_pred, last_eval, error
            if isinstance(line, bytes):
                line = line.decode("utf-8", "replace")
            line = line.strip()
            if not line or line.startswith(":"):
                return False
            if not line.startswith("data:"):
                return False
            payload = line[5:].strip()
            if payload == "[DONE]":
                return True
            try:
                d = json.loads(payload)
            except Exception:
                return False
            if not isinstance(d, dict):
                return False
            if d.get("error"):
                error = str(d.get("error"))[:200]
                return True
            if isinstance(d.get("timings"), dict):
                timings = d["timings"]
            if isinstance(d.get("tokens_predicted"), int):
                last_pred = d["tokens_predicted"]
            if isinstance(d.get("tokens_evaluated"), int):
                last_eval = d["tokens_evaluated"]
            c = d.get("content")
            if isinstance(c, str) and c:
                acc.append(c)
                if scanner.feed(c):
                    return True
            return d.get("stop") is True

        if lines is not None:
            for line in lines:
                if _handle_line(line):
                    break
        else:
            while True:
                if cancel is not None and cancel.is_cancelled():
                    raise RequestCancelled("request cancelled")
                line = resp.readline()
                if not line:
                    break
                if _handle_line(line):
                    break
        if not timings and (last_pred is not None or last_eval is not None):
            if last_eval is not None:
                timings["prompt_n"] = last_eval
            if last_pred is not None:
                timings["predicted_n"] = last_pred
        res = {"content": "".join(acc), "timings": timings}
        if scanner.found:
            res["early_stop_at_json"] = True
        if scanner.found_template:
            res["template_echo_at_json"] = True
        if error:
            res["error"] = error
        return res
    except RequestCancelled:
        raise
    except Exception:
        if cancel is not None and cancel.is_cancelled():
            raise RequestCancelled("request cancelled")
        raise
    finally:
        if cancel is not None:
            cancel.remove_callback(_abort)
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass


def _post(port: int, prompt: str, n_predict: int, timeout: int = 3600,
          draft_n: int | None = None, slot: int | None = None,
          cancel: CancelToken | None = None,
          grammar: str | None = None) -> dict:
    use_stream = bool(
        n_predict > 1
        and prompt.rstrip().endswith("{")
        and os.environ.get("HARNESS_STOP_AT_JSON", "1") != "0")
    body = {"prompt": prompt, "n_predict": n_predict,
            "temperature": float(os.environ.get("HARNESS_TEMPERATURE", "0.0")),
            "top_k": int(os.environ.get("HARNESS_TOP_K", "1")),
            "stream": use_stream, "cache_prompt": True}
    if grammar:
        body["grammar"] = grammar
    # The model sometimes keeps generating prompt-like sections (markdown file
    # blocks, CURRENT blocks, Rules) after a complete JSON edit object.  Stop
    # at those section markers so output tokens/time are not wasted; actual
    # newlines cannot appear inside JSON strings, so a valid edit is complete.
    stops = [s for s in os.environ.get(
        "HARNESS_STOP_SEQS",
        "\n" + "`" * 3 + ",\n## File:,\n===== CURRENT,\n\nRules:").split(",") if s]
    if stops:
        body["stop"] = stops
    if slot is not None:
        body["id_slot"] = int(slot)
    if os.environ.get("HARNESS_TOP_P", "").strip():
        body["top_p"] = float(os.environ["HARNESS_TOP_P"])
    if os.environ.get("HARNESS_SEED", "").strip():
        body["seed"] = int(os.environ["HARNESS_SEED"])
    if draft_n is not None:
        # per-request draft depth. The schema resolves names with
        # data.contains(n), so the key is the flat dotted one, not a nested object.
        body["speculative.n_max"] = int(draft_n)
    try:
        if use_stream:
            d = _post_stream_completion(port, body, timeout, cancel=cancel)
        else:
            d = _http_json(port, "/completion", body, timeout, cancel=cancel)
    except RequestCancelled:
        raise
    except Exception as exc:
        return {"content": "", "tail": "", "timings": {}, "reasoning": "",
                "error": f"transport error: {exc}"[:200]}
    if not isinstance(d, dict):
        return {"content": "", "tail": "", "timings": {}, "reasoning": "",
                "error": "malformed completion response: expected JSON object"}
    txt = d.get("content")
    if txt is None:
        txt = ""
    elif not isinstance(txt, str):
        try:
            txt = json.dumps(txt, default=str)
        except Exception:
            txt = str(txt)
    reasoning = d.get("reasoning_content") or d.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, default=str)
    timings = d.get("timings")
    out = {"content": "{" + txt, "tail": txt,
           "timings": timings if isinstance(timings, dict) else {},
           "reasoning": reasoning,
           **({"error": str(d.get("error"))[:200]} if d.get("error") else {})}
    if d.get("early_stop_at_json"):
        out["early_stop_at_json"] = True
    if d.get("template_echo_at_json"):
        out["template_echo_at_json"] = True
    return out


_RAW_POST = _post


def _native_chat(port: int, messages: list[dict], n_predict: int,
                 timeout: int = 3600, draft_n: int | None = None,
                 slot: int | None = None, cancel: CancelToken | None = None,
                 enable_thinking: bool = False,
                 grammar: str | None = None) -> dict:
    """Raw completion replacement using llama-server's native chat template.

    Sends proper chat messages to ``/v1/chat/completions`` so Qwen4 gets its
    ``<|im_start|>``/``<|im_end|>`` wire format and stops at EOS after the
    JSON object instead of continuing like an unfinished raw document.
    """
    msgs = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, default=str)
        msgs.append({"role": role, "content": content})
    body = {
        "model": os.environ.get("HARNESS_CHAT_MODEL", "local-model"),
        "messages": msgs,
        "max_tokens": int(n_predict),
        "temperature": float(os.environ.get("HARNESS_TEMPERATURE", "0.0")),
        "top_k": int(os.environ.get("HARNESS_TOP_K", "1")),
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if grammar:
        body["grammar"] = grammar
    if os.environ.get("HARNESS_TOP_P", "").strip():
        body["top_p"] = float(os.environ["HARNESS_TOP_P"])
    if os.environ.get("HARNESS_SEED", "").strip():
        body["seed"] = int(os.environ["HARNESS_SEED"])
    if draft_n is not None:
        body["speculative.n_max"] = int(draft_n)
    if slot is not None:
        body["id_slot"] = int(slot)
    try:
        d = _http_json(port, "/v1/chat/completions", body, timeout, cancel=cancel)
    except RequestCancelled:
        raise
    except Exception as exc:
        return {"content": "", "tail": "", "reasoning": "", "timings": {},
                "finish_reason": None, "error": f"transport error: {exc}"[:200]}
    if not isinstance(d, dict):
        return {"content": "", "tail": "", "reasoning": "", "timings": {},
                "finish_reason": None,
                "error": "malformed chat response: expected JSON object"}
    choices = d.get("choices") if isinstance(d, dict) else None
    choice = (choices[0] if isinstance(choices, list) and choices
              and isinstance(choices[0], dict) else {})
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, default=str)
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, default=str)
    timings = d.get("timings")
    return {"content": content, "tail": content, "reasoning": reasoning,
            "timings": timings if isinstance(timings, dict) else {},
            "finish_reason": choice.get("finish_reason")}


def chat_raw_transcript(port: int, messages: list[dict], n_predict: int,
                        timeout: int = 3600, draft_n: int | None = None,
                        slot: int | None = None,
                        cancel: CancelToken | None = None) -> dict:
    """Raw /completion with multi-turn transcript (for tool rounds on raw path)."""
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    system = msgs[0]["content"] if msgs and msgs[0].get("role") == "system" else ""
    rest = msgs[1:] if (msgs and msgs[0].get("role") == "system") else msgs
    parts = []
    for m in rest:
        content = m.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, default=str)
        if content.strip():
            parts.append(f"{str(m.get('role') or 'user').upper()}:\n{content.strip()}")
    prompt = (str(system).strip() + "\n\n" + "\n\n".join(parts) + "\n\n{").strip()
    return _post(port, prompt, n_predict, timeout=timeout, draft_n=draft_n,
                 slot=slot, cancel=cancel)


def chat_reasoning(port: int, messages: list[dict], n_predict: int, timeout: int = 3600,
                   draft_n: int | None = None, slot: int | None = None,
                   cancel: CancelToken | None = None) -> dict:
    """Design-stage chat call through /v1/chat/completions with thinking enabled.

    Unlike raw ``chat()`` (which prefills '{' and suppresses the thinking
    channel), this lets the chat template emit reasoning_content before the
    final JSON answer.  Reasoning is returned separately so design's shape
    parser and agent log see it exactly like any other raw completion.
    """
    msgs = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content")
        msgs.append({"role": role,
                     "content": content if isinstance(content, str) else json.dumps(content)})
    body = {
        "model": os.environ.get("HARNESS_CHAT_MODEL", "local-model"),
        "messages": msgs,
        "max_tokens": int(n_predict),
        "temperature": float(os.environ.get("HARNESS_TEMPERATURE", "0.0")),
        "top_k": int(os.environ.get("HARNESS_TOP_K", "1")),
        "stream": False,
        "cache_prompt": True,
    }
    if os.environ.get("HARNESS_TOP_P", "").strip():
        body["top_p"] = float(os.environ["HARNESS_TOP_P"])
    if os.environ.get("HARNESS_SEED", "").strip():
        body["seed"] = int(os.environ["HARNESS_SEED"])
    if draft_n is not None:
        body["speculative.n_max"] = int(draft_n)
    if slot is not None:
        body["id_slot"] = int(slot)
    if os.environ.get("HARNESS_DESIGN_ENABLE_THINKING", "1") != "0":
        body["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    try:
        d = _http_json(port, "/v1/chat/completions", body, timeout, cancel=cancel)
    except RequestCancelled:
        raise
    except Exception as exc:
        return {"content": "", "reasoning": "",
                "timings": {}, "finish_reason": None,
                "error": f"transport error: {exc}"[:200]}
    choices = d.get("choices") if isinstance(d, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, default=str)
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, default=str)
    return {"content": content, "reasoning": reasoning,
            "timings": d.get("timings", {}) if isinstance(d, dict) else {},
            "finish_reason": choice.get("finish_reason")}


def chat_for_design(port: int, messages: list[dict], n_predict: int, timeout: int = 3600,
                    draft_n: int | None = None, slot: int | None = None,
                    cancel: CancelToken | None = None) -> dict:
    """Select reasoning (default on) or raw JSON chat for the design stage.

    HARNESS_DESIGN_REASONING=0 restores the old raw '{' prefill path.
    HARNESS_DESIGN_REASONING_EXTRA adds output-token headroom for thinking
    before the final JSON so the answer is not truncated by the thought.
    """
    if os.environ.get("HARNESS_DESIGN_REASONING", "1") != "0":
        extra = int(os.environ.get("HARNESS_DESIGN_REASONING_EXTRA", "1600"))
        if slot is not None or cancel is not None:
            return chat_reasoning(port, messages, max(1, int(n_predict) + extra),
                                  timeout=timeout, draft_n=draft_n, slot=slot,
                                  cancel=cancel)
        return chat_reasoning(port, messages, max(1, int(n_predict) + extra),
                              timeout=timeout, draft_n=draft_n)
    if slot is not None or cancel is not None:
        return chat(port, messages, n_predict, timeout=timeout, draft_n=draft_n,
                    slot=slot, cancel=cancel)
    return chat(port, messages, n_predict, timeout=timeout, draft_n=draft_n)

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
__cancellable_http_json_impl = _cancellable_http_json
_cancellable_http_json = CallProxy('_cancellable_http_json', __cancellable_http_json_impl)
_chat_impl = chat
chat = CallProxy('chat', _chat_impl)
__http_json_impl = _http_json
_http_json = CallProxy('_http_json', __http_json_impl)
__is_template_only_edits_impl = _is_template_only_edits
_is_template_only_edits = CallProxy('_is_template_only_edits', __is_template_only_edits_impl)
__usable_json_object_impl = _usable_json_object
_usable_json_object = CallProxy('_usable_json_object', __usable_json_object_impl)
__post_stream_completion_impl = _post_stream_completion
_post_stream_completion = CallProxy('_post_stream_completion', __post_stream_completion_impl)
__post_impl = _post
_post = CallProxy('_post', __post_impl)
__native_chat_impl = _native_chat
_native_chat = CallProxy('_native_chat', __native_chat_impl)
_chat_raw_transcript_impl = chat_raw_transcript
chat_raw_transcript = CallProxy('chat_raw_transcript', _chat_raw_transcript_impl)
_chat_reasoning_impl = chat_reasoning
chat_reasoning = CallProxy('chat_reasoning', _chat_reasoning_impl)
_chat_for_design_impl = chat_for_design
chat_for_design = CallProxy('chat_for_design', _chat_for_design_impl)
