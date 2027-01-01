"""Generation-call continuation and reasoning-budget transport helpers."""
from __future__ import annotations

import json
import os
import time
import urllib.request

DEFAULT_REASONING_BUDGET = 1600
DEFAULT_REASONING_BUDGET_MESSAGE = (
    "Stop reasoning now and return the final JSON tests object exactly as "
    "requested; no prose or markdown.")
CONTINUATION_INSTRUCTION = (
    "Your previous reply was cut off by the output token limit. Continue from "
    "the exact point where it stopped and append only the remaining "
    "characters. Do not restart, repeat the previous prefix, or add prose or "
    "markdown fences.")

_CHAT_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError)


def _env_int(name: str, default: int, env=None) -> int:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        return max(0, int(str(raw).strip()))
    except (TypeError, ValueError):
        return int(default)


def invariant_reasoning_budget(env=None) -> int:
    """Reasoning tokens reserved on top of n_predict for invariant tests."""
    return _env_int("INVARIANT_REASONING_BUDGET",
                    DEFAULT_REASONING_BUDGET, env=env)


def invariant_reasoning_budget_message(env=None) -> str:
    src = os.environ if env is None else env
    raw = src.get("INVARIANT_REASONING_BUDGET_MESSAGE")
    text = str(raw or "").strip()
    return text or DEFAULT_REASONING_BUDGET_MESSAGE


def _continuation_messages(messages: list[dict],
                           fragments: list[str]) -> list[dict]:
    msgs = [dict(m) for m in (messages or []) if isinstance(m, dict)]
    for fragment in fragments:
        msgs.append({"role": "assistant", "content": str(fragment)})
        msgs.append({"role": "user", "content": CONTINUATION_INSTRUCTION})
    return msgs


def _merge_continuation(previous: str, piece: str) -> str:
    prev = str(previous or "")
    cont = str(piece or "")
    if not prev:
        return cont
    if not cont:
        return prev
    if cont.startswith(prev):
        return cont
    return prev + cont


def http_chat_continue(port: int, previous_message_id: str, n_predict: int,
                       timeout: float = 600.0, *,
                       temperature: float | None = None,
                       top_k: int | None = None,
                       seed: int | None = None,
                       thinking: bool | None = None,
                       model: str | None = None,
                       reasoning_budget_tokens: int | None = None,
                       reasoning_budget_message: str | None = None) -> dict:
    """Continue a server-side message by id with a larger total token budget.

    The server retains the original prompt tokens, generated token ids, KV
    slot affinity, and sampler state, so the client sends no transcript and no
    synthetic continuation turn.
    """
    if thinking is None:
        thinking = os.environ.get("INVARIANT_THINKING", "0") != "0"
    answer_tokens = max(1, int(n_predict))
    total = answer_tokens
    if thinking:
        if reasoning_budget_tokens is None:
            budget = invariant_reasoning_budget()
        else:
            try:
                budget = max(0, int(reasoning_budget_tokens))
            except (TypeError, ValueError):
                budget = invariant_reasoning_budget()
        total += budget
    body = {
        "model": str(model or os.environ.get("HARNESS_CHAT_MODEL", "local-model")),
        "previous_message_id": str(previous_message_id),
        "max_tokens": int(total),
        "temperature": float(temperature if temperature is not None
                             else os.environ.get("INVARIANT_TEMP", "0.3")),
        "top_k": int(top_k if top_k is not None else 20),
        "seed": int(seed if seed is not None else os.environ.get("INVARIANT_SEED", "0")),
        "stream": False,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    choice = (d.get("choices") or [{}])[0] if isinstance(d, dict) else {}
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, default=str)
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, default=str)
    return {"content": content,
            "reasoning": reasoning,
            "timings": d.get("timings") or {},
            "finish_reason": choice.get("finish_reason"),
            "message_id": str(d.get("message_id") or d.get("id")
                              or previous_message_id),
            "request_max_tokens": int(total),
            "wall_s": round(time.time() - t0, 3)}


def chat_with_continuation(chat_fn, messages: list[dict], n_predict: int, *,
                           max_n_predict: int | None = None,
                           extend_step: int = 1600):
    """Run one generation request, continuing partial output on length.

    If the chat endpoint supports server-side message continuation by id
    (``chat_fn.continue_message`` + response ``message_id``), that is used so
    the exact KV/sampler state resumes with no transcript resend. Otherwise a
    ``finish_reason == "length"`` reply is appended as an assistant turn and
    the model is asked to continue from that exact point.
    """
    base = [dict(m) for m in (messages or []) if isinstance(m, dict)]
    cap = max(1, int(n_predict))
    ceiling = max(cap, int(max_n_predict or cap))
    continue_fn = getattr(chat_fn, "continue_message", None)
    fragments: list[str] = []
    combined = ""
    extensions: list[dict] = []
    continuations: list[dict] = []
    totals = {"prompt_n": 0, "predicted_n": 0}
    timing_seen = False
    reasoning_chars = 0
    reasoning_budget = None
    res: dict = {}
    message_id = ""
    use_server = False
    fallbacks: list[dict] = []
    while True:
        try:
            if use_server and continue_fn and message_id:
                res = continue_fn(message_id, cap)
            else:
                turn_messages = (base if not fragments
                                 else _continuation_messages(base, fragments))
                res = chat_fn(turn_messages, cap)
        except _CHAT_ERRORS as exc:
            res = {"content": "", "error": str(exc)[:240]}
        if not isinstance(res, dict):
            res = {"content": "", "error": "chat returned non-object"}
        if use_server and message_id and res.get("error"):
            # Server-side message state can be evicted/missing. Fall back to
            # the transcript continuation path once at the same token cap.
            fallbacks.append({
                "from": "message_id",
                "to": "transcript",
                "error": str(res.get("error"))[:240],
                "cap": cap,
            })
            use_server = False
            if combined and not fragments:
                fragments.append(combined)
            continue
        content = res.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        if use_server:
            combined = _merge_continuation(combined, content)
            if content and content != combined:
                fragments.append(content)
        elif fragments:
            combined = _merge_continuation(combined, content)
            if content:
                fragments.append(content)
        elif content:
            combined = content
            fragments.append(content)
        res = dict(res)
        res["content"] = combined
        latest_id = str(res.get("message_id") or res.get("id") or "")
        if latest_id:
            message_id = latest_id
            use_server = bool(continue_fn)
        timings = res.get("timings") if isinstance(res.get("timings"), dict) else {}
        for key in ("prompt_n", "predicted_n"):
            if key in timings:
                timing_seen = True
                try:
                    totals[key] += int(timings.get(key) or 0)
                except (TypeError, ValueError):
                    pass
        reasoning = res.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            reasoning_chars += len(reasoning)
        if res.get("reasoning_budget_tokens") is not None:
            reasoning_budget = res.get("reasoning_budget_tokens")
        if (res.get("finish_reason") != "length"
                or res.get("error") or cap >= ceiling):
            break
        new_cap = min(ceiling, cap + max(1, int(extend_step)))
        if new_cap <= cap:
            break
        extensions.append({"from": cap, "to": new_cap})
        continuations.append({"from": cap, "to": new_cap,
                              "chars_before": len(combined),
                              "via": ("message_id" if use_server and message_id
                                      else "transcript")})
        cap = new_cap
    final = dict(res)
    final["content"] = combined
    if timing_seen:
        final["timings"] = totals
    final["reasoning_chars"] = reasoning_chars
    final["reasoning_budget_tokens"] = reasoning_budget
    meta = {
        "budget_extensions": extensions,
        "continuations": continuations,
        "continuation_turns": len(continuations),
        "max_tokens": cap,
    }
    if fallbacks:
        meta["continuation_fallbacks"] = fallbacks
    return final, meta
