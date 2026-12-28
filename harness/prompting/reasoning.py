"""Optional reasoning-budget chat turns for executor repair output.

Mirrors the design-stage reasoning path: a ``/v1/chat/completions`` call with
thinking enabled, a per-request reasoning budget that reserves the requested
answer tokens for the final JSON object, and an explicit JSON instruction
appended to the user turn.  Off by default so existing native/raw repair paths
are unchanged unless ``HARNESS_REPAIR_REASONING`` is enabled.
"""

from __future__ import annotations

import json
import os

import harness.runtime.transport as _transport
from harness.runtime.concurrency import RequestCancelled
from harness.runtime.transport import _http_json as _transport_http_json

DEFAULT_REPAIR_REASONING_EXTRA = 1600
DEFAULT_REPAIR_REASONING_MESSAGE = (
    "Stop reasoning now and output the final JSON object exactly as requested; "
    "no prose or markdown.")
DEFAULT_REPAIR_JSON_INSTRUCTION = (
    "Reply with exactly ONE JSON object containing the edits and notes now; "
    "no prose or markdown.")

_TRUE = ("1", "true", "yes", "on")


def repair_reasoning_enabled(env=None) -> bool:
    """True when repair output turns should use the reasoning-budget path."""
    src = os.environ if env is None else env
    raw = src.get("HARNESS_REPAIR_REASONING", "0")
    return str(raw or "").strip().lower() in _TRUE


def _env_int(name: str, default: int, env=None) -> int:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return int(default)


def _available_output_tokens(messages) -> int | None:
    """Use transport's slot-aware sizing when available (best-effort)."""
    avail = getattr(_transport, "_available_output_tokens", None)
    est = getattr(_transport, "_estimate_messages_tokens", None)
    if callable(avail) and callable(est):
        try:
            return int(avail(est(messages)))
        except (TypeError, ValueError, RuntimeError):
            return None
    return None


def repair_reasoning_plan(messages, answer_tokens: int, *,
                           budget_tokens: int | None = None,
                           budget_message: str | None = None,
                           env=None) -> tuple[int, int, str]:
    """Return ``(max_tokens, reasoning_budget_tokens, budget_message)``.

    ``answer_tokens`` is reserved for the final JSON output; the reasoning
    budget is added on top (and clamped to available slot context when the
    transport exposes sizing helpers).
    """
    src = os.environ if env is None else env
    answer = max(1, int(answer_tokens))
    extra = max(0, _env_int("HARNESS_REPAIR_REASONING_EXTRA",
                            DEFAULT_REPAIR_REASONING_EXTRA, env=src))
    if budget_tokens is None:
        raw = src.get("HARNESS_REPAIR_REASONING_BUDGET")
        if raw is not None and str(raw).strip():
            budget_tokens = _env_int("HARNESS_REPAIR_REASONING_BUDGET",
                                     extra, env=src)
        else:
            budget_tokens = extra
    budget = max(0, int(budget_tokens))
    available = _available_output_tokens(messages)
    total = answer + budget
    if available is not None:
        total = max(1, min(total, max(1, available)))
    budget = min(budget, max(0, total - answer))
    msg = budget_message
    if msg is None:
        msg = src.get("HARNESS_REPAIR_REASONING_BUDGET_MESSAGE")
    if msg is None or not str(msg).strip():
        msg = DEFAULT_REPAIR_REASONING_MESSAGE
    return int(total), int(budget), str(msg).strip()


def chat_reasoning_budget(port: int, messages: list[dict], n_predict: int,
                          timeout: int = 3600, draft_n: int | None = None,
                          slot: int | None = None, cancel=None, *,
                          reasoning_budget_tokens: int | None = None,
                          reasoning_budget_message: str | None = None) -> dict:
    """Send one thinking-enabled chat turn with a bounded reasoning budget."""
    msgs: list[dict] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, default=str)
        msgs.append({"role": role, "content": content})
    total, budget, budget_msg = repair_reasoning_plan(
        msgs, n_predict, budget_tokens=reasoning_budget_tokens,
        budget_message=reasoning_budget_message)
    body = {
        "model": os.environ.get("HARNESS_CHAT_MODEL", "local-model"),
        "messages": msgs,
        "max_tokens": int(total),
        "temperature": float(os.environ.get("HARNESS_TEMPERATURE", "0.0")),
        "top_k": int(os.environ.get("HARNESS_TOP_K", "1")),
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if budget >= 0:
        body["reasoning_budget_tokens"] = min(budget, max(0, total - 1))
    if budget_msg:
        body["reasoning_budget_message"] = budget_msg
    if os.environ.get("HARNESS_TOP_P", "").strip():
        body["top_p"] = float(os.environ["HARNESS_TOP_P"])
    if os.environ.get("HARNESS_SEED", "").strip():
        body["seed"] = int(os.environ["HARNESS_SEED"])
    if draft_n is not None:
        body["speculative.n_max"] = int(draft_n)
    if slot is not None:
        body["id_slot"] = int(slot)
    try:
        d = _transport_http_json(port, "/v1/chat/completions", body,
                                 timeout, cancel=cancel)
    except RequestCancelled:
        raise
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        return {"content": "", "tail": "", "reasoning": "",
                "timings": {}, "finish_reason": None,
                "error": f"transport error: {exc}"[:200],
                "reasoning_budget_tokens": body.get("reasoning_budget_tokens"),
                "request_max_tokens": int(total)}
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
    timings = d.get("timings") if isinstance(d, dict) else {}
    return {"content": content, "tail": content, "reasoning": reasoning,
            "timings": timings if isinstance(timings, dict) else {},
            "finish_reason": choice.get("finish_reason"),
            "reasoning_budget_tokens": body.get("reasoning_budget_tokens"),
            "request_max_tokens": int(total)}
