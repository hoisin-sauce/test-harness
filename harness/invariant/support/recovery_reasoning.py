"""Deep static-recovery reasoning activation after repeated failures.

Normal static recovery stays reasoning-free.  Once at least two static
attempts have failed, a configured reasoning budget is supplied to the next
attempt through the chat adapter's ``chat_with_reasoning`` hook when available.
"""
from __future__ import annotations

import os

from . import generation_chat as _gc

DEFAULT_MIN_FAILURES = 2
MIN_FAILURES_ENV = "DESIGN_HELDOUT_STATIC_RECOVERY_REASONING_MIN_FAILURES"
BUDGET_ENV = "DESIGN_HELDOUT_STATIC_RECOVERY_REASONING_BUDGET"
DEEP_INSTRUCTION = (
    "Deep-recovery reflection: use the reasoning budget to explain why the "
    "current tests fail each diagnostic, which public contract/invariant "
    "requirement the offending case or assertion misses, and why your "
    "proposed correction satisfies the stated public rule. Do not invent "
    "APIs or hidden behavior; still reply with only the requested JSON."
)


def _env_int(name: str, default: int, env=None) -> int:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        return max(0, int(str(raw).strip()))
    except (TypeError, ValueError):
        return int(default)


def min_failures(env=None) -> int:
    return _env_int(MIN_FAILURES_ENV, DEFAULT_MIN_FAILURES, env=env)


def reasoning_budget(env=None) -> int:
    src = os.environ if env is None else env
    raw = src.get(BUDGET_ENV)
    if raw is None or not str(raw).strip():
        return _gc.invariant_reasoning_budget(env=env)
    try:
        return max(0, int(str(raw).strip()))
    except (TypeError, ValueError):
        return _gc.invariant_reasoning_budget(env=env)


def use_reasoning(failed_attempts: int, chat_fn: object, env=None) -> bool:
    threshold = min_failures(env)
    if threshold <= 0 or int(failed_attempts) < threshold:
        return False
    return callable(getattr(chat_fn, "chat_with_reasoning", None))


def prepare(deep: bool, messages: list[dict], chat_fn: object):
    if not deep:
        return messages, chat_fn
    reasoning_fn = getattr(chat_fn, "chat_with_reasoning", None)
    if not callable(reasoning_fn):
        return messages, chat_fn
    msgs = [dict(m) for m in (messages or []) if isinstance(m, dict)]
    for idx in range(len(msgs) - 1, -1, -1):
        if msgs[idx].get("role") == "user":
            content = str(msgs[idx].get("content") or "")
            msgs[idx]["content"] = content + "\n\n" + DEEP_INSTRUCTION
            break
    else:
        msgs.append({"role": "user", "content": DEEP_INSTRUCTION})
    budget = reasoning_budget()

    def chat(messages_for_attempt, n):
        return reasoning_fn(messages_for_attempt, n, budget_tokens=budget)

    return msgs, chat
