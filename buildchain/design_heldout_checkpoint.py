"""Restore a saved held-out case checkpoint for continued static recovery.

A case checkpoint is a prior run directory containing ``generated_tests.json``
with parsed generated tests.  Restoring it replays the saved failing
generation as the first model response (without spending GPU time), then lets
the current static-recovery budgets continue from that exact failing suite.
"""
from __future__ import annotations

import json
from pathlib import Path


def resolve_checkpoint_dir(path: str | Path, case_id: str | None = None) -> Path:
    """Resolve either a case run directory or a seed directory plus case id."""
    p = Path(path)
    if p.is_file():
        p = p.parent
    if (p / "generated_tests.json").is_file():
        return p
    if case_id:
        candidate = p / str(case_id)
        if (candidate / "generated_tests.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"no generated_tests.json checkpoint under {p}"
        + (f" or {p / str(case_id)}" if case_id else ""))


def load_checkpoint_responses(checkpoint_dir: str | Path) -> dict[str, dict]:
    """Return invariant-id -> replayable chat response from a saved case."""
    root = Path(checkpoint_dir)
    data = json.loads((root / "generated_tests.json").read_text(encoding="utf-8"))
    generated = data.get("generated") if isinstance(data, dict) else {}
    if not isinstance(generated, dict):
        raise ValueError(f"checkpoint {root} has no generated mapping")
    responses: dict[str, dict] = {}
    for inv_id, rec in sorted(generated.items()):
        if not isinstance(rec, dict):
            continue
        gen = rec.get("generation") if isinstance(rec.get("generation"), dict) else {}
        tests = gen.get("tests") if isinstance(gen.get("tests"), list) else []
        if not tests:
            continue
        payload = {"tests": tests,
                   "mutations": gen.get("mutations") or []}
        responses[str(inv_id)] = {
            "content": json.dumps(payload, ensure_ascii=False),
            "finish_reason": "stop",
            "timings": {},
            "restored_checkpoint": True,
        }
    if not responses:
        raise ValueError(f"checkpoint {root} has no reusable generated tests")
    return responses


def _copy_response(resp: dict) -> dict:
    out = dict(resp)
    timings = out.get("timings")
    if isinstance(timings, dict):
        out["timings"] = dict(timings)
    return out


def wrap_chat_with_checkpoint(chat_fn, responses: dict[str, dict]):
    """Replay each saved invariant response once, then delegate to chat_fn."""
    by_id = {str(k): dict(v) for k, v in (responses or {}).items() if v}
    if not by_id:
        return chat_fn
    replayed: set[str] = set()
    single = next(iter(by_id)) if len(by_id) == 1 else None

    def _take(messages) -> dict | None:
        if single is not None and single not in replayed:
            replayed.add(single)
            return _copy_response(by_id[single])
        joined = "\n".join(
            str(m.get("content") or "") for m in (messages or [])
            if isinstance(m, dict) and m.get("role") in ("system", "user"))
        for inv_id in sorted(by_id):
            if inv_id and inv_id not in replayed and inv_id in joined:
                replayed.add(inv_id)
                return _copy_response(by_id[inv_id])
        return None

    def chat(messages, n):
        restored = _take(messages)
        if restored is not None:
            return restored
        return chat_fn(messages, n)

    cont = getattr(chat_fn, "continue_message", None)
    if cont is not None:
        def continue_message(previous_message_id, n):
            return cont(previous_message_id, n)
        chat.continue_message = continue_message
    phase = getattr(chat_fn, "set_recovery_phase", None)
    if phase is not None:
        chat.set_recovery_phase = phase
    reasoning = getattr(chat_fn, "chat_with_reasoning", None)
    if reasoning is not None:
        def chat_with_reasoning(messages, n, budget_tokens=None,
                                budget_message=None):
            restored = _take(messages)
            if restored is not None:
                return restored
            return reasoning(messages, n, budget_tokens=budget_tokens,
                             budget_message=budget_message)
        chat.chat_with_reasoning = chat_with_reasoning
    chat.checkpoint_replayed = replayed
    return chat
