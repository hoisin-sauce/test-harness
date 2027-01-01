"""Experimental full sweep with the constrained logic verifier enabled (warn).

This driver does not change harness defaults.  It wraps the per-case chat
callable into a prompted verifier provider and passes it to the existing
optional public-validator hook, recording sidecar metrics for calibration.

Required env (set by gpuq):
  HARNESS_LOGIC_VERIFIER_MODE=warn and bounded HARNESS_LOGIC_VERIFIER_* caps.
"""
from __future__ import annotations

import atexit
import copy
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT / "tools"), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_full_suite_parallel as base  # noqa: E402
import design_heldout_bench as dh  # noqa: E402
from harness.invariant.support import logic_verifier as lv  # noqa: E402
from harness.invariant.support import logic_verifier_provider as lvp  # noqa: E402

CFG = lv.LogicVerifierConfig.from_env()
_CACHE = lv.VerifierCache(CFG.cache_max_entries)
_LOCK = threading.Lock()
_TLS = threading.local()
_SIDECAR_ERRORS = (
    TimeoutError, OSError, RuntimeError, ValueError, TypeError, KeyError,
    IndexError, AttributeError, ArithmeticError, MemoryError, RecursionError,
)
_STATS = {
    "mode": CFG.mode,
    "invocations": 0,
    "warnings": 0,
    "escalations": 0,
    "blocking": 0,
    "tests_scored": 0,
    "scores": 0,
    "label_counts": {},
    "status_counts": {},
    "provider_calls": 0,
    "cache_hits": 0,
    "skipped_segments": 0,
    "warning_samples": [],
    "by_invariant": {},
}
_SIDECAR = {
    "defer": True,
    "queued_tasks": 0,
    "executed_tasks": 0,
    "failed_tasks": 0,
    "enqueue_errors": 0,
    "queued_tests": 0,
    "tests": 0,
    "provider_calls": 0,
    "cache_hits": 0,
    "tokens": 0,
    "warnings": 0,
    "escalations": 0,
    "blocking": 0,
    "wall_s": 0.0,
    "error_samples": [],
}
_ORIG_VALIDATE = dh.pv_mod.validate_public_tests
_ORIG_RUN_CASE = dh.run_case


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return bool(default)
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _defer_enabled() -> bool:
    """Experimental wrapper defers sidecar scoring by default; opt out =0."""
    return _env_bool("HARNESS_LOGIC_VERIFIER_DEFER", True)


def _bump(mapping: dict, key: object, amount: int = 1) -> None:
    name = str(key or "unknown")
    mapping[name] = int(mapping.get(name, 0)) + int(amount)


def _adapter(chat):
    def call(messages, max_tokens=None):
        n = int(max_tokens or 64)
        return chat(messages, n)
    return call


def _record_result(res: dict, invariant: object) -> None:
    logic = res.get("logic_verifier") or {}
    if not logic.get("enabled"):
        return
    inv_id = str((invariant or {}).get("id") or "unknown") \
        if isinstance(invariant, dict) else "unknown"
    with _LOCK:
        _STATS["invocations"] += 1
        per_inv = _STATS["by_invariant"].setdefault(
            inv_id, {"invocations": 0, "warnings": 0, "scores": 0})
        per_inv["invocations"] += 1
        for item in logic.get("warnings") or []:
            _STATS["warnings"] += 1
            per_inv["warnings"] += 1
            if len(_STATS["warning_samples"]) < 300:
                _STATS["warning_samples"].append(item)
        _STATS["escalations"] += len(logic.get("escalations") or [])
        _STATS["blocking"] += len(logic.get("blocking") or [])
        for result in logic.get("results") or []:
            if not isinstance(result, dict):
                continue
            budget = result.get("budget_used") or {}
            _STATS["provider_calls"] += int(budget.get("provider_calls") or 0)
            _STATS["cache_hits"] += int(budget.get("cache_hits") or 0)
            _STATS["skipped_segments"] += len(result.get("skipped") or [])
            scores = result.get("scores") or []
            _STATS["tests_scored"] += 1
            _STATS["scores"] += len(scores)
            per_inv["scores"] += len(scores)
            for score in scores:
                if not isinstance(score, dict):
                    continue
                _bump(_STATS["label_counts"], score.get("label"))
                _bump(_STATS["status_counts"], score.get("status"))


def _enqueue_deferred(res: dict, kwargs: dict, invariant: object) -> None:
    """Capture a verifier task snapshot without calling the provider yet."""
    try:
        tasks = getattr(_TLS, "deferred", None)
        if tasks is None:
            return
        processed = [
            copy.deepcopy(test)
            for test in (res.get("processed_tests") or [])
            if isinstance(test, dict)
        ]
        if not processed:
            return
        skip_names = sorted({
            str(item.get("test"))
            for item in (res.get("blocking") or [])
            if isinstance(item, dict) and item.get("test")
        })
        inv_arg = kwargs.get("invariants")
        if isinstance(inv_arg, (list, tuple)):
            inv_list = copy.deepcopy(list(inv_arg))
        elif isinstance(inv_arg, dict):
            inv_list = [copy.deepcopy(inv_arg)]
        else:
            inv_list = []
        inv_id = (str((invariant or {}).get("id") or "unknown")
                  if isinstance(invariant, dict) else "unknown")
        tasks.append({
            "invariant_id": inv_id,
            "tests": processed,
            "contract": copy.deepcopy(kwargs.get("contract")),
            "invariants": inv_list,
            "skip_tests": skip_names,
        })
        with _LOCK:
            _SIDECAR["queued_tasks"] += 1
            _SIDECAR["queued_tests"] += len(processed)
    except _SIDECAR_ERRORS as exc:
        with _LOCK:
            _SIDECAR["enqueue_errors"] += 1
            if len(_SIDECAR["error_samples"]) < 20:
                _SIDECAR["error_samples"].append(
                    f"enqueue {type(exc).__name__}: {exc}"[:200])


def _result_counts(res: dict) -> dict:
    calls = hits = tokens = tests = 0
    for result in res.get("results") or []:
        if not isinstance(result, dict):
            continue
        tests += 1
        budget = result.get("budget_used") or {}
        if isinstance(budget, dict):
            calls += int(budget.get("provider_calls") or 0)
            hits += int(budget.get("cache_hits") or 0)
            tokens += int(budget.get("tokens") or 0)
    return {
        "tests": tests,
        "provider_calls": calls,
        "cache_hits": hits,
        "tokens": tokens,
        "warnings": len(res.get("warnings") or []),
        "escalations": len(res.get("escalations") or []),
        "blocking": len(res.get("blocking") or []),
    }


def _run_deferred_tasks(tasks: list[dict], chat) -> None:
    """Execute sidecar verifier tasks after the case's main run completes."""
    if not tasks or not callable(chat):
        return
    started = time.monotonic()
    for task in tasks:
        try:
            provider = lvp.PromptedVerifierProvider(
                _adapter(chat), model_id="bench-logic-verifier")
            res = lv.verify_tests_public(
                task.get("tests") or [],
                contract=task.get("contract"),
                invariants=task.get("invariants") or [],
                provider=provider, config=CFG, cache=_CACHE,
                skip_tests=task.get("skip_tests") or [])
            _record_result(
                {"logic_verifier": res}, {"id": task.get("invariant_id")})
            counts = _result_counts(res)
            with _LOCK:
                _SIDECAR["executed_tasks"] += 1
                for key in ("tests", "provider_calls", "cache_hits",
                            "tokens", "warnings", "escalations",
                            "blocking"):
                    _SIDECAR[key] += counts[key]
        except _SIDECAR_ERRORS as exc:
            with _LOCK:
                _SIDECAR["failed_tasks"] += 1
                if len(_SIDECAR["error_samples"]) < 20:
                    _SIDECAR["error_samples"].append(
                        f"run {type(exc).__name__}: {exc}"[:200])
    elapsed = max(0.0, time.monotonic() - started)
    with _LOCK:
        _SIDECAR["wall_s"] = round(_SIDECAR["wall_s"] + elapsed, 3)


def _wrapped_run_case(case, *args, **kwargs):
    previous = getattr(_TLS, "chat", None)
    previous_deferred = getattr(_TLS, "deferred", None)
    chat = kwargs.get("test_chat_fn")
    _TLS.chat = chat
    tasks = (
        [] if CFG.mode != "off" and _defer_enabled() and callable(chat)
        else None
    )
    _TLS.deferred = tasks
    try:
        result = _ORIG_RUN_CASE(case, *args, **kwargs)
    finally:
        _TLS.chat = previous
        _TLS.deferred = previous_deferred
    if tasks:
        _run_deferred_tasks(tasks, chat)
    return result


def _wrapped_validate(*args, **kwargs):
    chat = getattr(_TLS, "chat", None)
    invariant = kwargs.get("invariant")
    if CFG.mode == "off" or chat is None or invariant is None \
            or kwargs.get("verifier_provider") is not None:
        return _ORIG_VALIDATE(*args, **kwargs)
    if _defer_enabled() and getattr(_TLS, "deferred", None) is not None:
        res = _ORIG_VALIDATE(*args, **kwargs)
        _enqueue_deferred(res, kwargs, invariant)
        return res
    provider = lvp.PromptedVerifierProvider(
        _adapter(chat), model_id="bench-logic-verifier")
    res = _ORIG_VALIDATE(
        *args, verifier_provider=provider, verifier_config=CFG,
        verifier_cache=_CACHE, **kwargs)
    _record_result(res, invariant)
    return res


def _write_summary() -> None:
    out = base.OUT_DIR / "logic_verifier_summary.json"
    _SIDECAR["defer"] = _defer_enabled()
    payload = {
        "config": {
            "mode": CFG.mode,
            "defer": _defer_enabled(),
            "max_segments": CFG.max_segments,
            "max_tokens_per_segment": CFG.max_tokens_per_segment,
            "max_total_tokens": CFG.max_total_tokens,
            "timeout_s": CFG.timeout_s,
            "max_segment_chars": CFG.max_segment_chars,
            "context_chars": CFG.context_chars,
            "max_retries": CFG.max_retries,
            "warn_threshold": CFG.warn_threshold,
            "escalate_threshold": CFG.escalate_threshold,
        },
        "stats": _STATS,
        "sidecar": _SIDECAR,
    }
    try:
        out.write_text(json.dumps(payload, indent=1, default=str),
                       encoding="utf-8")
        print("LOGIC_VERIFIER_SUMMARY", out, flush=True)
    except OSError as exc:
        print("LOGIC_VERIFIER_SUMMARY_ERROR", exc, flush=True)


atexit.register(_write_summary)
dh.run_case = _wrapped_run_case
dh.pv_mod.validate_public_tests = _wrapped_validate

if __name__ == "__main__":
    raise SystemExit(base.main())
