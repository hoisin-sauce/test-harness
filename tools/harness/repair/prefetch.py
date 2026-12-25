"""Speculative repair prefetch job and timing helpers."""

from __future__ import annotations

import ast
import builtins
import difflib
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import agent_log as _agent_log
import events as _events
import harness_paths as _hp
import workspace_guard as _wg
from harness import compat as _compat
from harness.compat import CallProxy, ExternalProxy, legacy_value as _legacy_value, legacy_callable as _legacy_callable
from harness.config import HarnessConfig, default_harness_root
from harness.prompting.protocol import executor_native_enabled
from harness.runtime.concurrency import CancelToken, RequestCancelled
from harness.runtime.server import slot_action
from harness.runtime.transport import _native_chat, _post
from harness.prompting.prompts import EXECUTOR_SYS


class PrefetchJob:
    """Background speculative prefill on a leased spare slot.

    ``cancel()`` signals the token (which closes the HTTP connection and makes
    llama-server cancel the task).  ``erase_and_release()`` is idempotent.
    """

    def __init__(self, port: int, slot: int, lease, prefix: str,
                 strategy: str = "normal", *, timeout: float = 600.0,
                 cancel: CancelToken | None = None, system: str | None = None):
        self.port = int(port)
        self.slot = int(slot)
        self.lease = lease
        self.prefix = str(prefix)
        self.strategy = str(strategy)
        self.system = _legacy_value("EXECUTOR_SYS", EXECUTOR_SYS) if system is None else str(system)
        self.token = cancel if cancel is not None else CancelToken()
        self.timeout = float(timeout)
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.elapsed_s: float | None = None
        self.ok = False
        self.error: str | None = None
        self.prompt_n = None
        self.used = False
        self.cleaned = False
        self.cancelled_at: float | None = None
        self._discard_scheduled = False
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def start(self) -> "PrefetchJob":
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"prefetch-{self.slot}-{self.strategy}")
        self._thread.start()
        return self

    def _run(self) -> None:
        t0 = time.time()
        try:
            if executor_native_enabled():
                messages = [
                    {"role": "system", "content": self.system.strip()},
                    {"role": "user", "content": self.prefix.strip()},
                ]
                reply = _native_chat(
                    self.port, messages, 0, timeout=self.timeout,
                    slot=self.slot, cancel=self.token, enable_thinking=False)
            else:
                prompt = self.system.strip() + "\n\n" + self.prefix
                reply = _post(self.port, prompt, 0, timeout=self.timeout,
                              slot=self.slot, cancel=self.token)
            self.prompt_n = (reply.get("timings") or {}).get("prompt_n")
            self.ok = not self.token.is_cancelled()
            if self.token.is_cancelled():
                self.error = "cancelled"
        except RequestCancelled:
            self.error = "cancelled"
        except Exception as exc:
            if self.token.is_cancelled():
                self.error = "cancelled"
            else:
                self.error = str(exc)[:200]
        finally:
            self.finished_at = time.time()
            self.elapsed_s = round(self.finished_at - t0, 3)
            self._done.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def cancel(self) -> bool:
        if self.cancelled_at is None:
            self.cancelled_at = time.time()
        return self.token.cancel()

    def erase_and_release(self) -> None:
        with self._lock:
            if self.cleaned:
                return
            self.cleaned = True
        try:
            slot_action(self.port, self.slot, "erase", "", timeout=60.0)
        except Exception:
            pass
        if self.lease is not None:
            try:
                self.lease.release()
            except Exception:
                pass

    def summary(self) -> dict:
        return {"slot": self.slot, "strategy": self.strategy,
                "ok": self.ok, "used": self.used,
                "elapsed_s": self.elapsed_s, "prompt_n": self.prompt_n,
                "error": self.error, "cancelled": self.token.is_cancelled()}


def _discard_prefetch_job(job: PrefetchJob | None, *, wait_grace: float = 0.0) -> None:
    """Cancel/cleanup a speculative prefetch job without blocking gate flow."""
    if job is None or job.cleaned:
        return
    if job.done:
        # A finished prefetch is not a cancelled one: keep its summary truthful
        # and only release the slot state/lease.
        job.erase_and_release()
        return
    job.cancel()
    if job._discard_scheduled:
        return
    job._discard_scheduled = True
    if wait_grace > 0:
        job.wait(wait_grace)
        job.erase_and_release()
        return

    def _bg() -> None:
        job.wait(2.0)
        job.erase_and_release()

    threading.Thread(target=_bg, daemon=True,
                     name=f"prefetch-cleanup-{job.slot}").start()


def _timings_prefill_s(reply_or_timings) -> float | None:
    t = reply_or_timings.get("timings") if isinstance(reply_or_timings, dict) and "timings" in reply_or_timings else reply_or_timings
    if not isinstance(t, dict):
        return None
    for k in ("prompt_ms", "prompt_time_ms"):
        v = t.get(k)
        if v is not None:
            try:
                return round(float(v) / 1000.0, 3)
            except (TypeError, ValueError):
                return None
    return None

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
__discard_prefetch_job_impl = _discard_prefetch_job
_discard_prefetch_job = CallProxy('_discard_prefetch_job', __discard_prefetch_job_impl)
__timings_prefill_s_impl = _timings_prefill_s
_timings_prefill_s = CallProxy('_timings_prefill_s', __timings_prefill_s_impl)
