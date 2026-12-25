"""Runtime concurrency primitives: gates, attempt sync, request broker."""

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


class RequestCancelled(Exception):
    """Raised when an in-flight cancellable HTTP request is aborted."""


class CancelToken:
    """Thread-safe cancellation token; callbacks fire when cancelled.

    Cancellable HTTP requests register a callback that closes the underlying
    socket/connection, which makes llama-server abort the request
    (``req.is_connection_closed`` -> reader destructor -> CANCEL task).
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list = []

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> bool:
        with self._lock:
            if self._event.is_set():
                return False
            self._event.set()
            cbs = list(self._callbacks)
            self._callbacks.clear()
        for cb in cbs:
            try:
                cb()
            except Exception:
                pass
        return True

    def on_cancel(self, cb):
        """Register a callback; runs immediately if already cancelled."""
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                run_now = False
                self._callbacks.append(cb)
        if run_now:
            try:
                cb()
            except Exception:
                pass
        return cb

    def remove_callback(self, cb) -> None:
        with self._lock:
            try:
                self._callbacks.remove(cb)
            except ValueError:
                pass

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def reset(self) -> None:
        with self._lock:
            self._callbacks.clear()
        self._event.clear()


class StageGate:
    """Reusable barrier that keeps parallel branches in the same request stage."""

    def __init__(self, parties: int, timeout: float = 600.0) -> None:
        self.parties = int(parties)
        self.timeout = float(timeout)
        self._barrier = threading.Barrier(self.parties)
        self._lock = threading.Lock()
        self._stage = ""
        self.waits: dict[str, int] = {}
        self.broken = False
        self.aborted = False

    def wait(self, stage: str) -> bool:
        if self.parties <= 1:
            return True
        with self._lock:
            self._stage = stage
            self.waits[stage] = self.waits.get(stage, 0) + 1
        try:
            self._barrier.wait(timeout=self.timeout)
            return True
        except threading.BrokenBarrierError:
            self.broken = True
            return False

    def abort(self) -> None:
        self.aborted = True
        try:
            self._barrier.abort()
        except Exception:
            pass

    def summary(self) -> dict:
        return {"parties": self.parties, "waits": dict(self.waits),
                "broken": self.broken, "aborted": self.aborted}


class AttemptPhaseSync:
    """Cross-attempt barrier for phase waves and inner request stages.

    Parallel attempts can have different phase plans and different branch
    counts.  At each phase wave an attempt announces how many branches it will
    run via ``begin_wave(attempt_id, wave, n_branches)``; once every active
    attempt has announced, the coordinator creates a stage barrier for the
    total number of branches across attempts.  Every branch then calls
    ``stage_wait(attempt_id, wave, stage)`` at ``survey``/``plan``/``act``/
    ``tests``.  An attempt that finishes early (or raises) calls ``done()``,
    which removes it from the active set, aborts any outstanding stage barrier
    so peers cannot deadlock, and releases later waves.

    ``wait(attempt_id, wave)`` remains as a phase-only helper for callers that
    do not need inner-stage barriers.
    """

    def __init__(self, parties: int, timeout: float = 600.0) -> None:
        self.parties = int(parties)
        self.timeout = float(timeout)
        self._cond = threading.Condition()
        self._active = set(range(self.parties))
        self._done: set[int] = set()
        self._announced: dict[int, dict[int, int]] = {}
        self._wave_total: dict[int, int] = {}
        self._barriers: dict[int, threading.Barrier] = {}
        self._released: set[int] = set()
        self._broken = False
        self._aborted = False
        self.waits: dict[int, int] = {}
        self.stage_waits: dict[str, int] = {}

    def begin_wave(self, attempt_id: int, wave: int, n_branches: int = 1) -> int:
        """Announce branches for a phase wave; return total branches released."""
        if self.parties <= 1:
            self.waits[attempt_id] = self.waits.get(attempt_id, 0) + 1
            return max(0, int(n_branches))
        attempt_id = int(attempt_id)
        wave = int(wave)
        n_branches = max(0, int(n_branches))
        deadline = time.monotonic() + self.timeout
        with self._cond:
            self.waits[attempt_id] = self.waits.get(attempt_id, 0) + 1
            self._announced.setdefault(wave, {})[attempt_id] = n_branches
            while True:
                if self._aborted or self._broken:
                    return 0
                if wave in self._released:
                    return self._wave_total.get(wave, 0)
                active = self._active
                ann = self._announced.get(wave, {})
                if not active or active.issubset(ann.keys()):
                    total = sum(ann.get(a, 0) for a in active)
                    self._wave_total[wave] = total
                    self._barriers[wave] = threading.Barrier(max(1, total)) if total > 0 else None
                    self._released.add(wave)
                    self._cond.notify_all()
                    return total
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._broken = True
                    self._cond.notify_all()
                    return 0
                self._cond.wait(remaining)

    def wait(self, attempt_id: int, wave: int) -> bool:
        """Phase-wave-only barrier (backward-compatible helper)."""
        if self.parties <= 1:
            return True
        self.begin_wave(attempt_id, wave, 1)
        with self._cond:
            return (not self._aborted and not self._broken
                    and wave in self._released)

    def stage_wait(self, attempt_id: int, wave: int, stage: str) -> bool:
        if self.parties <= 1:
            return True
        wave = int(wave)
        with self._cond:
            if self._aborted or self._broken:
                return False
            self.stage_waits[stage] = self.stage_waits.get(stage, 0) + 1
            barrier = self._barriers.get(wave)
        if barrier is None:
            return True
        try:
            barrier.wait(timeout=self.timeout)
            return True
        except threading.BrokenBarrierError:
            return False

    def abort_wave(self, wave: int) -> None:
        with self._cond:
            barrier = self._barriers.get(int(wave))
        if barrier is not None:
            try:
                barrier.abort()
            except Exception:
                pass

    def done(self, attempt_id: int) -> None:
        if self.parties <= 1:
            return
        attempt_id = int(attempt_id)
        with self._cond:
            self._active.discard(attempt_id)
            self._done.add(attempt_id)
            barriers = [b for b in self._barriers.values() if b is not None]
            self._cond.notify_all()
        # an attempt leaving early must not strand peers inside a stage barrier
        for barrier in barriers:
            try:
                barrier.abort()
            except Exception:
                pass

    def abort(self) -> None:
        with self._cond:
            self._aborted = True
            barriers = [b for b in self._barriers.values() if b is not None]
            self._cond.notify_all()
        for barrier in barriers:
            try:
                barrier.abort()
            except Exception:
                pass

    def wave_summary(self, wave: int) -> dict:
        with self._cond:
            return {"wave": int(wave),
                    "parties": self._wave_total.get(int(wave), 0),
                    "waits": dict(self.stage_waits),
                    "broken": self._broken,
                    "aborted": self._aborted}

    def summary(self) -> dict:
        with self._cond:
            return {"parties": self.parties,
                    "active": sorted(self._active),
                    "done": sorted(self._done),
                    "waits": {str(k): v for k, v in sorted(self.waits.items())},
                    "released_waves": sorted(self._released),
                    "stage_waits": dict(self.stage_waits),
                    "broken": self._broken,
                    "aborted": self._aborted}


class _AttemptStageAdapter:
    """StageGate-compatible adapter for one attempt's wave in AttemptPhaseSync."""

    def __init__(self, sync: AttemptPhaseSync, attempt_id: int, wave: int) -> None:
        self.sync = sync
        self.attempt_id = int(attempt_id)
        self.wave = int(wave)

    def wait(self, stage: str) -> bool:
        return self.sync.stage_wait(self.attempt_id, self.wave, stage)

    def abort(self) -> None:
        self.sync.abort_wave(self.wave)

    def summary(self) -> dict:
        return self.sync.wave_summary(self.wave)


_REQUEST_BROKERS: dict[int, "RequestBroker"] = {}


_REQUEST_BROKERS_LOCK = threading.Lock()


class RequestBroker:
    """Coalescing request queue in front of one llama-server port.

    Worker threads submit callables; the dispatcher holds a short coalescing
    window so requests produced by one synchronized wave (StageGate /
    AttemptPhaseSync) are launched together.  This reduces the number of
    partial llama-server ``update_slots`` rounds without changing the bytes
    sent per request.
    """

    def __init__(self, port: int, *, max_batch: int = 8,
                 window_ms: float = 8.0) -> None:
        self.port = int(port)
        self.max_batch = max(1, int(max_batch))
        self.window_s = max(0.0, float(window_ms) / 1000.0)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: list[tuple] = []
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=self.max_batch)
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name=f"req-broker-{self.port}")
        self._thread.start()
        self.submitted = 0
        self.batches = 0
        self.batch_sizes: list[int] = []

    def submit(self, fn):
        fut: Future = Future()
        with self._cond:
            if self._closed:
                raise RuntimeError("RequestBroker is closed")
            self._pending.append((fn, fut))
            self.submitted += 1
            self._cond.notify()
        return fut.result()

    def _run(self, fn, fut: Future) -> None:
        try:
            fut.set_result(fn())
        except BaseException as exc:  # propagate to the submitting worker
            fut.set_exception(exc)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._closed:
                    self._cond.wait()
                if self._closed and not self._pending:
                    return
                deadline = time.monotonic() + self.window_s
                while (len(self._pending) < self.max_batch and not self._closed):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(remaining)
                batch = self._pending[:self.max_batch]
                del self._pending[:self.max_batch]
                self.batches += 1
                self.batch_sizes.append(len(batch))
            for fn, fut in batch:
                self._executor.submit(self._run, fn, fut)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._executor.shutdown(wait=True)

    def summary(self) -> dict:
        with self._lock:
            sizes = list(self.batch_sizes)
        return {"port": self.port, "submitted": self.submitted,
                "batches": self.batches,
                "max_batch_observed": max(sizes) if sizes else 0,
                "avg_batch": round(sum(sizes) / len(sizes), 3) if sizes else 0.0,
                "window_ms": round(self.window_s * 1000.0, 3)}


def register_request_broker(port: int, broker: RequestBroker) -> RequestBroker:
    with _REQUEST_BROKERS_LOCK:
        _REQUEST_BROKERS[int(port)] = broker
    return broker


def unregister_request_broker(port: int) -> None:
    with _REQUEST_BROKERS_LOCK:
        _REQUEST_BROKERS.pop(int(port), None)


def request_broker_for(port: int) -> RequestBroker | None:
    with _REQUEST_BROKERS_LOCK:
        return _REQUEST_BROKERS.get(int(port))

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
_register_request_broker_impl = register_request_broker
register_request_broker = CallProxy('register_request_broker', _register_request_broker_impl)
_unregister_request_broker_impl = unregister_request_broker
unregister_request_broker = CallProxy('unregister_request_broker', _unregister_request_broker_impl)
_request_broker_for_impl = request_broker_for
request_broker_for = CallProxy('request_broker_for', _request_broker_for_impl)
