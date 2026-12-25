"""Explicit run/phase context objects for the refactored harness.

These are introduced alongside the existing global/thread-local state; the
orchestrator migrates to them incrementally while preserving result/event
schemas and behavior.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import HarnessConfig


class CancelToken:
    """Thread-safe cancellation flag compatible with the legacy one."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._callbacks: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    def cancelled(self) -> bool:
        return self._event.is_set()

    def is_cancelled(self) -> bool:
        return self.cancelled()

    def cancel(self) -> bool:
        with self._lock:
            if self._event.is_set():
                return False
            self._event.set()
            callbacks = list(self._callbacks)
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass
        return True

    def on_cancel(self, cb: Callable[[], None]):
        """Register a callback invoked once on cancellation."""
        with self._lock:
            if self._event.is_set():
                fire = True
            else:
                self._callbacks.append(cb)
                fire = False
        if fire:
            try:
                cb()
            except Exception:
                pass
        return cb

    def remove_callback(self, cb: Callable[[], None]) -> None:
        with self._lock:
            try:
                self._callbacks.remove(cb)
            except ValueError:
                pass

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def reset(self) -> None:
        self._event.clear()


@dataclass
class RunState:
    """Mutable run-scoped state shared by planning and phase execution."""
    task: dict = field(default_factory=dict)
    phases: list = field(default_factory=list)
    results: dict = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    timings: dict[str, float] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
    shared: dict[str, Any] = field(default_factory=dict)
    phase_contexts: dict[Any, "PhaseContext"] = field(default_factory=dict)


@dataclass
class RunContext:
    """Explicit context replacing ambient globals/env reads for one run."""
    config: HarnessConfig
    workspace: Path
    task: dict
    log_path: Path | None = None
    state: RunState = field(default_factory=RunState)
    cancel: CancelToken = field(default_factory=CancelToken)
    deadline_ts: float | None = None
    event_sink: Callable[..., Any] | None = None
    log_sink: Callable[..., Any] | None = None

    @classmethod
    def create(cls, workspace: str | Path, task: dict,
               log_path: str | Path | None = None, *,
               config: HarnessConfig | None = None,
               env: dict[str, str] | None = None) -> "RunContext":
        cfg = config or HarnessConfig.from_env(env)
        return cls(
            config=cfg,
            workspace=Path(workspace),
            task=dict(task or {}),
            log_path=Path(log_path) if log_path is not None else None,
            state=RunState(task=dict(task or {}), phases=list(
                (task or {}).get("phases") or [])),
            deadline_ts=cfg.execution.deadline_ts,
        )

    def deadline_passed(self, now: float | None = None) -> bool:
        if self.deadline_ts is None:
            return False
        return (time.time() if now is None else now) >= self.deadline_ts


@dataclass
class PhaseContext:
    """Per-phase identity for parallel branch execution (replaces thread-local
    active phase globals during migration)."""
    phase_id: Any
    phase_paths: list[str] = field(default_factory=list)
    attempt_id: int | None = None
    extras: dict[str, Any] = field(default_factory=dict)
