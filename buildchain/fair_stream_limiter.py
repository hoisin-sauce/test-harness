"""Generic FIFO stream limiter with a strict no-barging queue.

A bounded concurrency primitive that grants slots strictly in submission
order. New callers may not bypass queued waiters even when a slot is free
momentarily, which prevents older requests from starving behind bursts of
fast ones. Non-positive capacities are clamped to one so callers cannot
deadlock accidentally.

The limiter is thread-safe and exposes ``acquire(timeout=...)``/``release()``
plus context-manager use. ``timeout=None`` waits indefinitely; a non-None
timeout returns ``False`` if the slot is not granted in time without
consuming capacity.
"""
from __future__ import annotations

import threading
import time
from collections import deque


class _Waiter:
    __slots__ = ("granted",)

    def __init__(self) -> None:
        self.granted = False


class FairStreamLimiter:
    """Strict FIFO counting limiter for at most ``limit`` active holders."""

    def __init__(self, streams: int):
        try:
            capacity = int(streams)
        except (TypeError, ValueError) as exc:
            raise ValueError("streams must be an integer") from exc
        if capacity < 1:
            capacity = 1
        self.streams = capacity
        self.limit = capacity
        self._cond = threading.Condition(threading.Lock())
        self._active = 0
        self._waiters: deque[_Waiter] = deque()

    @property
    def active(self) -> int:
        with self._cond:
            return self._active

    @property
    def waiting(self) -> int:
        with self._cond:
            return len(self._waiters)

    def _grant_locked(self) -> None:
        while self._waiters and self._active < self.limit:
            waiter = self._waiters.popleft()
            if waiter.granted:
                continue
            waiter.granted = True
            self._active += 1

    def acquire(self, timeout: float | None = None) -> bool:
        """Acquire a slot, waiting in FIFO order.

        Returns ``True`` when a slot is held and ``False`` on timeout. When
        ``timeout`` is ``0`` this is a non-blocking attempt.
        """
        deadline = None
        if timeout is not None:
            try:
                timeout_s = max(0.0, float(timeout))
            except (TypeError, ValueError) as exc:
                raise ValueError("timeout must be a number or None") from exc
            deadline = time.monotonic() + timeout_s
        with self._cond:
            if not self._waiters and self._active < self.limit:
                self._active += 1
                return True
            if deadline is not None and deadline - time.monotonic() <= 0.0:
                return False
            waiter = _Waiter()
            self._waiters.append(waiter)
            while not waiter.granted:
                if deadline is None:
                    self._cond.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    if waiter.granted:
                        return True
                    try:
                        self._waiters.remove(waiter)
                    except ValueError:
                        pass
                    self._grant_locked()
                    self._cond.notify_all()
                    return False
                self._cond.wait(remaining)
            return True

    def release(self) -> None:
        """Release a held slot and wake the next FIFO waiter(s)."""
        with self._cond:
            if self._active <= 0:
                raise ValueError("release called without matching acquire")
            self._active -= 1
            self._grant_locked()
            self._cond.notify_all()

    def __enter__(self) -> "FairStreamLimiter":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False


__all__ = ["FairStreamLimiter"]
