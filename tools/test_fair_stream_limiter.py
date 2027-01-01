"""CPU-only concurrency tests for the generic fair FIFO stream limiter."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

BUILDCHAIN = Path(__file__).resolve().parent.parent / "buildchain"
if str(BUILDCHAIN) not in sys.path:
    sys.path.insert(0, str(BUILDCHAIN))

from fair_stream_limiter import FairStreamLimiter  # noqa: E402


def _wait_until(predicate, timeout: float = 3.0, message: str = "") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.001)
    raise AssertionError(message or "condition not reached before timeout")


def test_zero_one_and_many_streams_validate_and_bound():
    assert FairStreamLimiter(0).limit == 1
    assert FairStreamLimiter(-5).streams == 1
    assert FairStreamLimiter(1).streams == 1
    many = FairStreamLimiter(4)
    assert many.streams == 4 and many.limit == 4
    with pytest.raises(ValueError):
        FairStreamLimiter("not-a-number")

    zero = FairStreamLimiter(0)
    assert zero.acquire(timeout=0.0) is True
    assert zero.active == 1
    assert zero.acquire(timeout=0.01) is False
    zero.release()
    with zero:
        assert zero.active == 1
    assert zero.active == 0

    one = FairStreamLimiter(1)
    assert one.acquire(timeout=1.0)
    assert one.acquire(timeout=0.0) is False
    one.release()
    with pytest.raises(ValueError):
        one.release()


def test_fifo_order_under_burst_no_barging():
    limiter = FairStreamLimiter(1)
    assert limiter.acquire(timeout=1.0)
    order: list[int] = []
    errors: list[str] = []
    count = 16

    def worker(index: int) -> None:
        if not limiter.acquire(timeout=5.0):
            errors.append(f"timeout {index}")
            return
        try:
            order.append(index)
            time.sleep(0.001)
        finally:
            limiter.release()

    threads: list[threading.Thread] = []
    for index in range(count):
        thread = threading.Thread(target=worker, args=(index,), daemon=True)
        thread.start()
        threads.append(thread)
        _wait_until(
            lambda expected=index + 1: limiter.waiting == expected,
            message=f"waiter {index} not queued")

    limiter.release()
    for thread in threads:
        thread.join(timeout=5.0)
        assert not thread.is_alive()
    assert not errors
    assert order == list(range(count))
    assert limiter.active == 0 and limiter.waiting == 0


def test_capacity_bound_is_never_exceeded():
    limiter = FairStreamLimiter(2)
    active = 0
    peak = 0
    errors: list[str] = []
    lock = threading.Lock()
    all_started = threading.Barrier(8)

    assert limiter.acquire(timeout=1.0)
    second = limiter.acquire(timeout=1.0)
    assert second is True
    assert limiter.acquire(timeout=0.0) is False

    def worker() -> None:
        nonlocal active, peak
        all_started.wait(timeout=3.0)
        for _ in range(10):
            if not limiter.acquire(timeout=5.0):
                errors.append("acquire timeout")
                return
            try:
                with lock:
                    active += 1
                    peak = max(peak, active)
                    if active > 2:
                        errors.append(f"capacity exceeded: {active}")
                time.sleep(0.0005)
            finally:
                with lock:
                    active -= 1
                limiter.release()

    threads = [
        threading.Thread(target=worker, daemon=True) for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    _wait_until(lambda: limiter.waiting == 8,
                message="burst workers did not queue")
    limiter.release()
    limiter.release()
    for thread in threads:
        thread.join(timeout=5.0)
        assert not thread.is_alive()
    assert not errors
    assert peak <= 2 and peak >= 1
    assert limiter.active == 0 and limiter.waiting == 0


def test_exception_releases_slot_and_context_manager_works():
    limiter = FairStreamLimiter(1)

    def boom() -> None:
        with limiter:
            assert limiter.active == 1
            raise RuntimeError("synthetic failure")

    for _ in range(3):
        with pytest.raises(RuntimeError):
            boom()
        assert limiter.active == 0 and limiter.waiting == 0
        assert limiter.acquire(timeout=0.5) is True
        limiter.release()

    entered = threading.Event()
    proceeded = threading.Event()
    errors: list[str] = []

    def failing_holder() -> None:
        try:
            with limiter:
                entered.set()
                time.sleep(0.02)
                raise ValueError("holder failed")
        except ValueError:
            pass

    def waiter() -> None:
        if limiter.acquire(timeout=3.0):
            try:
                proceeded.set()
            finally:
                limiter.release()

    first = threading.Thread(target=failing_holder, daemon=True)
    first.start()
    assert entered.wait(timeout=2.0)
    second = threading.Thread(target=waiter, daemon=True)
    second.start()
    _wait_until(lambda: limiter.waiting == 1,
                message="waiter did not queue behind failing holder")
    first.join(timeout=3.0)
    second.join(timeout=3.0)
    assert not first.is_alive() and not second.is_alive()
    assert not errors
    assert proceeded.is_set()
    assert limiter.active == 0 and limiter.waiting == 0


def test_no_lost_wakeups_under_repeated_contention():
    limiter = FairStreamLimiter(4)
    rounds = 25
    workers = 12
    completed = 0
    errors: list[str] = []
    lock = threading.Lock()

    def worker(worker_id: int) -> None:
        nonlocal completed
        for round_index in range(rounds):
            if not limiter.acquire(timeout=5.0):
                errors.append(f"timeout w{worker_id} r{round_index}")
                return
            try:
                time.sleep(0.0001 * ((worker_id + round_index) % 4))
                if limiter.active > limiter.limit:
                    errors.append(f"active {limiter.active} > {limiter.limit}")
            finally:
                limiter.release()
        with lock:
            completed += 1

    threads = [
        threading.Thread(target=worker, args=(i,), daemon=True)
        for i in range(workers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "limiter deadlocked (lost wakeup)"
    assert not errors
    assert completed == workers
    assert limiter.active == 0 and limiter.waiting == 0


def test_timed_out_waiter_cancels_cleanly_and_next_gets_slot():
    limiter = FairStreamLimiter(1)
    assert limiter.acquire(timeout=1.0)
    results: dict[str, bool] = {}
    errors: list[str] = []

    def waiter(name: str, timeout: float) -> None:
        results[name] = limiter.acquire(timeout=timeout)
        if results[name]:
            limiter.release()

    short = threading.Thread(target=waiter, args=("short", 0.05), daemon=True)
    short.start()
    _wait_until(lambda: limiter.waiting == 1)
    long_wait = threading.Thread(
        target=waiter, args=("long", 3.0), daemon=True)
    long_wait.start()
    _wait_until(lambda: limiter.waiting == 2)
    short.join(timeout=3.0)
    assert not short.is_alive()
    assert results.get("short") is False
    _wait_until(lambda: limiter.waiting == 1,
                message="timed-out waiter was not removed from queue")
    limiter.release()
    long_wait.join(timeout=3.0)
    assert not long_wait.is_alive()
    assert not errors
    assert results.get("long") is True
    assert limiter.active == 0 and limiter.waiting == 0


def test_nonblocking_acquire_does_not_barge_queued_waiters():
    limiter = FairStreamLimiter(1)
    assert limiter.acquire(timeout=1.0)
    results: dict[str, bool] = {}

    def queued() -> None:
        results["queued"] = limiter.acquire(timeout=3.0)
        if results["queued"]:
            limiter.release()

    thread = threading.Thread(target=queued, daemon=True)
    thread.start()
    _wait_until(lambda: limiter.waiting == 1)
    assert limiter.acquire(timeout=0.0) is False
    limiter.release()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert results.get("queued") is True
    assert limiter.active == 0 and limiter.waiting == 0
