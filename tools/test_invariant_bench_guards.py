"""CPU-only tests for the invariant capability bench's port/stop guards.

Run: python -m pytest tools/test_invariant_bench_guards.py -q
"""
from __future__ import annotations

import importlib.util
import socket
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "buildchain" / "invariant_capability_bench.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("inv_bench_guards", BENCH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_port_in_use_detects_listener_and_release():
    m = _load_bench()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        assert m.port_in_use(port) is True
    finally:
        srv.close()
    assert m.port_in_use(port) is False


def test_stop_runtime_calls_stop_and_tolerates_dead_pid():
    m = _load_bench()

    class FakeProc:
        pid = 2_000_000_000  # no such process; taskkill will fail benignly

    class FakeRt:
        exec_proc = FakeProc()
        plan_proc = None
        stopped = False

        def stop(self):
            FakeRt.stopped = True

    rt = FakeRt()
    m.stop_runtime(rt)
    assert FakeRt.stopped is True
