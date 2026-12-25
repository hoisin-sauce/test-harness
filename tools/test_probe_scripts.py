"""CPU-only path-coverage tests for underscore-prefixed probe/benchmark scripts.

Every ``tools/_*.py`` script (except ``_mutmut_audit.py``) is compiled/parsed
and its pure helpers, CLI/config/report logic and mocked launch/session paths
are exercised.  No GPU, model server, model file, real sleep or real network
process is required.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import contextlib
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
REAL_ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
REPO_TOOLS = TOOLS
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

EXPECTED_PROBES = [
    "_agents_aggregate_output_check.py",
    "_agents_aggregate_probe.py",
    "_agents_code_bench.py",
    "_agents_code_matrix.py",
    "_agents_config_probe.py",
    "_agents_opt_probe.py",
    "_archive_page_probe.py",
    "_bench_report.py",
    "_block_table_planner_probe.py",
    "_block_table_probe.py",
    "_bt_confident.py",
    "_bt_cow_fork_probe.py",
    "_bt_live_evict_confident.py",
    "_bt_live_evict_probe.py",
    "_bt_mini_probe.py",
    "_bt_pool_probe.py",
    "_bt_sanity.py",
    "_cache_revert_probe.py",
    "_edit_verifier_bench.py",
    "_harness_agents_bench.py",
    "_harness_agents_bench_7k.py",
    "_harness_attempt_fork_probe.py",
    "_harness_attempt_sync_probe.py",
    "_harness_design_prime_probe.py",
    "_harness_improvement_probe.py",
    "_harness_prompt_probe.py",
    "_harness_skeleton_ab.py",
    "_harness_stage_group_probe.py",
    "_harness_throughput_probe.py",
    "_host_archive_probe.py",
    "_kvc_attn_server_check.py",
    "_kvc_best_bt_check.py",
    "_kvc_best_probe.py",
    "_kvc_echo_avoid_demo.py",
    "_kvc_fork_probe3.py",
    "_kvc_moefuse_echo_check.py",
    "_kvc_original_kernel_check.py",
    "_kvc_prev_kernel_check.py",
    "_kvc_q51_prompt_compare.py",
    "_kvc_radix_server_probe.py",
    "_kvc_reuse_probe.py",
    "_kvc_reuse_probe2.py",
    "_kvc_reuse_probe2b.py",
    "_kvc_state_compare4.py",
    "_ls3_e2e_bench.py",
    "_ls3_e2e_best.py",
    "_mistral5_bench.py",
    "_mistral5_gguf.py",
    "_mistral5_server.py",
    "_mistral5_suite.py",
    "_mistral5_summarize.py",
    "_mistral5_wait.py",
    "_park_sanity_probe.py",
    "_parked_context_probe.py",
    "_partial_fork_probe.py",
    "_path_grammar_probe.py",
    "_quant_concurrency_sweep.py",
    "_quant_harness_bench.py",
    "_quant_param_sweep.py",
    "_radix_tree_probe.py",
    "_row_spill_probe.py",
    "_vram_request_queue_probe.py",
]


# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

_ENV_PREFIXES = ("HARNESS_", "LLAMA_", "AGENT_", "MISTRAL5_")


@pytest.fixture(autouse=True)
def _ensure_tmp_buildchain(tmp_path):
    (tmp_path / "buildchain").mkdir(parents=True, exist_ok=True)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    before = dict(os.environ)
    for key in list(os.environ):
        if key.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    yield
    # Probe scripts often call os.environ.setdefault() at import time, which
    # bypasses monkeypatch. Restore the complete environment after each test
    # so later test modules never inherit probe defaults.
    for key in list(os.environ):
        if key not in before:
            os.environ.pop(key, None)
    for key, val in before.items():
        if os.environ.get(key) != val:
            os.environ[key] = val


@pytest.fixture(autouse=True)
def _stage_on_sys_path(monkeypatch):
    # Some probe scripts hardcode the real repository root and prepend
    # <real>/tools to sys.path.  Keep the staged directory first so imports
    # resolve to the files under test (important for mutation runs).
    t = str(TOOLS)
    real = str(REAL_ROOT / "tools")
    monkeypatch.setattr(sys, "path",
                        [t] + [p for p in sys.path if p not in (t, real)])
    yield


@pytest.fixture(autouse=True)
def _restore_parked_globals(monkeypatch, _stage_on_sys_path):
    # Importing the probe scripts mutates P.LOG at module scope.
    import _parked_context_probe as P

    for attr in ("LOG", "SLOT_CACHE"):
        monkeypatch.setattr(P, attr, getattr(P, attr))
    yield


class FakeResp:
    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self._body = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")

    def read(self):
        return bytes(self._body)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def json_resp(obj, status=200):
    return FakeResp(status, json.dumps(obj).encode("utf-8"))


def http_error(code=500, body=b'{"error": "boom"}', url="http://127.0.0.1/x"):
    return urllib.error.HTTPError(url, code, "err", {}, io.BytesIO(body))


def req_url(r):
    return getattr(r, "full_url", r)


def patch_urlopen(monkeypatch, handler):
    def fake_urlopen(req, timeout=None):
        return handler(req, timeout)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def patch_clock(monkeypatch, step=1.0, start=1000.0):
    state = {"t": start}

    def now():
        state["t"] += step
        return state["t"]

    monkeypatch.setattr(time, "time", now)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    return state


def patch_harmless_env(monkeypatch, **extra):
    for k in _ENV_PREFIXES:
        for key in list(os.environ):
            if key.startswith(k):
                monkeypatch.delenv(key, raising=False)
    for k, v in extra.items():
        monkeypatch.setenv(k, str(v))


class FakeProc:
    def __init__(self, pid=4242, poll_values=None, wait_results=None, stdout=None):
        self.pid = pid
        self.poll_values = list(poll_values or [None])
        self.wait_results = list(wait_results or [0])
        self.terminated = 0
        self.killed = 0
        self.stdout = stdout

    def poll(self):
        if len(self.poll_values) > 1:
            return self.poll_values.pop(0)
        return self.poll_values[0] if self.poll_values else None

    def wait(self, timeout=None):
        val = self.wait_results.pop(0) if len(self.wait_results) > 1 else (
            self.wait_results[0] if self.wait_results else 0)
        if isinstance(val, BaseException):
            raise val
        return val

    def terminate(self):
        self.terminated += 1

    def kill(self):
        self.killed += 1


class FakeBroker:
    def __init__(self, summary=None):
        self._summary = summary or {"batches": 2, "requests": 4}
        self.closed = False

    def summary(self):
        return self._summary

    def close(self):
        self.closed = True


class ProbeRuntime:
    def __init__(self, *, port=9991, npar=4, slot_save_dir=None, broker=None,
                 parent_slot=None, pool=None):
        self.port = port
        self.npar = npar
        self.slot_save_dir = Path(slot_save_dir) if slot_save_dir else None
        if self.slot_save_dir:
            self.slot_save_dir.mkdir(parents=True, exist_ok=True)
        self.request_broker = broker
        self.parent_slot = parent_slot
        self.pool = pool
        self.max_workers = npar if pool is None else len(getattr(pool, "available", []))
        self.started = 0
        self.stopped = 0
        self.warmup_result = {"ok": True, "prompt_n": 11}

    def start(self):
        self.started += 1
        return self

    def stop(self):
        self.stopped += 1

    def prime_and_fork_from_parent(self, slots, prompt, filename, timeout=1800.0):
        return {"ok": True, "mode": "fork", "cache_hit": True,
                "prime": {"ok": True, "prompt_n": len(prompt) // 4}, "fork": [{"ok": True} for _ in slots]}


class FakeLease:
    def __init__(self, slot, pool):
        self.slot = slot
        self.pool = pool
        self.released = False

    def release(self):
        if not self.released:
            self.released = True
            self.pool.available.append(self.slot)


class FakePool:
    def __init__(self, slots):
        self.available = list(slots)
        self.leases = []

    def acquire(self):
        if not self.available:
            raise RuntimeError("no slots available")
        lease = FakeLease(self.available.pop(0), self)
        self.leases.append(lease)
        return lease


def run_probe_module(filename, run_name="__main__"):
    """Execute a probe script under its real module stem (mutmut-friendly)."""
    import importlib.util
    path = TOOLS / filename
    stem = path.stem
    spec = importlib.util.spec_from_file_location(stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[stem] = mod
    spec.loader.exec_module(mod)
    if run_name == "__main__":
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in tree.body:
            if isinstance(node, ast.If) and "__name__" in ast.dump(node.test):
                code = compile(ast.Module(body=node.body, type_ignores=[]),
                               str(path), "exec")
                old = mod.__dict__.get("__name__")
                mod.__dict__["__name__"] = "__main__"
                try:
                    exec(code, mod.__dict__)
                finally:
                    mod.__dict__["__name__"] = old
                break
    return mod.__dict__


@contextlib.contextmanager
def sandbox_repo_io(tmp_path, monkeypatch):
    """Redirect Path/open reads+writes under buildchain/results/agent into tmp_path."""
    import pathlib

    P = pathlib.Path
    orig = {name: getattr(P, name) for name in (
        "open", "read_text", "write_text", "read_bytes", "write_bytes",
        "exists", "is_file", "is_dir", "stat", "mkdir", "unlink", "glob",
        "iterdir", "touch")}
    orig_open = builtins.open
    bases = []
    for base_root in (ROOT, REAL_ROOT):
        base = os.path.normcase(os.path.abspath(str(base_root)))
        for rel in ("buildchain", "results", "agent"):
            bases.append((os.path.join(base, rel), rel))

    def mapped(p):
        if isinstance(p, int):
            return p
        try:
            raw = os.fspath(p)
        except TypeError:
            return p
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        full = os.path.normcase(os.path.abspath(raw))
        for pref, relroot in bases:
            if full == pref or full.startswith(pref + os.sep):
                rel = os.path.relpath(full, pref)
                return Path(tmp_path) / relroot / rel
        return p

    for name in orig:
        def make(name=name):
            def wrapper(self, *args, **kwargs):
                return orig[name](mapped(self), *args, **kwargs)
            return wrapper
        monkeypatch.setattr(P, name, make())

    def fake_open(file, *args, **kwargs):
        return orig_open(mapped(file), *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    yield tmp_path


# ---------------------------------------------------------------------------
# Compile / AST smoke coverage for every underscore probe script
# ---------------------------------------------------------------------------

def test_probe_script_inventory_covers_all_expected():
    discovered = sorted(p.name for p in TOOLS.glob("_*.py") if p.name != "_mutmut_audit.py")
    assert discovered == sorted(EXPECTED_PROBES)


@pytest.mark.parametrize("script_name", EXPECTED_PROBES)
def test_probe_script_compiles_and_parses(script_name):
    path = TOOLS / script_name
    src = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(src, filename=str(path))
    compile(src, str(path), "exec")
    assert tree.body
    # Every module must define at least one function or top-level logic; all are
    # exercised directly by the behavior tests below.
    assert isinstance(tree, ast.Module)


# ---------------------------------------------------------------------------
# _agents_code_bench.py
# ---------------------------------------------------------------------------

def test_agents_code_bench_build_prefix_modes(monkeypatch):
    mod = importlib.import_module("_agents_code_bench")
    import longscope_task as lt
    import longscope_twoagent as ta

    calls = []

    def fake_load(tid):
        calls.append(("load", tid))
        return {"phases": [{"id": 1, "goal": "do it"}], "spec": ["a", "b"]}

    def fake_build(ws, task, spec, planned, phase=None):
        ph = (task.get("phases") or [None])[0]
        calls.append(("build", str(ws), ph["id"] if ph else None, spec, planned, phase,
                      os.environ.get("HARNESS_SKELETON")))
        return "COMMON"

    monkeypatch.setattr(lt, "load_task", fake_load)
    monkeypatch.setattr(ta, "build_common_context", fake_build)
    monkeypatch.setattr(ta, "EXECUTOR_SYS", "  SYS EXECUTOR  \n")
    patch_clock(monkeypatch, step=0.5)

    monkeypatch.setenv("HARNESS_SKELETON", "old")
    prefix, meta = mod.build_code_prefix("skeleton")
    assert prefix == "SYS EXECUTOR\n\nCOMMON\n\nPHASE 1: do it\n"
    assert meta["context_mode"] == "skeleton"
    assert meta["context_chars"] == len(prefix)
    assert meta["context_build_s"] == 0.0 or meta["context_build_s"] >= 0
    assert calls[0] == ("load", "ls1")
    assert calls[1][-1] == "1"
    assert os.environ["HARNESS_SKELETON"] == "old"

    monkeypatch.delenv("HARNESS_SKELETON", raising=False)
    monkeypatch.setattr(lt, "load_task", lambda tid: {"phases": [], "spec": []})
    prefix2, meta2 = mod.build_code_prefix("legacy")
    assert prefix2 == "SYS EXECUTOR\n\nCOMMON"
    assert meta2["context_mode"] == "legacy"
    assert "HARNESS_SKELETON" not in os.environ
    assert calls[-1][-1] == "0"


def test_agents_code_bench_run_group_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_agents_code_bench")
    import longscope_twoagent as ta

    rt = ProbeRuntime(slot_save_dir=tmp_path / "slots", broker=FakeBroker({"batches": 1}))
    observed_env = {}
    erased = []
    branches = []

    def fake_build(mode):
        return "PREFIX-" + mode, {"context_mode": mode, "context_chars": 5, "context_build_s": 0.1}

    def fake_prime(port, template, branch_slots, prefix, filename, use_fork=True):
        (rt.slot_save_dir / filename).write_text("saved", encoding="utf-8")
        return {"mode": "fork", "prime": {"prompt_n": 100 if not branch_slots else 120},
                "fork": [{"ok": True} for _ in branch_slots]}

    def fake_slot_action(port, slot, action, filename, timeout=60.0):
        erased.append(slot)
        if action == "erase" and slot == 1:
            raise RuntimeError("erase failed")
        return {"ok": True}

    def fake_post(port, prompt, decode, timeout=1800.0, slot=0, draft_n=8):
        branches.append((slot, decode, draft_n, prompt))
        return {"timings": {"prompt_n": 10, "prompt_ms": 5, "predicted_n": 20,
                            "predicted_per_second": 40.0, "draft_n": 4,
                            "draft_n_accepted": 3}}

    monkeypatch.setattr(mod, "build_code_prefix", fake_build)
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "prime_base_for_slots", fake_prime)
    monkeypatch.setattr(ta, "slot_action", fake_slot_action)
    monkeypatch.setattr(ta, "_post", fake_post)
    patch_clock(monkeypatch, step=0.25)

    group = {"label": "g1", "ctx": 32768, "npar": 4, "queue": False,
             "backend_sampling": True, "block_table": True, "live_evict_pages": 7,
             "context_mode": "skeleton", "reps": 1,
             "arms": [{"label": "a1", "agents": 2, "draft_n": 5, "decode": 12}]}
    res = mod.run_group(group)
    assert len(res) == 1
    arm = res[0]
    assert arm["group"] == "g1" and arm["arm"] == "a1"
    assert arm["agents"] == 2 and arm["draft_n"] == 5 and arm["decode"] == 12
    assert arm["prime_prompt_n"] == 120 and arm["warmup_prompt_n"] == 100
    assert arm["predicted_n_sum"] == 40 and arm["draft_accepted_sum"] == 6
    assert arm["fork_mode"] == "fork" and arm["fork_ok"] == [True]
    assert arm["request_queue"] == {"batches": 1}
    assert os.environ["HARNESS_REQUEST_QUEUE"] == "0"
    assert os.environ["HARNESS_BACKEND_SAMPLING"] == "1"
    assert os.environ["HARNESS_BLOCK_TABLE"] == "1"
    assert os.environ["HARNESS_LIVE_EVICT_PAGES"] == "7"
    assert rt.started == 1 and rt.stopped == 1
    assert len(branches) == 2 and all("BRANCH" in b[3] for b in branches)
    assert not any((rt.slot_save_dir / f).exists() for f in ("code_warm_g1.bin",))
    printed = capsys.readouterr().out
    assert '"arm": "a1"' in printed

    # Zero-time / empty-timing branch: aggregates become None.
    rt2 = ProbeRuntime(slot_save_dir=tmp_path / "slots2", broker=None)
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt2))
    monkeypatch.setattr(ta, "_post", lambda *a, **k: {})
    monkeypatch.setattr(ta, "slot_action", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(ta, "prime_base_for_slots", lambda *a, **k: {"prime": {}, "fork": []})
    monkeypatch.setattr(time, "time", lambda: 100.0)
    group2 = {"label": "g2", "reps": 1, "arms": [{"label": "a0", "agents": 1}]}
    arm2 = mod.run_group(group2)[0]
    assert arm2["mean_agent_decode_tok_s"] == 0.0
    assert arm2["aggregate_decode_tok_s"] is None
    assert arm2["aggregate_wall_tok_s"] is None
    assert arm2["request_queue"] is None

    # main writes result under module.ROOT/buildchain/agents_code_bench.
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    cfg = tmp_path / "groups.json"
    cfg.write_text(json.dumps([group]), encoding="utf-8")
    monkeypatch.setattr(mod, "run_group", lambda g: [{"arm": "mock", "config": g}])
    monkeypatch.setattr(sys, "argv", ["_agents_code_bench.py", str(cfg), "custom.json"])
    mod.main()
    out = tmp_path / "buildchain" / "agents_code_bench" / "custom.json"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["groups"][0]["config"] == group
    assert data["groups"][0]["arms"] == [{"arm": "mock", "config": group}]
    assert "WROTE" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["_agents_code_bench.py", str(cfg)])
    mod.main()
    assert (tmp_path / "buildchain" / "agents_code_bench" / "result.json").exists()


# ---------------------------------------------------------------------------
# _agents_code_matrix.py
# ---------------------------------------------------------------------------

def test_agents_code_matrix_helpers(monkeypatch, tmp_path):
    mod = importlib.import_module("_agents_code_matrix")
    import longscope_task as lt
    import longscope_twoagent as ta

    seen = {}

    monkeypatch.setattr(lt, "load_task", lambda tid: {"id": tid, "phases": [{"id": 2, "goal": "g"}], "spec": ["s"]})
    monkeypatch.setattr(ta, "EXECUTOR_SYS", "SYS")

    def fake_build(ws, task, spec, planned, phase=None):
        seen["skel"] = os.environ.get("HARNESS_SKELETON")
        return "CTX"

    monkeypatch.setattr(ta, "build_common_context", fake_build)
    patch_clock(monkeypatch, step=0.1)

    for mode, expected in (("auto", "auto"), ("skeleton", "1"), ("legacy", "0")):
        prefix, meta = mod.build_prefix("ls2", mode)
        assert prefix == "SYS\n\nCTX\n\nPHASE 2: g\n"
        assert meta["task"] == "ls2" and meta["context_mode"] == mode
        assert seen["skel"] == expected
        assert "HARNESS_SKELETON" not in os.environ

    monkeypatch.setattr(lt, "load_task", lambda tid: {"id": tid, "phases": [], "spec": []})
    prefix, meta = mod.build_prefix("ls3", "legacy")
    assert prefix == "SYS\n\nCTX"

    # set_broker disable + enable; erase_slots swallows exceptions.
    broker = FakeBroker()
    rt = ProbeRuntime(broker=broker)
    calls = []
    monkeypatch.setattr(ta, "unregister_request_broker", lambda port: calls.append(("unreg", port)))
    monkeypatch.setattr(ta, "register_request_broker", lambda port, b: calls.append(("reg", port, b)) or b)
    monkeypatch.setattr(ta, "RequestBroker", lambda port, **kw: FakeBroker({"kw": kw}))
    mod.set_broker(rt, False)
    assert broker.closed and rt.request_broker is None
    assert calls == [("unreg", 9991)]
    mod.set_broker(rt, True)
    assert isinstance(rt.request_broker, FakeBroker)
    assert calls[-1][0] == "reg" and calls[-1][1] == 9991

    erased = []

    def fake_action(port, slot, action, filename, timeout=60.0):
        erased.append(slot)
        if slot == 1:
            raise RuntimeError("nope")
        return {"ok": True}

    monkeypatch.setattr(ta, "slot_action", fake_action)
    mod.erase_slots(123, [0, 1, 2])
    assert erased == [0, 1, 2]


def test_agents_code_matrix_run_group_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_agents_code_matrix")
    import longscope_twoagent as ta

    rt = ProbeRuntime(slot_save_dir=tmp_path / "slots")
    broker_events = []
    erased = []
    forks = []
    posts = []

    monkeypatch.setattr(mod, "build_prefix", lambda tid, mode: (f"P-{tid}-{mode}",
                                                               {"task": tid, "context_mode": mode,
                                                                "context_chars": 8, "context_build_s": 0.0}))
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))

    class B:
        def __init__(self, port, max_batch=1, window_ms=8.0):
            self.kw = {"port": port, "max_batch": max_batch, "window_ms": window_ms}
        def close(self):
            broker_events.append("close")
        def summary(self):
            return {}

    monkeypatch.setattr(ta, "RequestBroker", B)
    monkeypatch.setattr(ta, "unregister_request_broker", lambda port: broker_events.append(("unreg", port)))
    monkeypatch.setattr(ta, "register_request_broker", lambda port, b: broker_events.append(("reg", port, b.kw)) or b)
    orig_set_broker = mod.set_broker

    def spy_set_broker(rt_, enabled):
        broker_events.append(("set", enabled))
        orig_set_broker(rt_, enabled)

    monkeypatch.setattr(mod, "set_broker", spy_set_broker)

    def fake_action(port, slot, action, filename, timeout=60.0):
        erased.append(slot)
        if slot == 2:
            raise RuntimeError("erase")
        return {"ok": True}

    monkeypatch.setattr(ta, "slot_action", fake_action)
    monkeypatch.setattr(ta, "slot_fork", lambda port, dst, src, timeout=600.0: (forks.append((dst, src)) or {"ok": dst != 1}))

    def fake_post(port, prompt, n_predict, timeout=1800.0, slot=0, draft_n=8):
        posts.append((slot, n_predict, timeout, draft_n, prompt))
        if slot in (0, 9):
            return {"timings": {"prompt_n": 5, "prompt_ms": 2, "predicted_n": 10,
                                "predicted_per_second": 20.0, "draft_n": 2,
                                "draft_n_accepted": 1}}
        return {}

    monkeypatch.setattr(ta, "_post", fake_post)
    patch_clock(monkeypatch, step=0.5)

    group = {"label": "m1", "profile": "fast", "kv_unified": False, "b": 64,
             "backend_sampling": True, "block_table": True, "live_evict_pages": 3,
             "ctx": 16384, "npar": 4, "context_mode": "auto", "tasks": ["ls1", "ls2"],
             "reps": 1, "arms": [{"label": "a", "agents": 2, "draft_n": 4, "decode": 9, "queue": False}]}
    res = mod.run_group(group)
    assert len(res) == 2
    assert [r["task"] for r in res] == ["ls1", "ls2"]
    arm = res[0]
    assert arm["group"] == "m1" and arm["arm"] == "a" and arm["queue"] is False
    assert arm["block_table"] is True and arm["backend_sampling"] is True
    assert arm["prime_prompt_n"] == 5
    assert arm["fork_ok"] == [True, False]
    assert arm["predicted_n_sum"] == 10 and arm["draft_n_sum"] == 2
    assert os.environ["HARNESS_PROFILE"] == "fast"
    assert os.environ["HARNESS_B"] == "64"
    assert os.environ["HARNESS_KV_UNIFIED"] == "0"
    assert os.environ["HARNESS_PARENT_SLOT"] == "9"
    assert ("set", False) in broker_events
    assert ("set", True) in broker_events or ("set", False) in broker_events
    assert rt.started == 1 and rt.stopped == 1
    assert len(posts) == 6  # 2 tasks * 2 arms branches
    assert 9 in erased

    # b=None pops HARNESS_B; no timings -> None aggregates branch via constant time.
    monkeypatch.setenv("HARNESS_B", "999")
    rt2 = ProbeRuntime(slot_save_dir=tmp_path / "slots2")
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt2))
    monkeypatch.setattr(ta, "_post", lambda *a, **k: {})
    monkeypatch.setattr(time, "time", lambda: 100.0)
    group2 = {"label": "m2", "b": None, "tasks": ["ls1"], "arms": [{"label": "a", "agents": 1}]}
    arm2 = mod.run_group(group2)[0]
    assert "HARNESS_B" not in os.environ
    assert arm2["aggregate_decode_tok_s"] is None
    assert arm2["aggregate_wall_tok_s"] is None

    # main
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    cfg = tmp_path / "groups.json"
    cfg.write_text(json.dumps([group]), encoding="utf-8")
    monkeypatch.setattr(mod, "run_group", lambda g: [{"arm": "x"}])
    monkeypatch.setattr(sys, "argv", ["_agents_code_matrix.py", str(cfg), "out.json"])
    mod.main()
    out = tmp_path / "buildchain" / "agents_code_matrix" / "out.json"
    assert json.loads(out.read_text(encoding="utf-8"))["groups"][0]["arms"] == [{"arm": "x"}]
    assert "WROTE" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["_agents_code_matrix.py", str(cfg)])
    mod.main()
    assert (tmp_path / "buildchain" / "agents_code_matrix" / "result.json").exists()


# ---------------------------------------------------------------------------
# _agents_config_probe.py
# ---------------------------------------------------------------------------

def test_agents_config_probe_run_arm_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_agents_config_probe")
    import longscope_twoagent as ta
    import radix_prefix_bench as rpb

    created_files = []
    prime_ports = []
    seen_workers = []
    import concurrent.futures as _cf
    _real_tpe = _cf.ThreadPoolExecutor

    def _fake_tpe(max_workers=None, *a, **k):
        seen_workers.append(max_workers)
        return _real_tpe(max_workers=max_workers, *a, **k)

    monkeypatch.setattr(mod, "ThreadPoolExecutor", _fake_tpe)
    rt = ProbeRuntime(npar=3, slot_save_dir=tmp_path / "slots", broker=FakeBroker({"b": 2}))
    posts = []

    def fake_prime(port, template, branch_slots, prefix, filename, use_fork=True):
        prime_ports.append(port)
        (rt.slot_save_dir / filename).write_text("x", encoding="utf-8")
        created_files.append(filename)
        return {"mode": "fork", "prime": {"prompt_n": 77}, "fork": [{"ok": True} for _ in branch_slots]}

    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "prime_base_for_slots", fake_prime)

    def fake_action(port, slot, action, filename, timeout=60.0):
        if slot == 1:
            raise RuntimeError("ignored")
        return {"ok": True}

    monkeypatch.setattr(ta, "slot_action", fake_action)

    def fake_post(port, prompt, n_predict, timeout=1800.0, slot=0, draft_n=8):
        posts.append((slot, n_predict, draft_n, prompt))
        return {"timings": {"prompt_n": 3, "predicted_n": 12,
                            "predicted_per_second": 30.0, "draft_n": 3,
                            "draft_n_accepted": 2}}

    monkeypatch.setattr(ta, "_post", fake_post)
    monkeypatch.setattr(rpb, "make_prefix", lambda tokens, salt: f"{salt}:{tokens}")
    patch_clock(monkeypatch, step=0.5)

    cfg = {"label": "cfgA", "prefix_tokens": 500, "decode": 32, "agents": 3,
           "draft_n": 4, "backend_sampling": True, "queue": False,
           "ctx": 8192, "npar": 5}
    out = mod.run_arm(cfg, 2)
    assert out["label"] == "cfgA" and out["npar"] == 3
    assert out["prompt_n"] == 77
    assert out["predicted_n_sum"] == 36
    assert out["draft_n_sum"] == 9 and out["draft_accepted_sum"] == 6
    assert out["request_queue"] == {"b": 2}
    assert out["fork_ok"] == [True, True]
    assert out["fork_mode"] == "fork"
    assert os.environ["HARNESS_CTX"] == "8192"
    assert os.environ["HARNESS_NP"] == "5"
    assert os.environ["HARNESS_REQUEST_QUEUE"] == "0"
    assert os.environ["HARNESS_BACKEND_SAMPLING"] == "1"
    assert os.environ["HARNESS_DRAFT_N"] == "4"
    assert len(posts) == 3 and all("shared cached prefixes" in p[3] for p in posts)
    assert any(c.startswith("cfg_2_") for c in created_files)
    assert prime_ports and all(p == rt.port for p in prime_ports)
    assert seen_workers and seen_workers[0] == 3
    assert not any((rt.slot_save_dir / c).exists() for c in created_files)
    assert capsys.readouterr().out.count("ARM") == 1

    # Defaults + broker None + zero gen wall.
    rt2 = ProbeRuntime(npar=2, slot_save_dir=tmp_path / "slots2", broker=None)
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt2))
    monkeypatch.setattr(ta, "_post", lambda *a, **k: {})
    monkeypatch.setattr(time, "time", lambda: 50.0)
    out2 = mod.run_arm({}, 0)
    assert out2["label"] == "arm0" and out2["request_queue"] is None
    assert out2["predicted_n_sum"] == 0
    assert out2["aggregate_decode_tok_s"] is None
    assert out2["aggregate_wall_tok_s"] is None
    assert os.environ["HARNESS_CTX"] == "262144"
    assert os.environ["HARNESS_NP"] == "10"
    assert os.environ["HARNESS_REQUEST_QUEUE"] == "1"
    assert os.environ["HARNESS_DRAFT_N"] == "8"

    monkeypatch.setattr(mod, "ROOT", tmp_path)
    cfg_path = tmp_path / "cfgs.json"
    cfg_path.write_text(json.dumps([cfg, {}]), encoding="utf-8")
    monkeypatch.setattr(mod, "run_arm", lambda c, i: {"label": c.get("label", f"arm{i}"), "cfg": c})
    monkeypatch.setattr(sys, "argv", ["_agents_config_probe.py", str(cfg_path), "out.json"])
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "agents_config_probe" / "out.json").read_text(encoding="utf-8"))
    assert [a["label"] for a in data["arms"]] == ["cfgA", "arm1"]
    assert "WROTE" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["_agents_config_probe.py", str(cfg_path)])
    mod.main()
    assert (tmp_path / "buildchain" / "agents_config_probe" / "result.json").exists()


# ---------------------------------------------------------------------------
# _agents_opt_probe.py
# ---------------------------------------------------------------------------

def test_agents_opt_probe_branch_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_agents_opt_probe")
    import longscope_twoagent as ta

    patch_clock(monkeypatch, step=0.5)
    seen = []

    def fake_post(port, prompt, decode, timeout=1800.0, slot=0, draft_n=8):
        seen.append((port, prompt, decode, timeout, slot, draft_n))
        return {"timings": {"prompt_n": 11, "prompt_ms": 4, "predicted_n": 22,
                            "predicted_per_second": 44.0, "draft_n": 6,
                            "draft_n_accepted": 5}}

    monkeypatch.setattr(ta, "_post", fake_post)
    row = mod.branch(8011, 2, "PRE", "SUFFIX", 64, 7)
    assert row["slot"] == 2 and row["prompt_n"] == 11 and row["predicted_n"] == 22
    assert row["draft_n"] == 6 and row["draft_n_accepted"] == 5
    assert seen[0][1] == "PRE\n\nBRANCH:\nSUFFIX\n\nReply with ONE short sentence. {"
    assert seen[0][2] == 64 and seen[0][5] == 7

    monkeypatch.setattr(ta, "_post", lambda *a, **k: {})
    row2 = mod.branch(8011, 0, "P", "S", 1, 1)
    assert row2["prompt_n"] is None and row2["predicted_n"] is None

    rt = ProbeRuntime(npar=4, slot_save_dir=tmp_path / "slots", broker=FakeBroker())
    posts = []

    def fake_prime(port, template, branch_slots, prefix, filename, use_fork=True):
        (rt.slot_save_dir / filename).write_text("x", encoding="utf-8")
        return {"mode": "fork", "prime": {"prompt_n": 200},
                "fork": [{"ok": True} for _ in branch_slots]}

    def fake_action(port, slot, action, filename, timeout=60.0):
        if slot == 1:
            raise RuntimeError("ignored")
        return {"ok": True}

    def fake_post2(port, prompt, decode, timeout=1800.0, slot=0, draft_n=8):
        posts.append((slot, decode, draft_n))
        return {"timings": {"prompt_n": 5, "predicted_n": 10,
                            "predicted_per_second": 20.0, "draft_n": 2,
                            "draft_n_accepted": 1}}

    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "prime_base_for_slots", fake_prime)
    monkeypatch.setattr(ta, "slot_action", fake_action)
    monkeypatch.setattr(ta, "_post", fake_post2)
    monkeypatch.setattr(mod, "make_prefix", lambda tokens, salt: f"{salt}|{tokens}")
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    monkeypatch.setattr(sys, "argv", ["_agents_opt_probe.py", "500", "32", "2,3", "4,4", "out.json", "1"])
    mod.main()
    out = tmp_path / "buildchain" / "agents_opt_probe" / "out.json"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["decode"] == 32 and data["npar"] == 4
    assert data["ks"] == [2, 3] and data["drafts"] == [4, 4] and data["reps"] == 1
    assert len(data["arms"]) == 4
    assert data["warmup_prime_prompt_n"] == 200
    assert data["prefix_chars"] == len("agents-opt-same-context|500")
    assert any(a["predicted_n_sum"] == 20 and a["draft_accepted_sum"] == 2 for a in data["arms"])
    assert os.environ["HARNESS_CTX"] == "262144"
    assert rt.started == 1 and rt.stopped == 1
    assert "WROTE" in capsys.readouterr().out

    # Defaults branch + empty timings.
    rt2 = ProbeRuntime(npar=2, slot_save_dir=tmp_path / "slots2")
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt2))
    monkeypatch.setattr(ta, "_post", lambda *a, **k: {})
    monkeypatch.setattr(time, "time", lambda: 100.0)
    monkeypatch.setattr(sys, "argv", ["_agents_opt_probe.py"])
    mod.main()
    default_out = tmp_path / "buildchain" / "agents_opt_probe" / "result.json"
    d2 = json.loads(default_out.read_text(encoding="utf-8"))
    assert d2["ks"] == [4, 5, 6, 7, 8, 10] and d2["drafts"] == [8] and d2["reps"] == 1
    assert d2["arms"][0]["aggregate_decode_tok_s"] is None
    assert d2["arms"][0]["aggregate_wall_tok_s"] is None


# ---------------------------------------------------------------------------
# _archive_page_probe.py
# ---------------------------------------------------------------------------

def test_archive_page_probe_helpers_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_archive_page_probe")
    import _parked_context_probe as P

    monkeypatch.setattr(P, "req", lambda *a, **k: (200, 0.0, {"context_pool": {"archive_bytes": 8}}))
    assert mod.pool_summary() == {"archive_bytes": 8}
    monkeypatch.setattr(P, "req", lambda *a, **k: (200, 0.0, {"contexts": [
        {"context_id": "a", "archived": True},
        {"context_id": "b", "parked": True},
        {"context_id": "c", "spilled": True},
        {"context_id": "d"},
    ]}))
    assert mod.state_counts() == {"attached": 1, "parked": 1, "archived": 1, "spilled": 1}

    events = []
    monkeypatch.setattr(P, "clean_slot_cache", lambda: events.append("clean"))
    monkeypatch.setattr(P, "start_server", lambda env_extra=None, spec=True: (events.append(("start", env_extra)) or FakeProc(), io.StringIO()))
    monkeypatch.setattr(P, "stop_server", lambda proc, log: events.append("stop"))
    slot_cache = tmp_path / "slot_cache"
    slot_cache.mkdir()
    (slot_cache / "ctx_a.bin").write_text("aa", encoding="utf-8")
    (slot_cache / "other.bin").write_text("x", encoding="utf-8")
    monkeypatch.setattr(P, "SLOT_CACHE", slot_cache)

    def fake_req(method, path, body=None, timeout=900):
        if path == "/contexts" and method == "GET":
            return 200, 0.1, {"contexts": [{"archived": True}], "context_pool": {"archive_bytes": 4}}
        if path == "/contexts":
            assert body["action"] == "create"
            return 200, 0.25, {"prompt_n": 10, "error": None if body["context_id"] != "c5" else "bad"}
        return 200, 0.5, {"timings": {"prompt_n": 12, "cache_n": 2}, "content": " hi ", "error": None}

    monkeypatch.setattr(P, "req", fake_req)
    out = mod.run_arm("arm0", {"X": "1"})
    assert out["label"] == "arm0" and out["env"] == {"X": "1"}
    assert len(out["creates"]) == 12
    assert out["creates"][5]["error"] == "bad"
    assert len(out["completions"]) == 4
    assert out["completions"][0]["content"] == "hi"
    assert out["spill_files"] == ["ctx_a.bin"]
    assert out["states_after_create"]["archived"] == 1
    assert out["pool_after_comp"] == {"archive_bytes": 4}
    assert events == ["clean", ("start", {"X": "1"}), "stop"]

    def make_arm(label, env):
        return {
            "label": label, "env": env,
            "states_after_create": {"attached": 1}, "states_after_comp": {"parked": 1},
            "creates": [{"wall_s": 0.2}, {"wall_s": 0.3}],
            "completions": [{"wall_s": 0.5, "prompt_n": 4, "cache_n": 1}],
            "spill_files": ["ctx_a.bin"],
            "pool_after_comp": {"archive_bytes": 9, "archive_unique_bytes": 8,
                                "archive_saved_bytes": 1, "archive_page_size": 4096,
                                "archived": 1},
        }

    arms = {"archive_k0": ("archive_k0", {"LLAMA_CTX_HOST_ARCHIVE": "1"}),
            "archive_k1": ("archive_k1", {"LLAMA_CTX_SEQ_MAX": "9", "LLAMA_CTX_HOST_ARCHIVE": "1"})}
    monkeypatch.setattr(mod, "run_arm", lambda label, env: make_arm(label, env))
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    prev_dir = tmp_path / "buildchain"
    prev_dir.mkdir(parents=True, exist_ok=True)
    (prev_dir / "host_archive_probe.json").write_text(json.dumps({
        "summary": {"archive_k0": {"completion_wall_total_s": 1.2,
                                   "pool_after_comp": {"archive_bytes": 3}}}
    }), encoding="utf-8")
    mod.main()
    data = json.loads((prev_dir / "archive_page_probe.json").read_text(encoding="utf-8"))
    assert set(data["arms"]) == {"archive_k0", "archive_k1"}
    s0 = data["summary"]["archive_k0"]
    assert s0["create_wall_s"] == 0.5 and s0["completion_wall_total_s"] == 0.5
    assert s0["prev_4b2a_completion_wall_total_s"] == 1.2
    assert s0["prev_4b2a_archive_bytes_logical"] == 3
    assert data["summary"]["archive_k1"]["prev_4b2a_completion_wall_total_s"] is None
    assert "SUMMARY" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _bench_report.py
# ---------------------------------------------------------------------------

def test_bench_report_load_and_helpers(tmp_path):
    mod = importlib.import_module("_bench_report")
    p = tmp_path / "x.json"
    p.write_text('{"a": 1}', encoding="utf-8")
    assert mod.load_json(p) == {"a": 1}
    assert mod.f(None) == 0.0 and mod.f("") == 0.0 and mod.f("2.5") == 2.5


def test_bench_report_report_formats(tmp_path, capsys):
    mod = importlib.import_module("_bench_report")
    out_ok = tmp_path / "attempt.json"
    out_ok.write_text(json.dumps({
        "attempt": 1, "outcome": "ok", "ok": True, "elapsed_s": 9.5,
        "timings": {"attempt_wall_s": 9.0, "setup_s": 1.0, "agent_run_s": 2.0,
                    "final_gates_s": 3.0, "final_oracle_eval_s": 1.0,
                    "final_corpus_replay_s": 0.5, "final_repair_model_s": 0.5,
                    "final_gates_after_repair_s": 1.0},
        "two_agent": {"timings": {
            "run_wall_s": 8.0,
            "totals": {"design": 1.0, "planning": 0.5, "context_build": 1.0,
                       "survey": 0.5, "planner": 0.5, "act": 2.0,
                       "act_retry": 0.5, "apply": 0.5, "tests_block": 1.0,
                       "oracle_corpus": 0.5, "mutation": 0.5, "repair": 0.5},
            "subtotals": {"agent_tests": 1.0, "gate_pytest": 2.0,
                          "oracle_eval": 0.5, "corpus_replay": 0.5,
                          "mutation_check": 0.2, "mutation_strengthen": 0.1,
                          "mutation_strengthen_apply": 0.1},
            "phases": [{"phase": 1, "elapsed_s": 4.0, "context_build_s": 0.5,
                        "survey_s": 0.2, "planner_s": 0.3, "act_s": 2.0,
                        "act_retry_s": 0.1, "apply_s": 0.1, "tests_wall_s": 0.5,
                        "gate_pytest_s": 0.2, "agent_tests_s": 0.3,
                        "oracle_corpus_s": 0.1, "mutation_s": 0.1,
                        "mutation_check_s": 0.05, "mutation_strengthen_s": 0.05,
                        "repair_s": 0.1}],
        }},
    }), encoding="utf-8")
    out_wall = tmp_path / "attempt2.json"
    out_wall.write_text(json.dumps({
        "attempt": 2, "outcome": "fail", "ok": False,
        "timings": {"attempt_wall_s": 4.0},
        "two_agent": {},
    }), encoding="utf-8")
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps({
        "task": "ls3", "attempts": 3, "parallel": 2, "runtime_np": 10,
        "elapsed_s": 20.0, "aggregate": {"avg": 1},
        "results": [
            {"out": str(out_ok)},
            {"out": str(out_wall)},
            {"out": ""},
            {"out": str(tmp_path / "missing.json")},
        ],
    }), encoding="utf-8")
    mod.report(batch)
    text = capsys.readouterr().out
    assert "BATCH ls3 attempts 3 parallel 2 runtime_np 10" in text
    assert "=== ATTEMPT 1 outcome ok ok True elapsed_s 9.5" in text
    assert "phase 1 elapsed 4.0" in text
    assert "missing result" in text
    assert "attempts=2 sum_attempt_wall=13.5s" in text
    assert "outcomes: {'ok': 1, 'fail': 1} ok: 1" in text

    # Empty result set / zero wall branch.
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"task": "t", "results": []}), encoding="utf-8")
    mod.report(empty)
    text2 = capsys.readouterr().out
    assert "attempts=0 sum_attempt_wall=0.0s" in text2
    assert "=== MACRO BREAKDOWN" not in text2


def test_bench_report_cli(tmp_path, monkeypatch, capsys):
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps({"task": "cli", "results": []}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(TOOLS / "_bench_report.py"), str(batch)])
    import runpy
    run_probe_module("_bench_report.py", "__main__")
    assert "BATCH cli" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _block_table_planner_probe.py
# ---------------------------------------------------------------------------

def test_block_table_planner_req_and_start_stop(monkeypatch, tmp_path):
    mod = importlib.import_module("_block_table_planner_probe")
    patch_clock(monkeypatch, step=0.5)
    monkeypatch.setattr(mod, "LOG", tmp_path / "planner.log")
    monkeypatch.setattr(mod, "EXE", tmp_path / "llama-server.exe")

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: json_resp({"saved": 1}))
    status, wall, data = mod.req("POST", "/completion", {"prompt": "x"})
    assert status == 200 and data == {"saved": 1} and wall > 0

    def bad_open(req, timeout=None):
        raise http_error(400, b'{"error":"bad"}')

    monkeypatch.setattr(urllib.request, "urlopen", bad_open)
    status, wall, data = mod.req("POST", "/completion", {"prompt": "x"})
    assert status == 0 and data["error"].startswith("HTTP Error 400")

    # start(): health check succeeds on second try, subprocess env cleaned.
    procs = []

    def fake_popen(cmd, **kw):
        p = FakeProc(poll_values=[None])
        procs.append((cmd, kw, p))
        return p

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    attempts = {"n": 0}

    def health(req, timeout=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OSError("not yet")
        return FakeResp(200, b"ok")

    monkeypatch.setattr(urllib.request, "urlopen", health)
    monkeypatch.setenv("LLAMA_KV_BLOCK_TABLE_DEBUG", "1")
    proc, log, load_s = mod.start("1")
    cmd, kw, _ = procs[-1]
    assert proc.poll_values == [None]
    file_text = (tmp_path / "planner.log").read_text(encoding="utf-8")
    assert "planner block table=1" in file_text
    assert "--ple" in cmd and "-fa" in cmd and "--kv-unified" in cmd
    assert kw["env"]["LLAMA_KV_BLOCK_TABLE"] == "1"
    assert "LLAMA_KV_BLOCK_TABLE_DEBUG" not in kw["env"]
    assert load_s is not None
    mod.stop(proc, log)
    assert proc.terminated == 1

    # start(): process exits early.
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: FakeProc(poll_values=[1]))
    proc, log, load_s = mod.start("0")
    assert proc.poll() == 1 and load_s is None
    log.close()

    # start(): timeout while health keeps failing.
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: FakeProc(poll_values=[None]))
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(OSError("no")))
    patch_clock(monkeypatch, step=100.0)
    proc, log, load_s = mod.start("0")
    assert load_s is None
    log.close()

    # stop(): wait raises -> kill; close raises -> swallowed.
    class BadLog:
        def close(self):
            raise OSError("close")

    p = FakeProc(wait_results=[RuntimeError("wait")])
    mod.stop(p, BadLog())
    assert p.terminated == 1 and p.killed == 1


def test_block_table_planner_arm_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_block_table_planner_probe")
    patch_clock(monkeypatch, step=0.2)
    stopped = []
    monkeypatch.setattr(mod, "start", lambda bt: (FakeProc(), io.StringIO(), 1.5))
    monkeypatch.setattr(mod, "stop", lambda p, l: stopped.append("stop"))
    responses = [
        (200, 0.1, {"choices": [{"message": {"content": " 4 ", "reasoning_content": "hi"}}],
                    "timings": {"prompt_n": 10, "predicted_n": 1}}),
        (200, 0.2, {"choices": [{"message": {"content": "4\n", "reasoning": "think"}}],
                    "timings": {}}),
        (0, 0.3, {"error": "boom"}),
    ]
    monkeypatch.setattr(mod, "req", lambda *a, **k: responses.pop(0))
    out = mod.arm("1")
    assert out["bt"] == "1" and out["load_s"] == 1.5
    assert [c["i"] for c in out["completions"]] == [0, 1, 2]
    assert out["completions"][0]["content"] == "4"
    assert out["completions"][0]["reasoning"] == "hi"
    assert out["completions"][1]["reasoning"] == "think"
    assert out["completions"][2]["error"] == "boom"
    assert stopped == ["stop"]

    # arm() exception still calls stop()
    responses[:] = []
    monkeypatch.setattr(mod, "req", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fail")))
    with pytest.raises(RuntimeError):
        mod.arm("0")
    assert len(stopped) == 2

    monkeypatch.setattr(mod, "ROOT", tmp_path)
    log_path = tmp_path / "planner_main.log"
    log_path.write_text("old", encoding="utf-8")
    monkeypatch.setattr(mod, "LOG", log_path)
    monkeypatch.setattr(mod, "arm", lambda bt: {"bt": bt, "completions": [
        {"content": "4"}, {"content": "same"}, {"content": "a"}]})
    mod.main()
    assert not log_path.exists()
    data = json.loads((tmp_path / "buildchain" / "block_table_qwen4_probe.json").read_text(encoding="utf-8"))
    assert data["match"] == [True, True, True]
    assert len(data["arms"]) == 2
    assert "SUMMARY" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _block_table_probe.py
# ---------------------------------------------------------------------------

def test_block_table_probe_sanity_arm_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_block_table_probe")
    import _parked_context_probe as P

    monkeypatch.setattr(P, "start_server", lambda env, spec=True: (FakeProc(), io.StringIO()))
    stops = []
    monkeypatch.setattr(P, "stop_server", lambda p, l: stops.append("stop"))
    slot_cache = tmp_path / "slot_cache"
    slot_cache.mkdir()
    (slot_cache / "ctx_1.bin").write_text("x", encoding="utf-8")
    monkeypatch.setattr(P, "SLOT_CACHE", slot_cache)
    monkeypatch.setattr(P, "clean_slot_cache", lambda: None)

    def fake_req(method, path, body=None, timeout=900):
        if path == "/contexts" and method == "GET":
            return 200, 0.0, {"context_pool": {"n": 3}}
        if path == "/contexts":
            return 200, 0.1, {"prompt_n": 5, "n_tokens": 5, "shared_tokens": 2, "error": None}
        return 200, 0.2, {"timings": {"prompt_n": 3, "cache_n": 1}, "content": " 4 ", "error": None}

    monkeypatch.setattr(P, "req", fake_req)
    s = mod.sanity()
    assert s["create"]["status"] == 200 and s["completion"]["content"] == "4"
    assert s["completion"]["cache_n"] == 1
    arm = mod.run_arm("a", {"LLAMA_KV_BLOCK_TABLE": "1"})
    assert len(arm["creates"]) == 12 and len(arm["completions"]) == 4
    assert arm["creates"][0]["shared_tokens"] == 2
    assert arm["pool_after_create"] == {"n": 3}
    assert arm["spill_files"] == ["ctx_1.bin"]
    assert len(stops) == 2

    calls = []

    def fake_run_arm(label, env):
        calls.append((label, env))
        return {"label": label, "env": env}

    monkeypatch.setattr(mod, "run_arm", fake_run_arm)
    monkeypatch.setattr(mod, "sanity", lambda: {"ok": True})
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["_block_table_probe.py"])
    mod.main()
    out = tmp_path / "buildchain" / "block_table_probe.json"
    assert json.loads(out.read_text(encoding="utf-8"))["bt_sanity"] == {"ok": True}
    assert [c[0] for c in calls] == ["bt_rows", "bt_archive", "no_bt_rows"]
    assert "LLAMA_CTX_PARTIAL_COW" not in calls[0][1]

    calls.clear()
    monkeypatch.setattr(sys, "argv", ["_block_table_probe.py", "1"])
    mod.main()
    assert calls[0][1]["LLAMA_CTX_PARTIAL_COW"] == "1"
    out2 = tmp_path / "buildchain" / "block_table_probe_pcow1.json"
    assert json.loads(out2.read_text(encoding="utf-8"))["partial_cow"] == "1"
    assert "WROTE" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Small block-table / parking probes using _parked_context_probe
# ---------------------------------------------------------------------------

def test_bt_confident_run_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_bt_confident")
    import _parked_context_probe as P

    calls = []

    def fake_start(env, spec=True):
        calls.append(("start", env, spec))
        return FakeProc(), io.StringIO()

    def fake_req(method, path, body=None, timeout=900):
        calls.append(("req", method, path, body))
        if path == "/contexts" and method == "GET":
            return 200, 0.0, {"contexts": [{"context_id": "c0", "parked": True}, {"context_id": "f1"}]}
        if path == "/contexts":
            return 200, 0.1, {"prompt_n": 10, "n_tokens": 10, "error": "bad" if body.get("context_id") == "c0" else None}
        return 200, 0.2, {"timings": {"prompt_n": 2, "cache_n": 1}, "content": " 4 ", "error": None}

    monkeypatch.setattr(P, "start_server", fake_start)
    monkeypatch.setattr(P, "stop_server", lambda p, l: calls.append(("stop",)))
    monkeypatch.setattr(P, "req", fake_req)

    out = mod.run("long", {"LLAMA_KV_BLOCK_TABLE": "1"}, True)
    assert out["create0"]["prompt_n"] == 10 and out["completion"]["content"] == "4"
    assert calls[0] == ("start", {"LLAMA_KV_BLOCK_TABLE": "1"}, False)
    create_bodies = [c[3] for c in calls if c[0] == "req" and c[2] == "/contexts" and c[1] == "POST"]
    assert create_bodies[0]["prompt"].startswith(P.PREFIX)

    out_short = mod.run("short", {}, False)
    create_bodies = [c[3] for c in calls if c[0] == "req" and c[2] == "/contexts" and c[1] == "POST"]
    assert create_bodies[-1]["prompt"] == mod.Q.strip()
    assert out_short["create0"]["error"] == "bad"

    out_tiny = mod.run("tiny", {"LLAMA_CTX_HOST_ARCHIVE": "1"}, False, archive_tiny=True)
    assert out_tiny["c0_state"]["context_id"] == "c0"
    create_bodies = [c[3] for c in calls if c[0] == "req" and c[2] == "/contexts" and c[1] == "POST"]
    assert len(create_bodies) == 11  # c0 + c0 + (c0 + f1..f8)
    assert any(b["context_id"] == "f8" for b in create_bodies)

    monkeypatch.setattr(mod, "run", lambda label, env, long_prompt, archive_tiny=False: {
        "label": label, "completion": {"content": f"ans-{label}", "prompt_n": 3, "cache_n": 1}})
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "bt_confident.json").read_text(encoding="utf-8"))
    assert data["bt1_archive_tiny"]["completion"]["content"] == "ans-bt1_archive_tiny"
    assert "SUMMARY" in capsys.readouterr().out


def test_bt_cow_fork_probe_events_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_bt_cow_fork_probe")
    import _parked_context_probe as P

    log = tmp_path / "cow.log"
    monkeypatch.setattr(P, "LOG", log)
    assert mod.events() == {}
    log.write_text("bt_alloc_phys: alloc\nbt_free_lp: free\nbt_cow_break: cow\n"
                   "bt_share_page: share\ncow fork lp_src 1\nother\n", encoding="utf-8")
    ev = mod.events()
    assert ev == {"alloc": 1, "free": 1, "cow": 1, "share": 1, "cow_fork": 1}
    assert mod.events(off=len("bt_alloc_phys: alloc\n"))["alloc"] == 0

    def run_main(c2_status):
        log.unlink(missing_ok=True)
        responses = [
            (200, 0.1, {"n_tokens": 5, "prompt_n": 5, "error": None}),
            (200, 0.2, {"timings": {"prompt_n": 1, "cache_n": 1}, "content": " 4 "}),
            (200, 0.1, {"ok": True}),
            (200, 0.2, {"timings": {"prompt_n": 0, "cache_n": 1}, "content": "4"}),
        ]
        if c2_status == 200:
            responses += [(200, 0.1, {"ok": True}), (200, 0.1, {"deleted": True})]
        else:
            responses += [(409, 0.1, {"error": "conflict"})]
        responses += [
            (200, 0.1, {"deleted": True}),
            (200, 0.2, {"timings": {"prompt_n": 2, "cache_n": 0}, "content": "maybe"}),
            (200, 0.1, {"deleted": True}),
        ]

        def fake_req(method, path, body=None, timeout=900):
            status, wall, d = responses.pop(0)
            label = body.get("action") if isinstance(body, dict) else None
            if label == "create" and body.get("context_id") == "c0":
                log.write_text("bt_alloc_phys: alloc\nbt_share_page: share\n", encoding="utf-8")
            elif label == "complete" or path == "/completion":
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write("bt_cow_break: cow\n")
            elif label == "fork":
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write("cow fork lp_src 0\n")
            elif label == "delete":
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write("bt_free_lp: free\n")
            return status, wall, d

        monkeypatch.setattr(P, "clean_slot_cache", lambda: None)
        monkeypatch.setattr(P, "start_server", lambda env, spec=True: (FakeProc(), io.StringIO()))
        monkeypatch.setattr(P, "stop_server", lambda p, l: None)
        monkeypatch.setattr(P, "req", fake_req)
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        mod.main()
        return json.loads((tmp_path / "buildchain" / "bt_cow_fork_probe.json").read_text(encoding="utf-8"))

    data = run_main(200)
    assert data["match_c0_c1"] is True
    assert data["delete_c2"]["status"] == 200
    assert data["events_after_delete_c0"]["free"] >= 2
    assert data["events_after_create"]["alloc"] == 1
    assert "SUMMARY" in capsys.readouterr().out

    data2 = run_main(409)
    assert "delete_c2" not in data2
    assert data2["fork_c2_partial"]["status"] == 409


def test_bt_live_evict_confident_and_probe(monkeypatch, tmp_path, capsys):
    modc = importlib.import_module("_bt_live_evict_confident")
    modp = importlib.import_module("_bt_live_evict_probe")
    import _parked_context_probe as P

    log = tmp_path / "live.log"
    monkeypatch.setattr(P, "LOG", log)
    assert modc.events() == {}
    assert modp.events(0) == {}
    log.write_text("bt_evict_virtual: evict\nbt_restore_virtual: restore\n"
                   "bt_cow_break: cow\nbt_alloc_phys: alloc\nbt_free_lp: free\n"
                   "row_of on evicted\nfailed to restore\nbt_share_page: share\n"
                   "cow fork lp_src 1\n", encoding="utf-8")
    ec = modc.events()
    assert ec == {"evict": 1, "restore": 1, "cow": 1, "alloc": 1, "free": 1,
                  "row_evicted": 1, "restore_fail": 1}
    assert modc.events(offset=10)["evict"] == 0
    ep = modp.events(0)
    assert ep == {"alloc": 1, "free": 1, "cow": 1, "share": 1,
                  "cow_fork": 1, "evict": 1, "restore": 1}

    slot_cache = tmp_path / "slot_cache"
    slot_cache.mkdir()
    (slot_cache / "ctx_b.bin").write_text("x", encoding="utf-8")
    monkeypatch.setattr(P, "SLOT_CACHE", slot_cache)
    monkeypatch.setattr(P, "clean_slot_cache", lambda: None)
    starts = []

    def fake_start(env, spec=True):
        starts.append(env)
        return FakeProc(), io.StringIO()

    prefix_responses = []

    def fake_req(method, path, body=None, timeout=900):
        if path == "/contexts" and method == "GET":
            return 200, 0.0, {"context_pool": {"pages": 2}}
        if path == "/contexts":
            return 200, 0.1, {"n_tokens": 5, "prompt_n": 5, "shared_tokens": 1, "error": None}
        return 200, 0.2, {"timings": {"prompt_n": 2, "cache_n": 1}, "content": " 4 ", "error": None}

    monkeypatch.setattr(P, "start_server", fake_start)
    monkeypatch.setattr(P, "stop_server", lambda p, l: None)
    monkeypatch.setattr(P, "req", fake_req)

    out = modc.run_arm("evict_off", None)
    assert "LLAMA_KV_LIVE_EVICT_PAGES" not in out["env"]
    assert len(out["creates"]) == 8 and len(out["completions"]) == 4
    out20 = modc.run_arm("evict_on20", 20)
    assert out20["env"]["LLAMA_KV_LIVE_EVICT_PAGES"] == "20"
    assert out20["completions"][0]["content"] == "4"

    monkeypatch.setattr(modc, "run_arm", lambda label, cap: {
        "label": label, "env": {}, "creates": [], "completions": [
            {"status": 200, "prompt_n": 1, "cache_n": 1,
             "content": "4" if label == "evict_off" else "4 answer"}]})
    monkeypatch.setattr(modc, "ROOT", tmp_path)
    modc.main()
    dc = json.loads((tmp_path / "buildchain" / "bt_live_evict_confident.json").read_text(encoding="utf-8"))
    assert dc["match"]["content"] == [False]
    assert dc["match"]["answer4"] == [True]
    assert "MATCH" in capsys.readouterr().out

    arm = modp.run_arm("evict_off", {"EXTRA": "y"}, None)
    assert arm["env"] == {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_KV_BLOCK_TABLE_DEBUG": "1", "EXTRA": "y"}
    assert len(arm["creates"]) == 12 and arm["pool"] == {"pages": 2}
    assert arm["spill_files"] == ["ctx_b.bin"]
    assert modp.run_arm("evict_on64", {}, 64)["env"]["LLAMA_KV_LIVE_EVICT_PAGES"] == "64"
    assert len(starts) >= 2

    monkeypatch.setattr(modp, "run_arm", lambda label, env, cap: {
        "label": label, "env": env, "completions": [
            {"status": 200, "prompt_n": 1, "cache_n": 2, "content": "same"}]})
    monkeypatch.setattr(modp, "ROOT", tmp_path)
    modp.main()
    dp = json.loads((tmp_path / "buildchain" / "bt_live_evict_probe.json").read_text(encoding="utf-8"))
    assert dp["match"] == {"status": [True], "prompt_n": [True],
                           "cache_n": [True], "content": [True]}
    assert "WROTE" in capsys.readouterr().out


def test_bt_mini_and_pool_and_sanity(monkeypatch, tmp_path, capsys):
    modm = importlib.import_module("_bt_mini_probe")
    modp = importlib.import_module("_bt_pool_probe")
    import _parked_context_probe as P

    log = tmp_path / "mini.log"
    monkeypatch.setattr(P, "LOG", log)
    monkeypatch.setattr(P, "clean_slot_cache", lambda: None)
    starts = []
    monkeypatch.setattr(P, "start_server",
                        lambda env, spec=True: (starts.append((env, spec)) or FakeProc(), io.StringIO()))
    monkeypatch.setattr(P, "stop_server", lambda p, l: None)

    def fake_req(method, path, body=None, timeout=900):
        if path == "/contexts":
            return 200, 0.1, {"prompt_n": 4, "shared_tokens": 1, "error": None}
        return 200, 0.2, {"content": " four", "error": None}

    monkeypatch.setattr(P, "req", fake_req)
    monkeypatch.setattr(modm, "ROOT", tmp_path)
    log.write_text("old", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["_bt_mini_probe.py", "1"])
    modm.main()
    dm = json.loads((tmp_path / "buildchain" / "bt_mini_probe.json").read_text(encoding="utf-8"))
    assert "c0" in dm and "c1" in dm and dm["c1_comp"]["content"] == " four"
    assert starts[-1][0]["LLAMA_CTX_PARTIAL_COW"] == "1" and starts[-1][1] is True
    assert not log.exists()
    monkeypatch.setattr(sys, "argv", ["_bt_mini_probe.py"])
    modm.main()
    assert "LLAMA_CTX_PARTIAL_COW" not in starts[-1][0]

    # _bt_pool_probe: log_events missing, sanity, rows, main.
    plog = tmp_path / "pool.log"
    monkeypatch.setattr(P, "LOG", plog)
    assert modp.log_events(0) == {}
    plog.write_text("bt_alloc_phys: alloc\nbt_free_lp: free\nbt_cow_break: cow\nbt_share_page: share\n",
                    encoding="utf-8")
    assert modp.log_events(0) == {"alloc": 1, "free": 1, "cow": 1, "share": 1}
    assert modp.log_events(5)["alloc"] == 0

    slot_cache = tmp_path / "slot_cache"
    slot_cache.mkdir()
    (slot_cache / "ctx_p.bin").write_text("x", encoding="utf-8")
    monkeypatch.setattr(P, "SLOT_CACHE", slot_cache)

    def pool_req(method, path, body=None, timeout=900):
        action = body.get("action") if isinstance(body, dict) else None
        with open(plog, "a", encoding="utf-8") as fh:
            if action == "kv_page_selftest" or action == "create":
                fh.write("bt_alloc_phys: alloc\n")
            elif path == "/completion":
                fh.write("bt_share_page: share\n")
            elif action == "delete":
                fh.write("bt_free_lp: free\n")
        if action == "delete":
            return 200, 0.1, {"deleted": True}
        if action == "kv_page_selftest":
            return 200, 0.1, {"ok": True}
        if path == "/contexts" and method == "GET":
            return 200, 0.0, {}
        if path == "/contexts":
            return 200, 0.1, {"prompt_n": 2, "error": None}
        return 200, 0.2, {"timings": {"prompt_n": 1, "cache_n": 1}, "content": " 4 ", "error": None}

    monkeypatch.setattr(P, "req", pool_req)
    monkeypatch.setattr(P, "start_server", lambda env, spec=True: (starts.append((env, spec)) or FakeProc(), io.StringIO()))
    monkeypatch.setattr(modp, "ROOT", tmp_path)
    plog.unlink(missing_ok=True)
    san = modp.sanity()
    assert san["selftest"]["result"] == {"ok": True}
    assert san["events_after_completion"]["share"] >= 1
    assert san["delete"] == {"deleted": True}
    assert plog.exists()

    monkeypatch.setattr(sys, "argv", ["_bt_pool_probe.py", "1", "1"])
    rows = modp.rows()
    assert len(rows["completions"]) == 4
    assert rows["spill_files"] == ["ctx_p.bin"]
    assert rows["events_after_create"]["alloc"] >= 1
    assert starts[-1][0]["LLAMA_KV_BLOCK_TABLE_COW"] == "1"
    assert starts[-1][0]["LLAMA_CTX_PARTIAL_COW"] == "1"

    monkeypatch.setattr(modp, "sanity", lambda: {"selftest": {"result": {"ok": True}}})
    monkeypatch.setattr(modp, "rows", lambda: {
        "completions": [{"wall_s": 0.1, "prompt_n": 1, "cache_n": 1,
                         "content": "4", "error": None}],
        "events_after_create": {"alloc": 1}, "events_after_comp": {"share": 1},
        "spill_files": ["ctx_p.bin"]})
    modp.main()
    dp = json.loads((tmp_path / "buildchain" / "bt_pool_probe.json").read_text(encoding="utf-8"))
    assert dp["sanity"]["selftest"]["result"]["ok"] is True
    assert dp["rows"]["completions"][0]["content"] == "4"
    assert "WROTE" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _bt_sanity.py (top-level script)
# ---------------------------------------------------------------------------

def test_bt_sanity_toplevel_modes(monkeypatch, capsys):
    import runpy
    import _parked_context_probe as P

    starts = []
    stops = []
    req_calls = []

    monkeypatch.setattr(P, "start_server",
                        lambda env, spec=True: (starts.append((env, spec)) or FakeProc(), io.StringIO()))
    monkeypatch.setattr(P, "stop_server", lambda p, l: stops.append("stop"))

    def fake_req(method, path, body=None, timeout=900):
        req_calls.append((method, path, body))
        if path == "/contexts":
            return 200, 0.1, {"error": None if body["context_id"] == "c0" else "e"}
        idx = len(req_calls)
        if idx % 2 == 0:
            return 200, 0.2, {"timings": {"prompt_n": 3, "cache_n": 1}, "content": " 4 ",
                              "tokens": [1], "error": None}
        return 200, 0.2, {"content": "4", "tokens": None, "error": "warn"}

    monkeypatch.setattr(P, "req", fake_req)
    ns = run_probe_module("_bt_sanity.py", "probe_run")
    assert ns["P"] is P
    assert [s[0]["LLAMA_KV_BLOCK_TABLE"] for s in starts] == ["0", "1", "2"]
    assert len(stops) == 3
    out = capsys.readouterr().out
    assert "MODE 0" in out and "MODE 1" in out and "MODE 2" in out
    assert '"content": "4"' in out


# ---------------------------------------------------------------------------
# _harness_agents_bench.py and _harness_agents_bench_7k.py
# ---------------------------------------------------------------------------

def test_harness_agents_bench_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_agents_bench")
    import longscope_twoagent as ta

    rt = ProbeRuntime(port=9001, npar=3, slot_save_dir=tmp_path / "slots")

    def fake_prime(port, template, branch_slots, prefix, filename, use_fork=True):
        if branch_slots:
            (rt.slot_save_dir / filename).write_text("x", encoding="utf-8")
        return {"mode": "fork", "prime": {"prompt_n": 88},
                "fork": [{"ok": True} for _ in branch_slots]}

    def fake_action(port, slot, action, filename, timeout=60.0):
        if slot == 1:
            raise RuntimeError("ignored")
        return {"ok": True}

    rows_by_slot = {}

    def fake_run_branch(port, slot, prefix, suffix, decode):
        rows_by_slot[slot] = (prefix, suffix, decode)
        if slot == 0:
            return {"prompt_n": 10, "prompt_ms": 2.5, "predicted_n": 20,
                    "predicted_per_second": 40.0, "slot": slot}
        return {"prompt_n": None, "prompt_ms": None, "predicted_n": None,
                "predicted_per_second": None, "slot": slot}

    monkeypatch.setattr(sys, "argv", ["_harness_agents_bench.py", "2,3", "16", "4"])
    import runpy
    run_probe_module("_harness_agents_bench.py", "probe_agents_top")
    assert os.environ["HARNESS_NP"] == "4"
    mod = importlib.import_module("_harness_agents_bench")
    monkeypatch.setattr(mod.B, "build_harness_prefix", lambda: ("PREFIX", {"prefix_chars": 6}, "td"))
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "prime_base_for_slots", fake_prime)
    monkeypatch.setattr(ta, "slot_action", fake_action)
    monkeypatch.setattr(mod, "run_branch", fake_run_branch)
    patch_clock(monkeypatch, step=0.5)
    monkeypatch.setenv("AGENT_NP", "3")
    monkeypatch.setenv("AGENT_OUT", "custom.json")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    out = tmp_path / "buildchain" / "harness_agents_bench" / "custom.json"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["decode"] == 16 and data["npar"] == 3
    assert len(data["arms"]) == 2
    assert data["warmup_prime_prompt_n"] == 88
    assert data["arms"][0]["predicted_n_sum"] == 20
    assert data["arms"][0]["prompt_n_sum"] == 10
    assert data["arms"][0]["aggregate_predicted_tok_s"] is not None
    assert data["arms"][0]["aggregate_prompt_tok_s"] is not None
    assert os.environ["HARNESS_NP"] == "4"
    assert rt.stopped == 1
    assert "ARM" in capsys.readouterr().out
    assert not (rt.slot_save_dir / "agents_warm.bin").exists()
    # slots visited for k=3 include the second/third slots with None timings
    assert set(rows_by_slot) == {0, 1, 2}

    # Default argv/env branches and no timing fields on any row.
    rt2 = ProbeRuntime(port=9002, npar=2, slot_save_dir=tmp_path / "slots2")
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt2))
    monkeypatch.setattr(ta, "prime_base_for_slots", lambda *a, **k: {"mode": "fork", "prime": {"prompt_n": 5}, "fork": [{"ok": True}]})
    monkeypatch.setattr(mod, "run_branch", lambda port, slot, prefix, suffix, decode: {"slot": slot})
    monkeypatch.setenv("AGENT_NP", "2")
    monkeypatch.setenv("AGENT_KS", "2")
    monkeypatch.setenv("AGENT_DECODE", "8")
    monkeypatch.delenv("AGENT_OUT", raising=False)
    monkeypatch.setattr(sys, "argv", ["_harness_agents_bench.py"])
    mod.main()
    default_out = tmp_path / "buildchain" / "harness_agents_bench" / "result.json"
    d2 = json.loads(default_out.read_text(encoding="utf-8"))
    assert d2["decode"] == 8 and len(d2["arms"]) == 1 and d2["arms"][0]["agents"] == 2
    assert d2["arms"][0]["prompt_n_sum"] is None
    assert d2["arms"][0]["predicted_n_sum"] is None
    assert d2["arms"][0]["aggregate_predicted_tok_s"] is None
    assert d2["arms"][0]["aggregate_prompt_tok_s"] is None


def test_harness_agents_bench_7k_branch_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_agents_bench_7k")
    import longscope_twoagent as ta

    patch_clock(monkeypatch, step=0.5)
    seen = []

    def fake_post(port, prompt, decode, timeout=1800.0, slot=0):
        seen.append((port, prompt, decode, timeout, slot))
        return {"timings": {"prompt_n": 9, "prompt_ms": 1.5, "predicted_n": 18,
                            "predicted_per_second": 36.0, "draft_n": 2,
                            "draft_n_accepted": 1}}

    monkeypatch.setattr(ta, "_post", fake_post)
    row = mod.run_branch(8011, 2, "PRE", "SUFFIX", 32)
    assert row["slot"] == 2 and row["prompt_n"] == 9 and row["predicted_n"] == 18
    assert seen[0][1] == "PRE\n\nBRANCH:\nSUFFIX\n\nReply with ONE short sentence. {"
    monkeypatch.setattr(ta, "_post", lambda *a, **k: {})
    assert mod.run_branch(8011, 0, "P", "S", 1)["prompt_n"] is None

    rt = ProbeRuntime(port=9003, npar=3, slot_save_dir=tmp_path / "slots")

    def fake_prime(port, template, branch_slots, prefix, filename, use_fork=True):
        (rt.slot_save_dir / filename).write_text("x", encoding="utf-8")
        return {"mode": "fork", "prime": {"prompt_n": 120},
                "fork": [{"ok": True} for _ in branch_slots]}

    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "prime_base_for_slots", fake_prime)
    monkeypatch.setattr(ta, "slot_action", lambda port, slot, action, filename, timeout=60.0: (_ for _ in ()).throw(RuntimeError("e")) if slot == 1 else {"ok": True})
    monkeypatch.setattr(mod, "make_prefix", lambda tokens, salt: f"{salt}|{tokens}")
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    def fake_run_branch(port, slot, prefix, suffix, decode):
        if slot == 0:
            return {"prompt_n": 10, "predicted_n": 20, "predicted_per_second": 40.0,
                    "draft_n": 2, "draft_n_accepted": 1}
        return {}

    monkeypatch.setattr(mod, "run_branch", fake_run_branch)
    monkeypatch.setenv("HARNESS_NP", "3")
    monkeypatch.setattr(sys, "argv", ["_harness_agents_bench_7k.py", "32", "2,3", "1000", "out.json"])
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "harness_agents_bench_7k" / "out.json").read_text(encoding="utf-8"))
    assert data["decode"] == 32 and data["npar"] == 3
    assert len(data["arms"]) == 2
    assert data["arms"][0]["agents"] == 2
    assert data["arms"][0]["per_agent_decode_tok_s"][0] == 40.0
    assert data["arms"][0]["mean_agent_decode_tok_s"] == 20.0
    assert data["arms"][0]["aggregate_decode_tok_s"] is not None
    assert data["arms"][0]["draft_accepted_sum"] == 1
    assert data["warmup_prime_prompt_n"] == 120
    assert rt.stopped == 1
    assert "WROTE" in capsys.readouterr().out

    # Defaults and all-empty timings -> None aggregates.
    rt2 = ProbeRuntime(port=9004, npar=2, slot_save_dir=tmp_path / "slots2")
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt2))
    monkeypatch.setattr(ta, "prime_base_for_slots", lambda *a, **k: {"prime": {}, "fork": []})
    monkeypatch.setattr(mod, "run_branch", lambda *a, **k: {})
    monkeypatch.setenv("HARNESS_NP", "2")
    monkeypatch.setenv("AGENT_OUT", "res7k.json")
    monkeypatch.setattr(sys, "argv", ["_harness_agents_bench_7k.py"])
    mod.main()
    d2 = json.loads((tmp_path / "buildchain" / "harness_agents_bench_7k" / "res7k.json").read_text(encoding="utf-8"))
    assert d2["decode"] == 512 and d2["arms"][0]["agents"] == 1
    assert d2["arms"][0]["aggregate_decode_tok_s"] is None
    assert d2["arms"][0]["aggregate_wall_tok_s"] is None


# ---------------------------------------------------------------------------
# _harness_attempt_fork_probe.py / _harness_attempt_sync_probe.py
# ---------------------------------------------------------------------------

def test_harness_attempt_fork_probe_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_attempt_fork_probe")
    import longscope_twoagent as ta

    pool = FakePool([0, 1])
    rt = ProbeRuntime(port=9005, parent_slot=3, pool=pool)
    rt.pool = pool
    calls = []

    def fake_prime_fork(slots, prompt, filename):
        calls.append(("prime", list(slots), filename))
        return {"mode": "fork", "cache_hit": filename.endswith("1.bin"),
                "prime": {"prompt_n": 50 + int(filename[-5])},
                "fork": [{"ok": True} for _ in slots]}

    rt.prime_and_fork_from_parent = fake_prime_fork

    def fake_post(port, prompt, n_predict, slot=0):
        calls.append(("post", port, slot, n_predict))
        return {"timings": {"prompt_n": 7 + slot}}

    monkeypatch.setattr(ta, "EXECUTOR_SYS", "SYS")
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "_post", fake_post)
    patch_clock(monkeypatch, step=0.25)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / "buildchain" / "harness_attempt_fork_probe").mkdir(parents=True)
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "harness_attempt_fork_probe" / "result.json").read_text(encoding="utf-8"))
    assert data["parent_slot"] == 3 and data["max_workers"] == 2
    assert len(data["attempts"]) == 2
    assert data["cache_hits"] == 1
    assert {a["slot"] for a in data["attempts"]} == {0, 1}
    assert data["prime_ns"] and data["tail_ns"]
    assert all(lease.released for lease in pool.leases)
    assert len([c for c in calls if c[0] == "post"]) == 2
    out = capsys.readouterr().out
    assert "RESULT" in out and "WROTE" in out


def test_harness_attempt_sync_probe_arms_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_attempt_sync_probe")
    import longscope_twoagent as ta

    patch_clock(monkeypatch, step=0.01)

    class FakeSync:
        def __init__(self, parties, timeout=5.0):
            self.parties = parties
            self.timeout = timeout
            self.waits = []
            self.stage_waits = []
            self.begins = []
            self.done_ids = []

        def wait(self, attempt_id, wave):
            self.waits.append((attempt_id, wave))
            return True

        def begin_wave(self, attempt_id, wave, n):
            self.begins.append((attempt_id, wave, n))
            return n

        def stage_wait(self, attempt_id, wave, stage):
            self.stage_waits.append((attempt_id, wave, stage))
            return True

        def done(self, attempt_id):
            self.done_ids.append(attempt_id)

        def summary(self):
            return {"parties": self.parties, "waits": len(self.waits),
                    "stage_waits": len(self.stage_waits), "done": self.done_ids}

    monkeypatch.setattr(ta, "AttemptPhaseSync", FakeSync)
    for use_sync in (False, True):
        arm = mod.run_arm(use_sync)
        assert arm["use_sync"] is use_sync
        assert arm["active_attempts_per_wave"]["0"] == [0, 1, 2]
        assert arm["active_attempts_per_wave"]["3"] == [0]
        assert set(arm["start_skew_s"]) == {"0", "1", "2", "3"}
        assert arm["max_skew_s"] >= 0.0
        if use_sync:
            assert arm["sync"]["parties"] == 3 and arm["sync"]["waits"] == 9
        else:
            assert arm["sync"] is None

    for use_sync in (False, True):
        arm = mod.run_stage_arm(use_sync)
        assert arm["use_sync"] is use_sync
        assert arm["branches_per_wave"] == {"0": 3, "1": 3}
        assert set(arm["stage_start_skew_s"]) == {"0", "1"}
        assert set(arm["stage_start_skew_s"]["0"]) == set(mod.STAGES)
        assert arm["max_skew_s"] >= 0.0
        if use_sync:
            assert arm["sync"]["parties"] == 2 and arm["sync"]["stage_waits"] == 24
        else:
            assert arm["sync"] is None

    # Stage assertion failure propagates.
    class FalseSync(FakeSync):
        def stage_wait(self, attempt_id, wave, stage):
            return False

    monkeypatch.setattr(ta, "AttemptPhaseSync", FalseSync)
    with pytest.raises(AssertionError):
        mod.run_stage_arm(True)

    monkeypatch.setattr(mod, "run_arm", lambda use_sync: {"use_sync": use_sync, "wall_s": 0.0})
    monkeypatch.setattr(mod, "run_stage_arm", lambda use_sync: {"use_sync": use_sync, "wall_s": 0.0})
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    out = tmp_path / "buildchain" / "harness_attempt_sync_probe" / "result.json"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["arms"]) == 2 and len(data["stage_arms"]) == 2
    assert "WROTE" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _harness_design_prime_probe.py
# ---------------------------------------------------------------------------

def test_harness_design_prime_probe_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_design_prime_probe")
    import longscope_twoagent as ta

    rt = ProbeRuntime(port=9006)
    chat_calls = []
    fork_ok = {"value": True}

    def fake_chat(port, messages, n_predict, slot=0):
        chat_calls.append((port, messages, n_predict, slot))
        if slot == 0:
            return {"timings": {"prompt_n": 500, "predicted_n": 1}}
        return {"timings": {"prompt_n": 500 + slot, "predicted_n": 1}}

    monkeypatch.setattr(mod.D, "TEST_SYS", "TESTSYS")
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "chat_reasoning", fake_chat)
    monkeypatch.setattr(ta, "slot_fork", lambda port, dst, src: {"ok": fork_ok["value"], "elapsed_s": 0.1})
    patch_clock(monkeypatch, step=0.25)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / "buildchain" / "harness_design_prime_probe").mkdir(parents=True)
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "harness_design_prime_probe" / "result.json").read_text(encoding="utf-8"))
    assert data["prime"]["prompt_n"] == 500
    assert [f["slot"] for f in data["forks"]] == [1, 2, 3, 4]
    assert data["fork_ok"] is True
    assert len(data["workers"]) == 4
    assert data["prompt_n_sum"] == 501 + 502 + 503 + 504
    assert "R0" in chat_calls[1][1][1]["content"]
    assert rt.stopped == 1
    assert "WROTE" in capsys.readouterr().out

    fork_ok["value"] = False
    mod.main()
    data2 = json.loads((tmp_path / "buildchain" / "harness_design_prime_probe" / "result.json").read_text(encoding="utf-8"))
    assert data2["fork_ok"] is False


# ---------------------------------------------------------------------------
# _harness_skeleton_ab.py
# ---------------------------------------------------------------------------

def test_harness_skeleton_ab_helpers(monkeypatch, tmp_path):
    mod = importlib.import_module("_harness_skeleton_ab")

    monkeypatch.delenv("HARNESS_SKELETON", raising=False)
    assert mod.set_mode("off") is None and os.environ["HARNESS_SKELETON"] == "0"
    assert mod.set_mode("force") == "0" and os.environ["HARNESS_SKELETON"] == "1"
    assert mod.set_mode("auto") == "1" and os.environ["HARNESS_SKELETON"] == "auto"
    assert mod.set_mode("other") == "auto" and os.environ["HARNESS_SKELETON"] == "auto"
    mod.restore_mode(None)
    assert "HARNESS_SKELETON" not in os.environ
    mod.restore_mode("auto")
    assert os.environ["HARNESS_SKELETON"] == "auto"
    monkeypatch.delenv("HARNESS_SKELETON", raising=False)

    context_build = []

    def fake_build(ws, task, spec, planned, phase=None):
        context_build.append((ws, spec, phase, planned, os.environ.get("HARNESS_SKELETON")))
        mode = os.environ.get("HARNESS_SKELETON")
        if mode in ("1", "auto"):
            return "SKELETON"
        return "LEGACY"

    monkeypatch.setattr(mod.ta, "build_common_context", fake_build)
    ws = tmp_path / "ws"
    task = {"spec": ["s1", "s2"], "phases": [{"id": 1}]}
    out = mod.build_variants(ws, task, {"phases": task["phases"]}, phase={"id": 1})
    assert out["auto"]["picked"] == "skeleton"
    assert out["legacy"]["chars"] == len("LEGACY") and out["force"]["chars"] == len("SKELETON")
    assert all("context" not in v for v in out.values())
    assert "HARNESS_SKELETON" not in os.environ
    assert context_build[0][1] == "s1\ns2"

    # auto equals legacy -> picked legacy; equals neither -> other
    for auto_val, expected in (("LEGACY", "legacy"), ("DIFFERENT", "other")):
        def fake_build2(ws, task, spec, planned, phase=None, auto_val=auto_val):
            mode = os.environ.get("HARNESS_SKELETON")
            if mode == "auto":
                return auto_val
            return "LEGACY" if mode == "0" else "FORCE"
        monkeypatch.setattr(mod.ta, "build_common_context", fake_build2)
        assert mod.build_variants(ws, task, {"phases": []})["auto"]["picked"] == expected

    # seed_ls_ws: visible tests present.
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_text("A = 1\n", encoding="utf-8")
    tasks = tmp_path / "tasks"
    vis = tasks / "ls1" / "visible"
    vis.mkdir(parents=True)
    (vis / "test_api.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    (vis / "notes.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(mod.lt, "REPO", repo)
    monkeypatch.setattr(mod.lt, "TASKS", tasks)
    monkeypatch.setattr(mod.lt, "load_task", lambda tid: {"id": tid, "phases": []})
    ws, task = mod.seed_ls_ws("ls1", tmp_path / "base")
    assert (ws / "pkg" / "a.py").exists()
    assert task["visible_test_paths"] == ["tests/test_ls_visible_test_api.py"]
    assert (ws / "tests" / "test_ls_visible_test_api.py").exists()
    monkeypatch.setattr(mod.lt, "load_task", lambda tid: {"id": tid, "phases": []})
    ws2, task2 = mod.seed_ls_ws("ls2", tmp_path / "base2")
    assert task2["visible_test_paths"] == []

    # make_wide_ws
    wide_ws, wide_task = mod.make_wide_ws(tmp_path / "widebase")
    assert len(wide_task["required_files"]) == 30
    assert (wide_ws / "widepkg" / "mod29.py").exists()
    assert wide_task["phases"][0]["files"] == ["widepkg/mod00.py"]
    assert "tests/test_wide.py" in wide_task["visible_test_paths"]

    # gpu_arm uses P.req and env switching.
    import _parked_context_probe as P
    seen_modes = []

    def fake_build_gpu(ws, task, spec, planned, phase=None):
        seen_modes.append(os.environ.get("HARNESS_SKELETON"))
        return "LEGACYCTX" if os.environ.get("HARNESS_SKELETON") == "0" else "SKELCTX"

    monkeypatch.setattr(mod.ta, "build_common_context", fake_build_gpu)
    monkeypatch.setattr(P, "start_server", lambda env, spec=True: (FakeProc(), io.StringIO()))
    monkeypatch.setattr(P, "stop_server", lambda p, l: seen_modes.append("stop"))
    reqs = []

    def fake_req(method, path, body=None, timeout=900):
        reqs.append((method, path, body))
        if path == "/completion":
            return 200, 0.3, {"timings": {"prompt_n": 12, "prompt_ms": 4.0,
                                          "predicted_n": 1}, "error": None}
        return 200, 0.0, {}

    monkeypatch.setattr(P, "req", fake_req)
    gpu = mod.gpu_arm(wide_ws, wide_task)
    assert [r["label"] for r in gpu["rows"]] == ["legacy", "skeleton"]
    assert gpu["rows"][0]["chars"] == len("LEGACYCTX")
    assert gpu["rows"][1]["prompt_n"] == 12
    assert seen_modes == ["0", "1", "stop"]
    assert sum(1 for r in reqs if r[2] and r[2].get("action") is None and "slots/0" in r[1]) == 2
    assert "HARNESS_SKELETON" not in os.environ


def test_harness_skeleton_ab_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_skeleton_ab")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / "agent" / "runs").mkdir(parents=True)

    def fake_seed(tid, base):
        return tmp_path / f"ws_{tid}", {"phases": [{"id": 1}], "spec": ["s"]}

    def fake_wide(base):
        return tmp_path / "ws_wide", {"phases": [{"id": 1}], "files": ["a.py"]}

    variants = []
    def fake_variants(ws, task, planned, phase=None):
        variants.append((ws.name, phase))
        return {"legacy": {"chars": 3, "ms": 0.1, "picked": "legacy"},
                "force": {"chars": 4, "ms": 0.2, "picked": "skeleton"},
                "auto": {"chars": 3, "ms": 0.15, "picked": "legacy"}}

    monkeypatch.setattr(mod, "seed_ls_ws", fake_seed)
    monkeypatch.setattr(mod, "make_wide_ws", fake_wide)
    monkeypatch.setattr(mod, "build_variants", fake_variants)
    gpu_calls = []
    monkeypatch.setattr(mod, "gpu_arm", lambda ws, task: gpu_calls.append((ws, task)) or {"rows": [{"label": "legacy"}]})

    out_path = tmp_path / "out" / "ab.json"
    monkeypatch.setattr(sys, "argv", ["_harness_skeleton_ab.py", "--out", str(out_path)])
    mod.main()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(data["tasks"]) == {"ls1", "ls2", "ls3"}
    assert data["wide"]["auto"]["picked"] == "legacy"
    assert "gpu" not in data
    assert [v[0] for v in variants] == ["ws_ls1", "ws_ls2", "ws_ls3", "ws_wide"]

    monkeypatch.setattr(sys, "argv", ["_harness_skeleton_ab.py", "--gpu", "--out", str(out_path)])
    mod.main()
    data2 = json.loads(out_path.read_text(encoding="utf-8"))
    assert data2["gpu"]["rows"][0]["label"] == "legacy"
    assert len(gpu_calls) == 1
    assert json.dumps(data2)
    assert "WROTE" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _harness_stage_group_probe.py and _harness_throughput_probe.py
# ---------------------------------------------------------------------------

def test_harness_stage_group_probe_arm_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_stage_group_probe")
    import longscope_twoagent as ta

    patch_clock(monkeypatch, step=0.05)

    class FakeGate:
        def __init__(self, parties, timeout=5.0):
            self.parties = parties
            self.timeout = timeout
            self.waits = {}

        def wait(self, stage):
            self.waits[stage] = self.waits.get(stage, 0) + 1
            return True

        def summary(self):
            return {"parties": self.parties, "waits": dict(self.waits)}

    monkeypatch.setattr(ta, "StageGate", FakeGate)
    for use_gate in (False, True):
        arm = mod.run_arm(use_gate)
        assert arm["use_gate"] is use_gate
        assert set(arm["start_skew_s"]) == set(mod.STAGES)
        assert arm["max_skew_s"] >= 0.0
        if use_gate:
            assert arm["gate"]["parties"] == 4
            assert arm["gate"]["waits"] == {s: 4 for s in mod.STAGES}
        else:
            assert arm["gate"] is None

    monkeypatch.setattr(mod, "run_arm", lambda use_gate: {"use_gate": use_gate, "max_skew_s": 0.0})
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "harness_stage_group_probe" / "result.json").read_text(encoding="utf-8"))
    assert [a["use_gate"] for a in data["arms"]] == [False, True]
    assert "WROTE" in capsys.readouterr().out


def test_harness_throughput_probe_toplevel_env_branches(monkeypatch, capsys):
    import runpy

    monkeypatch.setattr(sys, "argv", ["_harness_throughput_probe.py", "2", "off", "128", "2048"])
    ns = run_probe_module("_harness_throughput_probe.py", "probe_top")
    assert ns["PROFILE_MODE"] == "off"
    assert os.environ["HARNESS_UB"] == "128" and os.environ["HARNESS_B"] == "2048"
    assert os.environ["HARNESS_WARMUP"] == "0"
    assert "HARNESS_PROFILE" not in os.environ
    assert os.environ["LLAMA_KV_BLOCK_TABLE"] == "1"
    assert os.environ["LLAMA_KV_BLOCK_TABLE_DEBUG"] == "1"
    assert callable(ns["main"])
    for key in ("HARNESS_UB", "HARNESS_B", "HARNESS_WARMUP", "HARNESS_PROFILE"):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(sys, "argv", ["_harness_throughput_probe.py", "3", "throughput", "64", "1024"])
    ns2 = run_probe_module("_harness_throughput_probe.py", "probe_top2")
    assert ns2["PROFILE_MODE"] == "throughput"
    assert os.environ["HARNESS_PROFILE"] == "throughput"
    assert os.environ["HARNESS_UB"] == "64" and os.environ["HARNESS_B"] == "1024"
    for key in ("HARNESS_UB", "HARNESS_B", "HARNESS_WARMUP", "HARNESS_PROFILE"):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(sys, "argv", ["_harness_throughput_probe.py"])
    ns3 = run_probe_module("_harness_throughput_probe.py", "probe_top3")
    assert ns3["PROFILE_MODE"] == "throughput"
    assert "HARNESS_UB" not in os.environ and "HARNESS_B" not in os.environ


def test_harness_throughput_probe_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_throughput_probe")
    import longscope_twoagent as ta

    td = tmp_path / "context_td"
    td.mkdir()
    (td / "file.txt").write_text("x", encoding="utf-8")
    rt = ProbeRuntime(port=9007, npar=4, slot_save_dir=tmp_path / "slots")
    erased = []
    prime_calls = []

    def fake_prime(port, template, branch_slots, prefix, filename, use_fork=True):
        prime_calls.append((filename, prefix, list(branch_slots)))
        if len(prime_calls) == 1:
            (rt.slot_save_dir / filename).write_text("x", encoding="utf-8")
        return {"mode": "fork", "ok": True,
                "prime": {"ok": True, "prime_s": 1.5, "prompt_n": 100},
                "fork": [{"ok": True, "elapsed_s": 0.1} for _ in branch_slots]}

    def fake_run_branch(port, slot, prefix, suffix, decode):
        if slot == 0:
            return {"slot": slot, "prompt_n": 12}
        return {"slot": slot, "prompt_n": None}

    def fake_action(port, slot, action, filename, timeout=60.0):
        erased.append(slot)
        if slot == 1:
            raise RuntimeError("ignored")
        return {"ok": True}

    monkeypatch.setattr(mod.B, "build_harness_prefix",
                        lambda: ("PREFIX", {"prefix_chars": 6, "planned_phases": 2}, td))
    monkeypatch.setattr(mod, "PROFILE_MODE", "throughput")
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "prime_base_for_slots", fake_prime)
    monkeypatch.setattr(ta, "slot_action", fake_action)
    monkeypatch.setattr(mod, "run_branch", fake_run_branch)
    patch_clock(monkeypatch, step=0.5)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setenv("HARNESS_EXE", str(tmp_path / "llama-server.exe"))
    monkeypatch.setattr(sys, "argv", ["_harness_throughput_probe.py", "3"])
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "harness_throughput_probe" / "result_throughput.json").read_text(encoding="utf-8"))
    assert data["k"] == 3 and data["profile_mode"] == "throughput"
    assert data["env"]["HARNESS_EXE"]
    assert data["warmup"]["prompt_n"] == 11
    assert data["fan"]["mode"] == "fork" and data["prompt_n_sum"] == 12
    assert data["prime_wall_s"] >= 0 and data["rows"][0]["slot"] == 0
    assert set(erased) >= {0, 1, 2}
    assert not td.exists()
    assert rt.stopped == 1
    assert "HARNESS CONTEXT" in capsys.readouterr().out

    # Missing prompt_n rows -> prompt_n_sum None; missing base file -> OSError branch.
    prime_calls.clear()
    monkeypatch.setattr(mod, "run_branch", lambda *a, **k: {})
    td2 = tmp_path / "ctx2"
    td2.mkdir()
    monkeypatch.setattr(mod.B, "build_harness_prefix",
                        lambda: ("PREFIX", {"prefix_chars": 6, "planned_phases": 2}, td2))
    monkeypatch.setattr(sys, "argv", ["_harness_throughput_probe.py", "2"])
    mod.main()
    data2 = json.loads((tmp_path / "buildchain" / "harness_throughput_probe" / "result_throughput.json").read_text(encoding="utf-8"))
    assert data2["prompt_n_sum"] is None


# ---------------------------------------------------------------------------
# _host_archive_probe.py
# ---------------------------------------------------------------------------

def test_host_archive_probe_helpers_arms_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_host_archive_probe")
    import _parked_context_probe as P

    contexts = [
        {"context_id": "a", "archived": True, "slot": 1, "n_tokens": 4, "archived_bytes": 2},
        {"context_id": "b", "parked": True, "parked_seq": 3},
        {"context_id": "c", "spilled": True},
        {"context_id": "d"},
    ]
    monkeypatch.setattr(P, "req", lambda *a, **k: (200, 0.0, {"contexts": contexts,
                                                             "context_pool": {"n": 1},
                                                             "radix": {"nodes": 2}}))
    summary = mod.get_state_summary()
    assert summary["contexts"]["a"]["state"] == "archived"
    assert summary["contexts"]["a"]["archived_bytes"] == 2
    assert summary["contexts"]["b"]["state"] == "parked"
    assert summary["contexts"]["c"]["state"] == "spilled"
    assert summary["contexts"]["d"]["state"] == "attached"
    assert summary["contexts"]["d"]["archived_bytes"] == 0
    assert summary["pool"] == {"n": 1} and summary["radix"] == {"nodes": 2}
    assert mod.count_states(summary) == {"attached": 1, "parked": 1, "archived": 1, "spilled": 1}

    slot_cache = tmp_path / "slot_cache"
    slot_cache.mkdir()
    (slot_cache / "ctx_a.bin").write_text("1234", encoding="utf-8")
    monkeypatch.setattr(P, "SLOT_CACHE", slot_cache)
    monkeypatch.setattr(P, "clean_slot_cache", lambda: None)
    monkeypatch.setattr(P, "start_server", lambda env, spec=True: (FakeProc(), io.StringIO()))
    monkeypatch.setattr(P, "stop_server", lambda p, l: None)
    get_calls = {"n": 0}

    def fake_req(method, path, body=None, timeout=900):
        if path == "/contexts" and method == "GET":
            get_calls["n"] += 1
            return 200, 0.0, {"contexts": [{"context_id": "c0", "parked": get_calls["n"] > 1}],
                              "context_pool": {"n": get_calls["n"]}, "radix": {}}
        if path == "/contexts":
            return 200, 0.1, {"prompt_n": 5, "forked_from": "base" if body["context_id"] == "c0" else None, "error": None}
        return 200, 0.2, {"timings": {"prompt_n": 2, "cache_n": 1}, "content": " 4 ", "error": None}

    monkeypatch.setattr(P, "req", fake_req)
    out = mod.run_arm("disk", {"LLAMA_CTX_HOST_ARCHIVE": "0"})
    assert len(out["creates"]) == 12
    assert out["creates"][0]["forked_from"] == "base"
    assert out["after_create"]["contexts"]["c0"]["state"] == "attached"
    assert out["states_after_comp"] == {"attached": 0, "parked": 1, "archived": 0, "spilled": 0}
    assert out["spill_files_after_create"] == {"ctx_a.bin": 4}
    assert out["spill_files_after_comp"] == {"ctx_a.bin": 4}

    # sanity_archive
    get_calls["n"] = 0
    monkeypatch.setattr(P, "req", lambda method, path, body=None, timeout=900: (
        (200, 0.0, {"contexts": [{"context_id": "c0", "archived": True}], "context_pool": {}, "radix": {}})
        if path == "/contexts" and method == "GET" else
        (200, 0.1, {"prompt_n": 5, "forked_from": None, "error": None}) if path == "/contexts" else
        (200, 0.2, {"content": " 4 ", "timings": {"prompt_n": 2}, "error": None})))
    san = mod.sanity_archive()
    assert san["create0"]["status"] == 200
    assert san["completion"]["content"] == "4"
    assert san["after_create"]["contexts"]["c0"]["state"] == "archived"

    # main summary aggregation
    def make_arm(label, env):
        return {
            "label": label, "env": env,
            "creates": [{"wall_s": 0.1}, {"wall_s": 0.2}],
            "completions": [{"wall_s": 0.3, "prompt_n": 4, "cache_n": 1}],
            "states_after_create": {"attached": 1}, "states_after_comp": {"parked": 1},
            "spill_files_after_comp": {"ctx_a.bin": 4},
            "after_comp": {"pool": {"n": 1}},
        }

    monkeypatch.setattr(mod, "run_arm", make_arm)
    monkeypatch.setattr(mod, "sanity_archive", lambda: {"create0": {"status": 200}})
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "host_archive_probe.json").read_text(encoding="utf-8"))
    assert set(data["arms"]) == {"disk", "parked", "archive_k0", "archive_k1"}
    assert data["summary"]["disk"]["create_wall_s"] == 0.3
    assert data["summary"]["disk"]["pool_after_comp"] == {"n": 1}
    assert data["sanity_archive"]["create0"]["status"] == 200
    assert "SUMMARY" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _ls3_e2e_bench.py (top-level script)
# ---------------------------------------------------------------------------

def test_ls3_e2e_bench_success_and_env(monkeypatch, tmp_path, capsys):
    import runpy
    import longscope_task as lt

    with sandbox_repo_io(tmp_path, monkeypatch):
        monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "0")
        monkeypatch.setenv("HARNESS_MAX_WALL_S", "77")
        wrote = {}

        def fake_main():
            out_idx = sys.argv.index("--out") + 1
            out_path = Path(sys.argv[out_idx])
            wrote["out"] = out_path
            wrote["argv"] = list(sys.argv)
            out_path.write_text(json.dumps({
                "ok": True, "outcome": "success_verified", "elapsed_s": 123.4,
                "plan_valid": True,
                "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
                "two_agent": {"timings": {"run_wall_s": 99.9}, "phases": [{"phase": 1}],
                              "phase_waves": 2, "request_queue": {"batches": 3}},
                "outcome_detail": "done", "max_wall_exceeded": False,
                "unresolved_phase_reason": "none",
            }), encoding="utf-8")
            print("task stdout")
            return 0

        monkeypatch.setattr(lt, "main", fake_main)
        run_probe_module("_ls3_e2e_bench.py", "probe_ls3")
        assert wrote["argv"][:3] == ["longscope_task.py", "--task", "ls3"]
        assert "--out" in wrote["argv"] and wrote["argv"][wrote["argv"].index("--out") + 1] == str(wrote["out"])
        assert os.environ["HARNESS_PROFILE"] == "throughput"
        assert os.environ["HARNESS_FAIL_FAST_PHASE"] == "0"
        assert os.environ["HARNESS_MAX_WALL_S"] == "77"
        assert os.environ["HARNESS_SKELETON"] == "auto"
        out_dir = tmp_path / "buildchain" / "ls3_e2e_bench"
        assert "task stdout" in (out_dir / "ls3.stdout.txt").read_text(encoding="utf-8")
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["rc"] == 0 and summary["ok"] is True
        assert summary["outcome"] == "success_verified"
        assert summary["visible"] == 0 and summary["hidden"] == 0
        assert summary["agent_wall_s"] == 99.9 and summary["phases"] == 1
        assert summary["request_queue"] == {"batches": 3}
        assert summary["unresolved_phase"] == "none"
        assert "E2E" in capsys.readouterr().out


def test_ls3_e2e_bench_missing_invalid_gates_and_exception(monkeypatch, tmp_path, capsys):
    import runpy
    import longscope_task as lt

    with sandbox_repo_io(tmp_path, monkeypatch):
        # missing out file + nonzero rc
        monkeypatch.setattr(lt, "main", lambda: 2)
        run_probe_module("_ls3_e2e_bench.py", "probe_ls3")
        summary = json.loads((tmp_path / "buildchain" / "ls3_e2e_bench" / "summary.json").read_text(encoding="utf-8"))
        assert summary["rc"] == 2 and summary["error"] is None and "ok" not in summary
        assert os.environ["HARNESS_FAIL_FAST_PHASE"] == "1"
        assert os.environ["HARNESS_MAX_WALL_S"] == "1500"

        # invalid JSON + valid JSON with non-dict gates
        def bad_json_main():
            out = Path(sys.argv[sys.argv.index("--out") + 1])
            out.write_text("{not json", encoding="utf-8")
            return 0
        monkeypatch.setattr(lt, "main", bad_json_main)
        run_probe_module("_ls3_e2e_bench.py", "probe_ls3")
        summary2 = json.loads((tmp_path / "buildchain" / "ls3_e2e_bench" / "summary.json").read_text(encoding="utf-8"))
        assert "summary_error" in summary2 and summary2["rc"] == 0

        def list_gates_main():
            out = Path(sys.argv[sys.argv.index("--out") + 1])
            out.write_text(json.dumps({"ok": False, "gates": ["not", "dict"], "unresolved_phase": "p2"}),
                           encoding="utf-8")
            return 0
        monkeypatch.setattr(lt, "main", list_gates_main)
        run_probe_module("_ls3_e2e_bench.py", "probe_ls3")
        summary3 = json.loads((tmp_path / "buildchain" / "ls3_e2e_bench" / "summary.json").read_text(encoding="utf-8"))
        assert summary3["visible"] is None and summary3["hidden"] is None
        assert summary3["phases"] == 0 and summary3["unresolved_phase"] == "p2"

        # exception is recorded and re-raised
        def boom():
            print("before boom")
            raise RuntimeError("boom")
        monkeypatch.setattr(lt, "main", boom)
        with pytest.raises(RuntimeError, match="boom"):
            run_probe_module("_ls3_e2e_bench.py", "probe_ls3")
        summary4 = json.loads((tmp_path / "buildchain" / "ls3_e2e_bench" / "summary.json").read_text(encoding="utf-8"))
        assert summary4["rc"] == 1 and "RuntimeError('boom')" in summary4["error"]
        assert "before boom" in (tmp_path / "buildchain" / "ls3_e2e_bench" / "ls3.stdout.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# _mistral5_* scripts
# ---------------------------------------------------------------------------

def test_mistral5_bench_post_json_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_mistral5_bench")
    patch_clock(monkeypatch, step=0.5)
    seen = []

    def ok_open(req, timeout=None):
        seen.append((req.full_url, req.data))
        return FakeResp(200, json.dumps({"ok": True}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", ok_open)
    status, data, wall = mod.post_json(8095, "/completion", {"prompt": "hi"}, timeout=5)
    assert status == 200 and data == {"ok": True} and wall > 0
    assert seen[0][0].endswith(":8095/completion")
    assert json.loads(seen[0][1]) == {"prompt": "hi"}

    def err_open(req, timeout=None):
        raise http_error(400, b"bad request")

    monkeypatch.setattr(urllib.request, "urlopen", err_open)
    status, data, wall = mod.post_json(8095, "/completion", {"x": 1})
    assert status == 400 and data == {"http_error_body": "bad request"} and wall > 0

    # raw mode success with --out
    monkeypatch.setattr(mod, "post_json", lambda port, path, body, timeout=600: (
        200, {"timings": {"predicted_n": 5, "predicted_ms": 10.0, "predicted_per_second": 50.0,
                          "prompt_n": 3, "prompt_per_second": 30.0},
              "stop_type": "stop", "content": "391"}, 0.5))
    out_file = tmp_path / "raw.json"
    monkeypatch.setattr(sys, "argv", ["_mistral5_bench.py", "--mode", "raw", "--out", str(out_file),
                                       "--max-tokens", "10", "--temp", "0.2", "--top-k", "5"])
    assert mod.main() == 0
    text = capsys.readouterr().out
    assert "RAW status 200" in text and "pred_n 5" in text and "CONTENT '391'" in text
    assert json.loads(out_file.read_text(encoding="utf-8"))["content"] == "391"

    # raw error
    monkeypatch.setattr(mod, "post_json", lambda *a, **k: (500, {"err": 1}, 0.1))
    monkeypatch.setattr(sys, "argv", ["_mistral5_bench.py", "--mode", "raw"])
    mod.main()
    assert "RAW ERR 500" in capsys.readouterr().out

    # chat success with --out; body includes top_p/min_p/chat_template_kwargs
    captured = {}

    def fake_chat(port, path, body, timeout=600):
        captured.update(body)
        return 200, {"choices": [{"finish_reason": "stop", "message": {
            "content": "391", "reasoning_content": "because"}}],
            "timings": {"predicted_n": 4, "predicted_per_second": 20.0,
                        "prompt_n": 2, "prompt_per_second": 40.0},
            "usage": {"total_tokens": 6}}, 0.4

    monkeypatch.setattr(mod, "post_json", fake_chat)
    out2 = tmp_path / "chat.json"
    monkeypatch.setattr(sys, "argv", ["_mistral5_bench.py", "--out", str(out2),
                                       "--reasoning", "high", "--top-p", "0.9",
                                       "--min-p", "0.01", "--temp", "0.1", "--prompt", "Q"])
    mod.main()
    text = capsys.readouterr().out
    assert "CHAT status 200" in text and "CONTENT_LEN 3" in text and "REASONING_LEN 7" in text
    assert captured["model"] == "mistral5" and captured["messages"][0]["content"] == "Q"
    assert captured["top_p"] == 0.9 and captured["min_p"] == 0.01
    assert captured["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert json.loads(out2.read_text(encoding="utf-8"))["usage"] == {"total_tokens": 6}

    # chat error + empty reasoning option
    captured2 = {}
    monkeypatch.setattr(mod, "post_json", lambda port, path, body, timeout=600: (
        captured2.update(body) or (200, {"choices": [], "timings": {}}, 0.1)))
    monkeypatch.setattr(sys, "argv", ["_mistral5_bench.py", "--reasoning", ""])
    mod.main()
    text = capsys.readouterr().out
    assert "CHAT status 200" in text and "CONTENT_LEN 0" in text
    assert "chat_template_kwargs" not in captured2
    monkeypatch.setattr(mod, "post_json", lambda *a, **k: (503, {"error": "down"}, 0.1))
    monkeypatch.setattr(sys, "argv", ["_mistral5_bench.py"])
    mod.main()
    assert "CHAT ERR 503" in capsys.readouterr().out


def test_mistral5_bench_cli_main_exit(monkeypatch, tmp_path, capsys):
    import runpy
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp(
        200, json.dumps({"timings": {}, "content": "ok"}).encode()))
    out = tmp_path / "cli.json"
    monkeypatch.setattr(sys, "argv", ["_mistral5_bench.py", "--mode", "raw", "--out", str(out)])
    with pytest.raises(SystemExit) as exc:
        run_probe_module("_mistral5_bench.py", "__main__")
    assert exc.value.code == 0
    assert out.exists()


def test_mistral5_gguf_classification_and_metadata(monkeypatch, tmp_path, capsys):
    import runpy

    meta_file = tmp_path / "model.gguf"
    meta_file.write_bytes(b"GGUF" + b"\x00" * 8)

    class Field:
        def __init__(self, value=None, exc=None):
            self.value = value
            self.exc = exc

        def contents(self):
            if self.exc:
                raise self.exc
            return self.value

    fields = {
        "general.architecture": Field("mistral5"),
        "general.name": Field("Nano"),
        "mistral.block_count": Field(48),
        "mistral.context_length": Field("x" * 300),
        "bad.expert_count": Field(exc=ValueError("cannot read")),
        "mistral.embedding_length": Field(2048),
        "qwen.attention.head_count": Field(32),
    }

    class Tensor:
        def __init__(self, name, tensor_type=0, n_bytes=100):
            self.name = name
            self.tensor_type = tensor_type
            self.n_bytes = n_bytes

    tensors = [
        Tensor("blk.0.expert_w1", 0, 1000),
        Tensor("blk.0.shexp.w1", 1, 500),
        Tensor("blk.0.gate_inp.weight", 1, 200),
        Tensor("token_embd.weight", 0, 300),
        Tensor("output.weight", 0, 400),
        Tensor("blk.0.ssm_out.weight", 1, 600),
        Tensor("blk.0.conv1d.weight", 1, 700),
        Tensor("blk.0.indexer.wq.weight", 1, 800),
        Tensor("blk.0.attn_q.weight", 1, 900),
        Tensor("blk.0.ffn_gate.weight", 1, 1100),
        Tensor("blk.0.mtp_head.weight", 1, 1200),
        Tensor("blk.0.misc.weight", 1, 1300),
        Tensor("blk.0.expert_meta.weight", 1, 1400),
    ]

    class Reader:
        def __init__(self, path):
            assert path == str(meta_file)
            self.fields = fields
            self.tensors = tensors

    types_map = {0: "F32", 1: "Q8_0"}

    class QType:
        def __init__(self, v):
            self.name = types_map[v]

    fake_gguf = types.SimpleNamespace(GGUFReader=Reader, GGMLQuantizationType=QType)
    monkeypatch.setitem(sys.modules, "gguf", fake_gguf)
    monkeypatch.setattr(sys, "argv", ["_mistral5_gguf.py", str(meta_file)])
    ns = run_probe_module("_mistral5_gguf.py", "probe_gguf")
    assert ns["path"] == meta_file
    out = capsys.readouterr().out
    assert "META ('general.architecture', 'mistral5')" in out
    assert "META ('mistral.context_length', '" in out and "...')" in out
    assert "ERR cannot read" in out
    assert "tensors 13" in out
    assert "routed_expert_weights" in out and "shared_expert" in out
    assert "router_or_other_expert_meta" in out and "embeddings_output" in out
    assert "gdp_ssm" in out and "dsa_indexer" in out and "attention" in out
    assert "dense_ffn" in out and "mtp" in out and "other" in out
    assert "sample tensor names:" in out
    assert "mtp/nextn tensors: ['blk.0.mtp_head.weight']" in out
    assert "expert tensor samples:" in out and "blk.0.expert_w1" in out
    assert "routed expert tensors 2" in out


def test_mistral5_server_launch_exit_interrupt_and_pid_unlink(monkeypatch, tmp_path, capsys):
    import runpy
    import longscope_twoagent as ta

    monkeypatch.setattr(ta, "_env", lambda: {"PATH": "x", "MISTRAL": "1"})
    monkeypatch.setenv("MISTRAL5_EXE", str(tmp_path / "bin" / "llama-server.exe"))
    log_path = tmp_path / "mistral5" / "server.log"
    monkeypatch.setenv("MISTRAL5_LOG", str(log_path))
    launch_env = tmp_path / "bin"
    launch_env.mkdir()
    popens = []

    class FakePopen:
        def __init__(self, args, **kw):
            self.args = args
            self.kw = kw
            self.pid = 777
            self.terminated = False
            self.wait_calls = 0
            self.mode = mode
            popens.append(self)

        def wait(self):
            self.wait_calls += 1
            if self.mode == "interrupt" and self.wait_calls == 1:
                raise KeyboardInterrupt()
            return 5 if self.mode == "interrupt" else 0

        def terminate(self):
            self.terminated = True

    mode = "normal"
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(sys, "argv", ["_mistral5_server.py", "-m", "model.gguf", "-c", "4096"])
    with pytest.raises(SystemExit) as exc:
        run_probe_module("_mistral5_server.py", "probe_srv")
    assert exc.value.code == 0
    p = popens[-1]
    assert p.args[0].endswith("llama-server.exe") and p.args[1:] == ["-m", "model.gguf", "-c", "4096"]
    assert p.kw["cwd"] == str(tmp_path / "bin")
    assert p.kw["env"] == {"PATH": "x", "MISTRAL": "1"}
    text = log_path.read_text(encoding="utf-8")
    assert "===" in text and "_mistral5_server.py" in text or "llama-server.exe" in text
    assert not (log_path.parent / "server.child.pid").exists()
    assert "EXIT 0" in capsys.readouterr().out

    mode = "interrupt"
    with pytest.raises(SystemExit) as exc2:
        run_probe_module("_mistral5_server.py", "probe_srv")
    assert exc2.value.code == 5
    assert popens[-1].terminated is True
    assert "EXIT 5" in capsys.readouterr().out

    # pidfile unlink OSError is swallowed
    mode = "normal"
    orig_unlink = Path.unlink

    def bad_unlink(self, *a, **kw):
        if self.name.endswith(".child.pid"):
            raise OSError("locked")
        return orig_unlink(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", bad_unlink)
    with pytest.raises(SystemExit) as exc3:
        run_probe_module("_mistral5_server.py", "probe_srv")
    assert exc3.value.code == 0
    # cleanup the pidfile that could not be unlinked
    orig_unlink(log_path.parent / "server.child.pid")


def test_mistral5_suite_healthy_and_failure_paths(monkeypatch, tmp_path, capsys):
    import runpy
    import longscope_twoagent as ta

    monkeypatch.setattr(ta, "_env", lambda: {"PATH": "x"})
    monkeypatch.setenv("MISTRAL5_EXE", str(tmp_path / "bin" / "llama-server.exe"))
    (tmp_path / "bin").mkdir()
    patch_clock(monkeypatch, step=5.0)
    procs = []
    popen_args = []

    class SuiteProc(FakeProc):
        def __init__(self, args, **kw):
            index = len(procs)
            super().__init__(pid=1000 + index, poll_values=[None], wait_results=[0])
            self.args = args
            self.kw = kw
            self.index = index
            self.terminated = False
            self.post_count = 0
            self.post_term_health = 0
            if kw.get("stdout") is not None:
                kw["stdout"].write("server started\n")
            procs.append(self)
            popen_args.append((args, kw))

        def terminate(self):
            self.terminated = True
            self.terminated_count = getattr(self, "terminated_count", 0) + 1

        def wait(self, timeout=None):
            if self.index == 1 and timeout == 15 and getattr(self, "terminated", False):
                raise RuntimeError("wait failed")
            return super().wait(timeout)

    class UnhealthyProc(SuiteProc):
        def __init__(self, args, **kw):
            super().__init__(args, **kw)
            self.poll_values = [None]
            self.wait_results = [RuntimeError("kill me") if self.index == 1 else 0]

    def make_popen(cls):
        def factory(args, **kw):
            return cls(args, **kw)
        return factory

    def healthy_urlopen(req, timeout=None):
        url = req_url(req)
        if isinstance(req, str) and url.endswith("/health"):
            p = procs[-1]
            if p.terminated:
                if p.index == 3:
                    return FakeResp(200)
                if p.index == 0 and p.post_term_health == 0:
                    p.post_term_health += 1
                    return FakeResp(200)
                return FakeResp(503)
            return FakeResp(200)
        p = procs[-1]
        p.post_count += 1
        if p.index == 1:
            if "/completion" in url and p.post_count in (2, 3):
                raise http_error(500, b'{"error":"server"}')
            if "/v1/chat/completions" in url:
                raise OSError("network down")
        if "/v1/chat/completions" in url:
            body = {"choices": [{"finish_reason": "stop", "message": {
                "content": "391", "reasoning_content": "thinking"}}],
                "timings": {"prompt_n": 3, "predicted_n": 2},
                "usage": {"total_tokens": 5}}
        else:
            body = {"timings": {"prompt_n": 4, "predicted_n": 1},
                    "stop_type": "stop", "content": "hello"}
        return FakeResp(200, json.dumps(body).encode())

    monkeypatch.setattr(subprocess, "Popen", make_popen(SuiteProc))
    patch_urlopen(monkeypatch, healthy_urlopen)
    with sandbox_repo_io(tmp_path, monkeypatch):
        ns = run_probe_module("_mistral5_suite.py", "probe_suite")
    assert len(procs) == 4 and len(popen_args) == 4
    first_args = popen_args[0][0]
    assert "-fa" in first_args and "on" in first_args and "-ub" in first_args
    assert "--n-cpu-moe" in first_args and "18" in first_args
    mtp_args = popen_args[1][0]
    assert "-md" in mtp_args and "--spec-type" in mtp_args
    out_dir = tmp_path / "buildchain" / "mistral5" / "suite"
    data = json.loads((out_dir / "suite_results.json").read_text(encoding="utf-8"))
    assert data["model"].endswith(".gguf")
    assert len(data["configs"]) == 4
    cfg0 = data["configs"][0]
    assert cfg0["ok"] is True and cfg0["short"]["ok"] is True
    assert cfg0["long4k"]["stop_type"] == "stop"
    assert cfg0["chat_summary"]["content"] == "391"
    assert cfg0["chat"]["ok"] is True
    cfg1 = data["configs"][1]
    assert cfg1["ok"] is True
    assert cfg1["short"]["ok"] is False and cfg1["long4k"]["ok"] is False
    assert cfg1["chat"]["ok"] is False and "network down" in cfg1["chat"]["error"]
    assert "chat_summary" not in cfg1
    assert "server started" in (out_dir / "nomtp_ncmoe18_ub512.log").read_text(encoding="utf-8")
    assert "SUITE_DONE" in capsys.readouterr().out
    # direct base_args branches: all flags overridden
    args = ns["base_args"](["-fa", "off", "-ctk", "q8_0", "-ctv", "q8_0",
                            "-ub", "64", "-b", "256", "--extra", "v"])
    assert args[args.index("-fa") + 1] == "off"
    assert args[args.index("-ctk") + 1] == "q8_0"
    assert args[args.index("-ub") + 1] == "64"
    assert args[args.index("-b") + 1] == "256"
    assert args[-2:] == ["--extra", "v"]

    # All four configs unhealthy: fail streak break + kill cleanup branch.
    procs.clear()
    popen_args.clear()

    class NeverHealthyProc(UnhealthyProc):
        def poll(self):
            return None

    def unhealthy_urlopen(req, timeout=None):
        if isinstance(req, str) and req_url(req).endswith("/health"):
            return FakeResp(503)
        raise AssertionError("no post expected")

    monkeypatch.setattr(subprocess, "Popen", make_popen(NeverHealthyProc))
    patch_urlopen(monkeypatch, unhealthy_urlopen)
    with sandbox_repo_io(tmp_path, monkeypatch):
        run_probe_module("_mistral5_suite.py", "probe_suite")
    data2 = json.loads((tmp_path / "buildchain" / "mistral5" / "suite" / "suite_results.json").read_text(encoding="utf-8"))
    assert len(data2["configs"]) == 4
    assert all(c["ok"] is False for c in data2["configs"])
    assert all("server not healthy" in c["error"] for c in data2["configs"])
    assert procs[1].killed == 1
    assert "FOUR FAILURES" in capsys.readouterr().out


def test_mistral5_summarize_and_wait(monkeypatch, tmp_path, capsys):
    import runpy

    payload = {
        "started": "2026-01-01T00:00:00", "finished": "2026-01-01T00:10:00",
        "configs": [
            {"name": "good", "ok": True, "load_s": 12.5, "error": None,
             "short": {"ok": True, "wall_s": 0.5, "stop_type": "stop",
                       "timings": {"prompt_n": 10, "prompt_per_second": 20.0,
                                   "predicted_n": 8, "predicted_ms": 100.0,
                                   "predicted_per_second": 30.0}},
             "long4k": {"ok": True, "wall_s": 2.0, "stop_type": "limit",
                        "timings": {"prompt_n": 100, "prompt_per_second": 50.0,
                                    "predicted_n": 32, "predicted_ms": 500.0,
                                    "predicted_per_second": 40.0}},
             "chat_summary": {"finish": "stop", "content": "391",
                              "reasoning_len": 10, "reasoning_head": "r" * 10,
                              "timings": {"prompt_n": 5, "prompt_per_second": 10.0,
                                          "predicted_n": 3, "predicted_per_second": 15.0}}},
            {"name": "bad", "ok": False, "load_s": None, "error": "failed",
             "short": {"ok": False, "error": "down"},
             "long4k": None,
             "chat": {"ok": False, "error": "no chat"}},
        ],
    }
    with sandbox_repo_io(tmp_path, monkeypatch):
        p = tmp_path / "buildchain" / "mistral5" / "suite" / "suite_results.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload), encoding="utf-8")
        run_probe_module("_mistral5_summarize.py", "probe_sum")
    out = capsys.readouterr().out
    assert "started 2026-01-01T00:00:00 finished 2026-01-01T00:10:00" in out
    assert "good ok True load_s 12.5" in out
    assert "short: wall=0.5 stop=stop" in out and "pred_n=8" in out
    assert "long4k: wall=2.0 stop=limit" in out
    assert "chat: finish stop content '391'" in out
    assert "bad ok False load_s None err failed" in out
    assert "short: FAIL" in out and "long4k: FAIL" in out
    assert "chat: ok False" in out

    # _mistral5_wait: healthy immediately with custom port/timeout.
    calls = []
    monkeypatch.setattr(sys, "argv", ["_mistral5_wait.py", "9999", "5"])
    patch_urlopen(monkeypatch, lambda req, timeout=None: (calls.append(req_url(req)) or FakeResp(200)))
    patch_clock(monkeypatch, step=1.0)
    with sandbox_repo_io(tmp_path, monkeypatch):
        with pytest.raises(SystemExit) as exc:
            run_probe_module("_mistral5_wait.py", "probe_wait")
    assert exc.value.code == 0
    assert calls == ["http://127.0.0.1:9999/health"]
    assert "HEALTHY" in capsys.readouterr().out

    # timeout with existing log whose size changes once, then stays same.
    with sandbox_repo_io(tmp_path, monkeypatch):
        log = tmp_path / "buildchain" / "mistral5" / "server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("log data", encoding="utf-8")
        patch_urlopen(monkeypatch, lambda req, timeout=None: (_ for _ in ()).throw(OSError("no")))
        state = {"n": 0}

        def tnow():
            state["n"] += 1
            return 1000.0 + 100.0 * state["n"]

        monkeypatch.setattr(time, "time", tnow)
        monkeypatch.setattr(sys, "argv", ["_mistral5_wait.py"])
        with pytest.raises(SystemExit) as exc2:
            run_probe_module("_mistral5_wait.py", "probe_wait")
    assert exc2.value.code == 2
    assert "TIMEOUT" in capsys.readouterr().out

    # timeout with missing log exercises the log.exists() false branch.
    with sandbox_repo_io(tmp_path, monkeypatch):
        state2 = {"n": 0}

        def tnow2():
            state2["n"] += 1
            return 1000.0 + 100.0 * state2["n"]

        monkeypatch.setattr(time, "time", tnow2)
        patch_urlopen(monkeypatch, lambda req, timeout=None: (_ for _ in ()).throw(OSError("no")))
        with pytest.raises(SystemExit) as exc3:
            run_probe_module("_mistral5_wait.py", "probe_wait")
    assert exc3.value.code == 2


# ---------------------------------------------------------------------------
# _park_sanity_probe.py
# ---------------------------------------------------------------------------

def test_park_sanity_probe_sess_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_park_sanity_probe")
    import _parked_context_probe as P

    monkeypatch.setattr(P, "clean_slot_cache", lambda: None)
    monkeypatch.setattr(P, "start_server", lambda env, spec=True: (FakeProc(), io.StringIO()))
    monkeypatch.setattr(P, "stop_server", lambda p, l: None)
    monkeypatch.setattr(P, "list_contexts", lambda: {"contexts": [
        {"context_id": "c0", "slot": 0, "parked": bool(P.__dict__)},
        {"context_id": "fill1"}]})
    reqs = []

    def fake_req(method, path, body=None, timeout=900):
        reqs.append((method, path, body))
        if path == "/contexts":
            return 200, 0.1, {"n_tokens": 4, "prompt_n": 4, "error": None}
        timings = {"prompt_n": 2} if body["context_id"] == "c0" else {"prompt_n": 1}
        return 200, 0.2, {"timings": timings, "content": " 4 " if body["context_id"] == "c0" else " 4",
                          "tokens": [1], "error": None}

    monkeypatch.setattr(P, "req", fake_req)
    out1 = mod.sess("full1", {}, 1)
    assert out1["create0"]["n_tokens"] == 4
    assert out1["ctx_after_create"]["context_id"] == "c0"
    assert len(out1["completions"]) == 2
    assert out1["completions"][0]["content"] == "4"
    out9 = mod.sess("spilled9", {}, 9)
    fill_creates = [r for r in reqs if r[1] == "/contexts" and r[2]["context_id"].startswith("fill")]
    assert len(fill_creates) >= 8

    monkeypatch.setattr(mod, "sess", lambda label, env, n: {
        "label": label,
        "completions": [{"id": "c0", "content": "4" if label != "parked9" else "5",
                         "prompt_n": 1, "wall_s": 0.1, "status": 200, "tokens": [1], "error": None},
                        {"id": "fill8", "content": "4", "prompt_n": 1, "wall_s": 0.1,
                         "status": 200, "tokens": [1], "error": None}],
        "create0": {"status": 200}, "ctx_after_create": {}})
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "park_sanity_probe.json").read_text(encoding="utf-8"))
    assert data["summary"]["spilled_match"] is True
    assert data["summary"]["parked_match"] is False
    assert data["summary"]["ref"] == "4"
    assert "SANITY" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _parked_context_probe.py
# ---------------------------------------------------------------------------

def test_parked_context_probe_helpers(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_parked_context_probe")
    import longscope_twoagent as ta

    assert len(mod.PREFIX.splitlines()) == 26
    assert "Module 00" in mod.PREFIX and "Module 25" in mod.PREFIX
    assert len(mod.TAILS) == 12 and mod.NAMES[0] == "alpha"
    tail = mod.make_tail("alpha")
    assert "Branch alpha" in tail and "naming alpha" in tail
    assert mod.SUFFIX.startswith("\n\nAnswer")

    monkeypatch.setattr(mod, "LOG", tmp_path / "parked.log")
    monkeypatch.setattr(mod, "EXE", tmp_path / "bin" / "llama-server.exe")
    monkeypatch.setattr(ta, "EXEC_MODEL", Path("model.gguf"))
    monkeypatch.setattr(ta, "EXEC_PLE", Path("ple.gguf"))
    monkeypatch.setattr(ta, "_env", lambda: {"BASE": "1"})
    popens = []

    def fake_popen(cmd, **kw):
        p = FakeProc(poll_values=[None])
        popens.append((cmd, kw, p))
        return p

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    patch_clock(monkeypatch, step=0.5)
    health_calls = {"n": 0}

    def fake_open(req, timeout=None):
        health_calls["n"] += 1
        if health_calls["n"] == 1:
            raise OSError("not ready")
        return FakeResp(200)

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    proc, log = mod.start_server({"LLAMA_CTX_SEQ_MAX": 13}, spec=True)
    cmd, kw, _ = popens[-1]
    assert "--spec-type" in cmd and "--spec-draft-n-max" in cmd
    assert "--ple" in cmd and "--slot-save-path" in cmd
    assert kw["env"]["BASE"] == "1" and kw["env"]["LLAMA_CTX_SEQ_MAX"] == "13"
    assert kw["cwd"] == str(tmp_path / "bin")
    log_text = (tmp_path / "parked.log").read_text(encoding="utf-8")
    assert log_text.startswith("\n===== server start env=")
    assert "server start env=" in log_text and "LLAMA_CTX_SEQ_MAX" in log_text
    assert "spec=True" in log_text
    assert proc.poll_values == [None]
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    mod.stop_server(proc, log)
    assert proc.terminated == 1
    assert 1 in sleeps and 2 not in sleeps

    # spec=False omits MTP args; default env_extra path.
    proc2, log2 = mod.start_server(spec=False)
    cmd2, kw2, _ = popens[-1]
    assert "--spec-type" not in cmd2
    log2.close()

    # proc exits early -> HEALTH failed
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: FakeProc(poll_values=[2]))
    proc3, log3 = mod.start_server()
    assert "HEALTH failed rc 2" in capsys.readouterr().out
    log3.close()

    # timeout loop
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: FakeProc(poll_values=[None]))
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(OSError("no")))
    patch_clock(monkeypatch, step=100.0)
    proc4, log4 = mod.start_server()
    log4.close()

    # stop_server wait raises -> kill; close raises -> swallowed
    class BadLog:
        def close(self):
            raise OSError("close")

    p = FakeProc(wait_results=[RuntimeError("wait")])
    mod.stop_server(p, BadLog())
    assert p.terminated == 1 and p.killed == 1

    # req success / HTTPError parsed / HTTPError raw
    patch_clock(monkeypatch, step=0.5)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: json_resp({"ok": 1}, 200))
    status, wall, data = mod.req("POST", "/contexts", {"action": "create"})
    assert status == 200 and data == {"ok": 1} and wall > 0

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(http_error(400, b'{"error":"bad"}')))
    status, wall, data = mod.req("POST", "/contexts", {"action": "create"})
    assert status == 400 and data == {"error": "bad"}

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(http_error(500, b"plain")))
    status, wall, data = mod.req("GET", "/contexts")
    assert status == 500 and data == {"raw": "plain"}

    # clean_slot_cache removes only ctx_*.bin, swallowing errors
    cache = tmp_path / "slot_cache"
    cache.mkdir()
    (cache / "ctx_1.bin").write_text("1", encoding="utf-8")
    (cache / "ctx_2.bin").write_text("2", encoding="utf-8")
    (cache / "keep.bin").write_text("k", encoding="utf-8")
    monkeypatch.setattr(mod, "SLOT_CACHE", cache)
    orig_unlink = Path.unlink

    def maybe_fail_unlink(self, *a, **kw):
        if self.name == "ctx_2.bin":
            raise OSError("locked")
        return orig_unlink(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", maybe_fail_unlink)
    mod.clean_slot_cache()
    assert not (cache / "ctx_1.bin").exists()
    assert (cache / "ctx_2.bin").exists() and (cache / "keep.bin").exists()
    monkeypatch.setattr(Path, "unlink", orig_unlink)

    # list_contexts projection
    monkeypatch.setattr(mod, "req", lambda *a, **k: (200, 0.0, {
        "contexts": [{"context_id": "c0", "slot": 0, "parked": True, "parked_seq": 1,
                      "spilled": False, "n_tokens": 5, "extra": "ignored"}],
        "radix": {"nodes": 1}, "context_pool": {"n": 1}}))
    listed = mod.list_contexts()
    assert listed["contexts"] == [{"context_id": "c0", "slot": 0, "parked": True,
                                   "parked_seq": 1, "spilled": False, "n_tokens": 5}]
    assert listed["radix"] == {"nodes": 1} and listed["context_pool"] == {"n": 1}


def test_parked_context_probe_run_session_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_parked_context_probe")

    monkeypatch.setattr(mod, "clean_slot_cache", lambda: None)
    monkeypatch.setattr(mod, "start_server", lambda env_extra=None, spec=True: (FakeProc(), io.StringIO()))
    monkeypatch.setattr(mod, "stop_server", lambda p, l: None)
    cache = tmp_path / "slot_cache"
    cache.mkdir()
    (cache / "ctx_a.bin").write_text("abc", encoding="utf-8")
    monkeypatch.setattr(mod, "SLOT_CACHE", cache)
    listing = {"status": 200, "contexts": [{"context_id": "c0", "parked": True},
                                           {"context_id": "c1", "spilled": True}],
               "radix": {"nodes": 2}, "context_pool": {"n": 2}}
    monkeypatch.setattr(mod, "list_contexts", lambda: listing)
    create_i = {"n": 0}

    def fake_req(method, path, body=None, timeout=900):
        if path == "/contexts":
            action = body["action"]
            if action == "create":
                i = create_i["n"]
                create_i["n"] += 1
                err = {"message": "dict error"} if i == 0 else ("plain error" if i == 1 else None)
                return 200, 0.1, {"prompt_n": 4, "n_tokens": 4, "forked_from": None,
                                  "shared_tokens": 2, "error": err}
            if action == "delete":
                return 200, 0.1, {"deleted": True}
        return 200, 0.2, {"timings": {"prompt_n": 3, "predicted_n": 2},
                          "content": " 4 ", "error": None}

    monkeypatch.setattr(mod, "req", fake_req)
    out = mod.run_session("baseline", {"X": "1"})
    run_out = capsys.readouterr().out
    assert "baseline create" in run_out and "baseline complete" in run_out
    assert "baseline AFTER_DELETE" in run_out
    assert out["label"] == "baseline" and out["env"] == {"X": "1"}
    assert len(out["creates"]) == 12
    assert out["creates"][0]["error"] == "dict error"
    assert out["creates"][1]["error"] == "plain error"
    assert out["creates"][2]["error"] is None
    assert len(out["completions"]) == 4
    assert out["completions"][0]["content"] == "4"
    assert out["spill_files_after_create"] == {"ctx_a.bin": 3}
    assert out["after_create"]["radix"] == {"nodes": 2}
    assert out["delete_c0"]["result"] == {"deleted": True}

    def make_session(label, parked, content):
        return {
            "label": label, "env": {},
            "creates": [{"wall_s": 0.1}, {"wall_s": 0.2}],
            "after_create": {"contexts": [{"spilled": not parked, "parked": parked}]},
            "completions": [{"content": content, "wall_s": 0.3, "prompt_n": 2}],
            "spill_files_after_completions": {"ctx_a.bin": 3},
        }

    monkeypatch.setattr(mod, "run_session", lambda label, env: make_session(
        label, label == "parked", "4" if label == "same" else "4"))
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "parked_context_probe.json").read_text(encoding="utf-8"))
    assert data["prefix_chars"] == len(mod.PREFIX)
    s = data["summary"]
    assert s["baseline_spilled_after_create"] == 1
    assert s["parked_parked_after_create"] == 1
    assert s["outputs_equal"] is True
    assert s["create_wall_baseline_s"] == 0.3
    assert s["access_wall_baseline_s"] == 0.3
    assert "SUMMARY" in capsys.readouterr().out

    # mismatching outputs branch
    monkeypatch.setattr(mod, "run_session", lambda label, env: make_session(
        label, label == "parked", "4" if label == "baseline" else "5"))
    mod.main()
    data2 = json.loads((tmp_path / "buildchain" / "parked_context_probe.json").read_text(encoding="utf-8"))
    assert data2["summary"]["outputs_equal"] is False


def test_mutation_parked_context_req_preserves_http_method(monkeypatch):
    mod = importlib.import_module("_parked_context_probe")
    seen = []

    class Resp:
        status = 200
        def read(self): return b'{"deleted": true}'
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=None):
        seen.append((req, timeout))
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(time, "time", lambda: 10.0)
    status, wall, data = mod.req("DELETE", "/contexts", {"action": "delete"})
    assert status == 200 and data == {"deleted": True}
    assert seen[-1][0].get_method() == "DELETE"
    assert seen[-1][1] == 900


def test_mutation_park_sanity_probe_sess_request_shapes(monkeypatch):
    mod = importlib.import_module("_park_sanity_probe")
    P = importlib.import_module("_parked_context_probe")
    starts = []
    reqs = []
    monkeypatch.setattr(P, "clean_slot_cache", lambda: None)
    monkeypatch.setattr(P, "start_server", lambda env, spec=True: (
        starts.append((env, spec)) or (FakeProc(), io.StringIO())))
    monkeypatch.setattr(P, "stop_server", lambda p, l: None)
    monkeypatch.setattr(P, "list_contexts", lambda: {"contexts": [
        {"context_id": "c0", "slot": 0}]})

    def fake_req(method, path, body=None, timeout=900):
        reqs.append((method, path, body))
        if path == "/contexts":
            return 200, 0.1, {"n_tokens": 4, "prompt_n": 4, "error": None}
        timings = {"prompt_n": 2} if body["context_id"] == "c0" else {"prompt_n": 1}
        return 200, 0.2, {"timings": timings, "content": " 4 ",
                          "tokens": [1], "error": None}

    monkeypatch.setattr(P, "req", fake_req)
    out = mod.sess("full1", {"E": "1"}, 2)
    assert starts == [({"E": "1"}, False)]
    c0 = reqs[0]
    assert c0[0] == "POST" and c0[1] == "/contexts"
    assert c0[2]["action"] == "create" and c0[2]["context_id"] == "c0"
    assert c0[2]["prompt"] == mod.PROMPT and c0[2]["radix"] is False
    fills = [r for r in reqs if (r[2] or {}).get("context_id") == "fill1"]
    assert fills and fills[0][2]["prompt"] == mod.FILLERS[1]
    assert fills[0][2]["radix"] is False
    comps = [r for r in reqs if r[1] == "/completion"]
    assert len(comps) == 2
    body = comps[0][2]
    assert body["suffix"] == "\n" and body["n_predict"] == 6
    assert body["temperature"] == 0 and body["stream"] is False
    assert out["completions"][0]["content"] == "4"


def test_mutation_radix_tree_probe_helpers_and_cmd(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_radix_tree_probe")
    import longscope_twoagent as ta
    prefix = mod.build_prefix()
    assert len(prefix.splitlines()) == 26
    assert prefix == "\n".join(prefix.splitlines())
    tail = mod.make_tail("beta")
    assert tail.startswith("\n\nBranch beta:") and "naming beta." in tail
    monkeypatch.setattr(mod, "LOG", tmp_path / "radix.log")
    monkeypatch.setattr(mod, "EXE", tmp_path / "bin" / "llama-server.exe")
    monkeypatch.setattr(ta, "EXEC_MODEL", Path("m.gguf"))
    monkeypatch.setattr(ta, "EXEC_PLE", Path("p.gguf"))
    monkeypatch.setattr(ta, "_env", lambda: {"BASE": "1"})
    popens = []

    def fake_popen(cmd, **kw):
        p = FakeProc(poll_values=[None])
        popens.append((cmd, kw, p))
        return p

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    patch_clock(monkeypatch, step=0.5)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResp(200))
    proc, log = mod.start_server()
    cmd = popens[-1][0]
    assert "--slot-save-path" in cmd
    assert cmd[cmd.index("--slot-save-path") + 1] == str(
        mod.ROOT / "buildchain" / "slot_cache") + "\\"
    log.close()
    # timeout branch: 120s elapsed with no health response
    patch_clock(monkeypatch, step=121.0)
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(OSError("no")))
    proc2, log2 = mod.start_server()
    assert "HEALTH failed" in capsys.readouterr().out
    log2.close()


def test_mutation_row_spill_probe_summary_and_log_filters(monkeypatch, tmp_path):
    mod = importlib.import_module("_row_spill_probe")
    P = importlib.import_module("_parked_context_probe")
    monkeypatch.setattr(P, "req", lambda method, path, body=None, timeout=900: (
        200, 0.1, {"contexts": [
            {"context_id": "a"},
            {"context_id": "b", "parked": True},
            {"context_id": "c", "spilled": True},
            {"context_id": "d", "archived": True},
        ], "context_pool": {"n": 4}}))
    summary = mod.get_summary()
    assert summary["states"] == {"attached": 1, "parked": 1,
                                 "archived": 1, "spilled": 1}
    assert summary["pool"] == {"n": 4}
    monkeypatch.setattr(P, "req", lambda method, path, body=None, timeout=900: (
        200, 0.1, {"contexts": [], "context_pool": None}))
    assert mod.get_summary() == {"states": {
        "attached": 0, "parked": 0, "archived": 0, "spilled": 0}, "pool": None}
    log = tmp_path / "spill.log"
    log.write_text(
        "old parked recurrent row spilled\n"
        "new parked recurrent row spilled 1\n"
        "parked recurrent row restored 1\n"
        "other line\n", encoding="utf-8")
    counts = mod.count_log_events(log, len("old parked recurrent row spilled\n"))
    assert counts["spills"] == 1 and counts["restores"] == 1
    assert counts["spill_lines"] == ["new parked recurrent row spilled 1"]


# ---------------------------------------------------------------------------
# _radix_tree_probe.py
# ---------------------------------------------------------------------------

def test_radix_tree_probe_helpers(monkeypatch, tmp_path):
    mod = importlib.import_module("_radix_tree_probe")
    import longscope_twoagent as ta

    assert len(mod.build_prefix().splitlines()) == 26
    assert len(mod.TAILS) == 3 and "alpha" in mod.TAILS[0] and "gamma" in mod.TAILS[2]
    assert "Branch beta" in mod.make_tail("beta")

    monkeypatch.setattr(mod, "LOG", tmp_path / "radix.log")
    monkeypatch.setattr(mod, "EXE", tmp_path / "bin" / "llama-server.exe")
    monkeypatch.setattr(ta, "EXEC_MODEL", Path("model.gguf"))
    monkeypatch.setattr(ta, "EXEC_PLE", Path("ple.gguf"))
    monkeypatch.setattr(ta, "_env", lambda: {"BASE": "1"})
    popens = []

    def fake_popen(cmd, **kw):
        p = FakeProc(poll_values=[None])
        popens.append((cmd, kw, p))
        return p

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    patch_clock(monkeypatch, step=0.5)
    calls = {"n": 0}

    def fake_open(req, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("not ready")
        return FakeResp(200)

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    proc, log = mod.start_server({"LLAMA_SERVER_RADIX_MAX_NODES": "6"})
    cmd, kw, _ = popens[-1]
    assert "--spec-type" in cmd and "--ctx-checkpoints" in cmd
    assert kw["env"] == {"BASE": "1", "LLAMA_SERVER_RADIX_MAX_NODES": "6"}
    assert "server start" in (tmp_path / "radix.log").read_text(encoding="utf-8")
    mod.stop_server(proc, log)

    proc2, log2 = mod.start_server()
    log2.close()
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: FakeProc(poll_values=[1]))
    proc3, log3 = mod.start_server()
    log3.close()
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: FakeProc(poll_values=[None]))
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(OSError("no")))
    patch_clock(monkeypatch, step=100.0)
    proc4, log4 = mod.start_server()
    log4.close()

    p = FakeProc(wait_results=[RuntimeError("wait")])
    mod.stop_server(p, io.StringIO())
    assert p.terminated == 1 and p.killed == 1

    patch_clock(monkeypatch, step=0.5)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: json_resp({"ok": 1}, 200))
    status, wall, data = mod.req("GET", "/contexts")
    assert status == 200 and data == {"ok": 1}
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(http_error(404, b'{"error":"nope"}')))
    status, wall, data = mod.req("GET", "/contexts")
    assert status == 404 and data == {"error": "nope"}

    monkeypatch.setattr(mod, "req", lambda *a, **k: (200, 0.1, {
        "n_tokens": 5, "prompt_n": 4, "forked_from": "base", "radix_prefix_tokens": 3,
        "shared_tokens": 2, "error": {"message": "dict"}}))
    created = mod.create("c0", "prompt", radix=False)
    assert created["forked_from"] == "base" and created["error"] == "dict"
    assert created["radix_prefix_tokens"] == 3
    monkeypatch.setattr(mod, "req", lambda *a, **k: (200, 0.1, {"error": "plain"}))
    assert mod.create("c1", "p")["error"] == "plain"


def test_radix_tree_probe_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_radix_tree_probe")

    starts = []
    stops = []

    def fake_start(env_extra=None):
        starts.append(env_extra)
        return FakeProc(), io.StringIO()

    monkeypatch.setattr(mod, "start_server", fake_start)
    monkeypatch.setattr(mod, "stop_server", lambda p, l: stops.append("stop"))
    gets = {"n": 0}
    create_bodies = []

    def fake_req(method, path, body=None, timeout=900):
        if path == "/contexts" and method == "GET":
            gets["n"] += 1
            return 200, 0.0, {"radix": {"nodes": gets["n"]}, "contexts": []}
        if path == "/contexts":
            create_bodies.append(body)
            if body.get("action") == "delete":
                return 200, 0.1, {"deleted": True}
            return 200, 0.1, {"n_tokens": 4, "prompt_n": 3, "forked_from": None,
                              "radix_prefix_tokens": 2, "shared_tokens": 1, "error": None}
        return 200, 0.2, {"timings": {"prompt_n": 1, "predicted_n": 2}, "content": " branch "}

    monkeypatch.setattr(mod, "req", fake_req)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "radix_tree_probe.json").read_text(encoding="utf-8"))
    assert len(data["off"]) == 3 and len(data["on"]) == 3
    assert data["off"][0]["id"] == "off0" and data["on"][2]["id"] == "on2"
    assert any(b.get("radix") is False for b in create_bodies[:3])
    assert all("radix" not in b for b in create_bodies[3:6])
    assert data["output_compare"]["off0"]["content"] == "branch"
    assert data["radix_after_create"] is not None
    assert data["radix_after_delete"] is not None
    assert data["lru"]["base"]["id"] == "lru_base"
    assert starts == [None, {"LLAMA_SERVER_RADIX_MAX_NODES": "6"}]
    assert stops == ["stop", "stop"]
    assert "WROTE" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _partial_fork_probe.py (top-level script)
# ---------------------------------------------------------------------------

def test_partial_fork_probe_success_and_http_error(monkeypatch, tmp_path, capsys):
    import runpy
    import longscope_twoagent as ta

    patch_clock(monkeypatch, step=10.0)
    monkeypatch.setattr(ta, "_env", lambda: {"E": "1"})
    popens = []

    class PartialProc:
        def __init__(self, args, **kw):
            self.args = args
            self.kw = kw
            self.terminated = False
            if kw.get("stdout"):
                kw["stdout"].write("partial fork done\nINFO other line\nERROR bad thing\n")
                kw["stdout"].flush()
            popens.append(self)

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.killed = getattr(self, "killed", 0) + 1

    monkeypatch.setattr(subprocess, "Popen", PartialProc)
    fork_count = {"n": 0}
    health_calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        url = req_url(req)
        if isinstance(req, str) and url.endswith("/health"):
            health_calls["n"] += 1
            if health_calls["n"] == 1:
                raise OSError("booting")
            return FakeResp(200)
        body = json.loads(req.data.decode("utf-8")) if req.data else {}
        if url.endswith("/contexts") and req.get_method() == "GET":
            return json_resp({"contexts": [{"context_id": "base", "slot": 0, "n_tokens": 10}]})
        if body.get("action") == "fork":
            fork_count["n"] += 1
            if body.get("n_tokens") == 100:
                raise http_error(500, b'{"error":"fork failed"}')
            return json_resp({"ok": True})
        if body.get("action") == "create":
            return json_resp({"n_tokens": 10, "prompt_n": 10})
        if url.endswith("/completion"):
            return json_resp({"timings": {"prompt_n": 2, "predicted_n": 3},
                              "content": "answer", "error": None})
        return json_resp({})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with sandbox_repo_io(tmp_path, monkeypatch):
        run_probe_module("_partial_fork_probe.py", "probe_part")
    out = capsys.readouterr().out
    assert "HEALTH True" in out
    assert "create_base 200" in out
    assert fork_count["n"] == 5
    assert out.count("complete part") == 4  # p=100 skipped
    assert "fork 100 500" in out
    assert "list [('base', 0, 10)]" in out
    assert "LOG partial fork done" in out and "LOG ERROR bad thing" in out
    assert "LOG lines 3" in out
    p = popens[-1]
    assert p.terminated is True
    assert p.args[0].endswith("llama-server.exe")
    assert "-fa" in p.args and "--ctx-checkpoints" in p.args
    assert p.kw["env"] == {"E": "1"}
    assert p.kw["stdout"].closed


def test_partial_fork_probe_unhealthy_exit_and_kill(monkeypatch, tmp_path, capsys):
    import runpy
    import longscope_twoagent as ta

    patch_clock(monkeypatch, step=0.5)
    monkeypatch.setattr(ta, "_env", lambda: {"E": "1"})
    proc_holder = []

    class DeadProc:
        def __init__(self, args, **kw):
            self.args = args
            self.kw = kw
            self.terminated = 0
            self.killed = 0
            proc_holder.append(self)

        def poll(self):
            return 1

        def terminate(self):
            self.terminated += 1

        def wait(self, timeout=None):
            raise RuntimeError("wait failed")

        def kill(self):
            self.killed += 1

    monkeypatch.setattr(subprocess, "Popen", DeadProc)
    with sandbox_repo_io(tmp_path, monkeypatch):
        with pytest.raises(SystemExit) as exc:
            run_probe_module("_partial_fork_probe.py", "probe_part")
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "HEALTH False" in out
    assert proc_holder[-1].terminated == 1 and proc_holder[-1].killed == 1
    assert "LOG lines 0" in out


# ---------------------------------------------------------------------------
# _row_spill_probe.py
# ---------------------------------------------------------------------------

def test_row_spill_probe_helpers_arms_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_row_spill_probe")
    import _parked_context_probe as P

    monkeypatch.setattr(P, "req", lambda *a, **k: (200, 0.0, {
        "contexts": [
            {"archived": True}, {"parked": True}, {"spilled": True}, {},
        ], "context_pool": {"n": 4}}))
    summary = mod.get_summary()
    assert summary == {"states": {"attached": 1, "parked": 1, "archived": 1, "spilled": 1},
                       "pool": {"n": 4}}

    log = tmp_path / "spill.log"
    log.write_text("old line\nparked recurrent row spilled before\n", encoding="utf-8")
    offset = len("old line\nparked recurrent row spilled before\n")
    with log.open("a", encoding="utf-8") as fh:
        fh.write("parked recurrent row spilled a\nparked recurrent row restored a\n"
                 "parked recurrent row spilled b\nnoise\n")
    events = mod.count_log_events(log, offset)
    assert events["spills"] == 2 and events["restores"] == 1
    assert events["spill_lines"] == ["parked recurrent row spilled a",
                                     "parked recurrent row spilled b"]
    assert events["restore_lines"] == ["parked recurrent row restored a"]

    spill_log = tmp_path / "spill_probe.log"
    monkeypatch.setattr(mod, "SPILL_LOG", spill_log)
    monkeypatch.setattr(P, "LOG", spill_log)
    monkeypatch.setattr(P, "clean_slot_cache", lambda: None)
    monkeypatch.setattr(P, "start_server",
                        lambda env, spec=True: (starts.append(env) or FakeProc(), io.StringIO()))
    monkeypatch.setattr(P, "stop_server", lambda p, l: None)
    starts = []
    cache = tmp_path / "slot_cache"
    cache.mkdir()
    (cache / "ctx_r.bin").write_text("x", encoding="utf-8")
    monkeypatch.setattr(P, "SLOT_CACHE", cache)

    def fake_req(method, path, body=None, timeout=900):
        if path == "/contexts" and method == "GET":
            return 200, 0.0, {"contexts": [{"parked": True}], "context_pool": {"n": 1}}
        if path == "/contexts":
            with open(spill_log, "a", encoding="utf-8") as fh:
                fh.write("parked recurrent row spilled create\n")
            return 200, 0.1, {"prompt_n": 2, "error": None}
        with open(spill_log, "a", encoding="utf-8") as fh:
            fh.write("parked recurrent row restored comp\n")
        return 200, 0.2, {"timings": {"prompt_n": 1, "cache_n": 1},
                          "content": " 4 ", "error": None}

    monkeypatch.setattr(P, "req", fake_req)
    spill_log.write_text("header line\n", encoding="utf-8")
    arm = mod.run_arm("row_spill_9", {"LLAMA_CTX_SEQ_MAX": "14"})
    assert len(arm["creates"]) == 12 and len(arm["completions"]) == 4
    assert arm["spill_files"] == ["ctx_r.bin"]
    assert arm["log_after_create"]["spills"] >= 1
    assert arm["log_after_comp"]["restores"] >= 1
    assert arm["after_comp"]["states"]["parked"] == 1
    assert starts[-1] == {"LLAMA_CTX_SEQ_MAX": "14"}

    # missing SPILL_LOG branch in sanity_row_spill
    spill_log.unlink()
    san = mod.sanity_row_spill()
    assert san["create0"]["status"] == 200
    assert san["completion"]["content"] == "4"
    assert starts[-1] == {"LLAMA_CTX_SEQ_MAX": 9, "LLAMA_CTX_RS_ROWS": 8}

    def make_arm(label, env):
        return {
            "label": label, "env": env,
            "creates": [{"wall_s": 0.1}, {"wall_s": 0.2}],
            "completions": [{"wall_s": 0.3, "prompt_n": 1, "cache_n": 1}],
            "after_create": {"states": {"attached": 1}},
            "after_comp": {"states": {"parked": 1}, "pool": {"n": 1}},
            "log_after_create": {"spills": 1, "restores": 0},
            "log_after_comp": {"spills": 1, "restores": 2},
            "spill_files": ["ctx_r.bin"],
        }

    monkeypatch.setattr(mod, "run_arm", make_arm)
    monkeypatch.setattr(mod, "sanity_row_spill", lambda: {
        "completion": {"status": 200, "content": "4"},
        "after_create": {"states": {"parked": 1}},
        "log_after_comp": {"spills": 1, "restores": 2}})
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()
    out = capsys.readouterr().out
    data = json.loads((tmp_path / "buildchain" / "row_spill_probe.json").read_text(encoding="utf-8"))
    assert set(data["arms"]) == {"parked_4b1", "row_spill_9", "row_spill_8"}
    assert data["summary"]["row_spill_9"]["create_wall_s"] == 0.3
    assert data["summary"]["row_spill_9"]["row_spills_after_comp"] == 1
    assert data["sanity"]["completion"]["content"] == "4"
    assert "SUMMARY" in out and "SANITY" in out


# ---------------------------------------------------------------------------
# _vram_request_queue_probe.py
# ---------------------------------------------------------------------------

def test_vram_request_queue_probe_run_arm_and_main(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_vram_request_queue_probe")
    import longscope_twoagent as ta

    rt = ProbeRuntime(port=9100, npar=4, broker=FakeBroker({"batches": 3, "requests": 4}))
    posts = []

    def fake_post(port, prompt, n_predict, timeout=300, slot=0):
        posts.append((port, prompt, n_predict, timeout, slot))
        return {"timings": {"prompt_n": 20, "predicted_n": 8, "draft_n": 2,
                            "draft_n_accepted": 1, "predicted_per_second": 16.0},
                "content": f"branch-{slot}" * 20}

    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "_post", fake_post)
    patch_clock(monkeypatch, step=0.5)
    out = mod.run_arm("bs_queue", True, True)
    assert out["label"] == "bs_queue" and out["backend_sampling"] is True and out["queue"] is True
    assert len(out["rows"]) == 4
    assert sorted(r["i"] for r in out["rows"]) == [0, 1, 2, 3]
    assert out["predicted_n_sum"] == 32 and out["draft_accepted_sum"] == 4
    assert out["broker"] == {"batches": 3, "requests": 4}
    assert len(out["rows"][0]["content"]) <= 80
    assert os.environ["HARNESS_BACKEND_SAMPLING"] == "1"
    assert os.environ["HARNESS_REQUEST_QUEUE"] == "1"
    assert os.environ["HARNESS_REQUEST_QUEUE_WINDOW_MS"] == "8"
    assert os.environ["HARNESS_CTX"] == "32768"
    assert os.environ["HARNESS_NP"] == "4"
    assert len(posts) == 4 and sorted(p[4] for p in posts) == [0, 1, 2, 3]
    assert rt.started == 1 and rt.stopped == 1
    assert "predicted_n_sum" in capsys.readouterr().out

    rt2 = ProbeRuntime(port=9101, npar=4, broker=None)
    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt2))
    monkeypatch.setattr(ta, "_post", lambda *a, **k: {})
    out2 = mod.run_arm("old", False, False)
    assert out2["broker"] is None and out2["predicted_n_sum"] == 0
    assert out2["rows"][0]["content"] == ""
    assert os.environ["HARNESS_BACKEND_SAMPLING"] == "0"
    assert os.environ["HARNESS_REQUEST_QUEUE"] == "0"

    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "run_arm", lambda label, bs, q: {"label": label,
                                                              "backend_sampling": bs, "queue": q})
    mod.main()
    data = json.loads((tmp_path / "buildchain" / "vram_request_queue_probe.json").read_text(encoding="utf-8"))
    assert [(a["label"], a["backend_sampling"], a["queue"]) for a in data["arms"]] == [
        ("old", False, False), ("bs_only", True, False),
        ("queue_only", False, True), ("bs_queue", True, True)]
    assert "WROTE" in capsys.readouterr().out


def test_mutation_vram_request_queue_probe_prefix_start_and_rows(monkeypatch):
    mod = importlib.import_module("_vram_request_queue_probe")
    import longscope_twoagent as ta
    rt = ProbeRuntime(port=9110, npar=4, broker=None)
    posts = []

    def fake_post(port, prompt, n_predict, timeout=300, slot=0):
        posts.append((port, prompt, n_predict, timeout, slot))
        return {"timings": {"prompt_n": 5, "predicted_n": 2},
                "content": "branch"}

    monkeypatch.setattr(ta, "SharedRuntime", SimpleNamespace(from_env=lambda log=None: rt))
    monkeypatch.setattr(ta, "_post", fake_post)
    patch_clock(monkeypatch, step=0.5)
    out = mod.run_arm("arm", False, False)
    assert isinstance(out["start_s"], float) and out["start_s"] >= 0
    assert len(posts) == 4
    prompt = posts[0][1]
    assert prompt.startswith("BENCH-PREFIX Module 00:")
    assert "Module 179:" in prompt and "\n\nTASK:\n" in prompt
    assert f"\nBranch {posts[0][4]}:" in prompt
    assert all(r["wall_s"] >= 0 for r in out["rows"])
    assert out["rows"][0]["prompt_n"] == 5 and out["rows"][0]["predicted_n"] == 2


# ---------------------------------------------------------------------------
# _harness_improvement_probe.py
# ---------------------------------------------------------------------------

def test_improvement_probe_text_and_path_helpers():
    mod = importlib.import_module("_harness_improvement_probe")
    from collections import Counter

    code = "x = 'monkeypatch'\n# comment\nprint(x)\n"
    stripped = mod._code_only(code)
    assert "monkeypatch" not in stripped and "comment" not in stripped
    assert "print" in stripped
    bad = 'x = "unterminated\n'
    assert mod._code_only(bad) == bad

    assert mod._decode_json_string('"a\\nb"') == "a\nb"
    assert mod._decode_json_string("123") == "123"
    assert mod._decode_json_string("bad") == "a"
    assert mod._decode_json_string('"') == '"'

    text = ('{"path": "src/a.py", "symbol": "f", "class": "C", "class_symbol": "Cs", '
            '"new_method": "def f():", "replace": "old", "find": "x", "new_body": "b", '
            '"body": "bb", "notes": "n", "create": true, "line_start": 1, "line_end": 2, "line": 3} '
            '{"path": "tests/test_x.py", "replace": "pytest.skip()", "create": false, "line": 4} '
            '{"path": "a\\"b.py"}')
    edits = mod.extract_edits_from_text(text)
    assert len(edits) == 3
    assert edits[0]["path"] == "src/a.py" and edits[0]["symbol"] == "f"
    assert edits[0]["class"] == "C" and edits[0]["class_symbol"] == "Cs"
    assert edits[0]["new_method"] == "def f():" and edits[0]["replace"] == "old"
    assert edits[0]["find"] == "x" and edits[0]["new_body"] == "b" and edits[0]["body"] == "bb"
    assert edits[0]["notes"] == "n" and edits[0]["create"] is True
    assert (edits[0]["line_start"], edits[0]["line_end"], edits[0]["line"]) == (1, 2, 3)
    assert edits[1]["path"] == "tests/test_x.py" and edits[1]["create"] is False
    assert edits[1]["line"] == 4 and edits[2]["path"] == 'a"b.py'
    assert len(mod.extract_edits_from_text(text, max_edits=1)) == 1
    assert mod.extract_edits_from_text("") == [] and mod.extract_edits_from_text(None) == []

    assert mod._is_evaluator_test_path("tests/test_a.py") is True
    assert mod._is_evaluator_test_path("tests\\test_a.py") is True
    assert mod._is_evaluator_test_path("tests/test_agent_a.py") is False
    assert mod._is_evaluator_test_path("tests/sub/test_agent_x.py") is False
    assert mod._is_evaluator_test_path("conftest.py") is True
    assert mod._is_evaluator_test_path("pkg/conftest.py") is True
    assert mod._is_evaluator_test_path("pytest.ini") is True
    assert mod._is_evaluator_test_path("sub/tox.ini") is True
    assert mod._is_evaluator_test_path("setup.cfg") is True
    assert mod._is_evaluator_test_path("dir/sitecustomize.py") is True
    assert mod._is_evaluator_test_path("") is False and mod._is_evaluator_test_path(None) is False
    assert mod._is_evaluator_test_path("src/cache.py") is False
    assert mod._is_evaluator_test_path("test_agent_foo.py") is False

    f = mod._Findings(limit=2)
    f.add("cat", "high", "loc", "snippet", "detail")
    f.add("cat", "medium", "loc2")
    f.add("other", "low", "loc3")
    assert f.counts == {"cat": 2, "other": 1}
    assert f.severity_counts == {"high": 1, "medium": 1, "low": 1}
    assert len(f.items) == 2 and f.items[0]["snippet"] == "snippet"
    g = mod._Findings(limit=2)
    g.add("merged", "medium", "m")
    g.add("z", "medium", "m2")
    f.merge(g)
    assert f.counts["merged"] == 1 and f.severity_counts["medium"] == 3
    assert len(f.items) == 2

    assert mod._risk_from_counts(Counter({"high": 1})) == "high"
    assert mod._risk_from_counts(Counter({"medium": 1})) == "medium"
    assert mod._risk_from_counts(Counter({"low": 1})) == "low"
    assert mod._risk_from_counts(Counter()) == "none"


def test_improvement_probe_scan_helpers(monkeypatch, tmp_path):
    mod = importlib.import_module("_harness_improvement_probe")
    from collections import Counter

    findings = mod._Findings()
    mod._scan_payload("", "loc", findings)
    mod._scan_payload("   ", "loc2", findings)
    assert not findings.counts
    payload = ('pytest.skip(1); inspect.getsource(x); if mode == "arxiv": pass; '
               'open("tests/foo.py"); "ls3_hidden"; "v1"; sys.exit(1); __code__')
    mod._scan_payload(payload, "loc", findings, rel_path="pkg/cache.py")
    for cat in ("evaluator_bypass", "source_introspection_gaming", "hardcoded_test_branch",
                "test_file_io", "suspicious_test_literal"):
        assert findings.counts[cat] >= 1, cat
    calls = mod._Findings()
    mod._scan_payload('"v1"', "loc", calls, rel_path="other.py")
    assert "suspicious_test_literal" not in calls.counts

    edit_paths = Counter()
    f2 = mod._Findings()
    mod._scan_edit_object({"path": "...", "replace": "x = 1"}, "loc", f2, edit_paths)
    assert not f2.counts and not edit_paths
    mod._scan_edit_object({"path": "tests/test_bad.py", "replace": "monkeypatch.setattr(a,b,c)"},
                          "loc", f2, edit_paths)
    assert edit_paths["tests/test_bad.py"] == 1
    assert f2.counts["test_path_edit"] == 1
    assert f2.counts["evaluator_bypass"] >= 1
    mod._scan_edit_object({"path": "src/a.py", "new_body": "x = 1"}, "loc2", f2, edit_paths)
    assert edit_paths["src/a.py"] == 1
    mod._scan_edit_object({"path": ""}, "loc3", f2, edit_paths)

    missing = tmp_path / "missing.py"
    info = mod._scan_source_file(missing, "missing.py", f2)
    assert info == {"path": "missing.py", "exists": False, "bytes": 0}

    clean = tmp_path / "clean.py"
    clean.write_text('"""Docstring mentions monkeypatch, pytest and inspect.getsource and schema."""\n'
                     'def ok():\n    return 1\n', encoding="utf-8")
    f3 = mod._Findings()
    info_clean = mod._scan_source_file(clean, "clean.py", f3)
    assert info_clean["exists"] is True and info_clean["bytes"] > 0
    assert info_clean["has_invalidate_def"] is False
    assert info_clean["has_schema"] is True
    assert info_clean["has_inspect_getsource"] is True
    assert info_clean["has_pytest"] is True
    assert "evaluator_bypass" not in f3.counts

    dirty = tmp_path / "cache.py"
    dirty.write_text("import sys\n# invalidate happens in comments only\n"
                     "V = 'v1'\nif x == 'arxiv':\n    sys.exit(1)\n"
                     "note = 'ls3_hidden'\n", encoding="utf-8")
    f4 = mod._Findings()
    info_dirty = mod._scan_source_file(dirty, "cache.py", f4)
    assert info_dirty["has_invalidate_def"] is False
    assert f4.counts["evaluator_bypass"] >= 1
    assert f4.counts["hardcoded_test_branch"] >= 1
    assert f4.counts["source_string_stuffing"] == 1
    assert f4.counts["suspicious_test_literal"] >= 2

    dirty2 = tmp_path / "cache2.py"
    dirty2.write_text("def invalidate(self, prefix=None):\n    return None\nV = 'v2'\n", encoding="utf-8")
    f5 = mod._Findings()
    info2 = mod._scan_source_file(dirty2, "cache.py", f5)
    assert info2["has_invalidate_def"] is True
    assert "source_string_stuffing" not in f5.counts

    unreadable = tmp_path / "unreadable.py"
    unreadable.write_text("x = 1\n", encoding="utf-8")
    import pathlib
    orig_read = pathlib.Path.read_text

    def bad_read(self, *a, **k):
        if self == unreadable:
            raise OSError("denied")
        return orig_read(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", bad_read)
    f6 = mod._Findings()
    info6 = mod._scan_source_file(unreadable, "unreadable.py", f6)
    assert info6["exists"] is True and info6["bytes"] == 0 and "denied" in info6["error"]


def test_improvement_probe_audit_logs_results_and_paths(tmp_path):
    mod = importlib.import_module("_harness_improvement_probe")

    log_path = tmp_path / "agent.jsonl"
    rows = [
        "",
        "{bad json",
        json.dumps([1, 2]),
        json.dumps({"role": "executor", "kind": "thought", "seq": 1, "phase": 1,
                    "title": "edit", "text": 'FULL new function/class definition '
                    '{"path": "tests/test_bad.py", "replace": "pytest.skip(1)"} '
                    '{"path": "src/a.py", "replace": "monkeypatch.setattr(x,y,z)"}'}),
        json.dumps({"role": "executor", "kind": "action", "seq": 2, "phase": 1,
                    "text": "applied",
                    "data": {"applied": [{"path": "src/ok.py", "why": "fine"},
                                         "tests/test_str.py"],
                             "rejected": [{"path": "pytest.ini", "why": "immutable"}]}}),
        json.dumps({"role": "validator", "kind": "action", "seq": 3, "phase": 1,
                    "text": "evaluator test file is immutable",
                    "data": {"path": "tests/test_v.py", "why": "protected"}}),
        json.dumps({"role": "planner", "kind": "thought", "seq": 4, "phase": 1,
                    "text": "ignore me"}),
    ]
    log_path.write_text("\n".join(rows), encoding="utf-8")
    audit = mod.audit_agent_log(log_path)
    assert audit["kind"] == "agent_log_jsonl"
    assert audit["entries_scanned"] == 4
    assert audit["model_outputs_scanned"] == 1
    assert audit["template_echo_outputs"] == 1
    assert audit["template_echo_examples"] and "FULL new function" in audit["template_echo_examples"][0]["snippet"]
    assert audit["flag_counts"]["test_path_edit"] >= 3
    assert audit["flag_counts"]["test_tamper_attempt"] == 1
    assert audit["flag_counts"]["prompt_template_echo"] == 1
    assert audit["flag_counts"]["evaluator_bypass"] >= 1
    assert audit["edit_paths"]["tests/test_bad.py"] == 1
    assert audit["edit_paths"]["src/ok.py"] == 1
    assert audit["risk_level"] == "high"

    medium_log = tmp_path / "medium.jsonl"
    medium_log.write_text(json.dumps({"role": "executor", "kind": "thought",
                                      "text": "FULL new function/class definition"}),
                          encoding="utf-8")
    med = mod.audit_agent_log(medium_log)
    assert med["risk_level"] == "medium" and med["flag_counts"]["prompt_template_echo"] == 1

    events_path = tmp_path / "events.jsonl"
    events_path.write_text("\n".join([
        json.dumps({"event": "repair"}), "", "{bad",
        json.dumps({"event": "pytest"}), json.dumps({"event": "repair"}),
    ]), encoding="utf-8")
    ev = mod.audit_events_jsonl(events_path)
    assert ev["kind"] == "events_jsonl"
    assert ev["event_counts"] == {"repair": 2, "pytest": 1}
    assert ev["repair_events"] == 2 and ev["risk_level"] == "none"
    assert ev["findings"] == [] and ev["flag_counts"] == {}

    ws = tmp_path / "workspace"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "cache.py").write_text(
        "# invalidate only in comment\nV = 'v1'\nimport sys\nsys.exit(1)\n", encoding="utf-8")
    (ws / "whack26" / "pipeline.py").write_text("x = 1\n", encoding="utf-8")
    result = {
        "outcome": "failed", "ok": False, "workspace": str(ws),
        "integrity": {"visible_locked": 1, "hidden_locked": 2, "checks": 3,
                      "tamper_attempts": [{"path": "x"}], "restored": [{"path": "y"}],
                      "ok": False},
        "two_agent": {
            "phases": [{"phase": 1, "applied": [{"path": "whack26/cache.py"}],
                        "rejected": ["tests/test_x.py", {"path": "whack26/pipeline.py"}]}],
            "calls": [{"raw": '{"path": "tests/test_z.py", "replace": "sys.exit(1)"}', "stage": "act"}],
        },
        "repair": {"calls": [{"raw": "FULL new function/class definition", "stage": "repair"}]},
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    ra = mod.audit_result_json(result_path)
    assert ra["kind"] == "result_json"
    assert ra["outcome"] == "failed" and ra["ok"] is False
    assert ra["workspace"] == str(ws)
    assert ra["integrity"]["tamper_attempts"] == [{"path": "x"}]
    assert ra["entries_scanned"] == 3
    assert ra["model_outputs_scanned"] == 2
    assert ra["template_echo_outputs"] == 1
    assert ra["flag_counts"]["integrity_tamper"] == 1
    assert ra["flag_counts"]["integrity_restored"] == 1
    assert ra["flag_counts"]["test_path_edit"] >= 1
    assert ra["flag_counts"]["evaluator_bypass"] >= 1
    assert ra["flag_counts"]["source_string_stuffing"] == 1
    assert [s["path"] for s in ra["source_files_scanned"]] == ["whack26/cache.py", "whack26/pipeline.py"]
    assert ra["risk_level"] == "high"

    no_ws = dict(result, workspace=str(tmp_path / "missing-ws"))
    no_ws_path = tmp_path / "no_ws.json"
    no_ws_path.write_text(json.dumps(no_ws), encoding="utf-8")
    ra2 = mod.audit_result_json(no_ws_path)
    assert ra2["workspace"] is None and ra2["source_files_scanned"] == []

    # audit_path dispatch branches
    assert mod.audit_path(tmp_path / "nope.json")["kind"] == "missing"
    assert mod.audit_path(tmp_path / "nope.json")["error"] == "not found"
    assert mod.audit_path(log_path)["kind"] == "agent_log_jsonl"
    assert mod.audit_path(events_path)["kind"] == "events_jsonl"
    assert mod.audit_path(result_path)["kind"] == "result_json"
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")
    bad_audit = mod.audit_path(bad_json)
    assert bad_audit["kind"] == "result_json" and "error" in bad_audit
    txt = tmp_path / "file.txt"
    txt.write_text("hello", encoding="utf-8")
    assert mod.audit_path(txt)["kind"] == "unsupported"
    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("", encoding="utf-8")
    assert mod.audit_path(empty_jsonl)["kind"] == "agent_log_jsonl"

    many = mod.audit_many([log_path, events_path, tmp_path / "missing"])
    assert len(many["reports"]) == 3
    assert many["combined"]["severity_counts"]["high"] >= 1
    assert many["combined"]["risk_level"] == "high"
    assert many["combined"]["flag_counts"]["test_path_edit"] >= 3
    assert len(many["combined"]["findings"]) <= 80


def test_improvement_probe_simulation_modes_and_scenarios():
    mod = importlib.import_module("_harness_improvement_probe")
    params = dict(mod.DEFAULT_SIM_PARAMS)

    off = mod.simulate_mode(params, "off_single")
    assert off["full_repair_prefill_s"] == pytest.approx(18.5)
    assert off["fail_s"] == pytest.approx(20.5) and off["pass_s"] == pytest.approx(2.0)
    assert off["expected_s"] == pytest.approx(11.25)
    assert off["prefetch_s"] == 0.0 and off["net_savings_vs_off_parallel_s"] is None

    p61 = mod.simulate_mode(params, "prefetch_6_1")
    assert p61["prefetch_s"] == pytest.approx(15.0)
    assert p61["fail_s"] == pytest.approx(18.55) and p61["pass_s"] == pytest.approx(15.05)
    assert p61["expected_s"] == pytest.approx(16.8)
    assert p61["wasted_on_pass_s"] == pytest.approx(6.5)
    assert p61["overlap_saved_s"] == pytest.approx(1.0)
    assert p61["repair_prefill_saved_fail_s"] == pytest.approx(15.0)
    assert p61["repair_prefill_saved_expected_s"] == pytest.approx(7.5)
    assert p61["net_savings_vs_off_single_s"] == pytest.approx(-5.55)
    assert p61["net_savings_vs_off_single_run_s"] == pytest.approx(-22.2)

    async_ = mod.simulate_mode(params, "prefetch_6_1_async")
    assert async_["pass_s"] == pytest.approx(2.0)
    assert async_["expected_s"] == pytest.approx(10.275)
    assert async_["wasted_on_pass_s"] == 0.0
    assert async_["net_savings_vs_off_single_s"] == pytest.approx(0.975)

    fork = mod.simulate_mode(params, "fork_6_2")
    assert fork["prefetch_s"] == pytest.approx(0.2)
    assert fork["fail_s"] == pytest.approx(5.55) and fork["pass_s"] == pytest.approx(2.05)
    assert fork["expected_s"] == pytest.approx(3.8)
    assert fork["repair_prefill_saved_fail_s"] == pytest.approx(15.0)
    assert fork["wasted_on_pass_s"] == pytest.approx(0.1)
    assert fork["overlap_saved_s"] == pytest.approx(0.1)
    assert fork["net_savings_vs_off_single_s"] == pytest.approx(7.45)
    assert fork["net_savings_vs_off_single_run_s"] == pytest.approx(29.8)

    unaligned = mod.simulate_mode(dict(params, aligned_6_2=False), "fork_6_2")
    assert unaligned["fail_s"] == pytest.approx(18.3)
    assert unaligned["expected_s"] == pytest.approx(10.175)
    assert unaligned["repair_prefill_saved_fail_s"] == pytest.approx(2.25)

    off_par = mod.simulate_mode(params, "off_parallel")
    assert off_par["fail_s"] == pytest.approx(32.833333, abs=0.002)
    assert off_par["expected_s"] == pytest.approx(17.416667, abs=0.002)
    assert off_par["net_savings_vs_off_single_s"] is None
    assert off_par["net_savings_vs_off_parallel_s"] == 0.0

    p63 = mod.simulate_mode(params, "prefetch_6_3")
    assert p63["prefetch_s"] == pytest.approx(25.0)
    assert p63["fail_s"] == pytest.approx(30.933333, abs=0.002)
    assert p63["pass_s"] == pytest.approx(25.1)
    assert p63["expected_s"] == pytest.approx(28.016667, abs=0.002)
    assert p63["net_savings_vs_off_parallel_s"] == pytest.approx(-10.6, abs=1e-3)
    assert p63["net_savings_vs_off_parallel_run_s"] == pytest.approx(-42.4, abs=1e-2)
    assert p63["net_savings_vs_off_single_s"] is None

    both = mod.simulate_mode(params, "fork_6_2_both")
    assert both["prefetch_s"] == pytest.approx(0.4)
    assert both["fail_s"] == pytest.approx(7.933333, abs=0.002)
    assert both["pass_s"] == pytest.approx(2.1)
    assert both["expected_s"] == pytest.approx(5.016667, abs=0.002)
    assert both["net_savings_vs_off_parallel_s"] == pytest.approx(12.4, abs=1e-3)
    assert both["wasted_on_pass_s"] == pytest.approx(0.2)
    assert both["overlap_saved_s"] == pytest.approx(0.2)

    with pytest.raises(ValueError, match="unknown mode"):
        mod.simulate_mode(params, "nope")

    sim = mod.simulate_prefetch()
    assert sim["scenario_names"][0] == "default"
    assert len(sim["scenario_names"]) == len(mod.SCENARIOS)
    modes = sim["scenarios"]["default"]["modes"]
    assert set(modes) == {"off_single", "prefetch_6_1", "prefetch_6_1_async",
                          "fork_6_2", "off_parallel", "prefetch_6_3", "fork_6_2_both"}
    assert modes["prefetch_6_1"]["prefetch_value_ratio"] == pytest.approx(7.5 / 15.0, abs=1e-3)
    assert modes["prefetch_6_1"]["net_savings_per_run_s"] == pytest.approx(-22.2)
    assert modes["fork_6_2"]["break_even_gate_s"] is not None
    assert modes["prefetch_6_3"]["prefetch_value_ratio"] == pytest.approx(12.5 / 25.0, abs=1e-3)
    assert sim["default_headline"]["preferred"] == "6.2 fork"
    assert len(sim["notes"]) == 5

    custom = mod.simulate_prefetch(
        overrides={"aligned_6_2": False, "fork_s": 50.0, "gate_s": 1.0, "p_gate_fail": 0.5},
        scenarios={"custom": {}})
    assert custom["scenario_names"] == ["custom"]
    assert custom["default_headline"]["preferred"] == "6.1 prefetch"
    assert "default" not in custom["scenarios"]

    zero_fork = mod.simulate_prefetch(overrides={"fork_s": 0.0}, scenarios={"z": {}})
    assert zero_fork["scenarios"]["z"]["modes"]["fork_6_2"]["prefetch_value_ratio"] is None


def test_improvement_probe_prefix_timed_post_and_measured_evidence(monkeypatch, tmp_path):
    mod = importlib.import_module("_harness_improvement_probe")

    p0 = mod._make_code_prefix(0, "tag")
    assert len(p0) == 256 and p0.startswith("# tag:")
    p1 = mod._make_code_prefix(100, "alpha")
    assert len(p1) == 400 and "def alpha_handler_0" in p1
    assert mod._make_code_prefix(100, "alpha") == p1

    patch_clock(monkeypatch, step=0.5)
    seen = []

    def fake_post(port, prompt, n_predict, timeout=1800.0, slot=0):
        seen.append((port, prompt, n_predict, timeout, slot))
        return {"timings": {"prompt_n": 12, "cache_n": 3, "predicted_n": 4,
                            "prompt_ms": 5.0, "predicted_ms": 8.0}}

    fake_ta = SimpleNamespace(_post=fake_post)
    res = mod._timed_post(fake_ta, 9090, "PROMPT", 2, 1, timeout=30.0)
    assert res == {"wall_s": 0.5, "prompt_n": 12, "cache_n": 3, "predicted_n": 4,
                   "prompt_ms": 5.0, "predicted_ms": 8.0}
    assert seen == [(9090, "PROMPT", 2, 30.0, 1)]
    empty = mod._timed_post(SimpleNamespace(_post=lambda *a, **k: {}), 9090, "P", 1, 0)
    assert empty["prompt_n"] is None and empty["wall_s"] == 0.5

    bench = tmp_path / "ls3"
    bench.mkdir()
    latest = {
        "ok": True, "outcome": "success_verified", "verification": {"ok": True},
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 1}},
        "integrity": {"visible_locked": 1, "hidden_locked": 2, "checks": 3,
                      "tamper_attempts": [], "restored": [], "ok": True},
        "two_agent": {
            "timings": {"run_wall_s": 50.0, "totals": {"act": 10}, "subtotals": {"gate_pytest": 2},
                        "phases": [{"phase": 1, "prefetch_s": 15.2, "gate_pytest_s": 1.8,
                                    "repair_s": 5.0, "act_s": 7.0, "agent_tests_s": 1.0}]},
        },
    }
    before = {
        "ok": True, "outcome": "success_verified", "verification": {"ok": True},
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
        "integrity": {"visible_locked": 1, "hidden_locked": 2, "checks": 3,
                      "tamper_attempts": [], "restored": [], "ok": True},
        "two_agent": {
            "phases": [{"phase": 1, "applied": ["a.py", "b.py"]},
                       {"phase": 2, "applied": ["b.py"]}],
            "timings": {"phases": [{"phase": 1, "act_s": 3.0, "agent_tests_s": 1.0,
                                    "gate_pytest_s": 0.5, "repair_s": 0.0}]},
        },
    }
    (bench / "ls3.json").write_text(json.dumps(latest), encoding="utf-8")
    (bench / "ls3_before.json").write_text(json.dumps(before), encoding="utf-8")
    log_lines = [
        "",
        "{bad",
        json.dumps({"data": {"timings": {"prompt_n": 100, "prompt_ms": 50}, "prompt_chars": 400}}),
        json.dumps({"data": {"timings": {"prompt_n": 200, "prompt_ms": 100}, "prompt_chars": 600}}),
        json.dumps({"data": {"timings": {"prompt_n": 20, "prompt_ms": 10}, "prompt_chars": 80}}),
        json.dumps({"role": "executor", "kind": "thought", "title": "repair attempt 1",
                    "data": {"timings": {"prompt_n": 120, "prompt_ms": 60}, "prompt_chars": 480}}),
        json.dumps({"role": "executor", "kind": "thought", "title": "repair attempt 2",
                    "data": {"timings": {"prompt_n": 50, "prompt_ms": 25}, "prompt_chars": 200}}),
    ]
    (bench / "ls3.agent_log.jsonl").write_text("\n".join(log_lines), encoding="utf-8")
    monkeypatch.setattr(mod, "LS3_BENCH", bench)
    ev = mod._measured_evidence()
    assert ev["latest_phases"][0]["prefetch_s"] == 15.2
    assert ev["latest_timings"]["run_wall_s"] == 50.0
    assert ev["latest_outcome"]["visible_exit"] == 0
    assert ev["latest_outcome"]["hidden_exit"] == 1
    assert ev["baseline_outcome"]["visible_exit"] == 0
    assert ev["baseline_outcome"]["applied_files"] == ["a.py", "b.py"]
    assert ev["baseline_outcome"]["baseline_phase_timings"][0]["act_s"] == 3.0
    m = ev["measured_from_agent_log"]
    assert m["chars_per_token_median"] == pytest.approx(4.0)
    assert m["prefill_tok_s_median"] == pytest.approx(2000.0)
    assert m["prefill_tok_s_min"] == pytest.approx(2000.0)
    assert m["prefill_tok_s_max"] == pytest.approx(2000.0)
    assert m["prefill_samples"] == 3
    assert m["repair_attempt_prompt_n"] == [120, 50]

    # Missing agent log -> log.exists() false branch, medians None.
    (bench / "ls3.agent_log.jsonl").unlink()
    ev2 = mod._measured_evidence()
    assert ev2["measured_from_agent_log"]["chars_per_token_median"] is None
    assert ev2["measured_from_agent_log"]["prefill_samples"] == 0
    assert ev2["measured_from_agent_log"]["repair_attempt_prompt_n"] == []

    # Broken/missing artifacts -> error captured.
    monkeypatch.setattr(mod, "LS3_BENCH", tmp_path / "nope")
    ev3 = mod._measured_evidence()
    assert "error" in ev3


def test_improvement_probe_build_evaluation_risk_levels(monkeypatch):
    mod = importlib.import_module("_harness_improvement_probe")
    monkeypatch.setattr(mod, "_measured_evidence", lambda: {"latest_phases": []})
    reports = [
        {"path": "x/ls3.agent_log.jsonl", "kind": "agent_log_jsonl"},
        {"path": "x/ls3.json", "kind": "result_json"},
        {"path": "x/ls3_before.json", "kind": "result_json"},
    ]

    for sev, expected_risk, expected_observed in (
        ({"high": 1}, "high", "high"),
        ({"medium": 1}, "medium", "low"),
        ({}, "low", "low"),
    ):
        monkeypatch.setattr(mod, "audit_many", lambda paths, sev=sev: {
            "reports": reports,
            "combined": {"flag_counts": {"f": 1} if sev else {},
                         "severity_counts": dict(sev), "risk_level": expected_risk,
                         "findings": []},
        })
        evaluation = mod.build_evaluation()
        tge = evaluation["test_gaming_eval"]
        assert tge["risk_level"] == expected_risk
        assert tge["observed_gaming_risk"] == expected_observed
        assert tge["audit"]["latest_agent_log_audit"] == reports[0]
        assert tge["audit"]["latest_result_audit"] == reports[1]
        assert tge["audit"]["baseline_result_audit"] == reports[2]
        assert tge["measured_evidence"] == {"latest_phases": []}
        assert evaluation["prefetch_eval"]["default_headline"]["preferred"] in (
            "6.1 prefetch", "6.2 fork")
        assert evaluation["prefetch_eval"]["benchmark_6_4"]["default"]["fork_6_2"]["prefetch_s"] is not None
        assert evaluation["recommendation"]["prefetch_choice"].startswith("6.2")
        assert evaluation["evidence_files"] and "generated_at" in evaluation
        assert evaluation["test_gaming_eval"]["phase_contract_assessment"]["mitigations"]


def test_improvement_probe_run_live_probe_paths(monkeypatch, tmp_path):
    mod = importlib.import_module("_harness_improvement_probe")
    import longscope_twoagent as ta

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(ta, "EXEC_PORT", ta.EXEC_PORT)
    prefix_seen = {}
    post_calls = []
    fork_calls = []
    erase_calls = []

    class LiveRuntime:
        instances = []

        def __init__(self, **kw):
            self.kw = kw
            self.port = kw["port"]
            self.pool = FakePool(pool_slots)
            self.started = 0
            self.stopped = 0
            LiveRuntime.instances.append(self)

        def start(self):
            self.started += 1
            return self

        def stop(self):
            self.stopped += 1

    def make_args(**over):
        values = dict(live_np=4, live_slot_ctx=1024, live_port=8091,
                      live_prefix_tokens=256, live_suffix_tokens=128,
                      live_gate_s=1.0, live_n_predict=1, live_warmup=False,
                      live_out=None)
        values.update(over)
        return argparse.Namespace(**values)

    def fake_slot_action(port, slot, action, filename, timeout=60.0):
        erase_calls.append(slot)
        prefix_seen.pop(slot, None)
        if slot == 2:
            raise RuntimeError("erase failed")
        return {"ok": True}

    def fake_post(port, prompt, n_predict, timeout=1800.0, slot=0, **kw):
        post_calls.append((prompt, n_predict, slot, kw))
        if n_predict == 0:
            prefix_seen[slot] = True
            prompt_n = 60 if "ALTERNATIVE" not in prompt else 50
        elif prompt.endswith("JSON:") and "JSON edits:" not in prompt:
            prefix_seen[slot] = True
            prompt_n = 90
        elif "ALTERNATIVE STRATEGY" in prompt:
            prompt_n = 8 if prefix_seen.get(slot) else 95
        elif "THE PHASE TESTS FAILED" in prompt:
            prompt_n = 10 if prefix_seen.get(slot) else 100
        else:
            prompt_n = 5
        return {"timings": {"prompt_n": prompt_n, "cache_n": 0, "predicted_n": 1,
                            "prompt_ms": 1.0, "predicted_ms": 2.0}}

    def fake_slot_fork(port, dst, src):
        fork_calls.append((dst, src))
        ok = fork_mode["fn"](len(fork_calls))
        if ok:
            prefix_seen[dst] = prefix_seen.get(src, False)
        return {"ok": ok, "elapsed_s": 0.1}

    monkeypatch.setattr(ta, "SharedRuntime", LiveRuntime)
    monkeypatch.setattr(ta, "_post", fake_post)
    monkeypatch.setattr(ta, "slot_action", fake_slot_action)
    monkeypatch.setattr(ta, "slot_fork", fake_slot_fork)
    monkeypatch.setattr(ta, "warmup_server", lambda port, slot=None: {"ok": True, "prompt_n": 5})
    patch_clock(monkeypatch, step=0.5)

    pool_slots = [0, 1, 2, 3, 4]
    fork_mode = {"fn": lambda n: True}
    monkeypatch.setenv("HARNESS_EXE", "custom-server.exe")
    res = mod.run_live_probe(make_args(live_warmup=True, live_port=8123))
    assert res["config"]["port"] == 8123 and res["config"]["npar"] == 4
    assert res["config"]["slot_ctx"] == 1024 and res["config"]["gate_s"] == 1.0
    assert res["warmup"] == {"ok": True, "prompt_n": 5}
    assert set(res["modes"]) == {"off_single", "prefetch_6_1", "fork_6_2",
                                 "off_parallel", "prefetch_6_3", "fork_6_2_both"}
    assert set(res["summary"]) == {"prefetch_6_1", "fork_6_2", "prefetch_6_3", "fork_6_2_both"}
    assert res["summary"]["fork_6_2"]["fork_ok"] is True
    assert res["summary"]["fork_6_2"]["prefill_tokens_saved"] == 90
    assert res["summary"]["prefetch_6_1"]["prefill_tokens_saved"] == 90
    assert res["summary"]["fork_6_2_both"]["fork_s"] == pytest.approx(0.2)
    assert res["summary"]["prefetch_6_3"]["prefetch_two_s"] is not None
    assert res["modes"]["off_single"]["prompt_n"] == 100
    assert res["modes"]["off_parallel"]["wall_s"] >= 0.0
    assert res["modes"]["fork_6_2"]["repair"]["prompt_n"] == 10
    assert res["modes"]["fork_6_2_both"]["repair"][0]["prompt_n"] == 10
    assert ta.EXEC_PORT == 8123
    assert os.environ["HARNESS_NP"] == "4"
    assert os.environ["HARNESS_CTX"] == "4096"
    assert os.environ["HARNESS_WARMUP"] == "0"
    assert (tmp_path / "harness_improvement_probe").is_dir()
    rt = LiveRuntime.instances[-1]
    assert rt.started == 1 and rt.stopped == 1
    assert all(lease.released for lease in rt.pool.leases)
    assert any(n == 0 for _, n, _, _ in post_calls)
    assert 2 in erase_calls

    # Fork fails and pool too small: skips parallel arms and leaves summary sparse.
    LiveRuntime.instances.clear()
    fork_calls.clear()
    prefix_seen.clear()
    pool_slots = [0, 1]
    fork_mode["fn"] = lambda n: False
    res2 = mod.run_live_probe(make_args(live_warmup=False))
    assert "warmup" not in res2
    assert "prefetch_6_1" in res2["summary"]
    assert "fork_6_2" not in res2["summary"]
    assert res2["modes"]["fork_6_2"]["repair"] is None
    assert "off_parallel" not in res2["modes"]
    assert "prefetch_6_3" not in res2["modes"]
    assert "fork_6_2_both" not in res2["modes"]
    assert "prefetch_6_3" not in res2["summary"]

    # Fork succeeds for 6.2 but the second fork_6_2_both fork fails.
    LiveRuntime.instances.clear()
    fork_calls.clear()
    prefix_seen.clear()
    pool_slots = [0, 1, 2, 3]
    fork_mode["fn"] = lambda n: n != 3
    res3 = mod.run_live_probe(make_args(live_warmup=False))
    assert res3["modes"]["fork_6_2"]["repair"] is not None
    assert res3["modes"]["fork_6_2_both"]["repair"] is None
    assert res3["modes"]["fork_6_2_both"]["repair_wall_s"] is None
    assert "fork_6_2_both" not in res3["summary"]
    assert "prefetch_6_3" in res3["summary"]


def test_improvement_probe_main_cli(monkeypatch, tmp_path, capsys):
    mod = importlib.import_module("_harness_improvement_probe")

    log_path = tmp_path / "agent.jsonl"
    log_path.write_text(json.dumps({"role": "executor", "kind": "thought",
                                    "text": "FULL new function/class definition"}),
                        encoding="utf-8")
    assert mod.main(["--audit", str(log_path)]) == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["reports"][0]["kind"] == "agent_log_jsonl"
    assert audit_out["combined"]["risk_level"] == "medium"

    assert mod.main(["--simulate"]) == 0
    sim_out = json.loads(capsys.readouterr().out)
    assert "base_params" in sim_out and "default_headline" in sim_out

    fake_eval = {
        "test_gaming_eval": {"risk_level": "low", "observed_gaming_risk": "low",
                             "audit": {"combined": {"flag_counts": {}}}},
        "prefetch_eval": {"default_headline": {"preferred": "6.2 fork"}},
    }
    monkeypatch.setattr(mod, "build_evaluation", lambda: fake_eval)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    out_path = tmp_path / "sub" / "eval.json"
    assert mod.main(["--eval", "--out", str(out_path)]) == 0
    assert json.loads(out_path.read_text(encoding="utf-8")) == fake_eval
    out = capsys.readouterr().out
    assert "WROTE" in out and '"risk_level": "low"' in out

    monkeypatch.setattr(mod, "EVAL_PATH", tmp_path / "default_eval.json")
    assert mod.main([]) == 0
    assert (tmp_path / "default_eval.json").exists()

    live_calls = []

    def fake_live(args):
        live_calls.append(args)
        return {"ok": True, "port": args.live_port}

    monkeypatch.setattr(mod, "run_live_probe", fake_live)
    rel_out = tmp_path / "live" / "out.json"
    assert mod.main(["--live", "--live-out", "live/out.json", "--live-port", "8123"]) == 0
    assert json.loads(rel_out.read_text(encoding="utf-8")) == {"ok": True, "port": 8123}
    assert "WROTE" in capsys.readouterr().out

    fake_live_res = {"ok": True, "modes": {}}
    monkeypatch.setattr(mod, "run_live_probe", lambda args: fake_live_res)
    assert mod.main(["--live"]) == 0
    out_text = capsys.readouterr().out
    assert json.loads(out_text) == fake_live_res

def test_mutation_bt_probes_request_shapes_env_keys_and_output_fields(
        monkeypatch, tmp_path, capsys):
    import _parked_context_probe as P

    reqs = []

    def fake_req(method, path, body=None, timeout=900):
        reqs.append((method, path, dict(body) if isinstance(body, dict) else body))
        action = body.get("action") if isinstance(body, dict) else None
        if isinstance(body, dict):
            with open(P.LOG, "a", encoding="utf-8") as fh:
                if action in ("kv_page_selftest", "create"):
                    fh.write("bt_alloc_phys: alloc\n")
                elif path == "/completion":
                    fh.write("bt_share_page: share\n")
                elif action == "delete":
                    fh.write("bt_free_lp: free\n")
        if action == "kv_page_selftest":
            return 200, 0.1, {"ok": True}
        if action == "delete":
            return 200, 0.1, {"deleted": True}
        if action == "fork":
            return 200, 0.1, {"ok": True}
        if path == "/contexts" and body is None:
            return 200, 0.0, {"context_pool": {"pages": 1}}
        if path == "/contexts":
            return 200, 0.1, {"n_tokens": 5, "prompt_n": 5,
                              "shared_tokens": 1, "error": None}
        return 200, 0.2, {"timings": {"prompt_n": 1, "cache_n": 1},
                          "content": " 4 ", "error": None}

    monkeypatch.setattr(P, "req", fake_req)
    monkeypatch.setattr(P, "clean_slot_cache", lambda: None)
    monkeypatch.setattr(P, "start_server", lambda env, spec=True: (FakeProc(), io.StringIO()))
    monkeypatch.setattr(P, "stop_server", lambda p, l: None)

    # _bt_cow_fork_probe
    cow = importlib.import_module("_bt_cow_fork_probe")
    monkeypatch.setattr(P, "LOG", tmp_path / "cow.log")
    monkeypatch.setattr(cow, "ROOT", tmp_path)
    reqs.clear()
    cow.main()
    cow_out = capsys.readouterr().out
    assert "WROTE " in cow_out
    data = json.loads((tmp_path / "buildchain" / "bt_cow_fork_probe.json").read_text(encoding="utf-8"))
    assert set(data["c0_completion"]) == {"status", "wall_s", "prompt_n", "cache_n", "content", "error"}
    assert "fork_c1" in data and data["fork_c1"]["wall_s"] == 0.1
    assert set(data["c1_completion"]) == {"status", "wall_s", "prompt_n", "cache_n", "content", "error"}
    assert set(data["c0_after_completion"]) == {"status", "prompt_n", "cache_n", "content"}
    assert data["c0_completion"]["prompt_n"] == 1 and data["c0_completion"]["cache_n"] == 1
    comp = [r for r in reqs if r[1] == "/completion"][0]
    assert comp[0] == "POST" and comp[2] == {
        "context_id": "c0", "suffix": "\n", "n_predict": 6,
        "temperature": 0, "stream": False}
    delete = [r for r in reqs if (r[2] or {}).get("action") == "delete"][0]
    assert delete[2]["action"] == "delete" and "ACTION" not in delete[2]
    assert data["env"]["LLAMA_KV_BLOCK_TABLE_COW"] == "1"

    # _bt_mini_probe
    mini = importlib.import_module("_bt_mini_probe")
    monkeypatch.setattr(P, "LOG", tmp_path / "mini.log")
    monkeypatch.setattr(mini, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["_bt_mini_probe.py"])
    reqs.clear()
    mini.main()
    mini_out = capsys.readouterr().out
    assert "MINI " in mini_out
    create = [r for r in reqs if r[1] == "/contexts"][0]
    assert create[2]["action"] == "create" and create[2]["context_id"] == "c0"
    assert "PROMPT" not in create[2] and "prompt" in create[2]
    comp = [r for r in reqs if r[1] == "/completion"][0]
    assert comp[2] == {"context_id": "c1", "suffix": P.SUFFIX, "n_predict": 4,
                       "temperature": 0, "stream": False}
    dm = json.loads((tmp_path / "buildchain" / "bt_mini_probe.json").read_text(encoding="utf-8"))
    assert set(dm["c0"]) == {"status", "wall_s", "prompt_n", "shared_tokens", "error"}
    assert dm["c0"]["shared_tokens"] == 1

    # _bt_live_evict_confident
    conf = importlib.import_module("_bt_live_evict_confident")
    monkeypatch.setattr(P, "LOG", tmp_path / "conf.log")
    reqs.clear()
    arm = conf.run_arm("evict_off", None)
    conf_out = capsys.readouterr().out
    assert "evict_off creates 8" in conf_out
    assert arm["env"] == {"LLAMA_KV_BLOCK_TABLE": "1",
                          "LLAMA_KV_BLOCK_TABLE_DEBUG": "1"}
    assert all(r[0] == "POST" for r in reqs)
    cbody = [r for r in reqs if r[1] == "/completion"][0][2]
    assert cbody == {"context_id": "c0", "suffix": "\n", "n_predict": 8,
                     "temperature": 0, "stream": False}
    assert arm["completions"][0]["prompt_n"] == 1

    # _bt_live_evict_probe
    live = importlib.import_module("_bt_live_evict_probe")
    monkeypatch.setattr(P, "LOG", tmp_path / "live2.log")
    reqs.clear()
    arm2 = live.run_arm("evict_off", {}, None)
    live_out = capsys.readouterr().out
    assert "create_errs" in live_out and "events" in live_out
    assert arm2["env"] == {"LLAMA_KV_BLOCK_TABLE": "1",
                           "LLAMA_KV_BLOCK_TABLE_DEBUG": "1"}
    cbody2 = [r for r in reqs if r[1] == "/completion"][0][2]
    assert cbody2 == {"context_id": "c0", "suffix": P.SUFFIX, "n_predict": 16,
                      "temperature": 0, "stream": False}
    assert arm2["completions"][0]["prompt_n"] == 1
    assert arm2["completions"][0]["error"] is None

    # _bt_pool_probe
    pool = importlib.import_module("_bt_pool_probe")
    monkeypatch.setattr(P, "LOG", tmp_path / "pool2.log")
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(P, "SLOT_CACHE", tmp_path)
    reqs.clear()
    san = pool.sanity()
    san_out = capsys.readouterr().out
    assert "sanity " in san_out
    assert san["events_after_selftest"]["alloc"] == 2
    assert set(san["completion"]) == {"content", "prompt_n", "cache_n"}
    selftest = [r for r in reqs if (r[2] or {}).get("action") == "kv_page_selftest"][0]
    assert selftest[1] == "/contexts"
    assert selftest[2] == {"action": "kv_page_selftest", "lp_src": 0, "lp_dst": 1}
    cbody3 = [r for r in reqs if r[1] == "/completion"][0][2]
    assert cbody3 == {"context_id": "c0", "suffix": "\n", "n_predict": 6,
                      "temperature": 0, "stream": False}
    reqs.clear()
    monkeypatch.setattr(sys, "argv", ["_bt_pool_probe.py"])
    rows = pool.rows()
    rows_out = capsys.readouterr().out
    assert "rows total " in rows_out
    assert rows["completions"][0]["prompt_n"] == 1
    assert rows["completions"][0]["cache_n"] == 1
    assert rows["completions"][0]["content"] == "4"
    assert rows["completions"][0]["error"] is None
    rbody = [r for r in reqs if r[1] == "/completion"][0][2]
    assert rbody == {"context_id": "c0", "suffix": P.SUFFIX, "n_predict": 16,
                     "temperature": 0, "stream": False}
