"""CPU-only CLI/bench/probe script tests for tools/*.py.

Covers the non-underscore benchmark, probe and reporting scripts without a GPU,
model server, network or real subprocess launches.  All subprocess/urlopen/time
calls are replaced with deterministic fakes and output writes under
results/, buildchain/ and agent/results/ are redirected to tmp_path.
"""
from __future__ import annotations

import ast
import builtins
import importlib.util
import io
import itertools
import json
import os
import py_compile
import runpy
import subprocess
import sys
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
# Modules under test hardcode the real repository root; include it so the
# sandbox still redirects their output when tests run from a mutmut copy.
REAL_ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")

SCRIPTS = [
    "analyze_ops.py",
    "analyze_orders.py",
    "api_index_probe.py",
    "append_probe.py",
    "bench_ab.py",
    "bench_context.py",
    "bench_context_speed.py",
    "bench_harness_primed.py",
    "bench_model.py",
    "bench_mtp.py",
    "bench_overhead.py",
    "bench_parity.py",
    "bench_phase0.py",
    "bench_ple.py",
    "bench_prefill.py",
    "bench_qwen4.py",
    "bench_raw.py",
    "bench_topk.py",
    "bench_ubctl.py",
    "bench_var.py",
    "cache_ab.py",
    "chat_probe.py",
    "compare_t240.py",
    "debug_overlap.py",
    "design_efficacy.py",
    "finish_t240_fast.py",
    "gen_configs.py",
    "mem_probe.py",
    "ppl_compare.py",
    "prefix_probe.py",
    "prompt_overlap.py",
    "qsa_ab.py",
    "qsa_logits.py",
    "qsa_probe.py",
    "qsa_recall.py",
    "qsa_repoqa.py",
    "qwen4_profile.py",
    "qwen4_t240.py",
    "qwen4_task.py",
    "radix_prefix_bench.py",
    "switch_prefill_probe.py",
    "testdev_agent.py",
]

_LOAD_COUNTER = itertools.count()


# ===========================================================================
# Shared CPU-only fakes / helpers
# ===========================================================================

class FakeResponse:
    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self._body = body if isinstance(body, bytes) else str(body).encode("utf-8")

    def read(self, n=-1):
        if n is None or n < 0:
            return self._body
        return self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakePopen:
    def __init__(self, rec, cmd, *args, **kw):
        self.env = rec
        self.cmd = [str(c) for c in cmd]
        self.kwargs = kw
        self.pid = rec.next_pid()
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.wait_calls = []
        self.poll_calls = []
        self._polls = list(rec.popen_poll_sequence)
        out = kw.get("stdout")
        if out is not None and hasattr(out, "write"):
            try:
                out.write(rec.popen_log_text)
                if hasattr(out, "flush"):
                    out.flush()
            except Exception:
                pass
        rec.popens.append(self)

    def poll(self):
        self.poll_calls.append(1)
        if self._polls:
            val = self._polls.pop(0)
            self.returncode = val
            return val
        if self.env.popen_poll_exit is not None:
            self.returncode = self.env.popen_poll_exit
            return self.returncode
        return None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        wt = self.env.wait_timeout
        if wt is True:
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        if isinstance(wt, int) and not isinstance(wt, bool) and wt > 0:
            self.env.wait_timeout = wt - 1
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        self.returncode = 0
        return 0


class PathRedirect:
    def __init__(self, tmp_path):
        self.root = tmp_path / "_redirected"
        self.prefixes = []
        for base in (ROOT, REAL_ROOT):
            for rel in ("results", "buildchain", "agent/results"):
                self.prefixes.append((base / rel, Path(rel)))
        self.norm_prefixes = [
            (os.path.normcase(os.path.abspath(str(p))), rel) for p, rel in self.prefixes
        ]

    def map(self, path, for_write=False):
        try:
            raw = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else None
        except Exception:
            raw = None
        if raw is None:
            return path
        if not os.path.isabs(raw):
            return Path(raw) if isinstance(path, (str, os.PathLike)) else path
        norm = os.path.normcase(os.path.abspath(raw))
        for npre, relroot in self.norm_prefixes:
            if norm == npre or norm.startswith(npre + os.sep):
                rel = os.path.relpath(norm, npre)
                mapped = self.root / relroot / rel
                if for_write:
                    mapped.parent.mkdir(parents=True, exist_ok=True)
                return mapped
        return Path(raw) if isinstance(path, (str, os.PathLike)) else path


class CliEnv:
    def __init__(self, monkeypatch, tmp_path):
        self.mp = monkeypatch
        self.tmp = tmp_path
        self.clock = 1000.0
        self.time_step = 1.0
        self.popens = []
        self.run_calls = []
        self.urlopen_calls = []
        self.sleeps = []
        self._pid = 5000
        self.popen_log_text = (
            "0.0 I Flash Attention over K/V rows enabled\n"
            "0.0 I resolve_fused_ops: kv_rows\n"
            "0.0 W kv_unified true\n"
            "0.0 I QSA_KERNEL dense path\n"
        )
        self.popen_poll_exit = None
        self.popen_poll_sequence = []
        self.wait_timeout = False
        self.health_fail = False
        self.health_status = 200
        self.health_raise = False
        self.props = {}
        self.props_error = None
        self.completion_queue = None
        self.default_completion = {"content": "ok", "timings": {}}
        self.completion_error = None
        self.urlopen_hook = None
        self.run_queue = None
        self.run_result = None
        self.run_handler = None
        self.redirect = PathRedirect(tmp_path)
        self.read_text_override = {}
        self.rglob_override = None
        self.exists_override = None

    # -- helpers ------------------------------------------------------------
    def next_pid(self):
        self._pid += 1
        return self._pid

    def redirect_path(self, path):
        return self.redirect.map(path, for_write=True)

    def write_redirected(self, path, text):
        mapped = self.redirect.map(path, for_write=True)
        mapped.write_text(text, encoding="utf-8")
        return mapped

    def read_redirected(self, path):
        mapped = self.redirect.map(path)
        return mapped.read_text(encoding="utf-8")

    def set_read_text_override(self, suffix, content):
        self.read_text_override[suffix.replace("\\", "/")] = content

    def fake_time(self):
        self.clock += self.time_step
        return self.clock

    def fake_sleep(self, sec):
        self.sleeps.append(sec)
        self.clock += self.time_step * max(1.0, float(sec))

    def open_handler(self, cmd, kw):
        if self.run_handler is not None:
            return self.run_handler(cmd, kw)
        item = self.run_result
        if self.run_queue:
            item = self.run_queue.pop(0) if isinstance(self.run_queue, list) else self.run_queue
        if callable(item):
            item = item(cmd, kw)
        if isinstance(item, BaseException):
            raise item
        if item is None:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if isinstance(item, dict):
            return subprocess.CompletedProcess(
                cmd, item.get("returncode", 0),
                item.get("stdout", ""), item.get("stderr", ""))
        if isinstance(item, str):
            return subprocess.CompletedProcess(cmd, 0, item, "")
        return item

    def fake_urlopen(self, url_or_req, timeout=None, *args, **kw):
        request_obj = url_or_req if isinstance(url_or_req, urllib.request.Request) else None
        url = request_obj.full_url if request_obj else str(url_or_req)
        data = request_obj.data if request_obj else None
        self.urlopen_calls.append({
            "url": url, "data": data, "timeout": timeout, "request": request_obj,
        })
        if self.urlopen_hook is not None:
            res = self.urlopen_hook(url, data, timeout, request_obj)
            if res is not None:
                return res
        path = urllib.parse.urlparse(url).path
        if path.endswith("/health"):
            if self.health_raise:
                raise OSError("connection refused")
            return FakeResponse(self.health_status, b"{}")
        if path.endswith("/props"):
            if self.props_error is not None:
                raise RuntimeError(self.props_error)
            return FakeResponse(200, json.dumps(self.props).encode("utf-8"))
        if self.completion_error is not None:
            raise self.completion_error
        item = self.default_completion
        if self.completion_queue is not None:
            if self.completion_queue:
                item = self.completion_queue.pop(0)
            else:
                item = self.default_completion
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, (dict, list)):
            body = json.dumps(item).encode("utf-8")
        elif isinstance(item, bytes):
            body = item
        else:
            body = str(item).encode("utf-8")
        return FakeResponse(200, body)

    # -- installation -------------------------------------------------------
    def install(self):
        mp = self.mp
        mp.setattr(time, "time", self.fake_time)
        mp.setattr(time, "sleep", self.fake_sleep)

        def fake_popen(cmd, *a, **kw):
            return FakePopen(self, cmd, *a, **kw)

        mp.setattr(subprocess, "Popen", fake_popen)
        mp.setattr(subprocess, "run", lambda cmd, *a, **kw: (
            self.run_calls.append({"cmd": [str(c) for c in cmd], "kwargs": kw}),
            self.open_handler([str(c) for c in cmd], kw),
        )[1])
        mp.setattr(urllib.request, "urlopen", self.fake_urlopen)

        redir = self.redirect
        cli = self
        orig_open = builtins.open
        orig_path_open = Path.open
        orig_mkdir = Path.mkdir
        orig_exists = Path.exists
        orig_is_file = Path.is_file
        orig_is_dir = Path.is_dir
        orig_stat = Path.stat
        orig_rglob = Path.rglob
        orig_read_text = Path.read_text

        def patched_open(file, mode="r", *a, **kw):
            if isinstance(file, (str, bytes, os.PathLike)):
                write = isinstance(mode, str) and any(c in mode for c in "wax+")
                mapped = redir.map(file, for_write=write)
                return orig_open(mapped, mode, *a, **kw)
            return orig_open(file, mode, *a, **kw)

        def patched_path_open(self, mode="r", *a, **kw):
            write = isinstance(mode, str) and any(c in mode for c in "wax+")
            mapped = redir.map(self, for_write=write)
            return orig_path_open(mapped, mode, *a, **kw)

        def patched_mkdir(self, *a, **kw):
            mapped = redir.map(self, for_write=True)
            return orig_mkdir(mapped, *a, **kw)

        def override_for(path):
            if cli.exists_override is None:
                return None
            return cli.exists_override(path)

        def patched_exists(self):
            ov = override_for(self)
            if ov is not None:
                return ov
            return orig_exists(redir.map(self))

        def patched_is_file(self):
            ov = override_for(self)
            if ov is not None:
                return ov
            return orig_is_file(redir.map(self))

        def patched_is_dir(self):
            return orig_is_dir(redir.map(self))

        def patched_stat(self, *a, **kw):
            return orig_stat(redir.map(self), *a, **kw)

        def patched_read_text(self, *a, **kw):
            norm = str(self).replace("\\", "/")
            for suffix, content in cli.read_text_override.items():
                if norm.endswith(suffix):
                    return content
            return orig_read_text(self, *a, **kw)

        def patched_rglob(self, pattern, *a, **kw):
            if cli.rglob_override is not None:
                result = cli.rglob_override(self, pattern)
                if result is not None:
                    return iter(result)
            return orig_rglob(self, pattern, *a, **kw)

        mp.setattr(builtins, "open", patched_open)
        mp.setattr(Path, "open", patched_path_open)
        mp.setattr(Path, "mkdir", patched_mkdir)
        mp.setattr(Path, "exists", patched_exists)
        mp.setattr(Path, "is_file", patched_is_file)
        mp.setattr(Path, "is_dir", patched_is_dir)
        mp.setattr(Path, "stat", patched_stat)
        mp.setattr(Path, "rglob", patched_rglob)
        mp.setattr(Path, "read_text", patched_read_text)

    def close(self):
        pass


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    # The GUI venv (used to run the full suite including Qt tests) does not
    # ship psutil; mem_probe imports it at module load.  Provide a tiny stub
    # only when the real package is absent so the suite runs in both venvs.
    try:
        import psutil  # noqa: F401
    except ModuleNotFoundError:
        fake_ps = types.ModuleType("psutil")
        fake_ps.Process = lambda pid: types.SimpleNamespace(
            io_counters=lambda: types.SimpleNamespace(read_bytes=0, read_count=0),
            memory_info=lambda: types.SimpleNamespace(rss=0, private=0))
        fake_ps.virtual_memory = lambda: types.SimpleNamespace(available=0)
        monkeypatch.setitem(sys.modules, "psutil", fake_ps)
    env = CliEnv(monkeypatch, tmp_path)
    env.install()
    yield env
    env.close()


def load_script(name):
    """Import a guarded script as a fresh module without running __main__.

    The module name matches the file stem so mutmut's trampoline keys line up
    with the expected ``module.function`` keys.
    """
    path = TOOLS / name
    mod_name = path.stem
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cli(monkeypatch, name, args=(), run_name="__main__"):
    """Run a CLI script as a normal module, then execute its __main__ guard.

    This preserves ``SystemExit``/argv behaviour while keeping function
    ``__module__`` values equal to the script stem (needed by mutmut).
    """
    path = TOOLS / name
    monkeypatch.setattr(sys, "argv", [str(path), *[str(a) for a in args]])
    mod = load_script(name)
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


def json_lines(text):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                pass
    return out


def make_prompt_dir(base: Path, prompts):
    base.mkdir(parents=True, exist_ok=True)
    for i, messages in enumerate(prompts):
        (base / f"prompt_{i:04d}.json").write_text(
            json.dumps(messages), encoding="utf-8")
    return base


# ===========================================================================
# Compile + AST coverage for every script
# ===========================================================================

@pytest.mark.parametrize("script", SCRIPTS)
def test_script_py_compile(script, tmp_path):
    src = TOOLS / script
    assert src.is_file()
    cfile = tmp_path / (script + "c")
    py_compile.compile(str(src), cfile=str(cfile), doraise=True)
    assert cfile.exists()


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_ast_parse(script):
    tree = ast.parse((TOOLS / script).read_text(encoding="utf-8-sig"))
    assert tree.body
    assert any(isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef)) for n in tree.body)


# ===========================================================================
# analyze_ops.py
# ===========================================================================

def test_analyze_ops_groups_and_skips_bad_rows(cli_env, monkeypatch, capsys, tmp_path):
    csv_path = tmp_path / "ops.csv"
    csv_path.write_text(
        "op,total_ms,share_pct,calls\n"
        "MUL_MAT,100.0,50.0,10\n"
        "FLASH_ATTN,50.0,25.0,5\n"
        "GET_ROWS,20.0,10.0,4\n"
        "RMS_NORM,10.0,5.0,2\n"
        "ROPE,5.0,2.5,1\n"
        "SOFT_MAX,3.0,1.5,1\n"
        "ADD,2.0,1.0,1\n"
        "SCALE,1.0,0.5,1\n"
        "CUSTOM_OP,0.5,0.25,1\n"
        "BAD,notanumber,1,1\n",
        encoding="utf-8",
    )
    run_cli(monkeypatch, "analyze_ops.py", [csv_path])
    out = capsys.readouterr().out
    assert "op" in out and "ms/call" in out
    assert "MUL_MAT" in out and "CUSTOM_OP" in out
    assert "BAD" not in out
    lines = out.splitlines()
    # sorted descending by total_ms
    op_order = [l.split()[0] for l in lines[1:10]]
    assert op_order[0] == "MUL_MAT"
    assert op_order.index("FLASH_ATTN") < op_order.index("GET_ROWS")
    # grouped view covers every classification branch
    for label in ("matmul", "attention", "get_rows (PLE/embd)", "norm", "rope",
                  "softmax", "elementwise", "other: CUSTOM_OP"):
        assert label in out
    assert "100.0 ms" in out


def test_analyze_ops_empty_csv(cli_env, monkeypatch, capsys, tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("op,total_ms,share_pct,calls\n", encoding="utf-8")
    run_cli(monkeypatch, "analyze_ops.py", [csv_path])
    out = capsys.readouterr().out
    assert "--- grouped" in out
    assert "matmul" not in out


# ===========================================================================
# analyze_orders.py
# ===========================================================================

def test_analyze_orders_helpers_and_load(cli_env, tmp_path):
    mod = load_script("analyze_orders.py")
    assert mod.block_key("TASK SPEC: x") == "spec"
    assert mod.block_key("TARGET FILES list") == "targets"
    assert mod.block_key("FILE: a.py") == "file"
    assert mod.block_key("This file does not exist") == "instr"
    assert mod.block_key("THE VISIBLE TESTS STILL FAIL") == "failure"
    assert mod.block_key("random block") == "other"
    assert mod.lcp("abcdef", "abcxyz") == 3
    assert mod.lcp("abc", "abc") == 3
    assert mod.lcp("", "abc") == 0

    d = make_prompt_dir(tmp_path / "dumps", [
        [{"content": "SYS"}, {"content": "TASK SPEC: a\n\nMODEL-AUTHORED PLAN: p"}],
        [{"content": "SYS"}],
    ])
    (d / "ignore.json").write_text("[]", encoding="utf-8")
    rows = mod.load(d)
    assert len(rows) == 2
    assert rows[0][0] == "SYS"
    assert rows[0][1] == ["TASK SPEC: a", "MODEL-AUTHORED PLAN: p"]
    assert rows[1] == ("SYS", [""])

    rendered_legacy = mod.render("S", ["MODEL-AUTHORED PLAN: p", "TASK SPEC: a"], mod.ORDERS["legacy"])
    assert rendered_legacy.startswith("S\nTASK SPEC: a")
    rendered_unknown = mod.render("S", ["mystery", "TASK SPEC: a"], mod.ORDERS["legacy"])
    assert rendered_unknown == "S\nTASK SPEC: a\n\nmystery"


def test_analyze_orders_main_reports_all_orderings(cli_env, monkeypatch, capsys, tmp_path):
    d = make_prompt_dir(tmp_path / "dumps", [
        [{"content": "SYS"},
         {"content": "TASK SPEC: task\n\nFILE: a.py\n\nCURRENT CONTENT\ncode1"}],
        [{"content": "SYS"},
         {"content": "TASK SPEC: task\n\nFILE: a.py\n\nCURRENT CONTENT\ncode2"}],
        [{"content": "SYS"},
         {"content": "TASK SPEC: task\n\nFILE: a.py\n\nCURRENT CONTENT\ncode1"}],
    ])
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "analyze_orders.py", [d])
    out = capsys.readouterr().out
    assert "requests 3" in out
    for name in ("legacy", "stable_first", "content_last", "failure_last",
                 "stable_plus_content_last"):
        assert name in out
    assert "prefill saved" in out
    assert "Note: 'share'" in out


# ===========================================================================
# api_index_probe.py
# ===========================================================================

def test_api_index_probe_helpers_inline_and_cli(cli_env, tmp_path, capsys, monkeypatch):
    mod = load_script("api_index_probe.py")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text(
        '"""mod doc"""\n'
        'def alpha(x, y=1):\n    """Alpha does a thing that has a really long description beyond seventy chars for truncation."""\n'
        '    return x\n'
        'async def beta():\n    pass\n'
        'class Gamma:\n'
        '    """Gamma doc"""\n'
        '    def m1(self):\n        """method doc"""\n'
        '    async def m2(self):\n        pass\n'
        'class NoDoc:\n'
        '    def n(self):\n        pass\n',
        encoding="utf-8")
    (ws / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    (ws / "notes.txt").write_text("def nope(): pass\n", encoding="utf-8")
    (ws / "empty.py").write_text("x = 1\n", encoding="utf-8")

    idx = mod.api_index(ws, ["a.py", "bad.py", "notes.txt", "missing.py", "empty.py"])
    assert idx.startswith("API INDEX (signatures from the current files):\n")
    assert "  a.py:" in idx
    assert "    def alpha(x, y=1)  # Alpha does a thing" in idx
    assert "    def beta()" in idx
    assert "    class Gamma  # Gamma doc" in idx
    assert "      def m1(self)  # method doc" in idx
    assert "      def m2(self)" in idx
    assert "    class NoDoc" in idx
    assert "bad.py" not in idx
    assert "notes.txt" not in idx
    assert "empty.py" not in idx
    assert idx.endswith("\n\n")

    assert mod.api_index(ws, ["empty.py"]) == ""
    limited = mod.api_index(ws, ["a.py"], max_defs_per_file=2)
    assert limited.count("def ") == 2
    assert "Gamma" not in limited

    run_cli(monkeypatch, "api_index_probe.py", [ws, "a.py"])
    out = capsys.readouterr().out
    assert "chars " in out and "~tokens " in out
    assert "API INDEX" in out


# ===========================================================================
# append_probe.py
# ===========================================================================

def test_append_probe_helpers(cli_env, tmp_path, monkeypatch):
    mod = load_script("append_probe.py")
    p1 = tmp_path / "one.py"
    p2 = tmp_path / "two.py"
    p1.write_text("abc", encoding="utf-8")
    p2.write_text("defg", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", [p1, p2, tmp_path / "missing.py"])
    assert mod.corpus(0) == ""
    assert mod.corpus(5) == "abc\n\n"
    chunk = "abc\n\ndefg"
    assert mod.corpus(20) == (chunk * 3)[:20]

    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 2.0
    assert mod.wait_health(timeout=3) is False
    assert len(cli_env.sleeps) >= 1

    cli_env.completion_queue = [{
        "timings": {"prompt_n": 12, "prompt_per_second": 123.45},
    }]
    res = mod.ask("hello")
    assert res == {"wall_s": 2.0, "prompt_n": 12, "prefill_tok_s": 123.5}
    body = json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))
    assert body["prompt"] == "hello" and body["cache_prompt"] is True
    assert body["n_predict"] == 8 and body["temperature"] == 0.0
    # missing timings fall through to None / 0.0
    cli_env.completion_queue = [{"timings": {}}]
    res2 = mod.ask("x")
    assert res2["prompt_n"] is None and res2["prefill_tok_s"] == 0.0


def test_append_probe_main_success_and_flags(cli_env, monkeypatch, capsys, tmp_path):
    mod = load_script("append_probe.py")
    monkeypatch.setenv("AP_BASE_CHARS", "120")
    monkeypatch.setenv("AP_CTK", "q4_0")
    monkeypatch.setenv("AP_CTV", "q4_1")
    mod.BASE_CHARS = 120
    cli_env.completion_queue = [
        {"timings": {"prompt_n": 100, "prompt_per_second": 10.0}},
        {"timings": {"prompt_n": 3, "prompt_per_second": 20.0}},
        {"timings": {"prompt_n": 1, "prompt_per_second": 30.0}},
        {"timings": {"prompt_n": 0, "prompt_per_second": 40.0}},
    ]
    assert mod.main() == 0
    out = capsys.readouterr().out
    payload = json.loads(out.strip().splitlines()[-1])
    assert payload["base_chars"] == 120
    assert [c["label"] for c in payload["calls"]] == [
        "base", "base+t1", "base+t1+t2", "base+t1+t2 again"]
    assert payload["calls"][1]["prompt_n"] == 3
    proc = cli_env.popens[0]
    assert proc.cmd[0].endswith("llama-server.exe")
    assert "-ctk" in proc.cmd and proc.cmd[proc.cmd.index("-ctk") + 1] == "q4_0"
    assert proc.cmd[proc.cmd.index("-ctv") + 1] == "q4_1"
    assert proc.terminated and proc.wait_calls == [30]
    # Kept in tmp_path, not the real buildchain
    assert cli_env.redirect.map(ROOT / "buildchain" / "append-probe.log").exists()


def test_append_probe_main_server_fail_and_wait_timeout(cli_env, monkeypatch, capsys):
    mod = load_script("append_probe.py")
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    assert mod.main() == 1
    out = capsys.readouterr().out
    assert json.loads(out.strip()) == {"ok": False, "err": "server failed"}
    assert cli_env.popens[0].terminated

    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.wait_timeout = True
    mod.BASE_CHARS = 10
    cli_env.completion_queue = [
        {"timings": {"prompt_n": 1}}, {"timings": {"prompt_n": 1}},
        {"timings": {"prompt_n": 1}}, {"timings": {"prompt_n": 1}},
    ]
    assert mod.main() == 0
    assert cli_env.popens[0].killed


# ===========================================================================
# bench_ab.py
# ===========================================================================

def test_bench_ab_run_once(cli_env, monkeypatch):
    mod = load_script("bench_ab.py")
    calls = []

    def fake_run(cfg):
        calls.append(cfg)
        if cfg["label"].startswith("bad"):
            return {"ok": False}
        return {"ok": True, "prefill_tok_s": 10.0, "decode_tok_s": 2.0, "wall_s": 1.5}

    monkeypatch.setattr(mod.bm, "run", fake_run)
    r = mod.run_once({"label": "x", "ctx": 10}, "ours", "exe1")
    assert r == {"prefill": 10.0, "decode": 2.0, "wall": 1.5}
    assert calls[0]["exe_path"] == "exe1" and calls[0]["label"] == "x-ours"
    assert calls[0]["ctx"] == 10
    assert mod.run_once({"label": "bad"}, "ours", "exe1") is None


def test_bench_ab_main_default_arms_paired_delta(cli_env, monkeypatch, capsys, tmp_path):
    cfg_file = tmp_path / "cfgs.json"
    cfg_file.write_text(json.dumps([{"label": "m1"}]), encoding="utf-8")
    monkeypatch.setenv("AB_CONFIGS", str(cfg_file))
    monkeypatch.setenv("AB_REPS", "2")
    import bench_model as bm
    vals = iter([
        ("m1-ours", 100.0, 20.0, 4.0), ("m1-base", 80.0, 10.0, 2.0),
        ("m1-ours", 110.0, 22.0, 5.0), ("m1-base", 90.0, 11.0, 2.5),
    ])

    def fake_run(cfg):
        label, p, d, w = next(vals)
        assert cfg["label"] == label
        return {"ok": True, "prefill_tok_s": p, "decode_tok_s": d, "wall_s": w}

    monkeypatch.setattr(bm, "run", fake_run)
    run_cli(monkeypatch, "bench_ab.py")
    out = json.loads(capsys.readouterr().out.strip())
    assert out["label"] == "m1" and out["reps"] == 2
    assert out["arms"]["ours"] == {"n": 2, "prefill": 105.0, "decode": 21.0, "wall": 4.5}
    assert out["arms"]["base"] == {"n": 2, "prefill": 85.0, "decode": 10.5, "wall": 2.25}
    delta = out["paired_delta_pct"]["base_vs_ours"]
    assert delta["prefill"] == -19.1
    assert delta["decode"] == -50.0
    assert delta["wall"] == -50.0


def test_bench_ab_main_custom_arms_failure_and_single_arm(cli_env, monkeypatch, capsys, tmp_path):
    cfg_file = tmp_path / "cfgs.json"
    cfg_file.write_text(json.dumps([
        {"label": "x", "arms": {"a": "pa", "b": "pb", "c": "pc"}},
        {"label": "y", "arms": {"only": "po"}},
    ]), encoding="utf-8")
    monkeypatch.setenv("AB_CONFIGS", str(cfg_file))
    monkeypatch.setenv("AB_REPS", "1")
    import bench_model as bm

    def fake_run(cfg):
        if cfg["label"] == "x-a":
            return {"ok": True, "prefill_tok_s": 10.0, "decode_tok_s": 5.0, "wall_s": 2.0}
        if cfg["label"] == "x-b":
            return {"ok": False}
        if cfg["label"] == "x-c":
            return {"ok": True, "prefill_tok_s": 12.0, "decode_tok_s": 4.0, "wall_s": 3.0}
        return {"ok": True, "prefill_tok_s": 7.0, "decode_tok_s": 1.0, "wall_s": 1.0}

    monkeypatch.setattr(bm, "run", fake_run)
    run_cli(monkeypatch, "bench_ab.py")
    rows = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.strip()]
    x = rows[0]
    assert x["arms"]["b"] == {"n": 0}
    assert "paired_delta_pct" not in x  # not all arms succeeded
    y = rows[1]
    assert y["arms"]["only"]["n"] == 1
    assert "paired_delta_pct" not in y  # only one arm


# ===========================================================================
# bench_context.py
# ===========================================================================

def test_bench_context_success_and_props(cli_env, capsys, monkeypatch):
    cli_env.props = {"default_generation_settings": {"n_ctx": 65536}}
    run_cli(monkeypatch, "bench_context.py")
    out = capsys.readouterr().out
    rows = json_lines(out)
    assert len(rows) == 5
    assert [r["ctx"] for r in rows] == [32768, 65536, 131072, 262144, 524288]
    assert all(r["ok"] for r in rows)
    assert rows[0]["n_ctx"] == 65536
    assert len(cli_env.popens) == 5
    first = cli_env.popens[0]
    assert first.cmd[first.cmd.index("-c") + 1] == "32768"
    assert "--alias" in first.cmd and "qwen4-ctx" in first.cmd
    assert all(p.terminated and p.wait_calls == [20] for p in cli_env.popens)
    assert cli_env.redirect.map(ROOT / "results" / "qwen4_ctx_524288.log").exists()


def test_bench_context_props_fallback_and_error(cli_env, capsys, monkeypatch):
    # No default_generation_settings -> top-level n_ctx
    cli_env.props = {"n_ctx": 4096}
    run_cli(monkeypatch, "bench_context.py")
    rows = json_lines(capsys.readouterr().out)
    assert all(r["n_ctx"] == 4096 for r in rows)

    cli_env.popens.clear()
    cli_env.urlopen_calls.clear()
    cli_env.props_error = "boom-" + "x" * 300
    run_cli(monkeypatch, "bench_context.py")
    rows = json_lines(capsys.readouterr().out)
    assert all("props_error" in r for r in rows)
    assert all(len(r["props_error"]) <= 120 for r in rows)


def test_bench_context_health_fail_and_exit(cli_env, capsys, monkeypatch):
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    run_cli(monkeypatch, "bench_context.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 5
    assert all(r["ok"] is False for r in rows)
    assert all(p.terminated for p in cli_env.popens)

    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.popen_poll_exit = 7
    run_cli(monkeypatch, "bench_context.py")
    rows = json_lines(capsys.readouterr().out)
    assert all(r["ok"] is False and r["exit"] == 7 for r in rows)


def test_bench_context_wait_timeout_kills(cli_env, capsys, monkeypatch):
    cli_env.wait_timeout = True
    run_cli(monkeypatch, "bench_context.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 5 and all(r["ok"] for r in rows)
    assert all(p.killed for p in cli_env.popens)


# ===========================================================================
# bench_context_speed.py
# ===========================================================================

def test_bench_context_speed_success(cli_env, capsys, monkeypatch, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n" * 50, encoding="utf-8")
    (src / "b.py").write_text("y = 2\n" * 50, encoding="utf-8")
    cli_env.rglob_override = lambda p, pat: sorted(src.glob("*.py")) if p.name == "whack26" else None
    cli_env.default_completion = {
        "timings": {
            "prompt_n": 100, "prompt_per_second": 55.5,
            "predicted_per_second": 12.3, "draft_n_accepted": 7, "draft_n": 10,
        }
    }
    run_cli(monkeypatch, "bench_context_speed.py")
    out = capsys.readouterr().out
    assert "HEALTH True" in out
    rows = json_lines(out)
    assert [r["target_chars"] for r in rows] == [32000, 128000, 480000]
    assert all(r["prompt_n"] == 100 for r in rows)
    assert rows[0]["draft_accept"] == 7 and rows[0]["draft_n"] == 10
    proc = cli_env.popens[0]
    assert proc.cmd[proc.cmd.index("-c") + 1] == "131072"
    assert proc.terminated
    assert cli_env.redirect.map(ROOT / "results" / "qwen4_context_speed.log").exists()


def test_bench_context_speed_health_fail_exit_and_timeout(cli_env, capsys, monkeypatch):
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "bench_context_speed.py")
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "HEALTH False" in out
    assert cli_env.popens[0].terminated

    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"timings": {}}
    cli_env.wait_timeout = True
    run_cli(monkeypatch, "bench_context_speed.py")
    assert cli_env.popens[0].killed

    # Process exits early before health is ready
    cli_env.popens.clear()
    cli_env.popen_poll_exit = 9
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "bench_context_speed.py")
    assert "HEALTH False" in capsys.readouterr().out


# ===========================================================================
# bench_harness_primed.py
# ===========================================================================

def test_bench_harness_primed_build_prefix(cli_env, tmp_path, monkeypatch):
    mod = load_script("bench_harness_primed.py")
    root = tmp_path / "root"
    repo = tmp_path / "repo"
    tasks = tmp_path / "tasks"
    (repo).mkdir()
    (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "x.pyc").write_text("x", encoding="utf-8")
    (tasks / "ls3" / "visible").mkdir(parents=True)
    (tasks / "ls3" / "visible" / "test_a.py").write_text("def test_a(): assert True\n", encoding="utf-8")
    (root / "results").mkdir(parents=True)

    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod.lt, "REPO", repo)
    monkeypatch.setattr(mod.lt, "TASKS", tasks)
    monkeypatch.setattr(mod.lt, "EXCLUDE", ["__pycache__", "*.pyc"])
    monkeypatch.setattr(mod.lt, "load_task", lambda name: {
        "spec": ["line1", "line2"], "phases": [{"id": "p1"}], "files": ["mod.py"],
    })
    monkeypatch.setattr(mod.lt, "TASKS", tasks)
    monkeypatch.setattr(mod.ta, "pack", lambda ws, files: "PACK[{}]".format(",".join(files)))
    monkeypatch.setattr(mod.ta, "pack_list", lambda task: ["mod.py", "second.py"])
    monkeypatch.setattr(mod.ta, "module_manifest", lambda ws: "MANIFEST\n")
    monkeypatch.setattr(mod.ta, "api_index", lambda ws, files: "API\n")
    monkeypatch.setattr(mod.ta, "EXECUTOR_SYS", "EXEC SYS")

    prefix, meta, td = mod.build_harness_prefix()
    try:
        assert prefix.startswith("EXEC SYS")
        assert "MANIFEST" in prefix and "PACK[mod.py,second.py]" in prefix
        assert "TASK:\nline1\nline2" in prefix
        assert "planned_phases" in meta and meta["planned_phases"] == 1
        assert meta["task"] == "ls3"
        assert meta["prefix_chars"] == len(prefix)
        assert meta["packed_files"] == ["mod.py", "second.py"]
        assert meta["workspace"] == str(td / "ws")
        assert (td / "ws" / "mod.py").exists()
        assert not (td / "ws" / "__pycache__").exists()
        assert (td / "ws" / "tests" / "test_ls_visible_test_a.py").exists()
        assert meta["planned_phases"] == 1
    finally:
        import shutil
        shutil.rmtree(td, ignore_errors=True)

    # A valid ls3_design_v5.json overrides the planned phases
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "ls3_design_v5.json").write_text(json.dumps({
        "two_agent": {"plan": {"phases": [{"id": "a"}, {"id": "b"}]}},
    }), encoding="utf-8")
    prefix2, meta2, td2 = mod.build_harness_prefix()
    try:
        assert meta2["planned_phases"] == 2
        assert "{'id': 'a'}" in prefix2 or '"id": "a"' in prefix2
    finally:
        import shutil
        shutil.rmtree(td2, ignore_errors=True)


class _FakeRuntime:
    def __init__(self, slot_save_dir, ctx=32768, npar=1, port=8123):
        self.slot_save_dir = slot_save_dir
        self.ctx = ctx
        self.npar = npar
        self.port = port
        self.started = 0
        self.stopped = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1


def test_bench_harness_primed_main_projection_and_warning(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("bench_harness_primed.py")
    td = tmp_path / "work_td"
    td.mkdir()
    (td / "keep.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(mod, "build_harness_prefix", lambda: (
        "PREFIX", {"task": "ls3", "prefix_chars": 6}, td))
    rt = _FakeRuntime(tmp_path / "slots")
    rt.slot_save_dir.mkdir()
    class FakeSR:
        @staticmethod
        def from_env(log=None):
            assert log == tmp_path / "srvlog"
            return rt
    monkeypatch.setattr(mod.ta, "SharedRuntime", FakeSR)

    def prime(port, slot, prefix, basefile):
        (rt.slot_save_dir / basefile).write_bytes(b"x" * 1024)
        return {"ok": True, "prompt_n": 10, "prime_s": 1.2, "save_s": 0.3}

    def restore(port, slot, basefile):
        return {"ok": True, "elapsed_s": 0.1 * slot}

    def run_branch(port, slot, prefix, suffix, decode):
        assert decode == 4
        return {"slot": slot, "wall_s": 2.0 + slot, "prompt_n": 20 + slot, "prompt_ms": 100.0}

    monkeypatch.setattr(mod.ta, "prime_base_slot", prime)
    monkeypatch.setattr(mod.ta, "restore_base_slot", restore)
    monkeypatch.setattr(mod, "run_branch", run_branch)
    out = tmp_path / "out" / "results.json"
    argv = ["--branches", "2,,3", "--decode", "4", "--out", str(out), "--log", str(tmp_path / "srvlog")]
    assert mod.main(argv) == 0
    output = capsys.readouterr().out
    assert "HARNESS CONTEXT" in output and "WARNING: primed prompt_n 10" in output
    assert "wrote" in output
    assert rt.started == 1 and rt.stopped == 1
    assert not td.exists()  # temp workspace cleaned up
    assert not list(rt.slot_save_dir.glob("*.bin"))
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["context"]["task"] == "ls3"
    arms = data["results"]
    # 2 k-values * 2 arms + 2 radix projections
    assert len(arms) == 6
    assert [r["arm"] for r in arms[:4]] == ["baseline", "primed", "baseline", "primed"]
    assert [r["branches"] for r in arms[:4]] == [2, 2, 3, 3]
    primed = arms[1]
    assert primed["prefix_tokens_measured"] == 10
    assert primed["slot_file_mb"] == 0.0  # 1024 bytes rounds to 0.0 MB
    assert primed["restores"][0]["slot"] == 1
    assert primed["prime"]["ok"] is True
    radix = arms[4]
    assert radix["arm"] == "radix" and radix["projection"] is True
    assert radix["speedup_primed_vs_baseline"] == round(arms[0]["wall_s"] / primed["wall_s"], 2)
    assert radix["wall_s_projected"] == round(1.2 + max(2.0, 3.0), 3)
    assert radix["suffix_prompt_tokens_est"] == [20, 21]


def test_bench_harness_primed_main_prime_failure_skips_radix(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("bench_harness_primed.py")
    td = tmp_path / "td2"
    td.mkdir()
    monkeypatch.setattr(mod, "build_harness_prefix", lambda: (
        "P", {"task": "ls3"}, td))
    rt = _FakeRuntime(tmp_path / "slots2")
    rt.slot_save_dir.mkdir()
    class FakeSR:
        @staticmethod
        def from_env(log=None):
            return rt
    monkeypatch.setattr(mod.ta, "SharedRuntime", FakeSR)
    monkeypatch.setattr(mod.ta, "prime_base_slot", lambda *a: {"ok": False, "error": "bad"})
    monkeypatch.setattr(mod.ta, "restore_base_slot", lambda *a: {"ok": True})
    monkeypatch.setattr(mod, "run_branch", lambda *a: {
        "slot": a[1], "wall_s": 1.0, "prompt_n": None, "prompt_ms": None})
    out = tmp_path / "res2.json"
    assert mod.main(["--branches", "2", "--out", str(out), "--log", str(tmp_path / "l")]) == 0
    assert "WARNING" not in capsys.readouterr().out
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [r["arm"] for r in data["results"]] == ["baseline", "primed"]
    primed = data["results"][1]
    assert primed["prefix_tokens_measured"] == 0
    assert primed["estimated_prefix_kv_saved_mb"] is None
    assert primed["slot_file_mb"] is None
    assert primed["restores"] == []
    assert rt.stopped == 1


def test_bench_harness_primed_parse_args_defaults(cli_env, tmp_path, monkeypatch):
    mod = load_script("bench_harness_primed.py")
    captured = {}
    def fake_build():
        return "P", {"task": "ls3"}, tmp_path
    class Stop(Exception):
        pass
    class FakeSR:
        @staticmethod
        def from_env(log=None):
            captured["log"] = log
            raise Stop()
    monkeypatch.setattr(mod, "build_harness_prefix", fake_build)
    monkeypatch.setattr(mod.ta, "SharedRuntime", FakeSR)
    with pytest.raises(Stop):
        mod.main([])
    assert captured["log"] == Path(mod.__dict__["ROOT"]) / "buildchain" / "primed_harness_bench" / "server"
    assert (ROOT / "buildchain" / "primed_harness_bench" / "results.json").name == "results.json"


# ===========================================================================
# bench_model.py
# ===========================================================================

def test_bench_model_corpus_and_wait_health(cli_env, tmp_path, monkeypatch):
    mod = load_script("bench_model.py")
    p = tmp_path / "src.py"
    p.write_text("ABCDE", encoding="utf-8")
    empty = tmp_path / "empty.py"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC_FILES", [p, tmp_path / "missing.py"])
    assert mod.corpus(0) == ""
    assert mod.corpus(12) == ("ABCDE" * 3)[:12]
    monkeypatch.setattr(mod, "SRC_FILES", [empty])
    assert mod.corpus(10) == ""

    class Proc:
        def __init__(self, rc=None):
            self.rc = rc
        def poll(self):
            return self.rc

    log = tmp_path / "srv.log"
    log.write_text("x" * 1000 + "TAIL", encoding="utf-8")
    assert mod.wait_health(Proc(1), log, timeout=10) == (False, ("x" * 1000 + "TAIL")[-600:])
    assert mod.wait_health(Proc(1), tmp_path / "missing.log", timeout=10) == (False, "process exited")
    assert mod.wait_health(Proc(None), log, timeout=10) == (True, "")
    cli_env.health_raise = True
    cli_env.time_step = 1.0
    assert mod.wait_health(Proc(None), log, timeout=5) == (False, "health timeout")
    assert len(cli_env.sleeps) >= 1


def test_bench_model_start_coresident_success_and_failure(cli_env, monkeypatch, capsys):
    mod = load_script("bench_model.py")
    c = {"label": "planner", "coresident": {
        "exe_path": str(ROOT / "fake" / "srv.exe"),
        "model": "m.gguf",
        "ngl": 50, "ctx": 4096, "ub": 64, "b": 512,
    }}
    proc, fh = mod.start_coresident(c, {"PATH": "x"})
    try:
        assert proc.cmd[proc.cmd.index("-ngl") + 1] == "50"
        assert proc.cmd[proc.cmd.index("-c") + 1] == "4096"
        assert proc.cmd[proc.cmd.index("-ub") + 1] == "64"
        assert proc.cmd[proc.cmd.index("-b") + 1] == "512"
        assert proc.cmd[-1] == str(mod.PORT + 2)
        assert cli_env.popens[-1] is proc
    finally:
        fh.close()

    cli_env.popen_poll_exit = 3
    with pytest.raises(RuntimeError, match="coresident model failed to load"):
        mod.start_coresident({"label": "bad", "coresident": {
            "exe_path": str(ROOT / "fake" / "srv.exe"), "model": "m.gguf"}},
            {"PATH": "x"})
    assert cli_env.popens[-1].killed


def test_bench_model_run_defaults_and_all_options(cli_env, tmp_path, monkeypatch):
    mod = load_script("bench_model.py")
    cli_env.default_completion = {
        "content": "hello world",
        "timings": {
            "prompt_n": 10, "prompt_per_second": 100.0,
            "predicted_per_second": 20.0, "predicted_n": 5,
        },
    }
    res = mod.run({"label": "def", "model": "m.gguf"})
    assert res["ok"] is True
    assert res["prefill_tok_s"] == 100.0 and res["decode_tok_s"] == 20.0
    assert res["content_head"] == "hello world"
    assert len(res["content_sha"]) == 16
    proc = cli_env.popens[0]
    assert proc.cmd[proc.cmd.index("-ngl") + 1] == "99"
    assert proc.cmd[proc.cmd.index("-c") + 1] == "32768"
    assert proc.cmd[proc.cmd.index("-ub") + 1] == "2048"
    assert "--spec-type" not in proc.cmd
    assert str(mod.OURS) == proc.cmd[0]
    assert "--lazy-mode" not in proc.cmd

    # Exercise every optional config branch
    cli_env.popens.clear()
    cli_env.urlopen_calls.clear()
    cli_env.completion_queue = [
        {"timings": {}},  # prime call
        {"content": "done", "timings": {"prompt_n": 5}},
    ]
    c = {
        "label": "full", "model": "m.gguf", "exe_path": str(tmp_path / "e.exe"),
        "exe": "base", "ngl": 12, "ctx": 2048, "ctk": "f16", "ctv": "f16",
        "ub": 64, "b": 128, "load_mode": "mmap", "ple": "p.gguf", "kvu": True,
        "spec": "draft-mtp", "draft_n": 5, "draft_p_min": 0.25,
        "threads": 8, "topk": 4, "env": {"FOO": 123},
        "prime": True, "chars": 10, "n_predict": 7, "req_draft_n": 2,
    }
    res2 = mod.run(c)
    assert res2["ok"] is True and res2["content_head"] == "done"
    proc2 = cli_env.popens[0]
    assert proc2.cmd[0] == str(tmp_path / "e.exe")
    assert proc2.cmd[proc2.cmd.index("-lm") + 1] == "mmap"
    assert proc2.cmd[proc2.cmd.index("--ple") + 1] == "p.gguf"
    assert "--kv-unified" in proc2.cmd
    assert proc2.cmd[proc2.cmd.index("--spec-draft-n-max") + 1] == "5"
    assert proc2.cmd[proc2.cmd.index("--spec-draft-p-min") + 1] == "0.25"
    assert proc2.cmd[proc2.cmd.index("-t") + 1] == "8"
    assert "qwen4exp.expert_used_count=int:4" in proc2.cmd
    assert proc2.kwargs["env"]["FOO"] == "123"
    # first completion is prime (n_predict 1), second is the measured request
    assert len(cli_env.urlopen_calls) >= 2
    prime_body = json.loads(cli_env.urlopen_calls[-2]["data"].decode("utf-8"))
    body = json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))
    assert prime_body["n_predict"] == 1 and prime_body["cache_prompt"] is True
    assert body["n_predict"] == 7 and body["cache_prompt"] is True
    assert "Continue the code:" in body["prompt"]
    assert body["speculative.n_max"] == 2


def test_bench_model_run_error_paths_and_coresident(cli_env, tmp_path, monkeypatch):
    mod = load_script("bench_model.py")
    # process exits during health wait
    cli_env.popen_poll_exit = 1
    bad = mod.run({"label": "bad", "model": "m.gguf"})
    assert bad["ok"] is False and "error" in bad

    # HTTP error from completion is reported as a result
    cli_env.popen_poll_exit = None
    def hook(url, data, timeout, req):
        if url.endswith("/completion"):
            raise urllib.error.HTTPError(url, 400, "bad request", {}, io.BytesIO(b"invalid field"))
        return None
    cli_env.urlopen_hook = hook
    bad2 = mod.run({"label": "http", "model": "m.gguf"})
    assert bad2["ok"] is False
    assert bad2["error"] == "HTTP 400: invalid field"

    # coresident launches and is terminated even when the main server fails
    cli_env.urlopen_hook = None
    cli_env.popen_poll_exit = stage = 2
    co_closed = []
    class FH(io.StringIO):
        def close(self):
            co_closed.append(True)
            super().close()
    co_proc = types.SimpleNamespace(cmd=["co"], terminated=False, killed=False,
                                    wait_calls=[], wait=lambda timeout=None: 0,
                                    terminate=lambda: setattr(co_proc, "terminated", True))
    monkeypatch.setattr(mod, "start_coresident", lambda c, env: (co_proc, FH()))
    cli_env.popen_poll_exit = 9  # main server fails
    res = mod.run({"label": "co", "model": "m.gguf", "coresident": {"exe_path": "x", "model": "y"}})
    assert res["ok"] is False
    assert co_proc.terminated and co_closed == [True]

    # wait timeout triggers kill
    cli_env.popen_poll_exit = None
    cli_env.wait_timeout = True
    cli_env.default_completion = {"content": "ok", "timings": {}}
    res3 = mod.run({"label": "wt", "model": "m.gguf"})
    assert res3["ok"] is True
    assert cli_env.popens[-1].killed


def test_bench_model_main_matrix(cli_env, tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "matrix.json"
    cfg.write_text(json.dumps([{"label": "one", "model": "m.gguf"}]), encoding="utf-8")
    monkeypatch.setenv("MATRIX_CONFIGS", str(cfg))
    cli_env.default_completion = {
        "content": "ok", "timings": {"prompt_per_second": 1.0, "predicted_per_second": 2.0},
    }
    run_cli(monkeypatch, "bench_model.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 1 and rows[0]["label"] == "one" and rows[0]["ok"] is True


# ===========================================================================
# bench_mtp.py
# ===========================================================================

def test_bench_mtp_top_level_all_depths(cli_env, monkeypatch, capsys):
    cli_env.completion_queue = [
        {"timings": {"draft_n": 10, "draft_n_accepted": 7, "prompt_n": 1,
                     "predicted_per_second": 3.0, "prompt_per_second": 4.0}},
        {"timings": {"draft_n": 0, "draft_n_accepted": 2}},
        {"timings": {"draft_n": None, "draft_n_accepted": 2}},
        {"timings": {"draft_n": 5, "draft_n_accepted": None}},
        {"timings": {"draft_n": 4, "draft_n_accepted": 0}},
    ]
    ns = run_cli(monkeypatch, "bench_mtp.py")
    out = capsys.readouterr().out
    rows = json_lines(out)
    assert [r["depth"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[0]["acceptance"] == 0.7
    assert rows[1]["acceptance"] is None
    assert rows[2]["acceptance"] is None
    assert rows[3]["acceptance"] is None
    assert rows[4]["acceptance"] == 0.0
    assert len(cli_env.popens) == 5
    for i, p in enumerate(cli_env.popens, 1):
        assert p.cmd[p.cmd.index("--spec-draft-n-max") + 1] == str(i)
        assert p.terminated and p.wait_calls == [20]
        assert cli_env.redirect.map(ROOT / "results" / f"mtp_depth_{i}.log").exists()
    # Also exercise wait_health helper directly through the returned namespace
    cli_env.health_raise = False
    class P:
        def poll(self): return None
    assert ns["wait_health"](P(), timeout=5) is True
    class PExit:
        def poll(self): return 2
    assert ns["wait_health"](PExit(), timeout=5) is False


def test_bench_mtp_server_fail_and_timeout(cli_env, monkeypatch, capsys):
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    run_cli(monkeypatch, "bench_mtp.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 5
    assert all(r["ok"] is False and r["error"] == "server failed" for r in rows)
    assert all(p.terminated for p in cli_env.popens)

    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.wait_timeout = True
    cli_env.default_completion = {"timings": {"draft_n": 1, "draft_n_accepted": 1}}
    run_cli(monkeypatch, "bench_mtp.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 5 and all(r["acceptance"] == 1.0 for r in rows)
    assert all(p.killed for p in cli_env.popens)


# ===========================================================================
# bench_overhead.py
# ===========================================================================

def test_bench_overhead_corpus_health_and_run(cli_env, tmp_path, monkeypatch):
    mod = load_script("bench_overhead.py")
    p = tmp_path / "a.py"
    p.write_text("0123456789", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", [p, tmp_path / "missing.py"])
    assert mod.corpus(5) == "01234"
    assert mod.corpus(25) == ("0123456789" * 3)[:25]
    assert mod.corpus(0) == ""

    cli_env.health_raise = False
    class Prog:
        def poll(self): return None
    assert mod.wait_health(Prog(), timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 5.0
    assert mod.wait_health(Prog(), timeout=2) is False

    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.completion_queue = [
        {"tokens_predicted": 10, "timings": {
            "prompt_n": 200, "prompt_per_second": 100.0,
            "predicted_per_second": 20.0}},
        {"tokens_predicted": 0, "timings": {}},
    ]
    out = mod.run(256, [100, 200], n_predict=16)
    assert out["ub"] == 256 and out["ok"] is True
    r0, r1 = out["rows"]
    assert r0["chars"] == 100 and r0["prompt_n"] == 200 and r0["gen"] == 10
    assert r0["wall_s"] == 1.0
    assert r0["model_s"] == round(200 / 100.0 + 10 / 20.0, 2)
    assert r0["overhead_s"] == round(1.0 - r0["model_s"], 2)
    assert r0["prefill_ms_per_tok"] == 10.0
    assert r0["prefill_tok_s"] == 100.0 and r0["decode_tok_s"] == 20.0
    assert r1["prefill_ms_per_tok"] is None and r1["model_s"] == 0.0
    proc = cli_env.popens[0]
    assert proc.cmd[proc.cmd.index("-ub") + 1] == "256"
    assert "GGML_HIP_MMQ" not in proc.kwargs["env"]
    comps = [c for c in cli_env.urlopen_calls if c["data"] is not None]
    req0 = json.loads(comps[0]["data"].decode("utf-8"))
    assert req0["n_predict"] == 16 and req0["cache_prompt"] is False


def test_bench_overhead_run_failure_timeout_and_main(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("bench_overhead.py")
    cli_env.popen_poll_exit = 4
    assert mod.run(128, [10]) == {"ub": 128, "ok": False}

    cli_env.popen_poll_exit = None
    cli_env.default_completion = {"tokens_predicted": 1, "timings": {"prompt_per_second": 2.0}}
    cli_env.wait_timeout = True
    out = mod.run(128, [10], n_predict=4)
    assert out["ok"] is True and cli_env.popens[-1].killed

    monkeypatch.setenv("OVER_SIZES", "10,20")
    monkeypatch.setenv("OVER_UBS", "256,2048")
    cli_env.wait_timeout = False
    cli_env.popens.clear()
    cli_env.completion_queue = None
    cli_env.default_completion = {"tokens_predicted": 1, "timings": {"prompt_per_second": 2.0}}
    run_cli(monkeypatch, "bench_overhead.py")
    rows = json_lines(capsys.readouterr().out)
    assert [r["ub"] for r in rows] == [256, 2048]
    assert all(len(r["rows"]) == 2 for r in rows)


# ===========================================================================
# bench_parity.py
# ===========================================================================

def test_bench_parity_probe_and_env_flags(cli_env, tmp_path, monkeypatch):
    cli_env.set_read_text_override("research/pipeline.py", "CODE" * 20)
    monkeypatch.setenv("PARITY_PROMPT_CHARS", "12")
    mod = load_script("bench_parity.py")
    assert mod.PROMPT == ("CODE" * 20)[:12]

    cli_env.default_completion = {
        "tokens_predicted": 9,
        "timings": {"prompt_n": 12, "prompt_per_second": 50.25, "predicted_per_second": 4.321},
    }
    exe = tmp_path / "bin" / "llama-server.exe"
    res = mod.probe(exe, "mylabel")
    assert res["label"] == "mylabel" and res["ok"] is True
    assert res["prompt_n"] == 12 and res["prefill_tok_s"] == 50.2
    assert res["decode_tok_s"] == 4.32 and res["generated"] == 9
    assert res["wall_s"] == 1.0
    proc = cli_env.popens[0]
    assert "draft-mtp" in proc.cmd
    assert proc.cwd if hasattr(proc, "cwd") else True
    assert proc.kwargs["cwd"] == str(exe.parent)

    # PARITY_* env overrides and MTP disabled
    cli_env.popens.clear()
    monkeypatch.setenv("PARITY_MTP", "0")
    monkeypatch.setenv("PARITY_FA", "off")
    monkeypatch.setenv("PARITY_CTK", "f16")
    monkeypatch.setenv("PARITY_CTV", "f16")
    mod.probe(exe, "custom")
    cmd = cli_env.popens[0].cmd
    assert "--spec-type" not in cmd
    assert cmd[cmd.index("-fa") + 1] == "off"
    assert cmd[cmd.index("-ctk") + 1] == "f16"
    assert cmd[cmd.index("-ctv") + 1] == "f16"
    assert cli_env.redirect.map(ROOT / "buildchain" / "parity-custom.log").exists()


def test_bench_parity_failures_and_cli(cli_env, tmp_path, monkeypatch, capsys):
    cli_env.set_read_text_override("research/pipeline.py", "CODE")
    monkeypatch.setenv("PARITY_PROMPT_CHARS", "4")
    mod = load_script("bench_parity.py")

    cli_env.popen_poll_exit = 3
    cli_env.popen_log_text = "E" * 900
    res = mod.probe(tmp_path / "exe.exe", "died")
    assert res["ok"] is False and "E" * 300 in res["error"]
    assert len(res["error"]) <= 300

    # process exits with missing log -> empty tail
    cli_env.popen_log_text = ""
    cli_env.urlopen_hook = lambda url, data, timeout, req: None
    cli_env.popen_poll_exit = 1
    # prevent Popen writing content by using a log path that is not written? still empty tail
    res2 = mod.probe(tmp_path / "exe.exe", "died2")
    assert res2["ok"] is False and res2["error"] == ""

    cli_env.popen_poll_exit = None
    cli_env.health_raise = True
    cli_env.time_step = 400.0
    res3 = mod.probe(tmp_path / "exe.exe", "slow")
    assert res3["ok"] is False and res3["error"] == "timeout"

    # CLI: label defaults to exe.parent.parent.name
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.popen_poll_exit = None
    cli_env.default_completion = {"timings": {}}
    exe = tmp_path / "proj" / "bin" / "server.exe"
    exe.parent.mkdir(parents=True)
    run_cli(monkeypatch, "bench_parity.py", [exe])
    rows = json_lines(capsys.readouterr().out)
    assert rows[-1]["label"] == "proj"


def test_bench_parity_wait_timeout_kills(cli_env, tmp_path, monkeypatch):
    cli_env.set_read_text_override("research/pipeline.py", "CODE")
    monkeypatch.setenv("PARITY_PROMPT_CHARS", "4")
    mod = load_script("bench_parity.py")
    cli_env.default_completion = {"timings": {}}
    cli_env.wait_timeout = True
    res = mod.probe(tmp_path / "exe.exe", "wt")
    assert res["ok"] is True
    assert cli_env.popens[0].killed


# ===========================================================================
# bench_phase0.py
# ===========================================================================

def test_bench_phase0_config_loading_and_fa_lines(cli_env, tmp_path, monkeypatch):
    monkeypatch.delenv("P0_CONFIGS_FILE", raising=False)
    monkeypatch.setenv("P0_CONFIGS", '[{"label":"a","ctx":1,"chars":1}]')
    mod = load_script("bench_phase0.py")
    assert mod.CONFIGS == [{"label": "a", "ctx": 1, "chars": 1}]

    cfg = tmp_path / "p0.json"
    cfg.write_text(json.dumps([{"label": "b", "ctx": 2, "chars": 2}]), encoding="utf-8")
    monkeypatch.setenv("P0_CONFIGS", "[]")
    monkeypatch.setenv("P0_CONFIGS_FILE", str(cfg))
    mod2 = load_script("bench_phase0.py")
    assert mod2.CONFIGS == [{"label": "b", "ctx": 2, "chars": 2}]

    log = tmp_path / "p0.log"
    lines = [
        "1.0 I Flash Attention enabled",
        "1.0 W kv_unified true",
        "1.0 I fused_ops: enabled",
        "1.0 I unrelated",
    ] + [f"1.0 I Flash Attention row {i}" for i in range(6)]
    log.write_text("\n".join(lines), encoding="utf-8")
    got = mod.fa_lines(log)
    assert len(got) == 6  # capped at 6
    assert got[0].startswith("Flash Attention") or got[0] == "Flash Attention enabled"
    assert "kv_unified true" in got
    assert mod.fa_lines(tmp_path / "missing.log") == []


def test_bench_phase0_corpus_health_and_run(cli_env, tmp_path, monkeypatch):
    mod = load_script("bench_phase0.py")
    p = tmp_path / "s.py"
    p.write_text("ab", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC_FILES", [p, tmp_path / "missing.py"])
    assert mod.corpus(5) == "ababa"

    class Prog:
        def __init__(self, rc=None): self.rc = rc
        def poll(self): return self.rc
    lpath = tmp_path / "srv.log"
    lpath.write_text("x" * 700 + "END", encoding="utf-8")
    assert mod.wait_health(Prog(2), lpath, timeout=5) == (False, ("x" * 700 + "END")[-600:])
    assert mod.wait_health(Prog(2), tmp_path / "none.log", timeout=5) == (False, "process exited")
    assert mod.wait_health(Prog(), lpath, timeout=5) == (True, "")
    cli_env.health_raise = True
    cli_env.time_step = 10.0
    assert mod.wait_health(Prog(), lpath, timeout=3) == (False, "health timeout")

    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"timings": {
        "prompt_n": 7, "prompt_per_second": 12.34, "predicted_per_second": 5.678}}
    res = mod.run("lab", tmp_path / "exe.exe", 2048, 50, kv_unified=True, cache_ram=99, n_predict=5)
    assert res["ok"] is True and res["label"] == "lab"
    assert res["prompt_n"] == 7 and res["prefill_tok_s"] == 12.3 and res["decode_tok_s"] == 5.68
    assert any("Flash Attention" in x for x in res["fa"])
    proc = cli_env.popens[0]
    assert "--kv-unified" in proc.cmd
    assert proc.cmd[proc.cmd.index("--cache-ram") + 1] == "99"
    assert proc.cmd[proc.cmd.index("-c") + 1] == "2048"
    assert proc.terminated and proc.wait_calls == [30]


def test_bench_phase0_run_failures_and_main(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("bench_phase0.py")
    cli_env.popen_poll_exit = 5
    res = mod.run("x", tmp_path / "e.exe", 1024, 10)
    assert res["ok"] is False and "error" in res
    assert "--kv-unified" not in cli_env.popens[0].cmd

    cli_env.popen_poll_exit = None
    cli_env.default_completion = {"timings": {}}
    cli_env.wait_timeout = True
    res2 = mod.run("wt", tmp_path / "e.exe", 1024, 10, cache_ram=7, n_predict=9)
    assert res2["ok"] is True and cli_env.popens[-1].killed

    # Main with inline configs: one ours, one base, with kvu/cram/n_predict
    cli_env.wait_timeout = False
    cli_env.popens.clear()
    cfg = [
        {"label": "a", "ctx": 100, "chars": 5, "kvu": True, "cram": 2, "n_predict": 3},
        {"label": "b", "ctx": 200, "chars": 5, "exe": "base"},
    ]
    monkeypatch.setenv("P0_CONFIGS", json.dumps(cfg))
    monkeypatch.delenv("P0_CONFIGS_FILE", raising=False)
    # runpy fresh load uses the env configs
    run_cli(monkeypatch, "bench_phase0.py")
    rows = json_lines(capsys.readouterr().out)
    assert [r["label"] for r in rows] == ["a", "b"]
    assert cli_env.popens[0].cmd[0] == str(mod.OURS)
    assert cli_env.popens[1].cmd[0] == str(mod.BASE)
    assert "--kv-unified" in cli_env.popens[0].cmd
    assert cli_env.popens[0].cmd[cli_env.popens[0].cmd.index("-c") + 1] == "100"


# ===========================================================================
# bench_ple.py
# ===========================================================================

def test_bench_ple_env_import_and_helpers(cli_env, tmp_path, monkeypatch):
    cli_env.set_read_text_override("research/pipeline.py", "ABCDEFGHIJ")
    monkeypatch.setenv("BENCH_CHARS", "6")
    monkeypatch.setenv("BENCH_CTX", "4096")
    monkeypatch.setenv("BENCH_EXE", str(tmp_path / "custom.exe"))
    mod = load_script("bench_ple.py")
    assert mod.PROMPT == "ABCDEF"
    assert mod.CTX == "4096"
    assert str(mod.EXE) == str(tmp_path / "custom.exe")

    class Prog:
        def __init__(self, rc=None): self.rc = rc
        def poll(self): return self.rc
    log = tmp_path / "l.log"
    log.write_text("y" * 700 + "TAIL", encoding="utf-8")
    assert mod.wait_health(Prog(1), log, timeout=5) == (False, ("y" * 700 + "TAIL")[-600:])
    assert mod.wait_health(Prog(1), tmp_path / "none.log", timeout=5) == (False, "process died")
    assert mod.wait_health(Prog(), log, timeout=5) == (True, "")
    cli_env.health_raise = True
    cli_env.time_step = 20.0
    assert mod.wait_health(Prog(), log, timeout=3) == (False, "health timeout")


def test_bench_ple_run_and_main(cli_env, monkeypatch, capsys):
    cli_env.set_read_text_override("research/pipeline.py", "CODE")
    monkeypatch.setenv("BENCH_CHARS", "4")
    mod = load_script("bench_ple.py")
    cli_env.default_completion = {"timings": {
        "prompt_n": 4, "prompt_per_second": 8.04, "predicted_per_second": 2.345}}
    res = mod.run("lazy", None)
    assert res["mode"] == "lazy" and res["ok"] is True
    assert len(res["calls"]) == 3
    assert res["calls"][0]["prefill_tok_s"] == 8.0
    assert res["calls"][0]["decode_tok_s"] == 2.35
    proc = cli_env.popens[0]
    assert "--lazy-mode" not in proc.cmd
    bodies = [json.loads(c["data"].decode("utf-8"))
              for c in cli_env.urlopen_calls if c["url"].endswith("/completion")]
    assert [b["prompt"] for b in bodies] == ["CODE\n# run 0\n", "CODE\n# run 1\n", "CODE\n# run 2\n"]
    assert all(b["n_predict"] == 64 for b in bodies)

    cli_env.popens.clear()
    res_e = mod.run("eager", "off")
    assert res_e["mode"] == "eager"
    cmd = cli_env.popens[0].cmd
    assert cmd[cmd.index("--lazy-mode") + 1] == "off"
    assert cli_env.popens[0].terminated and cli_env.popens[0].wait_calls == [30]

    # health failure
    cli_env.popen_poll_exit = 2
    bad = mod.run("bad", "off")
    assert bad["ok"] is False and "error" in bad and cli_env.popens[-1].terminated

    # timeout wait kills
    cli_env.popen_poll_exit = None
    cli_env.wait_timeout = True
    ok = mod.run("wt", None)
    assert ok["ok"] is True and cli_env.popens[-1].killed

    # __main__ runs lazy then eager and prints one JSON object per mode
    cli_env.wait_timeout = False
    cli_env.popens.clear()
    cli_env.default_completion = {"timings": {}}
    run_cli(monkeypatch, "bench_ple.py")
    rows = json_lines(capsys.readouterr().out)
    assert [r["mode"] for r in rows] == ["lazy", "eager"]
    assert rows[1]["calls"][0]["prompt_n"] is None


# ===========================================================================
# bench_prefill.py
# ===========================================================================

def test_bench_prefill_top_level_configs_and_env(cli_env, capsys, monkeypatch):
    cli_env.set_read_text_override("research/pipeline.py", "PIPELINE")
    cli_env.default_completion = {"timings": {"prompt_n": 2, "prompt_per_second": 9.0}}
    run_cli(monkeypatch, "bench_prefill.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 5
    assert [r["config"] for r in rows] == [
        "baseline q8 1024/4096", "ub2048 b8192", "f16 KV",
        "mlock PLE", "hip MMQ + queues"]
    assert all(r["ok"] for r in rows)
    cmds = [p.cmd for p in cli_env.popens]
    assert cmds[1][-4:] == ["-ub", "2048", "-b", "8192"]
    assert cmds[2][-4:] == ["-ctk", "f16", "-ctv", "f16"]
    assert "--load-mode" in cmds[3]
    env4 = cli_env.popens[4].kwargs["env"]
    assert env4["GGML_HIP_MMQ"] == "1" and env4["GPU_MAX_HW_QUEUES"] == "4"
    assert "GGML_HIP_MMQ" not in cli_env.popens[0].kwargs["env"]
    assert cli_env.redirect.map(
        ROOT / "results" / "prefill_baseline_q8_1024-4096.log").exists()
    assert all(p.terminated and p.wait_calls == [20] for p in cli_env.popens)


def test_bench_prefill_failure_and_timeout(cli_env, capsys, monkeypatch):
    cli_env.set_read_text_override("research/pipeline.py", "P")
    cli_env.popen_poll_exit = 7
    run_cli(monkeypatch, "bench_prefill.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 5
    assert all(r["ok"] is False and r["error"] == "exit 7" for r in rows)
    assert all(p.terminated for p in cli_env.popens)

    cli_env.popens.clear()
    cli_env.popen_poll_exit = None
    cli_env.default_completion = {"timings": {}}
    cli_env.wait_timeout = True
    run_cli(monkeypatch, "bench_prefill.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 5 and all(r["ok"] for r in rows)
    assert all(p.killed for p in cli_env.popens)


# ===========================================================================
# bench_qwen4.py
# ===========================================================================

def test_bench_qwen4_post_and_wait_health(cli_env, monkeypatch):
    mod = load_script("bench_qwen4.py")
    cli_env.default_completion = {"x": 1}
    res = mod.post("/completion", {"prompt": "hi"}, timeout=12)
    assert res == {"x": 1}
    call = cli_env.urlopen_calls[-1]
    assert call["url"] == mod.BASE + "/completion"
    assert call["timeout"] == 12
    assert json.loads(call["data"].decode("utf-8")) == {"prompt": "hi"}

    class Prog:
        def __init__(self, rc=None): self.rc = rc
        def poll(self): return self.rc
    assert mod.wait_health(Prog(), timeout=5) is True
    assert mod.wait_health(Prog(3), timeout=5) is False
    cli_env.health_raise = True
    cli_env.time_step = 1.0
    assert mod.wait_health(Prog(), timeout=5) is False
    assert 2 in cli_env.sleeps


def test_bench_qwen4_main_success_and_mtp_toggle(cli_env, monkeypatch, capsys, tmp_path):
    cli_env.set_read_text_override("research/pipeline.py", "REALCODE")
    mod = load_script("bench_qwen4.py")
    monkeypatch.setenv("QWEN4_MTP", "1")
    cli_env.completion_queue = [
        {"content": "def f():\n  return 1", "timings": {
            "prompt_n": 10, "predicted_n": 5, "prompt_per_second": 2.0,
            "predicted_per_second": 3.0, "draft_n": 4, "draft_n_accepted": 3}},
        {"content": "", "timings": {}},
        {"content": "hello\nworld", "timings": {"prompt_n": 1}},
    ]
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "CMD " in out and "HEALTH True" in out and "LOG_TAIL" in out
    rows = [json.loads(l) for l in out.splitlines()
            if l.startswith("{") and '"case"' in l]
    assert [r["case"] for r in rows] == ["short", "code_real", "code2k"]
    assert rows[0]["prompt_tokens"] == 10 and rows[0]["draft_n"] == 4
    assert rows[0]["text_head"] == "def f():   return 1"
    assert rows[2]["prompt_tokens"] == 1 and rows[2]["text_head"] == "hello world"
    proc = cli_env.popens[0]
    assert "--spec-type" in proc.cmd
    assert proc.cmd[proc.cmd.index("-m") + 1].endswith("00001-of-00002.gguf")
    assert proc.terminated and proc.wait_calls == [30]
    # log tail printed from the (redirected) log file
    assert "Flash Attention" in out
    # prompts sent: short, real code, and repeated code2k
    comps = [c for c in cli_env.urlopen_calls if c["url"].endswith("/completion")]
    prompts = [json.loads(c["data"].decode("utf-8"))["prompt"] for c in comps]
    assert prompts[0].startswith("Write a Python function")
    assert prompts[1] == "REALCODE"
    assert prompts[2].startswith("def process(rows):")


def test_bench_qwen4_main_real_missing_and_mtp_off_failure(cli_env, monkeypatch, capsys, tmp_path):
    cli_env.set_read_text_override("research/pipeline.py", "REALCODE")
    mod = load_script("bench_qwen4.py")
    monkeypatch.setenv("QWEN4_MTP", "0")
    # Move ROOT so the sibling whack-26 pipeline is missing -> fallback prompt
    monkeypatch.setattr(mod, "ROOT", tmp_path / "nope" / "whack-arch")
    cli_env.completion_queue = [{"content": "x", "timings": {}} for _ in range(3)]
    assert mod.main() == 0
    capsys.readouterr()
    proc = cli_env.popens[0]
    assert "--spec-type" not in proc.cmd
    comps = [c for c in cli_env.urlopen_calls if c["url"].endswith("/completion")]
    prompts = [json.loads(c["data"].decode("utf-8"))["prompt"] for c in comps]
    assert prompts[1] == "print('hello')"

    # health failure returns 1 and prints SERVER_EXIT; log still read in finally
    cli_env.popens.clear()
    cli_env.urlopen_calls.clear()
    cli_env.health_raise = True
    cli_env.time_step = 2000.0
    assert mod.main() == 1
    out = capsys.readouterr().out
    assert "HEALTH False" in out and "SERVER_EXIT" in out
    assert cli_env.popens[0].terminated
    # sys.exit(main()) CLI branch
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.completion_queue = [{"content": "x", "timings": {}} for _ in range(3)]
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "bench_qwen4.py")
    assert exc.value.code == 0


def test_bench_qwen4_wait_timeout_kills(cli_env, monkeypatch, capsys):
    cli_env.set_read_text_override("research/pipeline.py", "R")
    mod = load_script("bench_qwen4.py")
    cli_env.completion_queue = [{"content": "x", "timings": {}} for _ in range(3)]
    cli_env.wait_timeout = True
    assert mod.main() == 0
    capsys.readouterr()
    assert cli_env.popens[0].killed


# ===========================================================================
# bench_raw.py
# ===========================================================================

def test_bench_raw_success_and_failure_paths(cli_env, capsys, monkeypatch):
    payload = json.dumps([
        {"n_prompt": 512, "n_gen": 0, "avg_ts": 123.456, "backend": "ROCm0",
         "model_filename": "qwen4.gguf"},
        {"n_prompt": 0, "n_gen": 128, "avg_ts": 45.67, "backend": "ROCm0",
         "model_filename": "qwen4.gguf"},
    ])
    cli_env.run_queue = [
        {"returncode": 0, "stdout": "warning text\n" + payload, "stderr": ""},
        {"returncode": 1, "stdout": "no json", "stderr": "failed to load"},
    ]
    run_cli(monkeypatch, "bench_raw.py")
    out = capsys.readouterr().out
    rows = json_lines(out)
    assert rows[0] == {"label": "qwen4-35b-moe", "test": "pp", "n": 512,
                       "tok_s": 123.5, "backend": "ROCm0", "model": "qwen4.gguf"}
    assert rows[1]["test"] == "tg" and rows[1]["n"] == 128 and rows[1]["tok_s"] == 45.7
    assert rows[2] == {"label": "qwen35-9b-dense", "ok": False, "stderr": "failed to load"}
    assert len(cli_env.run_calls) == 2
    c0, c1 = cli_env.run_calls
    assert c0["cmd"][c0["cmd"].index("--ple") + 1].endswith("00002-of-00002.gguf")
    assert "--ple" not in c1["cmd"]
    assert "rocm-venv" in c0["kwargs"]["env"]["PATH"]
    assert c0["kwargs"]["capture_output"] is True
    assert c0["kwargs"]["timeout"] == 1800


def test_bench_raw_stderr_empty_falls_back_to_stdout(cli_env, capsys, monkeypatch):
    cli_env.run_queue = [
        {"returncode": 2, "stdout": "no bracket output", "stderr": ""},
        {"returncode": 0, "stdout": '[{"n_gen": 1, "avg_ts": 0}]', "stderr": ""},
    ]
    run_cli(monkeypatch, "bench_raw.py")
    rows = json_lines(capsys.readouterr().out)
    assert rows[0]["ok"] is False and rows[0]["stderr"] == "no bracket output"
    assert rows[1]["test"] == "tg" and rows[1]["tok_s"] == 0.0


# ===========================================================================
# bench_topk.py
# ===========================================================================

def test_bench_topk_top_level_success(cli_env, capsys, monkeypatch):
    cli_env.set_read_text_override("research/pipeline.py", "P")
    cli_env.completion_queue = [
        {"timings": {"prompt_n": 10, "prompt_per_second": 5.0,
                     "predicted_per_second": 2.0, "draft_n": 10, "draft_n_accepted": 7}},
        {"timings": {"draft_n": None}},
        {"timings": {"draft_n": 5}},
    ]
    run_cli(monkeypatch, "bench_topk.py")
    rows = json_lines(capsys.readouterr().out)
    assert [r["topk"] for r in rows] == [8, 6, 4]
    assert rows[0]["draft_acceptance"] == 0.7
    assert rows[1]["draft_acceptance"] is None
    assert rows[2]["draft_acceptance"] == 0.0
    cmds = [p.cmd for p in cli_env.popens]
    assert "qwen4exp.expert_used_count=int:8" in cmds[0]
    assert cmds[2][cmds[2].index("-c") + 1] == "32768"
    assert all(p.terminated and p.wait_calls == [20] for p in cli_env.popens)
    assert cli_env.redirect.map(ROOT / "results" / "topk_4.log").exists()


def test_bench_topk_failure_and_timeout(cli_env, capsys, monkeypatch):
    cli_env.set_read_text_override("research/pipeline.py", "P")
    cli_env.popen_poll_exit = 1
    run_cli(monkeypatch, "bench_topk.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 3
    assert all(r["ok"] is False and r["error"] == "server failed" for r in rows)
    assert all(p.terminated for p in cli_env.popens)

    cli_env.popens.clear()
    cli_env.popen_poll_exit = None
    cli_env.default_completion = {"timings": {"draft_n": 2, "draft_n_accepted": 1}}
    cli_env.wait_timeout = True
    run_cli(monkeypatch, "bench_topk.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 3 and all(r["draft_acceptance"] == 0.5 for r in rows)
    assert all(p.killed for p in cli_env.popens)


# ===========================================================================
# bench_ubctl.py
# ===========================================================================

def test_bench_ubctl_success_failure_and_empty_stderr(cli_env, capsys, monkeypatch):
    js = json.dumps([
        {"n_prompt": 512, "n_gen": 0, "avg_ts": 88.88},
        {"n_prompt": 0, "n_gen": 64, "avg_ts": 12.34},
    ])
    cli_env.run_queue = [
        {"returncode": 0, "stdout": js, "stderr": ""},
        {"returncode": 1, "stdout": "bad output", "stderr": ""},
        {"returncode": 0, "stdout": js, "stderr": ""},
    ]
    run_cli(monkeypatch, "bench_ubctl.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 5  # 2 rows for ub=256, one failure for ub=512, 2 rows for ub=2048
    assert rows[0] == {"ub": 256, "test": "pp", "n": 512, "tok_s": 88.9}
    assert rows[1] == {"ub": 256, "test": "tg", "n": 64, "tok_s": 12.3}
    assert rows[2] == {"ub": 512, "ok": False, "err": "bad output"}
    assert rows[3]["ub"] == 2048 and rows[4]["ub"] == 2048
    assert [c["cmd"][c["cmd"].index("-ub") + 1] for c in cli_env.run_calls] == [
        "256", "512", "2048"]


def test_bench_ubctl_stderr_preferred(cli_env, capsys, monkeypatch):
    cli_env.run_queue = [
        {"returncode": 1, "stdout": "stdout text", "stderr": "stderr wins"},
        {"returncode": 1, "stdout": "stdout text", "stderr": "stderr wins"},
        {"returncode": 1, "stdout": "stdout text", "stderr": "stderr wins"},
    ]
    run_cli(monkeypatch, "bench_ubctl.py")
    rows = json_lines(capsys.readouterr().out)
    assert len(rows) == 3
    assert all(r["ok"] is False and r["err"] == "stderr wins" for r in rows)


# ===========================================================================
# bench_var.py
# ===========================================================================

def test_bench_var_stats_and_one(cli_env, monkeypatch):
    mod = load_script("bench_var.py")
    assert mod.stats([]) == {"n": 0, "mean": None}
    assert mod.stats([5.0]) == {"n": 1, "mean": 5.0}
    s = mod.stats([10.0, 20.0, 30.0])
    assert s["n"] == 3 and s["mean"] == 20.0 and s["median"] == 20.0
    assert s["sd"] == 10.0 and s["cv_pct"] == 50.0
    assert s["min"] == 10.0 and s["max"] == 30.0 and s["spread_pct"] == 100.0
    z = mod.stats([-1.0, 1.0])
    assert z["mean"] == 0.0 and z["cv_pct"] is None and z["spread_pct"] is None

    monkeypatch.setattr(mod.bm, "run", lambda cfg: {
        "ok": True, "prefill_tok_s": 3.0, "decode_tok_s": 1.5, "wall_s": 2.0,
        "content_sha": "abc", "content_head": "head", "label": "ignored",
    })
    r = mod.one({"label": "c"})
    assert r == {"ok": True, "prefill": 3.0, "decode": 1.5, "wall": 2.0,
                 "content_sha": "abc", "content_head": "head"}
    fail = {"ok": False, "error": "nope"}
    monkeypatch.setattr(mod.bm, "run", lambda cfg: fail)
    assert mod.one({"label": "x"}) is fail


def test_bench_var_main_round_robin_and_failures(cli_env, monkeypatch, capsys, tmp_path):
    cfg = tmp_path / "var.json"
    cfg.write_text(json.dumps([{"label": "A"}, {"label": "B"}, {"label": "C"}]),
                   encoding="utf-8")
    monkeypatch.setenv("VAR_CONFIGS", str(cfg))
    monkeypatch.setenv("VAR_REPEATS", "2")
    import bench_model as bm
    calls = {"A": 0, "B": 0, "C": 0}

    def fake_run(c):
        lab = c["label"]
        base = lab.split("-")[0]
        calls[base] += 1
        if base == "A":
            return {"ok": True, "prefill_tok_s": 10.0 * calls[base],
                    "decode_tok_s": 2.0, "wall_s": 1.0,
                    "content_sha": "shaA", "content_head": "hA"}
        if base == "B":
            if calls[base] == 1:
                return {"ok": False, "error": "E" * 300}
            return {"ok": True, "prefill_tok_s": 20.0, "decode_tok_s": 3.0,
                    "wall_s": 2.0, "content_sha": "shaB1", "content_head": "hB"}
        if calls[base] == 1:
            return {"ok": True, "prefill_tok_s": 30.0, "decode_tok_s": 4.0,
                    "wall_s": 3.0, "content_sha": "shaC1", "content_head": "hC"}
        return {"ok": True, "prefill_tok_s": 31.0, "decode_tok_s": 4.0,
                "wall_s": 3.2, "content_sha": "shaC2", "content_head": "hC"}

    monkeypatch.setattr(bm, "run", fake_run)
    run_cli(monkeypatch, "bench_var.py")
    rows = json_lines(capsys.readouterr().out)
    assert [r["label"] for r in rows] == ["A", "B", "C"]
    a, b, c = rows
    assert a["failures"] == 0 and a["errors"] == []
    assert a["prefill"]["n"] == 2 and a["prefill"]["mean"] == 15.0
    assert a["sha_match_all_reps"] is True and a["content_sha"] == "shaA"
    assert b["failures"] == 1 and len(b["errors"][0]) == 200
    assert b["prefill"]["n"] == 1 and b["sha_match_all_reps"] is True
    assert c["prefill"]["mean"] == 30.5
    assert c["sha_match_all_reps"] is False and c["content_sha"] == "shaC1"


def test_bench_var_main_all_failures(cli_env, monkeypatch, capsys, tmp_path):
    cfg = tmp_path / "var.json"
    cfg.write_text(json.dumps([{"label": "X"}]), encoding="utf-8")
    monkeypatch.setenv("VAR_CONFIGS", str(cfg))
    monkeypatch.setenv("VAR_REPEATS", "2")
    import bench_model as bm
    monkeypatch.setattr(bm, "run", lambda c: {"ok": False, "error": "boom"})
    run_cli(monkeypatch, "bench_var.py")
    rows = json_lines(capsys.readouterr().out)
    assert rows[0]["failures"] == 2 and rows[0]["errors"] == ["boom", "boom"]
    assert rows[0]["prefill"] == {"n": 0, "mean": None}
    assert rows[0]["content_sha"] is None
    assert rows[0]["sha_match_all_reps"] is None


# ===========================================================================
# cache_ab.py
# ===========================================================================

def test_cache_ab_parse_and_edge_cases(tmp_path):
    # load without running main
    mod = load_script("cache_ab.py")
    log = tmp_path / "server.log"
    log.write_text(
        "prompt eval time =  1000.0 ms /   100 tokens\n"
        "prompt eval time =   500.0 ms /    50 tokens\n"
        "|    eval time =  2000.0 ms /    40 tokens\n"
        "|  eval time =  3000.0 ms /    60 tokens\n",
        encoding="utf-8")
    got = mod.parse(log)
    assert got == {
        "prefill_s": 1.5, "prefill_tok": 150,
        "decode_s": 5.0, "decode_tok": 100, "decode_tok_s": 20.0,
        "model_s": 6.5, "requests": 2,
    }
    empty = tmp_path / "empty.log"
    empty.write_text("nothing here\n", encoding="utf-8")
    assert mod.parse(empty) == {
        "prefill_s": 0.0, "prefill_tok": 0, "decode_s": 0.0,
        "decode_tok": 0, "decode_tok_s": 0, "model_s": 0.0, "requests": 0,
    }
    # prompt tokens present, no decode -> decode_tok_s stays 0
    only_p = tmp_path / "p.log"
    only_p.write_text("prompt eval time =   250.0 ms /    10 tokens\n", encoding="utf-8")
    assert mod.parse(only_p)["decode_tok_s"] == 0


def test_cache_ab_main_runs_all_arms(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("cache_ab.py")
    root = tmp_path / "root"
    results = root / "results"
    results.mkdir(parents=True)
    (root / "tools").mkdir()
    log = results / "qwen4_task_server.log"
    log.write_text(
        "prompt eval time =  1000.0 ms /   100 tokens\n"
        "|  eval time =  2000.0 ms /    40 tokens\n",
        encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "LOG", log)

    def fake_run(cmd, **kw):
        cli_env.run_calls.append({"cmd": cmd, "kwargs": kw})
        return subprocess.CompletedProcess(
            cmd, 0,
            'noise\nROW {"tests_passed": 1, "wall_s": 10.0}\n'
            'ROW {"tests_passed": 2, "wall_s": 12.0}\n', "")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    cli_env.time_step = 1.0
    assert mod.main() == 0
    out = json_lines(capsys.readouterr().out)
    assert len(out) == 3
    data = json.loads((results / "cache_ab.json").read_text(encoding="utf-8"))
    assert set(data) == {"A-nocache", "B-cache", "C-idle"}
    a = data["A-nocache"]
    assert a["wall_s"] == 1.0
    assert a["row"] == {"tests_passed": 2, "wall_s": 12.0}
    assert a["prefill_s"] == 1.0 and a["decode_s"] == 2.0
    assert a["model_s"] == 3.0
    assert a["other_s"] == round(12.0 - 3.0, 1)
    assert (results / "cache_ab_A-nocache.log").exists()
    calls = cli_env.run_calls
    assert len(calls) == 3
    assert calls[0]["cmd"][:4] == [mod.GPUQ, "run", "--name", "cache-ab-A-nocache"]
    env_a = calls[0]["cmd"]
    assert "AGENT_CACHE_PROMPT=0" in env_a and "QWEN4_CRAM=0" in env_a
    assert "AGENT_CACHE_PROMPT=1" in calls[1]["cmd"] and "QWEN4_CRAM=2048" in calls[1]["cmd"]
    assert "QWEN4_CACHE_IDLE=1" in calls[2]["cmd"]
    assert "QWEN4_CACHE_IDLE=1" not in calls[0]["cmd"]
    assert calls[0]["cmd"][-1].endswith("qwen4_task.py")


def test_cache_ab_main_missing_log_and_row(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("cache_ab.py")
    root = tmp_path / "root2"
    results = root / "results"
    results.mkdir(parents=True)
    log = results / "qwen4_task_server.log"
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "LOG", log)

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, "no row here\n", "")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod.main() == 0
    capsys.readouterr()
    data = json.loads((results / "cache_ab.json").read_text(encoding="utf-8"))
    for name, d in data.items():
        assert d["row"] is None and "model_s" not in d
        assert "other_s" not in d
        assert d["wall_s"] == 1.0


# ===========================================================================
# chat_probe.py
# ===========================================================================

def test_chat_probe_helpers(cli_env, tmp_path, monkeypatch):
    mod = load_script("chat_probe.py")
    src = tmp_path / "pipeline.py"
    src.write_text("abc", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", src)
    assert mod.corpus(0) == ""
    assert mod.corpus(7) == "abcabca"
    assert mod.corpus(3) == "abc"

    cli_env.default_completion = {
        "usage": {"prompt_tokens": 33},
        "timings": {"prompt_n": 30, "prompt_per_second": 12.34},
    }
    r = mod.post("/v1/chat/completions", {"x": 1})
    assert r == {"wall_s": 1.0, "prompt_tokens": 33, "processed": 30, "prefill_tok_s": 12.3}
    cli_env.default_completion = {"timings": {"prompt_n": 5}}
    r2 = mod.post("/completion", {"prompt": "p"}, timeout=77)
    assert r2["prompt_tokens"] == 5 and r2["prefill_tok_s"] == 0.0
    assert cli_env.urlopen_calls[-1]["timeout"] == 77

    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 200.0
    assert mod.wait_health(timeout=5) is False


def test_chat_probe_main_success_fail_and_timeout(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("chat_probe.py")
    src = tmp_path / "pipeline.py"
    src.write_text("PROMPT" * 2000, encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", src)
    cli_env.completion_queue = [
        {"usage": {"prompt_tokens": 10}, "timings": {"prompt_n": 9, "prompt_per_second": 1.0}},
        {"usage": {"prompt_tokens": 10}, "timings": {"prompt_n": 0, "prompt_per_second": 9.0}},
        {"timings": {"prompt_n": 8, "prompt_per_second": 2.0}},
        {"timings": {"prompt_n": 1, "prompt_per_second": 3.0}},
    ]
    assert mod.main() == 0
    out = capsys.readouterr().out
    payload = json.loads(out.strip())
    assert len(payload["chat"]) == 2 and len(payload["completion"]) == 2
    assert payload["chat"][0]["prompt_tokens"] == 10
    assert payload["completion"][0]["prompt_tokens"] == 8
    comp_calls = [c for c in cli_env.urlopen_calls if c["url"].endswith("/completion")
                  or c["url"].endswith("/v1/chat/completions")]
    assert len(comp_calls) == 4
    chat_body = json.loads(comp_calls[0]["data"].decode("utf-8"))
    assert chat_body["model"] == "qwen4" and chat_body["cache_prompt"] is True
    assert chat_body["messages"][0]["role"] == "system"
    comp_body = json.loads(comp_calls[2]["data"].decode("utf-8"))
    assert comp_body["n_predict"] == 8 and comp_body["cache_prompt"] is True
    assert "Return OK." in comp_body["prompt"]
    proc = cli_env.popens[0]
    assert proc.cmd[proc.cmd.index("--cache-ram") + 1] == "2048"
    assert proc.terminated and proc.wait_calls == [30]
    assert cli_env.redirect.map(ROOT / "buildchain" / "chat-probe.log").exists()

    # health failure returns 1
    cli_env.popens.clear()
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    assert mod.main() == 1
    assert json.loads(capsys.readouterr().out.strip()) == {"ok": False, "err": "server failed"}
    assert cli_env.popens[0].terminated

    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.completion_queue = [{"timings": {}} for _ in range(4)]
    cli_env.wait_timeout = True
    assert mod.main() == 0
    capsys.readouterr()
    assert cli_env.popens[0].killed


# ===========================================================================
# compare_t240.py
# ===========================================================================

def test_compare_t240_metrics_full_and_minimal(tmp_path):
    mod = load_script("compare_t240.py")
    rows = [
        {"dedupe": True, "ok": True},
        {"normalization": True, "ok": True},
        {"rebuild": True, "ok": True},
        {"completion": True, "ok": True},
        {"completion": True, "ok": True, "dedupe": True},
        {"completion": True, "ok": False},
        {"fallback": True, "ok": True},
        {"step": True, "ok": True},
        {"step": True, "ok": False},
        {"plan": True, "ok": True},
        {"plan": True, "ok": False},
        {"dedupe": True, "ok": False},
    ]
    data = {"rows": [{
        "resolved": 1, "tests_passed": 10, "tests_total": 12,
        "wall_s": "239", "tokens_in": "100", "tokens_out": 50,
        "file_log": rows, "workspace": "/ws",
    }]}
    p = tmp_path / "res.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    m = mod.metrics(p)
    assert m == {
        "resolved": True, "tests": "10/12", "wall_s": 239.0,
        "tokens_in": 100, "tokens_out": 50,
        "dedupe": 2, "normalize": 1, "rebuild": 1, "marker": 1,
        "fallback": 1, "steps_ok": 1, "steps_fail": 1,
        "plans_ok": 1, "plans_fail": 1, "workspace": "/ws",
    }
    p2 = tmp_path / "min.json"
    p2.write_text(json.dumps({"rows": [{}]}), encoding="utf-8")
    m2 = mod.metrics(p2)
    assert m2["resolved"] is False and m2["tests"] == "None/None"
    assert m2["wall_s"] == 0.0 and m2["dedupe"] == 0 and m2["workspace"] is None


def test_compare_t240_main_table_missing_and_zero_wall(tmp_path, monkeypatch, capsys):
    mod = load_script("compare_t240.py")
    f1 = tmp_path / "one.json"
    f1.write_text(json.dumps({"rows": [{
        "resolved": True, "tests_passed": 1, "tests_total": 1,
        "wall_s": 0, "tokens_in": 239, "tokens_out": 478,
        "file_log": [], "workspace": "ws1",
    }]}), encoding="utf-8")
    monkeypatch.setattr(mod, "FILES", {"Present": f1, "Missing": tmp_path / "nope.json"})
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "Missing MISSING" in out
    assert "metric" in out and "resolved" in out and "True" in out
    assert "per step: 0.0 s, 1 input tokens, 2 output tokens" in out
    assert "workspace: ws1" in out

    monkeypatch.setattr(mod, "FILES", {"M": tmp_path / "nope.json"})
    assert mod.main() == 1
    out2 = capsys.readouterr().out
    assert "M MISSING" in out2


# ===========================================================================
# debug_overlap.py
# ===========================================================================

def test_debug_overlap_cli_positions(cli_env, tmp_path, monkeypatch, capsys):
    d = make_prompt_dir(tmp_path / "dumps", [
        [{"content": "SYS"}, {"content": "same prefix AAA"}],
        [{"content": "SYS"}, {"content": "same prefix BBB"}],
        [{"content": "SYS"}, {"content": "different"}],
    ])
    run_cli(monkeypatch, "debug_overlap.py", [d, "0"])
    out = capsys.readouterr().out
    assert "file prompt_0000.json -> prompt_0001.json" in out
    assert "common tail" in out and "a continues" in out and "b continues" in out
    assert "AAA" in out and "BBB" in out
    assert "lcp=16" in out

    run_cli(monkeypatch, "debug_overlap.py", [d, "1"])
    out2 = capsys.readouterr().out
    assert "file prompt_0001.json -> prompt_0002.json" in out2
    assert "lcp=4" in out2  # just "SYS\n"

    # Default index is 0 when omitted
    run_cli(monkeypatch, "debug_overlap.py", [d])
    assert "prompt_0000.json -> prompt_0001.json" in capsys.readouterr().out


# ===========================================================================
# design_efficacy.py
# ===========================================================================

def test_design_efficacy_summarise_full_and_minimal(tmp_path):
    mod = load_script("design_efficacy.py")
    full = {
        "ok": True, "oracle_ok": True, "corpus_ok": True,
        "outcome": "success", "elapsed_s": 12.5,
        "integrity": {"ok": True},
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 1}},
        "oracle_gate": {"counts": {"pass": 3}, "mismatches": []},
        "oracle": {"final": {"ok": True, "invariant_failures": ["a", "b"]}},
        "two_agent": {
            "protocol": "design_v5",
            "design": {
                "status": "needs_clarification", "rounds": 2, "reason": "why",
                "elapsed_s": 3.4,
                "design": {"requirements": [1, 2], "tests": [1],
                           "phases": [1, 2, 3]},
                "supervisor": {"calls": 4, "kept": 3, "dropped": 1},
                "repair_calls": [1, 2], "failures": [1], "conflicts": [1, 2],
                "questions": [1, 2, 3], "clarifications": [1],
            },
            "calls": [
                {"stage": "exec-repair", "applied": [1, 2], "rejected": [1]},
                {"stage": "exec", "applied": [9], "rejected": [9]},
                {"stage": "design-repair", "applied": [], "rejected": []},
            ],
            "phases": [
                {"gate": {"exit": 0}}, {"gate": {"exit": 2}}, {},
            ],
            "oracle_phases": [
                {"invariant_failures": [1, 2], "pending_deltas": [1]},
                {"invariant_failures": [], "pending_deltas": []},
            ],
            "mutation": [
                {"total": 10, "killed": 8, "survived": [1, 2], "uncovered": [1]},
                {"total": 5, "killed": 5, "survived": [], "uncovered": []},
            ],
            "agent_tests": [
                {"written": True, "discarded": False, "vacuous": False,
                 "designed": [{"present": True}, {"present": False}]},
                {"written": True, "discarded": True, "vacuous": False,
                 "designed": [{"present": True}]},
                {"written": True, "discarded": False, "vacuous": True},
            ],
        },
    }
    p = tmp_path / "full.json"
    p.write_text(json.dumps(full), encoding="utf-8")
    s = mod.summarise(p)
    assert s["file"] == "full.json" and s["protocol"] == "design_v5"
    assert s["ok"] is True and s["oracle_ok"] is True and s["corpus_ok"] is True
    assert s["outcome"] == "success" and s["integrity_ok"] is True
    assert s["visible_exit"] == 0 and s["hidden_exit"] == 1 and s["elapsed_s"] == 12.5
    d = s["design"]
    assert d["present"] is True
    assert d["status"] == "needs_clarification" and d["rounds"] == 2
    assert d["reason"] == "why" and d["elapsed_s"] == 3.4
    assert d["requirements"] == 2 and d["tests"] == 1 and d["phases"] == 3
    assert d["supervisor_calls"] == 4 and d["supervisor_kept"] == 3
    assert d["supervisor_dropped"] == 1 and d["repair_calls"] == 2
    assert d["failures"] == 1 and d["conflicts"] == 2
    assert d["questions"] == 3 and d["clarifications"] == 1
    assert d["needs_clarification"] is True
    assert s["oracle"] == {"gate_counts": {"pass": 3}, "gate_mismatches": [],
                           "final_ok": True, "final_invariant_failures": 2}
    assert s["phases"] == {
        "count": 3, "gate_pass": 1,
        "oracle_invariant_failures": [2, 0],
        "oracle_pending_deltas": [1, 0],
    }
    assert s["repairs"] == {"repair_calls": 2, "applied": 2, "rejected": 1}
    assert s["agent_tests"] == {"files": 3, "kept": 1,
                                "designed_present": 2, "designed_total": 3}
    assert s["mutation"] == {"total": 15, "killed": 13, "survived": 2, "uncovered": 1}

    p2 = tmp_path / "min.json"
    p2.write_text("{}", encoding="utf-8")
    m = mod.summarise(p2)
    assert m["file"] == "min.json" and m["protocol"] is None
    assert m["design"]["present"] is False and m["design"]["needs_clarification"] is False
    assert m["oracle"]["gate_counts"] is None and m["oracle"]["final_ok"] is None
    assert m["phases"] == {"count": 0, "gate_pass": 0,
                           "oracle_invariant_failures": [],
                           "oracle_pending_deltas": []}
    assert m["repairs"] == {"repair_calls": 0, "applied": 0, "rejected": 0}
    assert m["agent_tests"] == {"files": 0, "kept": 0,
                                "designed_present": 0, "designed_total": 0}
    assert m["mutation"] == {"total": 0, "killed": 0, "survived": 0, "uncovered": 0}

    # protocol falls back to top-level when two_agent protocol missing
    p3 = tmp_path / "fallback.json"
    p3.write_text(json.dumps({"protocol": "top", "two_agent": {}}), encoding="utf-8")
    assert mod.summarise(p3)["protocol"] == "top"


def test_design_efficacy_main_modes(tmp_path, capsys):
    mod = load_script("design_efficacy.py")
    assert mod.main([]) == 2
    assert "Summarise design-mode efficacy" in capsys.readouterr().out

    full = {"ok": True, "two_agent": {"protocol": "p", "design": {"status": "ok"}}}
    f1 = tmp_path / "a.json"
    f1.write_text(json.dumps(full), encoding="utf-8")
    f2 = tmp_path / "b.json"
    f2.write_text("{}", encoding="utf-8")

    assert mod.main(["--json", str(f1), str(f2)]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2 and rows[0]["file"] == "a.json" and rows[1]["file"] == "b.json"

    assert mod.main([str(f1), str(f2)]) == 0
    out = capsys.readouterr().out
    assert "== a.json" in out and "design: status=ok" in out
    assert "== b.json" in out
    # b has no design payload, so no design detail line for it
    assert out.count("design: status=") == 1
    assert "mutation:" in out and "agent_tests:" in out


# ===========================================================================
# finish_t240_fast.py
# ===========================================================================

def _fake_fpa_module(agent_cls):
    mod = types.ModuleType("file_patch_agent")
    mod.FilePatchAgent = agent_cls
    return mod


def test_finish_t240_fast_missing_and_success(cli_env, tmp_path, monkeypatch, capsys):
    class FakeAgent:
        counts = []
        calls = []
        targets = []

        def __init__(self, ws, task, third, max_rounds=0):
            self.ws = ws
            self.task = task
            self.max_rounds = max_rounds
            self.n = FakeAgent.plan.pop(0) if FakeAgent.plan else 0
            self.tests = 0

        def _bump(self):
            if FakeAgent.targets:
                self.n = FakeAgent.targets.pop(0)
            return self.n

        def run_tests(self):
            FakeAgent.calls.append("run")
            self.tests += 1
            return "line1\nline2\nline3\nline4\nline5\nline6\nline7"

        def passed_count(self, out):
            return self.n

        def dedupe_markers(self, out):
            FakeAgent.calls.append("dedupe")
            self._bump()
            return ["m1", "m2"]

        def normalize_helpers(self, out):
            FakeAgent.calls.append("normalize")
            self._bump()
            return []

        def marker_completion(self, out):
            FakeAgent.calls.append("marker")
            self._bump()
            return ["x"] * 12

        def rebuild_markers(self, out):
            FakeAgent.calls.append("rebuild")
            self._bump()
            return ["r"]

    fake_mod = _fake_fpa_module(FakeAgent)
    monkeypatch.setitem(sys.modules, "file_patch_agent", fake_mod)
    mod = load_script("finish_t240_fast.py")

    agent_root = tmp_path / "agent"
    (agent_root / "results").mkdir(parents=True)
    (agent_root / "tasks" / "t240_semantic_fast").mkdir(parents=True)
    (agent_root / "tasks" / "t240_semantic_fast" / "task.json").write_text(
        json.dumps({"name": "t"}), encoding="utf-8")
    result_file = agent_root / "results" / "seeds_t240_semantic_fast_qwen4_iq2xxs_seed0.json"
    monkeypatch.setattr(mod, "AGENT", agent_root)

    # Missing result -> 2
    assert mod.main() == 2
    missing_out = capsys.readouterr().out
    assert "no result" in missing_out and str(result_file) in missing_out

    result_file.write_text(json.dumps({"resolved": True, "rows": [{
        "tests_passed": 200, "tests_total": 250, "wall_s": 5.0,
        "tokens_in": 10, "tokens_out": 20, "workspace": str(tmp_path / "ws"),
    }]}), encoding="utf-8")

    # Already above threshold -> no repair calls
    FakeAgent.plan = [247]
    FakeAgent.targets = []
    FakeAgent.calls = []
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "initial True 200 / 250 wall 5.0 tokens 10 / 20" in out
    assert "before repair 247" in out and "final 247" in out
    assert "line2" in out and "line7" in out
    assert FakeAgent.calls == ["run"]

    # Repair loop reaches threshold at dedupe -> breaks early
    FakeAgent.plan = [100]
    FakeAgent.targets = [247]
    FakeAgent.calls = []
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "dedupe 2 ['m1', 'm2']" in out
    assert "after dedupe 247" in out
    assert FakeAgent.calls == ["run", "dedupe", "run"]
    assert "normalize" not in out

    # All four repair steps fail to reach threshold -> returns 1
    FakeAgent.plan = [1]
    FakeAgent.targets = [2, 3, 4, 5]
    FakeAgent.calls = []
    assert mod.main() == 1
    out = capsys.readouterr().out
    assert FakeAgent.calls == ["run", "dedupe", "run", "normalize", "run",
                              "marker", "run", "rebuild", "run"]
    assert "marker 12 ['x', 'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x']" in out
    assert "final 5" in out


# ===========================================================================
# gen_configs.py
# ===========================================================================

def test_gen_configs_writes_all_configs(cli_env, capsys, monkeypatch):
    ns = run_cli(monkeypatch, "gen_configs.py")
    out = capsys.readouterr().out
    assert "wrote configs to" in out
    redir = cli_env.redirect
    names = ["mtp-depth.json", "ab3-ub256.json", "ubfine.json", "threads.json",
             "topk-iq2s.json"]
    datas = {}
    for name in names:
        p = redir.map(ROOT / "buildchain" / name)
        assert p.exists(), name
        datas[name] = json.loads(p.read_text(encoding="utf-8"))

    assert [c["label"] for c in datas["mtp-depth.json"]] == [
        "depth1", "depth2", "depth3", "depth4", "depth5"]
    assert [c["draft_n"] for c in datas["mtp-depth.json"]] == [1, 2, 3, 4, 5]
    base = datas["mtp-depth.json"][0]
    assert base["exe"] == "base" and base["ub"] == 256 and base["n_predict"] == 128
    assert base["ctx"] == 32768 and base["chars"] == 12000
    assert base["spec"] == "draft-mtp"
    assert base["model"] == ns["XXS"] and base["ple"] == ns["PLE"]

    ab = datas["ab3-ub256.json"]
    assert len(ab) == 1
    assert ab[0]["arms"] == {"base": ns["BASE"], "bundle": ns["BUNDLE"], "mmq": ns["OURS"]}
    assert [c["ub"] for c in datas["ubfine.json"]] == [192, 320, 384]
    assert [c["threads"] for c in datas["threads.json"]] == [4, 8, 16]
    assert [c["topk"] for c in datas["topk-iq2s.json"]] == [8, 6, 4]
    assert all(c["model"] == ns["IQ2S"] for c in datas["topk-iq2s.json"])

    cfg = ns["base_cfg"]("extra", ub=7, custom=1)
    assert cfg["label"] == "extra" and cfg["ub"] == 7 and cfg["custom"] == 1
    assert cfg["exe"] == "base"


# ===========================================================================
# mem_probe.py
# ===========================================================================

def test_mem_probe_helpers(cli_env, tmp_path, monkeypatch):
    mod = load_script("mem_probe.py")
    p = tmp_path / "a.py"
    p.write_text("abc", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", [p, tmp_path / "missing.py"])
    assert mod.corpus(0) == ""
    assert mod.corpus(7) == "abcabca"

    cli_env.default_completion = {"timings": {"prompt_n": 11, "prompt_per_second": 5.0}}
    elapsed, tm = mod.request("hello", n_predict=7)
    assert elapsed == 1.0 and tm["prompt_n"] == 11
    req = json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))
    assert req["prompt"] == "hello" and req["n_predict"] == 7 and req["cache_prompt"] is False

    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 20.0
    assert mod.wait_health(timeout=5) is False


def test_mem_probe_run_success_failure_and_main(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("mem_probe.py")
    p = tmp_path / "a.py"
    p.write_text("abc", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", [p])

    class IO:
        def __init__(self, rb, rc): self.read_bytes = rb; self.read_count = rc
    class Mem:
        def __init__(self, rss, private): self.rss = rss; self.private = private
    class Proc:
        def __init__(self, pid): self.pid = pid; self.n = 0
        def io_counters(self):
            return [IO(1000, 1), IO(3 * 2**20 + 1000, 3)][self.n // 2 % 2]
        def memory_info(self):
            return [Mem(10 * 2**20, 5 * 2**20),
                    Mem(20 * 2**20, 7 * 2**20)][self.n // 2 % 2]
    class PSu:
        def __init__(self, pid): self.inner = Proc(pid)
        def io_counters(self): return self.inner.io_counters()
        def memory_info(self): return self.inner.memory_info()

    class VM:
        def __init__(self, avail): self.available = avail

    states = {"io": 0, "mem": 0, "vm": 0}
    class SequenceProc(PSu):
        pass

    # Provide deterministic sequences per call
    io_vals = iter([IO(1000, 1), IO(3 * 2**20 + 1000, 3)])
    mem_vals = iter([Mem(10 * 2**20, 5 * 2**20), Mem(20 * 2**20, 7 * 2**20)])
    vm_vals = iter([VM(100 * 2**20), VM(99 * 2**20)])

    class FakeProcess:
        def __init__(self, pid):
            self.pid = pid
        def io_counters(self): return next(io_vals)
        def memory_info(self): return next(mem_vals)

    monkeypatch.setattr(mod.psutil, "Process", FakeProcess)
    monkeypatch.setattr(mod.psutil, "virtual_memory", lambda: next(vm_vals))
    cli_env.default_completion = {"timings": {
        "prompt_n": 12, "prompt_per_second": 6.789}}
    res = mod.run("lazy", None)
    assert res["mode"] == "lazy" and res["ok"] is True
    assert res["prompt_n"] == 12 and res["prefill_tok_s"] == 6.8
    assert res["disk_read_MB"] == 3.0 and res["disk_read_count"] == 2
    assert res["ws_MB"] == 20 and res["private_MB"] == 7
    assert res["sys_avail_MB_before"] == 100 and res["sys_avail_MB_after"] == 99
    assert "--lazy-mode" not in cli_env.popens[0].cmd
    # 2 requests (warm + measured)
    assert len([c for c in cli_env.urlopen_calls if c["url"].endswith("/completion")]) == 2

    # eager passes --lazy-mode off; health fail returns ok False
    io_vals = iter([IO(1000, 1), IO(1000, 1)])
    mem_vals = iter([Mem(1, 1), Mem(1, 1)])
    vm_vals = iter([VM(1), VM(1)])
    res_e = mod.run("eager", "off")
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("--lazy-mode") + 1] == "off"
    assert res_e["ok"] is True

    cli_env.health_raise = True
    cli_env.time_step = 500.0
    assert mod.run("bad", "off") == {"mode": "bad", "ok": False}

    # timeout wait kills
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.popen_poll_exit = None
    io_vals = iter([IO(1, 1), IO(1, 1)])
    mem_vals = iter([Mem(1, 1), Mem(1, 1)])
    vm_vals = iter([VM(1), VM(1)])
    cli_env.wait_timeout = True
    res_w = mod.run("wt", None)
    assert res_w["ok"] is True and cli_env.popens[-1].killed

    # __main__ runs lazy + eager
    cli_env.wait_timeout = False
    cli_env.popens.clear()
    io_vals = iter([IO(1, 1), IO(1, 1)] * 2)
    mem_vals = iter([Mem(1, 1), Mem(1, 1)] * 2)
    vm_vals = iter([VM(1), VM(1)] * 2)
    run_cli(monkeypatch, "mem_probe.py")
    rows = json_lines(capsys.readouterr().out)
    assert [r["mode"] for r in rows] == ["lazy", "eager"]
    assert "--lazy-mode" in cli_env.popens[1].cmd


# ===========================================================================
# ppl_compare.py
# ===========================================================================

def test_ppl_compare_build_corpus(tmp_path, monkeypatch):
    mod = load_script("ppl_compare.py")
    root = tmp_path / "root"
    repo = tmp_path / "whack-26" / "whack26"
    repo.mkdir(parents=True)
    (repo / "b.py").write_text("BBBB", encoding="utf-8")
    (repo / "a.py").write_text("AAAA", encoding="utf-8")
    (repo / "missing.py")  # not created; injected in rglob list
    monkeypatch.setattr(mod, "ROOT", root)
    corpus_path = root / "results" / "ppl_corpus.txt"
    monkeypatch.setattr(mod, "CORPUS", corpus_path)
    missing = repo / "missing.py"
    files = [repo / "a.py", missing, repo / "b.py"]
    cli_env_override = lambda p, pat: files if p == repo else None
    # use monkeypatch on Path.rglob through cli_env fixture in caller? do direct here:
    orig_rglob = Path.rglob
    monkeypatch.setattr(Path, "rglob", lambda self, pat, *a, **k: iter(files) if self == repo else orig_rglob(self, pat))

    out = mod.build_corpus(target_bytes=6)
    assert out == corpus_path
    assert corpus_path.read_text(encoding="utf-8") == "AAAABB"[:6]
    # existing corpus >= target is reused untouched
    corpus_path.write_text("CACHEDDATA", encoding="utf-8")
    assert mod.build_corpus(target_bytes=4) == corpus_path
    assert corpus_path.read_text(encoding="utf-8") == "CACHEDDATA"
    # smaller corpus gets rebuilt
    assert mod.build_corpus(target_bytes=20) == corpus_path
    assert corpus_path.read_text(encoding="utf-8") == "AAAABBBB"


def test_ppl_compare_main_variants(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("ppl_compare.py")
    model_root = tmp_path / "models"
    variant_dir = model_root / "V1"
    variant_dir.mkdir(parents=True)
    model = variant_dir / "Qwen4-35B-A3B-V1-00001-of-00002.gguf"
    model.write_text("x", encoding="utf-8")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("C", encoding="utf-8")
    monkeypatch.setattr(mod, "MODEL_ROOT", model_root)
    monkeypatch.setattr(mod, "CORPUS", corpus)
    monkeypatch.setattr(mod, "PPL", tmp_path / "llama-perplexity.exe")
    monkeypatch.setattr(mod, "build_corpus", lambda: corpus)

    # Missing model -> 2
    monkeypatch.setattr(sys, "argv", ["ppl_compare.py", "NOPE"])
    assert mod.main() == 2
    assert json.loads(capsys.readouterr().out) == {
        "variant": "NOPE", "ok": False, "error": "model missing"}

    # Success with PPL on stdout
    monkeypatch.setattr(sys, "argv", ["ppl_compare.py", "V1"])
    cli_env.run_queue = [{"returncode": 0, "stdout":
                          "xx Final estimate: PPL = 3.456 +/- 0.123 yy\n", "stderr": ""}]
    assert mod.main() == 0
    assert json.loads(capsys.readouterr().out) == {
        "variant": "V1", "ok": True, "ppl": 3.456, "ppl_err": 0.123}
    cmd = cli_env.run_calls[0]["cmd"]
    assert cmd[0].endswith("llama-perplexity.exe")
    assert cmd[cmd.index("-m") + 1] == str(model)
    assert cmd[cmd.index("-f") + 1] == str(corpus)
    assert cli_env.run_calls[0]["kwargs"]["timeout"] == 7200

    # Match in stderr
    cli_env.run_queue = [{"returncode": 0, "stdout": "",
                          "stderr": "Final estimate: PPL = 4.5 +/- 0.25"}]
    assert mod.main() == 0
    assert json.loads(capsys.readouterr().out)["ppl"] == 4.5

    # No match -> 3 with tail
    long_out = "no match " + "z" * 800
    cli_env.run_queue = [{"returncode": 1, "stdout": long_out, "stderr": ""}]
    assert mod.main() == 3
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is False and res["tail"] == long_out[-600:]
    assert len(res["tail"]) == 600

    # default variant selected when argv has no variant -> model missing -> 2
    monkeypatch.setattr(sys, "argv", ["ppl_compare.py"])
    assert mod.main() == 2
    assert json.loads(capsys.readouterr().out)["variant"] == "UD-IQ2_XXS"


# ===========================================================================
# prefix_probe.py
# ===========================================================================

def test_prefix_probe_helpers_main_and_failures(cli_env, tmp_path, monkeypatch, capsys):
    src = tmp_path / "a.py"
    src.write_text("abcd", encoding="utf-8")
    monkeypatch.setenv("PFX_CHARS", "50")
    mod = load_script("prefix_probe.py")
    assert mod.PREFIX_CHARS == 50
    monkeypatch.setattr(mod, "SRC", [src, tmp_path / "missing.py"])
    assert mod.corpus(3) == "abc"
    assert mod.corpus(0) == ""

    cli_env.default_completion = {"timings": {
        "prompt_n": 5, "prompt_per_second": 9.96}}
    res = mod.ask("p", cache=True)
    assert res == {"wall_s": 1.0, "prompt_n": 5, "prefill_tok_s": 10.0}
    assert json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))["cache_prompt"] is True
    mod.ask("q", cache=False)
    assert json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))["cache_prompt"] is False

    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 100.0
    assert mod.wait_health(timeout=5) is False

    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.completion_queue = [
        {"timings": {"prompt_n": 12, "prompt_per_second": 5.0}},
        {"timings": {"prompt_n": 3, "prompt_per_second": 6.0}},
        {"timings": {"prompt_n": 1, "prompt_per_second": 7.0}},
    ]
    assert mod.main() == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["prefix_chars"] == 50
    assert [c["label"] for c in payload["calls"]] == [
        "prefix+A", "prefix+B", "A-only(control)"]
    assert payload["calls"][1]["prompt_n"] == 3
    proc = cli_env.popens[0]
    assert proc.cmd[proc.cmd.index("-c") + 1] == "131072"
    assert proc.cmd[proc.cmd.index("--cache-ram") + 1] == "2048"
    assert proc.cmd[proc.cmd.index("--host") + 1] == "127.0.0.1"
    assert proc.kwargs.get("cwd") == str(mod.EXE.parent)
    assert proc.terminated and proc.wait_calls == [30]
    assert cli_env.redirect.map(ROOT / "buildchain" / "prefix-probe.log").exists()

    cli_env.popens.clear()
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    assert mod.main() == 1
    assert json.loads(capsys.readouterr().out.strip()) == {"ok": False, "err": "server failed"}
    assert cli_env.popens[0].terminated

    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.completion_queue = [{"timings": {}} for _ in range(3)]
    cli_env.wait_timeout = True
    assert mod.main() == 0
    capsys.readouterr()
    assert cli_env.popens[0].killed


# ===========================================================================
# prompt_overlap.py
# ===========================================================================

def test_prompt_overlap_helpers_and_main(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("prompt_overlap.py")
    assert mod.text_of([{"content": "a"}, {"content": "b"}, {}]) == "a\nb\n"
    assert mod.lcp_len("abc", "abd") == 2
    assert mod.lcp_len("", "x") == 0

    empty = tmp_path / "empty_dir"
    empty.mkdir()
    monkeypatch.setattr(sys, "argv", ["prompt_overlap.py", str(empty)])
    assert mod.main() == 1
    assert "no dumps in" in capsys.readouterr().out

    d = make_prompt_dir(tmp_path / "dumps", [
        [{"content": "SYS"}, {"content": "AAAA"}],
        [{"content": "SYS"}, {"content": "AAAB"}],
        [{"content": "SYS"}, {"content": "AAAA"}],
    ])
    (d / "prompt_0009.json").write_text("{bad json", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["prompt_overlap.py", str(d)])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "requests: 3" in out
    assert "reusable vs previous request:" in out
    assert "reusable vs best earlier  :" in out
    # prompt strings are "SYS\nAAAA", "SYS\nAAAB", "SYS\nAAAA":
    # LCPs with previous: 0, 7, 7 -> 14; best earlier: 0, 7, 8 -> 15
    assert "reusable vs previous request: 14 chars" in out
    assert "reusable vs best earlier  : 15 chars" in out
    assert "from" in out

    # AGENT_DUMP_DIR env fallback when no argv
    monkeypatch.setattr(sys, "argv", ["prompt_overlap.py"])
    monkeypatch.setenv("AGENT_DUMP_DIR", str(d))
    assert mod.main() == 0
    assert "requests: 3" in capsys.readouterr().out


def test_prompt_overlap_truncates_table_to_25(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("prompt_overlap.py")
    prompts = [[{"content": "P"}, {"content": f"unique-{i}"}] for i in range(27)]
    d = make_prompt_dir(tmp_path / "many", prompts)
    monkeypatch.setattr(sys, "argv", ["prompt_overlap.py", str(d)])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "requests: 27" in out
    table_lines = [l for l in out.splitlines() if l.strip().startswith(tuple(str(i) for i in range(10)))]
    assert len(table_lines) >= 25
    assert "  26 " not in out  # rows[:25] only shows 0..24


# ===========================================================================
# qsa_ab.py
# ===========================================================================

def test_qsa_ab_corpus_health_and_run_arm(cli_env, tmp_path, monkeypatch):
    mod = load_script("qsa_ab.py")
    root = tmp_path / "whack-arch"
    research = tmp_path / "whack-26" / "whack26" / "research"
    research.mkdir(parents=True)
    (research / "pipeline.py").write_text("abc", encoding="utf-8")
    (research / "errors.py").write_text("def", encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", root)
    (root / "buildchain").mkdir(parents=True)
    assert mod.corpus(7) == "abc\n\nde"
    assert mod.corpus(0) == ""

    cli_env.popen_log_text = "1.0 I QSA_KERNEL dense path\n1.0 I QSA_KERNEL other\n" + \
        "\n".join(f"1.0 I QSA_KERNEL line{i}" for i in range(6))
    cli_env.default_completion = {"content": "answer\nline2", "timings": {
        "prompt_n": 100, "prompt_per_second": 20.04, "predicted_per_second": 3.335}}
    exe = tmp_path / "exe.exe"
    res = mod.run_arm("dense", exe, 7, 1024, 5, "f16", "q8_0", ["--kv-unified"])
    assert res["arm"] == "dense" and res["ok"] is True
    assert res["prompt_n"] == 100 and res["prefill_tok_s"] == 20.0
    assert res["decode_tok_s"] == 3.33 and res["sample"] == "answer line2"
    assert len(res["qsa_diag"]) == 4  # capped at 4
    assert res["qsa_diag"][0] == "QSA_KERNEL dense path"
    proc = cli_env.popens[0]
    assert proc.cmd[proc.cmd.index("-c") + 1] == "1024"
    assert proc.cmd[proc.cmd.index("-ctk") + 1] == "f16"
    assert proc.cmd[proc.cmd.index("-ctv") + 1] == "q8_0"
    assert "--kv-unified" in proc.cmd
    assert 2 in cli_env.sleeps  # inter-arm pause is mocked
    assert proc.terminated and proc.wait_calls == [30]

    cli_env.health_raise = False
    class Prog:
        def poll(self): return None
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 200.0
    assert mod.wait_health(timeout=5) is False

    cli_env.health_raise = True
    cli_env.time_step = 500.0
    bad = mod.run_arm("qsa", exe, 1, 1024, 5, "f16", "f16", [])
    assert bad == {"arm": "qsa", "ok": False, "err": "server failed"}
    assert cli_env.popens[-1].terminated

    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"content": "x", "timings": {}}
    cli_env.wait_timeout = True
    ok = mod.run_arm("qsa", exe, 1, 1024, 5, "f16", "f16", [])
    assert ok["ok"] is True and cli_env.popens[-1].killed


def test_qsa_ab_main_arm_pairing(cli_env, monkeypatch, capsys):
    cli_env.set_read_text_override("research/pipeline.py", "abc")
    mod = load_script("qsa_ab.py")
    calls = []

    def fake_run_arm(name, exe, chars, ctx, n_predict, ctk, ctv, extra):
        calls.append((name, str(exe), chars, ctx, n_predict, ctk, ctv, list(extra)))
        return {"arm": name, "ok": True}

    monkeypatch.setattr(mod, "run_arm", fake_run_arm)
    monkeypatch.setenv("QSA_CTX", "2048")
    monkeypatch.setenv("QSA_CHARS", "100")
    monkeypatch.setenv("QSA_NPREDICT", "7")
    monkeypatch.setenv("QSA_CTK", "q8_0")
    monkeypatch.setenv("QSA_CTV", "q8_0")
    monkeypatch.setenv("QSA_KVU", "1")
    monkeypatch.setenv("QSA_ARMS", "dense,qsa")
    monkeypatch.setenv("QSA_REPS", "2")
    monkeypatch.setattr(sys, "argv", ["qsa_ab.py"])
    mod.main()
    rows = json_lines(capsys.readouterr().out)[-1]
    assert [r["arm"] for r in rows] == [
        "dense-r0", "qsa-r0", "qsa-r0b", "dense-r0b",
        "dense-r1", "qsa-r1", "qsa-r1b", "dense-r1b"]
    assert [r["rep"] for r in rows] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert len(calls) == 8
    assert calls[0][0] == "dense-r0"
    assert calls[0][1] == str(mod.ARMS["dense"])
    assert calls[1][6] == "q8_0" and calls[0][3] == 2048 and calls[0][4] == 7
    assert "--kv-unified" in calls[0][7]

    # KVU off and a single arm -> no reversed duplicate pass
    calls.clear()
    monkeypatch.setenv("QSA_KVU", "0")
    monkeypatch.setenv("QSA_ARMS", "qsa")
    monkeypatch.setenv("QSA_REPS", "1")
    mod.main()
    rows2 = json_lines(capsys.readouterr().out)[-1]
    assert [r["arm"] for r in rows2] == ["qsa-r0"]
    assert calls[0][7] == []


# ===========================================================================
# qsa_logits.py
# ===========================================================================

def test_qsa_logits_helpers(cli_env, tmp_path, monkeypatch):
    cli_env.set_read_text_override("research/pipeline.py", "X" * 100)
    cli_env.set_read_text_override("research/errors.py", "")
    mod = load_script("qsa_logits.py")
    assert mod.corpus(10) == "X" * 10
    text = mod.build(100, n_needles=2)
    assert "IMPORTANT RECORD 1: the vault access code for PROJECT ORION is 4817." in text
    assert "IMPORTANT RECORD 2: the vault access code for PROJECT VEGA is 9026." in text
    assert "Question: list every PROJECT vault access code" in text
    assert text.endswith("Answer:\n")
    assert "LYRA" not in text

    d1 = {"completion_probabilities": [{
        "probs": [{"tok_str": "a", "prob": 0.7}, {"token": 5, "prob": 0.3}],
        "content": "hello"}], "content": "other"}
    norm, content = mod.top_probs(d1)
    assert norm == [{"t": "a", "p": 0.7}, {"t": 5, "p": 0.3}]
    assert content == "hello"
    d2 = {"completion_probabilities": [{
        "top_logprobs": [{"token": "z", "prob": 0.9}]}], "content": "c"}
    norm2, content2 = mod.top_probs(d2)
    assert norm2 == [{"t": "z", "p": 0.9}] and content2 is None
    assert mod.top_probs({"content": "plain"}) == ([], "plain")
    assert mod.top_probs({"completion_probabilities": [{}]}) == ([], None)

    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 200.0
    assert mod.wait_health(timeout=5) is False


def test_qsa_logits_main_comparison_success(cli_env, monkeypatch, capsys):
    cli_env.set_read_text_override("research/pipeline.py", "X" * 100)
    cli_env.set_read_text_override("research/errors.py", "")
    mod = load_script("qsa_logits.py")
    monkeypatch.setenv("LOGITS_CHARS", "100")
    monkeypatch.setenv("LOGITS_CTX", "2048")
    monkeypatch.setenv("LOGITS_ARMS", "dense,qsa")
    monkeypatch.setenv("LOGITS_TAG", "t1")
    monkeypatch.setenv("LOGITS_EXTRA", "--kv-unified --cache-ram 0")
    monkeypatch.setenv("LOGITS_NPREDICT", "2")

    cp_common = {
        "completion_probabilities": [
            {"id": 1, "token": "A", "logprob": -0.1,
             "top_logprobs": [{"id": 1, "logprob": -0.1}, {"id": 2, "logprob": -2.0}]},
            {"id": 2, "token": "B", "logprob": -0.5,
             "top_logprobs": [{"id": 2, "logprob": -0.5}]},
        ],
    }
    cp_qsa = {
        "completion_probabilities": [
            {"id": 1, "token": "A", "logprob": -0.1,
             "top_logprobs": [{"id": 1, "logprob": -0.1}, {"id": 2, "logprob": -2.3}]},
            {"id": 3, "token": "C", "logprob": -0.5,
             "top_logprobs": [{"id": 3, "logprob": -0.5}]},
        ],
    }
    cli_env.completion_queue = [
        {**cp_common, "timings": {"prompt_n": 50}},
        {**cp_qsa, "timings": {"prompt_n": 50}},
    ]
    mod.main()
    out_lines = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    raw = json.loads(out_lines[0])
    summary = json.loads(out_lines[1])
    assert len(raw) == 2
    assert raw[0]["arm"] == "dense" and raw[0]["ok"] is True
    assert raw[0]["top1_id"] == 1 and raw[0]["top1_tok"] == "A"
    assert raw[0]["seq"] == [
        {"id": 1, "tok": "A", "lp": -0.1}, {"id": 2, "tok": "B", "lp": -0.5}]
    assert summary["prompt_n"] == 50
    assert summary["top1_same"] is True
    assert summary["dense_top1"] == [1, "A"] and summary["qsa_top1"] == [1, "A"]
    assert summary["max_abs_dlogp"] == 0.3
    assert summary["identical"] is False
    assert summary["steps_generated"] == [2, 2]
    assert summary["same_upto_step"] == 1
    assert summary["dense_seq"] == [1, 2] and summary["qsa_seq"] == [1, 3]
    # dense arm sets GGML_QSA_DENSE, qsa arm does not
    assert cli_env.popens[0].kwargs["env"]["GGML_QSA_DENSE"] == "1"
    assert "GGML_QSA_DENSE" not in cli_env.popens[1].kwargs["env"]
    cmd = cli_env.popens[0].cmd
    assert cmd[cmd.index("-c") + 1] == "2048"
    assert "--kv-unified" in cmd
    assert cli_env.redirect.map(ROOT / "buildchain" / "qsa-logits-t1.log").exists()
    assert 2 in cli_env.sleeps


def test_qsa_logits_main_identical_missing_shared_and_failure(cli_env, monkeypatch, capsys):
    cli_env.set_read_text_override("research/pipeline.py", "X" * 50)
    mod = load_script("qsa_logits.py")
    monkeypatch.setenv("LOGITS_CHARS", "50")
    monkeypatch.setenv("LOGITS_CTX", "1024")
    monkeypatch.setenv("LOGITS_ARMS", "dense,qsa")
    monkeypatch.setenv("LOGITS_EXTRA", "")
    monkeypatch.delenv("LOGITS_TAG", raising=False)
    monkeypatch.delenv("LOGITS_NPREDICT", raising=False)

    cp = {"completion_probabilities": [
        {"id": 1, "token": "A", "logprob": -1.0,
         "top_logprobs": [{"id": 1, "logprob": -1.0}]},
    ]}
    cli_env.completion_queue = [
        {**cp, "timings": {"prompt_n": 5}},
        {**cp, "timings": {"prompt_n": 5}},
    ]
    mod.main()
    lines = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    summary = json.loads(lines[1])
    assert summary["max_abs_dlogp"] == 0.0 and summary["identical"] is True
    assert "--kv-unified" in cli_env.popens[0].cmd  # always added by cmd

    # No shared logprob ids -> max_abs_dlogp None, identical False
    cli_env.popens.clear()
    cli_env.urlopen_calls.clear()
    cli_env.completion_queue = [
        {"completion_probabilities": [{"id": 1, "token": "A", "logprob": -1.0,
                                       "top_logprobs": [{"id": 1, "logprob": -1.0}]}]},
        {"completion_probabilities": [{"id": 2, "token": "B", "logprob": -2.0,
                                       "top_logprobs": [{"id": 2, "logprob": -2.0}]}]},
    ]
    mod.main()
    lines = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    summary = json.loads(lines[1])
    assert summary["max_abs_dlogp"] is None and summary["identical"] is False
    assert summary["top1_same"] is False

    # One arm fails health -> len(arms_ok) != 2, no summary line
    cli_env.popens.clear()
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    mod.main()
    lines = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert len(lines) == 1
    raw = json.loads(lines[0])
    assert raw[0]["ok"] is False and raw[1]["ok"] is False

    # timeout wait kills
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.completion_queue = [
        {**cp, "timings": {}}, {**cp, "timings": {}},
    ]
    cli_env.wait_timeout = True
    mod.main()
    capsys.readouterr()
    assert all(p.killed for p in cli_env.popens[-2:])


# ===========================================================================
# qsa_probe.py
# ===========================================================================

def test_qsa_probe_fa_lines_helpers_and_main(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("qsa_probe.py")
    p = tmp_path / "src.py"
    p.write_text("abc", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", [p, tmp_path / "missing.py"])
    assert mod.corpus(5) == "abcab"

    log = tmp_path / "qsa.log"
    lines = ["1.0 I Flash Attention over K/V rows enabled",
             "1.0 W kv_unified true",
             "1.0 I resolve_fused_ops: ok"] + [
        f"1.0 I resolve_fused_ops line {i}" for i in range(8)]
    log.write_text("\n".join(lines), encoding="utf-8")
    got = mod.fa_lines(log)
    assert len(got) == 8  # capped at 8
    assert "Flash Attention over K/V rows enabled" in got
    assert "kv_unified true" in got
    assert mod.fa_lines(tmp_path / "missing.log") == []

    cli_env.health_raise = False
    class Prog:
        def poll(self): return None
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 200.0
    assert mod.wait_health(timeout=5) is False

    # Missing bundle -> 2
    monkeypatch.setattr(mod, "EXE", tmp_path / "missing_bundle.exe")
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    assert mod.main() == 2
    out = capsys.readouterr().out
    assert json.loads(out.strip())["ok"] is False
    assert "bundle missing" in out

    exe = tmp_path / "bundle.exe"
    exe.write_text("x", encoding="utf-8")
    monkeypatch.setattr(mod, "EXE", exe)
    monkeypatch.setenv("QSA_CTX", "4096")
    monkeypatch.setenv("QSA_CTK", "q8_0")
    monkeypatch.setenv("QSA_CTV", "q8_0")
    monkeypatch.setenv("QSA_CHARS", "5")
    monkeypatch.setenv("QSA_KVU", "1")
    cli_env.default_completion = {"timings": {
        "prompt_n": 3, "prompt_per_second": 10.04, "predicted_per_second": 2.225}}
    assert mod.main() == 0
    out = capsys.readouterr().out
    payload = json.loads(out.strip().splitlines()[-1])
    assert payload["ok"] is True and payload["prompt_n"] == 3
    assert payload["prefill_tok_s"] == 10.0 and payload["decode_tok_s"] == 2.23
    assert any("Flash Attention" in x for x in payload["fa"])
    proc = cli_env.popens[0]
    assert proc.cmd[proc.cmd.index("-c") + 1] == "4096"
    assert proc.cmd[proc.cmd.index("-ctk") + 1] == "q8_0"
    assert "--kv-unified" in proc.cmd
    assert proc.terminated and proc.wait_calls == [30]
    assert cli_env.redirect.map(ROOT / "buildchain" / "qsa-probe.log").exists()

    # health failure -> 3
    cli_env.popens.clear()
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    assert mod.main() == 3
    out = capsys.readouterr().out
    assert json.loads(out.strip())["ok"] is False
    assert cli_env.popens[0].terminated

    # KVU off and timeout kill
    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    monkeypatch.setenv("QSA_KVU", "0")
    cli_env.wait_timeout = True
    assert mod.main() == 0
    capsys.readouterr()
    assert "--kv-unified" not in cli_env.popens[0].cmd
    assert cli_env.popens[0].killed


# ===========================================================================
# qsa_recall.py
# ===========================================================================

def test_qsa_recall_helpers_build_prompt_and_parse(cli_env):
    mod = load_script("qsa_recall.py")
    text = "0123456789" * 10
    mod.filler = lambda n: text[:n]
    p = mod.build_prompt(40, n_needles=2)
    assert "IMPORTANT RECORD 1: the vault access code for PROJECT ORION is 4817." in p
    assert "IMPORTANT RECORD 2: the vault access code for PROJECT VEGA is 9026." in p
    assert "Question: list every PROJECT vault access code" in p
    assert p.endswith("Answer:\n")
    assert "LYRA" not in p

    got = mod.parse("ORION=4817\nvega: 9026\nLYRA = 3514")
    assert got["ORION"] == "4817" and got["VEGA"] == "9026" and got["LYRA"] == "3514"
    # tolerant matching: code within +/-120 chars of project name
    tolerant = mod.parse("record for ORION says the vault code is 4817 ok")
    assert tolerant == {"ORION": "4817"}
    wrong = mod.parse("ORION appears here with 9999 but actual is 123456 far away")
    assert "ORION" not in wrong or wrong["ORION"] == "123456"
    # repeated name far from the code -> not counted
    far = "ORION " + ("x" * 300) + " 4817"
    assert mod.parse(far) == {}

    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 200.0
    assert mod.wait_health(timeout=5) is False


def test_qsa_recall_main_success_degen_and_failure(cli_env, monkeypatch, capsys):
    mod = load_script("qsa_recall.py")
    mod.filler = lambda n: "0123456789" * max(1, n // 10)
    monkeypatch.delenv("REC_EXTRA", raising=False)
    monkeypatch.setenv("REC_CHARS", "60")
    monkeypatch.setenv("REC_CTX", "4096")
    monkeypatch.setenv("REC_NPREDICT", "20")
    monkeypatch.setenv("REC_NEEDLES", "2")
    monkeypatch.setenv("REC_ARMS", "dense,qsa")
    monkeypatch.setenv("REC_REPS", "1")
    monkeypatch.setenv("REC_TAG", "tag1")

    cli_env.completion_queue = [
        {"content": "ORION=4817\nVEGA=9026", "timings": {
            "prompt_n": 5, "prompt_per_second": 10.0, "predicted_per_second": 3.333}},
        {"content": "Assistant: x\nAssistant: y\nAssistant: z\nVEGA=9026",
         "timings": {"prompt_n": 5}},
    ]
    mod.main()
    out = capsys.readouterr().out
    rows = json.loads(out.strip().splitlines()[-1])
    assert len(rows) == 2
    a, b = rows
    assert a["arm"] == "dense" and a["rep"] == 0 and a["ok"] is True
    assert a["recall"] == "2/2" and a["degen"] is False
    assert a["got"] == {"ORION": "4817", "VEGA": "9026"}
    assert a["decode_tok_s"] == 3.33
    assert b["arm"] == "qsa" and b["recall"] == "1/2" and b["degen"] is True
    assert b["answer"] == "Assistant: x | Assistant: y | Assistant: z | VEGA=9026"
    assert cli_env.popens[0].kwargs["env"]["GGML_QSA_DENSE"] == "1"
    assert "GGML_QSA_DENSE" not in cli_env.popens[1].kwargs["env"]
    cmd = cli_env.popens[0].cmd
    assert cmd[cmd.index("-c") + 1] == "4096"
    assert "--kv-unified" in cmd
    assert cli_env.redirect.map(ROOT / "buildchain" / "qsa-recall-tag1.log").exists()
    assert 2 in cli_env.sleeps

    # REC_EXTRA is appended; reps loop arms outer; health failure entry
    cli_env.popens.clear()
    cli_env.urlopen_calls.clear()
    monkeypatch.setenv("REC_EXTRA", "--foo bar")
    monkeypatch.setenv("REC_ARMS", "qsa")
    monkeypatch.setenv("REC_REPS", "2")
    cli_env.completion_queue = [
        {"content": "</assistant> x</assistant> y</assistant>",
         "timings": {}},
        {"content": "", "timings": {}},
    ]
    mod.main()
    rows2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert [(r["arm"], r["rep"]) for r in rows2] == [("qsa", 0), ("qsa", 1)]
    assert rows2[0]["degen"] is True and rows2[1]["degen"] is False
    assert "--foo" in cli_env.popens[0].cmd and "bar" in cli_env.popens[0].cmd

    cli_env.popens.clear()
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    monkeypatch.setenv("REC_REPS", "1")
    mod.main()
    rows3 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rows3 == [{"arm": "qsa", "rep": 0, "ok": False, "err": "server failed"}]

    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.wait_timeout = True
    cli_env.default_completion = {"content": "", "timings": {}}
    mod.main()
    capsys.readouterr()
    assert cli_env.popens[-1].killed


# ===========================================================================
# qsa_repoqa.py
# ===========================================================================

def test_qsa_repoqa_corpus_constants_and_score(cli_env, tmp_path, monkeypatch):
    mod = load_script("qsa_repoqa.py")
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "a.py").write_text("ALPHA_CONST = 12345\nBETA_STR = \"hello\"\n", encoding="utf-8")
    (repo / "sub" / "b.py").write_text("GAMMA_CONST = 99\n", encoding="utf-8")
    (repo / "ignore.txt").write_text("NOPE_CONST = 1\n", encoding="utf-8")
    monkeypatch.setattr(mod, "REPO", repo)
    text, files = mod.corpus(10000)
    assert len(files) == 2
    assert "# ===== FILE: a.py =====" in text
    assert "sub" in text and "b.py =====" in text
    assert "NOPE_CONST" not in text
    short, _ = mod.corpus(20)
    assert len(short) == 20

    # OSError in read_text is skipped
    orig_rt = Path.read_text
    def raising_rt(self, *a, **kw):
        if self.name == "b.py":
            raise OSError("gone")
        return orig_rt(self, *a, **kw)
    monkeypatch.setattr(Path, "read_text", raising_rt)
    text2, files2 = mod.corpus(10000)
    assert "GAMMA_CONST" not in text2 and len(files2) == 2
    monkeypatch.setattr(Path, "read_text", orig_rt)

    consts = mod.pick_constants("ALPHA_CONST = 12345\nBETA_STR = \"hello\"\n"
                               "short = 1\nlower_case = 2\nGAMMA_CONST = 9999999\n")
    assert consts == [("ALPHA_CONST", "12345"), ("BETA_STR", "hello")]
    many = "\n".join(f"CONST_STEP_{i:02d} = {i}" for i in range(12))
    picked = mod.pick_constants(many, n=6)
    assert len(picked) == 6
    assert [p[0] for p in picked] == [f"CONST_STEP_{i:02d}" for i in range(0, 12, 2)]
    # fewer than n -> all in pattern order
    few = "B_STR = \"zz\"\nA_NUM = 42\n"
    assert mod.pick_constants(few, n=6) == [("A_NUM", "42"), ("B_STR", "zz")]

    assert mod.score("A_NUM = 42 and B_STR = zz",
                     [("A_NUM", "42"), ("B_STR", "zz"), ("MISS", "1")]) == {
        "A_NUM": "42", "B_STR": "zz"}
    assert mod.score("A_NUM " + "x" * 200 + " 42", [("A_NUM", "42")]) == {}
    assert mod.score("A_NUM value is 42", [("A_NUM", "42")]) == {"A_NUM": "42"}

    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 200.0
    assert mod.wait_health(timeout=5) is False


def test_qsa_repoqa_main_success_failure_timeout(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("qsa_repoqa.py")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text(
        "ALPHA_CONST = 12345\nBETA_CONST = \"hello\"\n", encoding="utf-8")
    monkeypatch.setattr(mod, "REPO", repo)
    monkeypatch.delenv("QA_TAG", raising=False)
    monkeypatch.setenv("QA_CHARS", "10000")
    monkeypatch.setenv("QA_CTX", "8192")
    monkeypatch.setenv("QA_NPREDICT", "30")
    monkeypatch.setenv("QA_ARMS", "dense,qsa")
    monkeypatch.setenv("QA_REPS", "1")

    cli_env.completion_queue = [
        {"content": "ALPHA_CONST=12345\nBETA_CONST=hello", "timings": {
            "prompt_n": 22, "prompt_per_second": 10.0, "predicted_per_second": 4.444}},
        {"content": "ALPHA_CONST=wrong", "timings": {"prompt_n": 22}},
    ]
    mod.main()
    rows = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert len(rows) == 2
    a, b = rows
    assert a["arm"] == "dense" and a["rep"] == 0 and a["ok"] is True
    assert a["score"] == "2/2" and a["gt"] == {"ALPHA_CONST": "12345", "BETA_CONST": "hello"}
    assert a["got"] == {"ALPHA_CONST": "12345", "BETA_CONST": "hello"}
    assert a["decode_tok_s"] == 4.44
    assert b["arm"] == "qsa" and b["score"] == "0/2" and b["got"] == {}
    assert b["answer"] == "ALPHA_CONST=wrong"
    assert cli_env.popens[0].kwargs["env"]["GGML_QSA_DENSE"] == "1"
    assert "GGML_QSA_DENSE" not in cli_env.popens[1].kwargs["env"]
    cmd = cli_env.popens[0].cmd
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert "--kv-unified" in cmd
    assert cli_env.redirect.map(ROOT / "buildchain" / "qsa-repoqa-run.log").exists()
    assert 2 in cli_env.sleeps

    # reps outer / arms inner
    cli_env.popens.clear()
    cli_env.urlopen_calls.clear()
    monkeypatch.setenv("QA_ARMS", "qsa")
    monkeypatch.setenv("QA_REPS", "2")
    cli_env.completion_queue = [{"content": "", "timings": {}} for _ in range(2)]
    mod.main()
    rows2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert [(r["arm"], r["rep"]) for r in rows2] == [("qsa", 0), ("qsa", 1)]

    # health fail entry
    cli_env.popens.clear()
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    monkeypatch.setenv("QA_REPS", "1")
    mod.main()
    rows3 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rows3 == [{"arm": "qsa", "rep": 0, "ok": False, "err": "server failed"}]

    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.wait_timeout = True
    cli_env.default_completion = {"content": "", "timings": {}}
    mod.main()
    capsys.readouterr()
    assert cli_env.popens[-1].killed


# ===========================================================================
# qwen4_profile.py
# ===========================================================================

def test_qwen4_profile_main_thorough(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("qwen4_profile.py")
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    agent = tmp_path / "agent"
    agent.mkdir()
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "AGENT", agent)
    monkeypatch.setattr(mod, "EXE", tmp_path / "srv.exe")

    profile = {
        "task": "t1",
        "model_file": "models/m.gguf",
        "ple_file": "models/p.gguf",
        "server": {
            "ngl": 50, "device": "CPU", "main_gpu": 1, "fit": "on",
            "ctx": 4096, "flash_attn": "off", "cache_type_k": "f16",
            "cache_type_v": "f16", "ubatch": 128, "batch": 256,
            "slots": 2, "spec_type": "none", "spec_draft_n_max": 5,
            "cache_ram": 1024, "cache_reuse": 256,
        },
        "harness": {
            "compact_targets": True, "cache_prompt": True, "fast_tests": True,
            "skip_plan_tests": True, "no_plan": True, "async_tests": True,
        },
        "model": "mymodel",
    }
    pf = tmp_path / "profile.json"
    pf.write_text(json.dumps(profile), encoding="utf-8")
    cli_env.run_queue = [{"returncode": 3, "stdout": "seed output", "stderr": ""}]
    out_arg = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", [
        "qwen4_profile.py", "--profile", str(pf), "--task", "override",
        "--seeds", "1,2", "--out", str(out_arg)])
    assert mod.main() == 3
    out = capsys.readouterr().out
    assert "CMD " in out and "HEALTH True" in out and "seed output" in out
    proc = cli_env.popens[0]
    cmd = proc.cmd
    assert cmd[0].endswith("srv.exe")
    assert cmd[cmd.index("-m") + 1] == str(root / "models/m.gguf")
    assert cmd[cmd.index("--ple") + 1] == str(root / "models/p.gguf")
    assert cmd[cmd.index("-ngl") + 1] == "50"
    assert cmd[cmd.index("-dev") + 1] == "CPU"
    assert cmd[cmd.index("-c") + 1] == "4096"
    assert cmd[cmd.index("-fa") + 1] == "off"
    assert cmd[cmd.index("-ctk") + 1] == "f16"
    assert cmd[cmd.index("-ub") + 1] == "128"
    assert cmd[cmd.index("-np") + 1] == "2"
    assert cmd[cmd.index("--alias") + 1] == "mymodel"
    assert cmd[cmd.index("--cache-reuse") + 1] == "256"
    assert cmd[cmd.index("--cache-ram") + 1] == "1024"
    run_call = cli_env.run_calls[0]
    cmd2 = run_call["cmd"]
    assert cmd2[1].endswith("run_seeds.py")
    assert cmd2[cmd2.index("--task") + 1] == "override"
    assert cmd2[cmd2.index("--model") + 1] == "mymodel"
    assert cmd2[cmd2.index("--seeds") + 1] == "1,2"
    assert cmd2[cmd2.index("--out") + 1] == str(out_arg)
    env = run_call["kwargs"]["env"]
    for k in ("AGENT_COMPACT_TARGETS", "AGENT_CACHE_PROMPT", "AGENT_FAST_TESTS",
              "AGENT_SKIP_PLAN_TESTS", "AGENT_NO_PLAN", "AGENT_ASYNC_TESTS"):
        assert env[k] == "1"
    assert proc.terminated and proc.wait_calls == [20]
    assert (root / "results" / "override_profile_server.log").exists()


def test_qwen4_profile_defaults_health_fail_and_missing_arg(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("qwen4_profile.py")
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    agent = tmp_path / "agent"
    agent.mkdir()
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "AGENT", agent)
    monkeypatch.setattr(mod, "EXE", tmp_path / "srv.exe")

    pf = tmp_path / "min.json"
    pf.write_text(json.dumps({
        "task": "tdef", "model_file": "m.gguf", "ple_file": "p.gguf",
        "server": {}, "harness": {},
    }), encoding="utf-8")
    cli_env.run_queue = [{"returncode": 0, "stdout": "ok", "stderr": ""}]
    monkeypatch.setattr(sys, "argv", ["qwen4_profile.py", "--profile", str(pf)])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "CMD " in out
    cmd = cli_env.popens[0].cmd
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("-dev") + 1] == "ROCm0"
    assert cmd[cmd.index("-mg") + 1] == "0"
    assert cmd[cmd.index("-c") + 1] == "32768"
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert cmd[cmd.index("-ctv") + 1] == "q8_0"
    assert cmd[cmd.index("-ub") + 1] == "2048"
    assert cmd[cmd.index("-b") + 1] == "8192"
    assert cmd[cmd.index("-np") + 1] == "1"
    assert cmd[cmd.index("--alias") + 1] == "qwen4-fast"
    assert "--cache-reuse" not in cmd
    run_call = cli_env.run_calls[0]
    c2 = run_call["cmd"]
    assert c2[c2.index("--task") + 1] == "tdef"
    assert c2[c2.index("--out") + 1] == "results/seeds_tdef_qwen4-fast_seed0.json"
    env = run_call["kwargs"]["env"]
    for k in ("AGENT_COMPACT_TARGETS", "AGENT_CACHE_PROMPT", "AGENT_FAST_TESTS",
              "AGENT_SKIP_PLAN_TESTS", "AGENT_NO_PLAN", "AGENT_ASYNC_TESTS"):
        assert env[k] == "0"

    # Health failure returns 1, run_seeds not invoked
    cli_env.popens.clear()
    cli_env.run_calls.clear()
    cli_env.health_raise = True
    cli_env.time_step = 400.0
    monkeypatch.setattr(sys, "argv", ["qwen4_profile.py", "--profile", str(pf)])
    assert mod.main() == 1
    assert "HEALTH False" in capsys.readouterr().out
    assert cli_env.run_calls == []
    assert cli_env.popens[0].terminated

    # wait timeout kills
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.wait_timeout = True
    cli_env.popens.clear()
    assert mod.main() == 0
    capsys.readouterr()
    assert cli_env.popens[0].killed

    # argparse requires --profile
    monkeypatch.setattr(sys, "argv", ["qwen4_profile.py"])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 2


# ===========================================================================
# qwen4_t240.py
# ===========================================================================

def test_qwen4_t240_dry_run_flags(cli_env, monkeypatch, capsys):
    monkeypatch.setenv("QWEN4_DRYRUN", "1")
    monkeypatch.setenv("QWEN4_UB", "128")
    monkeypatch.setenv("QWEN4_B", "512")
    monkeypatch.setenv("QWEN4_SLOTS", "2")
    monkeypatch.setenv("QWEN4_LZM", "off")
    monkeypatch.setenv("QWEN4_TOPK", "4")
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "qwen4_t240.py")
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "CMD " in out
    assert "-ub 128" in out and "-b 512" in out and "-np 2" in out
    assert "--lazy-mode off" in out
    assert "qwen4exp.expert_used_count=int:4" in out
    assert cli_env.popens == []


def test_qwen4_t240_full_run(cli_env, monkeypatch, capsys):
    monkeypatch.delenv("QWEN4_DRYRUN", raising=False)
    for k in ("QWEN4_UB", "QWEN4_B", "QWEN4_SLOTS", "QWEN4_LZM", "QWEN4_TOPK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TASK", "my_task")
    cli_env.default_completion = {
        "choices": [{"message": {"content": "OK from preflight"}}],
    }
    cli_env.run_queue = [{"returncode": 0, "stdout": "seed run output", "stderr": ""}]
    run_cli(monkeypatch, "qwen4_t240.py")
    out = capsys.readouterr().out
    assert "CMD " in out and "HEALTH True" in out
    assert "PREFLIGHT OK from preflight" in out
    assert "TASK_EXIT 0" in out and "seed run output" in out
    proc = cli_env.popens[0]
    assert "--lazy-mode" not in proc.cmd and "--override-kv" not in proc.cmd
    assert proc.terminated and proc.wait_calls == [30]
    chat = [c for c in cli_env.urlopen_calls if c["url"].endswith("/v1/chat/completions")]
    assert len(chat) == 1
    assert json.loads(chat[0]["data"].decode("utf-8"))["model"] == "qwen4-iq2xxs"
    run_call = cli_env.run_calls[0]
    assert run_call["cmd"][1].endswith("run_seeds.py")
    assert run_call["cmd"][run_call["cmd"].index("--task") + 1] == "my_task"
    assert run_call["cmd"][run_call["cmd"].index("--out") + 1] == \
        "results/seeds_my_task_qwen4_iq2xxs_seed0.json"
    env = run_call["kwargs"]["env"]
    assert env["AGENT_COMPACT_TARGETS"] == "1" and env["AGENT_CACHE_PROMPT"] == "0"
    assert env["AGENT_NO_PLAN"] == "1" and env["AGENT_ASYNC_TESTS"] == "1"
    assert cli_env.redirect.map(ROOT / "results" / "qwen4_t240_server.log").exists()


def test_qwen4_t240_failures_and_timeout(cli_env, monkeypatch, capsys):
    monkeypatch.delenv("QWEN4_DRYRUN", raising=False)
    monkeypatch.delenv("TASK", raising=False)
    cli_env.popen_poll_exit = 5
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "qwen4_t240.py")
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "HEALTH False" in out and "SERVER_EXIT 5" in out
    assert cli_env.popens[0].terminated

    cli_env.popens.clear()
    cli_env.popen_poll_exit = None
    cli_env.default_completion = {"choices": [{"message": {"content": "OK"}}]}
    cli_env.run_queue = [{"returncode": 0, "stdout": "", "stderr": ""}]
    cli_env.wait_timeout = True
    run_cli(monkeypatch, "qwen4_t240.py")
    capsys.readouterr()
    assert cli_env.popens[0].killed


# ===========================================================================
# qwen4_task.py
# ===========================================================================

def test_qwen4_task_full_flags_and_row(cli_env, monkeypatch, capsys):
    monkeypatch.setenv("QWEN4_UB", "128")
    monkeypatch.setenv("QWEN4_B", "512")
    monkeypatch.setenv("QWEN4_SLOTS", "2")
    monkeypatch.setenv("QWEN4_CRAM", "2048")
    monkeypatch.setenv("QWEN4_SPEC", "draft-mtp")
    monkeypatch.setenv("QWEN4_DRAFT_N", "4")
    monkeypatch.setenv("QWEN4_LZM", "off")
    monkeypatch.setenv("QWEN4_TOPK", "6")
    monkeypatch.setenv("QWEN4_CACHE_REUSE", "256")
    monkeypatch.setenv("QWEN4_CACHE_IDLE", "1")
    monkeypatch.setenv("TASK", "tmy")
    monkeypatch.setenv("TEMP", "0.7")
    cli_env.write_redirected(
        ROOT / "agent" / "results" / "repo_tmy_low.jsonl",
        '{"tests_passed": 0}\n'
        '{"tests_passed": 7, "tests_total": 9, "resolved": true, "wall_s": 1.5,'
        ' "tokens_in": 3, "tokens_out": 4, "extra": "drop"}\n')
    cli_env.run_queue = [{"returncode": 0, "stdout": "TASKOUT", "stderr": "ERR"}]
    run_cli(monkeypatch, "qwen4_task.py")
    out = capsys.readouterr().out
    assert "CMD " in out and "HEALTH True" in out
    assert "TASK_EXIT 0" in out and "TASKOUT" in out and "ERR" in out
    assert "ROW " in out
    row_line = [l for l in out.splitlines() if l.startswith("ROW ")][-1]
    assert json.loads(row_line[4:]) == {
        "tests_passed": 7, "tests_total": 9, "resolved": True,
        "wall_s": 1.5, "tokens_in": 3, "tokens_out": 4}
    proc = cli_env.popens[0]
    cmd = proc.cmd
    assert cmd[cmd.index("-ub") + 1] == "128"
    assert cmd[cmd.index("-b") + 1] == "512"
    assert cmd[cmd.index("-np") + 1] == "2"
    assert cmd[cmd.index("--cache-ram") + 1] == "2048"
    assert cmd[cmd.index("--ple") + 1].endswith("00002-of-00002.gguf")
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "4"
    assert cmd[cmd.index("--lazy-mode") + 1] == "off"
    assert "qwen4exp.expert_used_count=int:6" in cmd
    assert cmd[cmd.index("--cache-reuse") + 1] == "256"
    assert "--cache-idle-slots" in cmd
    assert proc.terminated and proc.wait_calls == [30]
    assert cli_env.redirect.map(ROOT / "results" / "qwen4_task_server.log").exists()

    run_call = cli_env.run_calls[0]
    c2 = run_call["cmd"]
    assert c2[1].endswith("run_task.py")
    assert c2[c2.index("--task") + 1] == "tmy"
    assert c2[c2.index("--base-url") + 1].endswith("/v1")
    assert c2[c2.index("--temperature") + 1] == "0.7"
    env = run_call["kwargs"]["env"]
    assert env["WHACK26_LLM_PROVIDER"] == "mock"
    assert env["WHACK26_EMBED_PROVIDER"] == "mock"
    assert env["WHACK26_OFFLINE"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert "PYTHONPATH" in env


def test_qwen4_task_minimal_cmd_health_fail_and_timeout(cli_env, monkeypatch, capsys):
    for k in ("QWEN4_UB", "QWEN4_B", "QWEN4_SLOTS", "QWEN4_CRAM", "QWEN4_SPEC",
              "QWEN4_DRAFT_N", "QWEN4_LZM", "QWEN4_TOPK", "QWEN4_CACHE_REUSE",
              "QWEN4_CACHE_IDLE", "TASK", "TEMP"):
        monkeypatch.delenv(k, raising=False)
    # PLE missing -> --ple omitted; SPEC=none -> no spec flags; CRAM default 0
    monkeypatch.setenv("QWEN4_SPEC", "none")
    cli_env.exists_override = lambda p: False if str(p).endswith(".gguf") else None
    cli_env.run_queue = [{"returncode": 2, "stdout": "", "stderr": ""}]
    run_cli(monkeypatch, "qwen4_task.py")
    out = capsys.readouterr().out
    proc = cli_env.popens[0]
    assert "--ple" not in proc.cmd and "--spec-type" not in proc.cmd
    assert "--lazy-mode" not in proc.cmd and "--cache-reuse" not in proc.cmd
    assert "--cache-idle-slots" not in proc.cmd
    assert proc.cmd[proc.cmd.index("--cache-ram") + 1] == "0"
    assert "TASK_EXIT 2" in out
    # ROW missing -> nothing printed for ROW
    assert "ROW " not in out
    c2 = cli_env.run_calls[0]["cmd"]
    assert c2[c2.index("--task") + 1] == "t1_infer_target_boundary"
    assert c2[c2.index("--temperature") + 1] == "0"

    # health failure exits 1
    cli_env.popens.clear()
    cli_env.popen_poll_exit = 6
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "qwen4_task.py")
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "HEALTH False" in out and cli_env.popens[0].terminated

    # timeout wait kills
    cli_env.popens.clear()
    cli_env.popen_poll_exit = None
    cli_env.run_queue = [{"returncode": 0, "stdout": "", "stderr": ""}]
    cli_env.wait_timeout = True
    run_cli(monkeypatch, "qwen4_task.py")
    capsys.readouterr()
    assert cli_env.popens[0].killed

    # explicit SPEC=none disables spec even when PLE exists
    cli_env.wait_timeout = False
    cli_env.exists_override = None
    cli_env.popens.clear()
    monkeypatch.setenv("QWEN4_SPEC", "none")
    run_cli(monkeypatch, "qwen4_task.py")
    capsys.readouterr()
    assert "--spec-type" not in cli_env.popens[0].cmd


# ===========================================================================
# radix_prefix_bench.py
# ===========================================================================

def test_radix_prefix_bench_make_prefix_and_run_branch(cli_env, monkeypatch):
    mod = load_script("radix_prefix_bench.py")
    p = mod.make_prefix(10, "s1")
    assert len(p) == 400  # minimum target chars
    assert p.startswith("SHARED PREFIX s1. ")
    p2 = mod.make_prefix(100, "s2")
    assert len(p2) == 400
    p3 = mod.make_prefix(200, "s3")
    assert len(p3) == 800
    assert p3.startswith("SHARED PREFIX s3. ")
    assert "The quick brown fox" in p3
    assert p != p2

    calls = []
    def fake_post(port, prompt, decode, timeout=3600, slot=None):
        calls.append((port, prompt, decode, timeout, slot))
        return {"timings": {
            "prompt_n": 11, "prompt_ms": 22.5, "prompt_per_second": 7.0,
            "predicted_n": 4, "predicted_per_second": 2.0}}
    monkeypatch.setattr(mod.ta, "_post", fake_post)
    r = mod.run_branch(9000, 2, "PRE", "SUF", 6)
    assert calls[0][0] == 9000 and calls[0][2] == 6
    assert calls[0][3] == 1800.0 and calls[0][4] == 2
    assert calls[0][1].startswith("PRE\n\nBRANCH:\nSUF")
    assert r == {"slot": 2, "wall_s": 1.0, "prompt_n": 11, "prompt_ms": 22.5,
                 "prompt_per_second": 7.0, "predicted_n": 4,
                 "predicted_per_second": 2.0}
    monkeypatch.setattr(mod.ta, "_post", lambda *a, **k: {})
    r2 = mod.run_branch(1, 0, "P", "S", 1)
    assert r2["prompt_n"] is None and r2["wall_s"] == 1.0


def test_radix_prefix_bench_bench_arm_variants(cli_env, tmp_path, monkeypatch):
    mod = load_script("radix_prefix_bench.py")
    rt = _FakeRuntime(tmp_path / "slots")
    rt.slot_save_dir.mkdir()

    monkeypatch.setattr(mod, "run_branch",
                        lambda port, slot, prefix, suffix, decode: {
                            "slot": slot, "wall_s": 1.0 + slot,
                            "prompt_n": 10 + slot, "prompt_ms": 5.0})
    base = mod.bench_arm(1234, rt, "baseline", 2, 100, 4)
    assert base["arm"] == "baseline" and base["branches"] == 2
    assert [r["slot"] for r in base["rows"]] == [0, 1]
    assert base["prime"] is None and base["restores"] == []
    assert base["prefix_target_tokens"] == 100
    assert base["prefix_chars"] == 400
    assert base["prefix_tokens_measured"] == 10  # min of prompt_ns
    assert base["prompt_n_sum"] == 21
    assert base["prompt_ms_sum"] == 10.0
    assert base["wall_s"] == 1.0
    assert base["projected_radix_kv_saved_mb"] == round(
        1 * 10 * mod.KV_BYTES_PER_TOKEN / (1024 * 1024), 2)

    # primed arm saves/restores and unlinks slot file
    primed_calls = []
    def prime(port, slot, prefix, basefile):
        primed_calls.append(("prime", slot, basefile))
        (rt.slot_save_dir / basefile).write_bytes(b"abc")
        return {"ok": True, "prompt_n": 50, "prime_s": 2.0, "save_s": 0.5}
    def restore(port, slot, basefile):
        primed_calls.append(("restore", slot, basefile))
        return {"ok": True, "elapsed_s": 0.25}
    monkeypatch.setattr(mod.ta, "prime_base_slot", prime)
    monkeypatch.setattr(mod.ta, "restore_base_slot", restore)
    monkeypatch.setattr(mod, "run_branch",
                        lambda *a: {"slot": a[1], "wall_s": 3.0,
                                    "prompt_n": 2, "prompt_ms": 1.0})
    prim = mod.bench_arm(1234, rt, "primed", 3, 100, 4)
    assert prim["arm"] == "primed"
    assert prim["prefix_tokens_measured"] == 50
    assert prim["prime"]["ok"] is True
    assert [r["slot"] for r in prim["restores"]] == [1, 2]
    assert primed_calls[0][0] == "prime"
    basefile = primed_calls[0][2]
    assert not (rt.slot_save_dir / basefile).exists()
    assert prim["prompt_n_sum"] == 6
    assert prim["projected_radix_kv_saved_mb"] == round(
        2 * 50 * mod.KV_BYTES_PER_TOKEN / (1024 * 1024), 2)

    # primed with failed prime, missing prompt_n and missing slot file
    primed_calls.clear()
    monkeypatch.setattr(mod.ta, "prime_base_slot", lambda *a: {"ok": False})
    monkeypatch.setattr(mod, "run_branch",
                        lambda *a: {"slot": a[1], "wall_s": 1.0,
                                    "prompt_n": None, "prompt_ms": None})
    prim2 = mod.bench_arm(1234, rt, "primed", 2, 100, 4)
    assert prim2["prime"]["ok"] is False and prim2["restores"] == []
    assert prim2["prefix_tokens_measured"] is None
    assert prim2["prompt_n_sum"] is None and prim2["prompt_ms_sum"] == 0.0
    assert prim2["projected_radix_kv_saved_mb"] == round(
        1 * 100 * mod.KV_BYTES_PER_TOKEN / (1024 * 1024), 2)

    # radix arm is a projection with no rows
    rad = mod.bench_arm(1234, rt, "radix", 2, 100, 4)
    assert rad["arm"] == "radix" and rad["rows"] == []
    assert rad["prime"]["kind"] == "projection"
    assert rad["prompt_n_sum"] is None
    assert rad["prefix_tokens_measured"] is None
    assert rad["projected_radix_kv_saved_mb"] == round(
        1 * 100 * mod.KV_BYTES_PER_TOKEN / (1024 * 1024), 2)

    with pytest.raises(ValueError):
        mod.bench_arm(1234, rt, "bogus", 2, 100, 4)


def test_radix_prefix_bench_main_full_and_projection(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("radix_prefix_bench.py")
    rt = _FakeRuntime(tmp_path / "slots_main")
    rt.slot_save_dir.mkdir()
    seen = {}
    class FakeSR:
        @staticmethod
        def from_env(log=None):
            seen["log"] = log
            return rt
    monkeypatch.setattr(mod.ta, "SharedRuntime", FakeSR)

    def fake_bench_arm(port, rtt, arm, k, prefix_tokens, decode):
        seen.setdefault("calls", []).append((port, arm, k, prefix_tokens, decode))
        if arm == "baseline":
            return {"arm": "baseline", "branches": k, "wall_s": 2.0,
                    "prompt_n_sum": 10 * k, "prompt_ms_sum": 5.0,
                    "prime": None, "restores": []}
        return {"arm": "primed", "branches": k, "wall_s": 1.5,
                "prompt_n_sum": 2 * k, "prompt_ms_sum": 3.0,
                "prime": {"ok": True, "prime_s": 1.0, "save_s": 0.2},
                "restores": [{"elapsed_s": 0.1}, {"elapsed_s": 0.2}],
                "prefix_tokens_measured": 90,
                "projected_radix_kv_saved_mb": 12.34,
                "rows": [{"wall_s": 1.0, "prompt_n": 20},
                         {"wall_s": 1.3, "prompt_n": 21}]}

    monkeypatch.setattr(mod, "bench_arm", fake_bench_arm)
    out = tmp_path / "o" / "results.json"
    sha_before = set((tmp_path / "o").glob("*")) if (tmp_path / "o").exists() else set()
    argv = ["--branches", "2,,4", "--prefix-tokens", "100", "--decode", "3",
            "--out", str(out), "--log", str(tmp_path / "srv")]
    assert mod.main(argv) == 0
    text = capsys.readouterr().out
    assert "starting server ctx=" in text and "wrote" in text
    assert seen["log"] == tmp_path / "srv"
    assert [c[1:] for c in seen["calls"]] == [
        ("baseline", 2, 100, 3), ("primed", 2, 100, 3),
        ("baseline", 4, 100, 3), ("primed", 4, 100, 3)]
    assert rt.started == 1 and rt.stopped == 1
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["config"] == {
        "branches": [2, 4], "prefix_tokens": 100, "decode": 3,
        "ctx": rt.ctx, "np": rt.npar, "kv_bytes_per_token": mod.KV_BYTES_PER_TOKEN}
    results = data["results"]
    assert len(results) == 6  # 4 measured + 2 radix projections
    rad2 = results[4]
    assert rad2["arm"] == "radix" and rad2["branches"] == 2
    assert rad2["wall_s_projected"] == round(1.0 + 1.3, 3)
    assert rad2["baseline_wall_s"] == 2.0 and rad2["primed_wall_s"] == 1.5
    assert rad2["prime_s"] == 1.0 and rad2["save_s"] == 0.2
    assert rad2["restore_s"] == 0.3
    assert rad2["primed_save_restore_overhead_s"] == 0.5
    assert rad2["prefix_tokens_measured"] == 90
    assert rad2["estimated_prefix_kv_saved_mb"] == 12.34
    assert rad2["suffix_prompt_tokens_est"] == [20, 21]


def test_radix_prefix_bench_main_failed_prime_and_exception(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("radix_prefix_bench.py")
    rt = _FakeRuntime(tmp_path / "s2")
    rt.slot_save_dir.mkdir()
    class FakeSR:
        @staticmethod
        def from_env(log=None):
            return rt
    monkeypatch.setattr(mod.ta, "SharedRuntime", FakeSR)
    monkeypatch.setattr(mod, "bench_arm", lambda port, rtt, arm, k, pt, d: {
        "arm": arm, "branches": k, "wall_s": 1.0, "prompt_n_sum": None,
        "prompt_ms_sum": 0.0,
        "prime": {"ok": False} if arm == "primed" else None,
        "restores": [], "prefix_tokens_measured": None,
        "projected_radix_kv_saved_mb": 0.0})
    out = tmp_path / "r.json"
    assert mod.main(["--branches", "2", "--out", str(out), "--log", str(tmp_path / "l")]) == 0
    capsys.readouterr()
    results = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert [r["arm"] for r in results] == ["baseline", "primed"]  # no radix row

    # exception still stops runtime
    def boom(*a):
        raise RuntimeError("boom")
    monkeypatch.setattr(mod, "bench_arm", boom)
    with pytest.raises(RuntimeError, match="boom"):
        mod.main(["--branches", "2", "--out", str(out), "--log", str(tmp_path / "l")])
    assert rt.stopped == 2

    # empty branch list writes config with empty results
    monkeypatch.setattr(mod, "bench_arm", lambda *a: {})
    assert mod.main(["--branches", ",,", "--out", str(out), "--log", str(tmp_path / "l")]) == 0
    capsys.readouterr()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["config"]["branches"] == [] and data["results"] == []


# ===========================================================================
# switch_prefill_probe.py
# ===========================================================================

def test_switch_prefill_probe_helpers(cli_env, tmp_path, monkeypatch):
    mod = load_script("switch_prefill_probe.py")
    fsrc = tmp_path / "research"
    fsrc.mkdir()
    (fsrc / "pipeline.py").write_text("abcdef", encoding="utf-8")
    monkeypatch.setattr(mod, "FSRC", fsrc)
    monkeypatch.setattr(mod, "BODY_CHARS", 10)
    assert mod.body("pipeline.py") == "abcdefabcd"
    assert mod.body("missing.py") == ("missing.py" * 2)[:10]
    monkeypatch.setattr(mod, "BODY_CHARS", 0)
    assert mod.body("pipeline.py") == ""

    cli_env.default_completion = {"timings": {"prompt_n": 6, "prompt_per_second": 7.95}}
    r = mod.ask("hello")
    assert r == {"wall_s": 1.0, "prompt_n": 6, "prefill_tok_s": 8.0}
    body = json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))
    assert body["cache_prompt"] is True and body["n_predict"] == 8
    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 200.0
    assert mod.wait_health(timeout=5) is False


def test_switch_prefill_probe_run_and_main(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("switch_prefill_probe.py")
    fsrc = tmp_path / "research"
    fsrc.mkdir()
    for name, txt in {"base.py": "B" * 100, "pipeline.py": "P" * 80,
                      "cache.py": "C" * 80, "metrics.py": "M" * 80,
                      "catalog.py": "A" * 80}.items():
        (fsrc / name).write_text(txt, encoding="utf-8")
    monkeypatch.setattr(mod, "FSRC", fsrc)
    monkeypatch.setattr(mod, "PREAMBLE_CHARS", 40)
    monkeypatch.setattr(mod, "BODY_CHARS", 40)
    cli_env.completion_queue = [
        {"timings": {"prompt_n": i, "prompt_per_second": 5.0}} for i in range(7)]
    r = mod.run("cram0", 0)
    assert r["tag"] == "cram0" and r["ok"] is True
    assert len(r["calls"]) == 7
    assert [c["ctx"] for c in r["calls"]] == [
        "pipeline.py", "cache.py", "pipeline.py", "metrics.py",
        "pipeline.py", "catalog.py", "pipeline.py"]
    assert r["calls"][0]["prompt_n"] == 0
    assert r["preamble_tokens_est"] == 10 and r["body_tokens_est"] == 10
    proc = cli_env.popens[0]
    assert proc.cmd[proc.cmd.index("--cache-ram") + 1] == "0"
    assert proc.terminated and proc.wait_calls == [30]
    assert cli_env.redirect.map(ROOT / "buildchain" / "switch-cram0.log").exists()
    prompts = [json.loads(c["data"].decode("utf-8"))["prompt"]
               for c in cli_env.urlopen_calls if c["url"].endswith("/completion")]
    assert prompts[0].startswith("B" * 40 + "\n\n" + "P" * 40)

    cli_env.popens.clear()
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    bad = mod.run("bad", 4096)
    assert bad == {"tag": "bad", "ok": False}
    assert cli_env.popens[0].terminated

    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.completion_queue = [{"timings": {}} for _ in range(7)]
    cli_env.wait_timeout = True
    ok = mod.run("wt", 128)
    assert ok["ok"] is True and cli_env.popens[0].killed

    # __main__ writes results/switch_prefill.json with two tags
    cli_env.wait_timeout = False
    cli_env.popens.clear()
    cli_env.set_read_text_override("whack26/research/base.py", "B" * 60)
    for name in ("pipeline.py", "cache.py", "metrics.py", "catalog.py"):
        cli_env.set_read_text_override("whack26/research/" + name, name[0].upper() * 60)
    cli_env.completion_queue = []
    cli_env.default_completion = {"timings": {"prompt_n": 1}}
    run_cli(monkeypatch, "switch_prefill_probe.py")
    capsys.readouterr()
    out_path = cli_env.redirect.map(ROOT / "results" / "switch_prefill.json")
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert [d["tag"] for d in data] == ["cram0", "cram4096"]
    assert all(d["ok"] is True and len(d["calls"]) == 7 for d in data)
    assert cli_env.popens[0].cmd[cli_env.popens[0].cmd.index("--cache-ram") + 1] == "0"
    assert cli_env.popens[1].cmd[cli_env.popens[1].cmd.index("--cache-ram") + 1] == "4096"


# ===========================================================================
# testdev_agent.py
# ===========================================================================

def test_testdev_agent_helpers(cli_env, tmp_path, monkeypatch):
    mod = load_script("testdev_agent.py")
    src = tmp_path / "pipeline.py"
    src.write_text("def helper():\n    return 1\n", encoding="utf-8")
    conf = tmp_path / "conftest.py"
    conf.write_text("CONF" * 1500, encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", src)
    monkeypatch.setattr(mod, "CONFTEST", conf)
    monkeypatch.setattr(mod, "REPO", tmp_path / "repo")
    prefix = mod.build_prefix()
    assert "You are a Python test author." in prefix
    assert "def helper():\\n    return 1" in prefix or "def helper():\n    return 1" in prefix
    assert "# ===== tests/conftest.py (excerpt) =====" in prefix
    assert len(prefix) < len("CONF" * 1500) + 2000  # conftest truncated
    monkeypatch.setattr(mod, "CONFTEST", tmp_path / "missing_conf.py")
    prefix2 = mod.build_prefix()
    assert prefix2.endswith("# ===== tests/conftest.py (excerpt) =====\n")

    assert mod.clean_code("prose\n```python\nimport os\nx = 1\n```\n") == "import os\nx = 1"
    assert mod.clean_code("intro\nfrom whack26.research import x\n") == \
        "from whack26.research import x"
    assert mod.clean_code("intro\nfrom whack26.research import_x\n") == \
        "from whack26.research import_x"
    assert mod.clean_code("```\ndef f(): pass\n```") == "def f(): pass"
    assert mod.clean_code("  plain text  ") == "plain text"

    cli_env.run_queue = [
        {"returncode": 0, "stdout": "line1\n\n1 passed\n", "stderr": ""},
        {"returncode": 1, "stdout": "\nFAILED\n", "stderr": ""},
        {"returncode": 0, "stdout": "", "stderr": ""},
    ]
    rc, tail = mod.run_pytest(tmp_path, {"EXTRA": "1"})
    assert rc == 0 and tail == "1 passed"
    call = cli_env.run_calls[0]
    assert call["cmd"] == [str(mod.WHACK_PY), "-m", "pytest", "-q",
                           "-p", "no:cacheprovider", "."]
    assert call["kwargs"]["cwd"] == str(tmp_path)
    assert call["kwargs"]["env"]["PYTHONPATH"] == str(mod.REPO)
    assert call["kwargs"]["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert call["kwargs"]["env"]["EXTRA"] == "1"
    rc2, tail2 = mod.run_pytest(tmp_path)
    assert rc2 == 1 and tail2 == "FAILED"
    rc3, tail3 = mod.run_pytest(tmp_path)
    assert rc3 == 0 and tail3 == ""

    cli_env.default_completion = {
        "content": "```python\nimport math\n```", "timings": {
            "prompt_n": 5, "predicted_n": 3, "prompt_per_second": 9.0,
            "predicted_per_second": 2.04}}
    code, meta = mod.complete("P", max_tokens=12)
    assert code == "```python\nimport math\n```"
    assert meta == {"wall_s": 1.0, "prompt_n": 5, "prefill_tok_s": 9.0,
                    "decode_tok_s": 2.0, "tokens": 3}
    body = json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))
    assert body["n_predict"] == 12 and body["cache_prompt"] is True

    cli_env.health_raise = False
    assert mod.wait_health(timeout=5) is True
    cli_env.health_raise = True
    cli_env.time_step = 200.0
    assert mod.wait_health(timeout=5) is False


def test_testdev_agent_main_success_and_missing_source(cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("testdev_agent.py")
    repo = tmp_path / "repo"
    repo.mkdir()
    src = repo / "whack26" / "research" / "pipeline.py"
    src.parent.mkdir(parents=True)
    src.write_text("def f():\n    return 1\n", encoding="utf-8")
    conf = repo / "tests" / "conftest.py"
    conf.parent.mkdir(parents=True)
    conf.write_text("CONF", encoding="utf-8")
    run_dir = tmp_path / "run"
    exe = tmp_path / "srv.exe"
    monkeypatch.setattr(mod, "REPO", repo)
    monkeypatch.setattr(mod, "SRC", src)
    monkeypatch.setattr(mod, "CONFTEST", conf)
    monkeypatch.setattr(mod, "RUN_DIR", run_dir)
    monkeypatch.setattr(mod, "EXE", exe)
    monkeypatch.setattr(mod, "WHACK_PY", tmp_path / "py.exe")
    monkeypatch.setattr(mod, "SYMBOLS", ["_short_query", "_valid_query"])

    cli_env.completion_queue = [
        {"content": "```python\nimport pytest\n\ndef test_a():\n    assert f() == 1\n```",
         "timings": {"prompt_n": 100, "predicted_n": 10}},
        {"content": "import pytest\n\ndef test_b():\n    assert True",
         "timings": {"prompt_n": 20, "predicted_n": 5}},
    ]
    cli_env.run_queue = [
        {"returncode": 0, "stdout": "1 passed\n", "stderr": ""},
        {"returncode": 1, "stdout": "1 failed\n", "stderr": ""},
        {"returncode": 1, "stdout": "2 failed\n", "stderr": ""},
    ]
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "server" in out or "pytest_rc" in out
    # files written under RUN_DIR
    gen = (run_dir / "test_generated_pipeline.py").read_text(encoding="utf-8")
    assert gen.startswith("from whack26.research.pipeline import *  # noqa\n\n")
    assert "def test_a():" in gen and "def test_b():" in gen
    assert (run_dir / "conftest.py").exists()
    assert (run_dir / "server.log").exists()
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["ok"] is True and result["steps"] == 2
    assert result["passed"] == 1 and result["nonvacuous"] == 1
    assert result["prompt_n_total"] == 120
    assert result["prompt_tokens_if_uncached"] == (result["prefix_chars"] // 4) * 2
    rows = result["rows"]
    assert rows[0]["symbol"] == "_short_query"
    assert rows[0]["pytest_rc"] == 0 and rows[0]["fault_rc"] == 1
    assert rows[0]["pytest"] == "1 passed" and rows[0]["fault"] == "1 failed"
    assert rows[1]["symbol"] == "_valid_query"
    assert rows[1]["pytest_rc"] == 1 and rows[1]["fault_rc"] is None
    assert rows[1]["fault"] == ""
    # subprocess.run called 3 times: symbol1 pass, symbol1 fault, symbol2 initial
    assert len(cli_env.run_calls) == 3
    assert cli_env.run_calls[1]["kwargs"]["env"]["TDEV_FAULT"] == "_short_query"
    assert cli_env.popens[0].terminated and cli_env.popens[0].wait_calls == [30]
    assert cli_env.redirect.map(ROOT / "buildchain" / "tdev_runs").exists() or run_dir.exists()

    # Missing SRC returns 2 early
    monkeypatch.setattr(mod, "SRC", tmp_path / "missing.py")
    assert mod.main() == 2
    assert json.loads(capsys.readouterr().out.strip())["err"] == "pipeline.py missing"

    # Health failure returns 3
    monkeypatch.setattr(mod, "SRC", src)
    run_dir2 = tmp_path / "run2"
    monkeypatch.setattr(mod, "RUN_DIR", run_dir2)
    cli_env.popens.clear()
    cli_env.health_raise = True
    cli_env.time_step = 500.0
    assert mod.main() == 3
    out = capsys.readouterr().out
    assert json.loads(out.strip())["err"] == "server failed"
    assert cli_env.popens[0].terminated

    # timeout wait kills
    cli_env.popens.clear()
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.popen_poll_exit = None
    cli_env.wait_timeout = True
    monkeypatch.setattr(mod, "SYMBOLS", [])
    cli_env.run_queue = []
    assert mod.main() == 0
    capsys.readouterr()
    assert cli_env.popens[0].killed


def test_testdev_agent_env_config_at_import(cli_env, monkeypatch):
    monkeypatch.setenv("TDEV_SYMBOLS", "a, b")
    monkeypatch.setenv("TDEV_CRAM", "123")
    monkeypatch.setenv("TDEV_CTK", "q4_0")
    monkeypatch.setenv("TDEV_CTV", "q4_1")
    mod = load_script("testdev_agent.py")
    assert mod.SYMBOLS == ["a", " b"]
    assert mod.CACHE_RAM == "123" and mod.CTK == "q4_0" and mod.CTV == "q4_1"


# ---------------------------------------------------------------------------
# Regression tests for bugs found by the expanded script tests
# ---------------------------------------------------------------------------

def test_regression_analyze_ops_missing_columns_skips_row(
        cli_env, monkeypatch, capsys, tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text(
        "op,total_ms,share_pct,calls\n"
        "MISSING_COLS,1\n"
        "GOOD,2.0,1.0,2\n", encoding="utf-8")
    run_cli(monkeypatch, "analyze_ops.py", [csv_path])
    out = capsys.readouterr().out
    assert "GOOD" in out and "MISSING_COLS" not in out


def test_regression_prompt_overlap_malformed_only_no_zero_division(
        cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("prompt_overlap.py")
    d = tmp_path / "bad_dumps"
    d.mkdir()
    (d / "prompt_0000.json").write_text("{bad", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["prompt_overlap.py", str(d)])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "requests: 0" in out
    assert "0.0 %" in out


def test_regression_analyze_orders_empty_dir_no_zero_division(
        cli_env, tmp_path, monkeypatch, capsys):
    d = tmp_path / "empty_dumps"
    d.mkdir()
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "analyze_orders.py", [d])
    assert exc.value.code in (0, None)
    out = capsys.readouterr().out
    assert "requests 0" in out
    assert "0.0%" in out


def test_regression_testdev_agent_clean_code_preserves_from_whack26():
    mod = load_script("testdev_agent.py")
    src = "intro\nfrom whack26.research.pipeline import foo\n"
    assert mod.clean_code(src) == "from whack26.research.pipeline import foo"
    assert mod.clean_code("intro\nfrom whack26.research import_x\n") == \
        "from whack26.research import_x"
    assert mod.clean_code("intro\nimport os\nfrom whack26.x import y\n") == \
        "import os\nfrom whack26.x import y"


# ---------------------------------------------------------------------------
# Mutation-survivor tests for CLI scripts
# ---------------------------------------------------------------------------

def test_mutation_bench_mtp_wait_health_defaults_boundaries_and_url_timeout(
        cli_env, monkeypatch, capsys):
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    ns = run_cli(monkeypatch, "bench_mtp.py")
    capsys.readouterr()
    wait_health = ns["wait_health"]

    class P:
        def poll(self): return None

    cli_env.urlopen_calls.clear()
    cli_env.time_step = 1.0
    assert wait_health(P(), timeout=5) is True
    assert cli_env.urlopen_calls[-1]["timeout"] == 3

    # boundary: elapsed == timeout must NOT be considered healthy
    cli_env.time_step = 5.0
    assert wait_health(P(), timeout=5) is False

    # default timeout is 240, not 241: elapsed == 240 returns False
    cli_env.time_step = 240.0
    assert wait_health(P()) is False


def test_mutation_bench_overhead_cmd_kv_flags_and_content_type(
        cli_env, tmp_path, monkeypatch):
    mod = load_script("bench_overhead.py")
    p = tmp_path / "a.py"
    p.write_text("abc", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", [p])
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"timings": {}}
    out = mod.run(128, [10], n_predict=2)
    assert out["ok"] is True
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert cmd[cmd.index("-ctv") + 1] == "q8_0"
    req = cli_env.urlopen_calls[-1]["request"]
    assert req.headers.get("Content-type") == "application/json"


def test_mutation_analyze_orders_render_rank_default_and_token_estimate(
        cli_env, tmp_path, monkeypatch, capsys):
    mod = load_script("analyze_orders.py")
    monkeypatch.setattr(mod, "block_key", lambda b: b)
    order = [f"k{i}" for i in range(100)]
    rendered = mod.render("S", ["unknown", "k99"], order)
    assert rendered == "S\nunknown\n\nk99"

    d = make_prompt_dir(tmp_path / "one", [
        [{"content": "SYS"}, {"content": "TASK SPEC: abcdefghij"}]])
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "analyze_orders.py", [d])
    assert exc.value.code in (0, None)
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert "chars (~" in first
    chars = int(first.split("total ")[1].split(" chars")[0].replace(",", ""))
    tok = int(first.split("(~")[1].split(" tok")[0].replace(",", ""))
    assert tok == chars // 4


def test_mutation_bench_context_wait_health_defaults_and_exit(
        cli_env, monkeypatch, capsys):
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    ns = run_cli(monkeypatch, "bench_context.py")
    capsys.readouterr()
    wait = ns["wait_health"]

    class P:
        def poll(self): return None

    cli_env.urlopen_calls.clear()
    assert wait(P(), timeout=5) is True
    call = cli_env.urlopen_calls[-1]
    assert call["url"].endswith("/health") and call["timeout"] == 3
    cli_env.time_step = 5.0
    assert wait(P(), timeout=5) is False
    cli_env.time_step = 180.0
    assert wait(P()) is False

    class PExit:
        def poll(self): return 1

    cli_env.time_step = 1.0
    cli_env.urlopen_calls.clear()
    assert wait(PExit(), timeout=5) is False
    assert cli_env.urlopen_calls == []


def test_mutation_bench_prefill_health_cmd_request_and_result(
        cli_env, monkeypatch, capsys, tmp_path):
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"timings": {
        "prompt_n": 12, "prompt_per_second": 3.0,
        "predicted_n": 2, "predicted_per_second": 4.0}}
    ns = run_cli(monkeypatch, "bench_prefill.py")
    capsys.readouterr()
    health = ns["health"]

    class P:
        def poll(self): return None

    cli_env.time_step = 300.0
    assert health(P()) is False
    cli_env.time_step = 1.0
    assert health(P()) is True

    cli_env.urlopen_calls.clear()
    cli_env.popens.clear()
    res = ns["run_config"]("arm", ["--extra"], {"X": "1"})
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("--ple") + 1].endswith("gguf")
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("-b") + 1] == "4096"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cli_env.popens[-1].kwargs.get("cwd") == str(ns["EXE"].parent)
    call = cli_env.urlopen_calls[-1]
    payload = json.loads(call["data"].decode("utf-8"))
    assert "prompt" in payload and payload["n_predict"] == 1
    assert call["timeout"] == 300
    assert res["prompt_n"] == 12
    assert res["prompt_tok_s"] == 3.0
    assert "LOAD_S" not in res
    # health failure keeps load_s key and error text
    cli_env.health_raise = True
    cli_env.time_step = 400.0
    bad = ns["run_config"]("bad", [], {})
    assert bad["ok"] is False and "load_s" in bad and bad["error"] == "exit None"


def test_mutation_bench_ple_cmd_request_and_result(cli_env, monkeypatch, capsys, tmp_path):
    mod = load_script("bench_ple.py")
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"timings": {
        "prompt_n": 4, "prompt_per_second": 2.0,
        "predicted_n": 2, "predicted_per_second": 3.0}}
    out = mod.run("lazy", None)
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "3"
    assert cli_env.popens[-1].kwargs.get("cwd") == str(mod.EXE.parent)
    req = cli_env.urlopen_calls[-1]["request"]
    payload = json.loads(req.data.decode("utf-8"))
    assert payload["stream"] is False and payload["cache_prompt"] is False
    assert out["ok"] is True and out["calls"]
    assert isinstance(out["calls"][0]["wall_s"], float)
    # process exit path reads the log with errors=replace
    logp = tmp_path_placeholder = __import__("pathlib").Path(__file__).parent / "does-not-exist.log"
    class PExit:
        def poll(self): return 1
    ok, detail = mod.wait_health(PExit(), logp)
    assert ok is False and detail == "process died"
    badlog = tmp_path_placeholder.parent / "bad_ple.log"
    badlog.write_bytes(b"\xff bad")
    ok2, detail2 = mod.wait_health(PExit(), badlog)
    assert ok2 is False and "bad" in detail2


def test_mutation_bench_phase0_cmd_env_request_and_log_decode(
        cli_env, monkeypatch, tmp_path):
    mod = load_script("bench_phase0.py")
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"timings": {
        "prompt_n": 5, "prompt_per_second": 1.0,
        "predicted_n": 1, "predicted_per_second": 2.0}}
    out = mod.run("lab", mod.OURS, 4096, 10, kv_unified=True, cache_ram=0, n_predict=4)
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("-ctv") + 1] == "q8_0"
    assert "bin" in cli_env.popens[-1].kwargs["env"]["PATH"]
    payload = json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))
    assert payload["cache_prompt"] is False
    # wait_health must decode invalid bytes with errors=replace
    logp = tmp_path / "bad.log"
    logp.write_bytes(b"\xff\xfe bad")
    class PExit:
        def poll(self): return 1
    cli_env.health_raise = True
    cli_env.time_step = 1.0
    ok, detail = mod.wait_health(PExit(), logp, timeout=10)
    assert ok is False and "bad" in detail


def test_mutation_bench_parity_cmd_request_and_timeout(cli_env, monkeypatch, tmp_path):
    mod = load_script("bench_parity.py")
    exe = tmp_path / "llama-server.exe"
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"timings": {"prompt_n": 3, "predicted_n": 1}}
    out = mod.probe(exe, "ours")
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("-dev") + 1] == "ROCm0"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    call = cli_env.urlopen_calls[-1]
    assert call["url"].endswith("/completion")
    assert out is not None and out["ok"] is True


def test_mutation_append_probe_ask_default_timings_and_cmd(
        cli_env, monkeypatch, tmp_path, capsys):
    mod = load_script("append_probe.py")
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"content": "ok"}  # no timings key
    res = mod.ask("hello")
    assert "wall_s" in res
    cli_env.popens.clear()
    cli_env.default_completion = {"content": "ok", "timings": {}}
    assert mod.main() == 0
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    out = json.loads(capsys.readouterr().out)
    assert len(out["calls"]) == 4


def test_mutation_api_index_probe_default_cap_empty_doc_and_newlines(tmp_path):
    mod = load_script("api_index_probe.py")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "many.py").write_text(
        "".join(f"def f{i}():\n    pass\n" for i in range(65)), encoding="utf-8")
    idx = mod.api_index(ws, ["many.py"])
    assert idx.count("    def f") == 60
    assert "XXXX" not in idx
    (ws / "one.py").write_text("def a():\n    pass\n", encoding="utf-8")
    (ws / "two.py").write_text("def b():\n    pass\n", encoding="utf-8")
    both = mod.api_index(ws, ["one.py", "two.py"])
    assert "  one.py:\n" in both and "  two.py:\n" in both
    assert "XX\nXX" not in both


def test_mutation_prefix_probe_ask_cache_default_and_cmd_env(
        cli_env, monkeypatch, capsys, tmp_path):
    mod = load_script("prefix_probe.py")
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"timings": {
        "prompt_n": 2, "prompt_per_second": 4.0}}
    res = mod.ask("hello")
    payload = json.loads(cli_env.urlopen_calls[-1]["data"].decode("utf-8"))
    assert payload["cache_prompt"] is True
    assert "wall_s" in res
    cli_env.urlopen_calls.clear()
    cli_env.popens.clear()
    assert mod.main() == 0
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("-ctv") + 1] == "q8_0"
    env_path = cli_env.popens[-1].kwargs["env"]["PATH"]
    assert "lib" in env_path and "llvm" in env_path and "bin" in env_path
    out = json.loads(capsys.readouterr().out)
    assert len(out["calls"]) == 3


def test_mutation_bench_qwen4_popen_cwd_and_n_predict(
        cli_env, monkeypatch, capsys, tmp_path):
    cli_env.set_read_text_override("research/pipeline.py", "REALCODE")
    mod = load_script("bench_qwen4.py")
    monkeypatch.setenv("QWEN4_MTP", "0")
    monkeypatch.setattr(mod, "ROOT", tmp_path / "no-such" / "whack-arch")
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.completion_queue = [{"content": "x", "timings": {}} for _ in range(3)]
    assert mod.main() == 0
    capsys.readouterr()
    proc = cli_env.popens[0]
    assert proc.kwargs.get("cwd") == str(mod.EXE.parent)
    comps = [c for c in cli_env.urlopen_calls if c["url"].endswith("/completion")]
    payload = json.loads(comps[0]["data"].decode("utf-8"))
    assert payload["n_predict"] == 128
    assert "--spec-type" not in proc.cmd


def test_mutation_qsa_scripts_defaults_flags_and_timeouts(
        cli_env, tmp_path, monkeypatch, capsys):
    # qsa_ab: -dev/--host flags
    mod = load_script("qsa_ab.py")
    root = tmp_path / "whack-arch"
    research = tmp_path / "whack-26" / "whack26" / "research"
    research.mkdir(parents=True)
    (research / "pipeline.py").write_text("abc", encoding="utf-8")
    (research / "errors.py").write_text("def", encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", root)
    (root / "buildchain").mkdir(parents=True)
    cli_env.health_raise = False
    cli_env.time_step = 1.0
    cli_env.default_completion = {"content": "x", "timings": {}}
    exe = tmp_path / "exe.exe"
    res = mod.run_arm("dense", exe, 7, 1024, 5, "f16", "f16", [])
    assert res["ok"] is True
    cmd = cli_env.popens[-1].cmd
    assert cmd[cmd.index("-dev") + 1] == "ROCm0"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == str(mod.PORT)

    # qsa_logits: default LOGITS_CHARS=194000 and urlopen timeout=7200
    cli_env.set_read_text_override("research/pipeline.py", "X" * 100)
    cli_env.set_read_text_override("research/errors.py", "")
    logits = load_script("qsa_logits.py")
    for key in ("LOGITS_CHARS", "LOGITS_CTX", "LOGITS_ARMS", "LOGITS_TAG",
                "LOGITS_EXTRA", "LOGITS_NPREDICT"):
        monkeypatch.delenv(key, raising=False)
    cli_env.urlopen_calls.clear()
    cli_env.popens.clear()
    cli_env.completion_queue = [
        {"completion_probabilities": [{"id": 1, "token": "A", "logprob": -0.1,
                                        "top_logprobs": [{"id": 1, "logprob": -0.1}]}],
         "timings": {"prompt_n": 10}},
        {"completion_probabilities": [{"id": 1, "token": "A", "logprob": -0.1,
                                        "top_logprobs": [{"id": 1, "logprob": -0.1}]}],
         "timings": {"prompt_n": 10}},
    ]
    logits.main()
    capsys.readouterr()
    comps = [c for c in cli_env.urlopen_calls if c["url"].endswith("/completion")]
    assert len(comps) == 2
    assert all(c["timeout"] == 7200 for c in comps)
    payload = json.loads(comps[0]["data"].decode("utf-8"))
    assert len(payload["prompt"]) > 190000
    assert "IMPORTANT RECORD 6:" in payload["prompt"]

    # qsa_recall: default n_needles=6 and default REC_CHARS=180000
    recall = load_script("qsa_recall.py")
    recall.filler = lambda n: "0123456789" * max(1, n // 10)
    p = recall.build_prompt(400)
    assert "IMPORTANT RECORD 6:" in p and "IMPORTANT RECORD 7:" not in p
    for key in ("REC_CHARS", "REC_CTX", "REC_NPREDICT", "REC_NEEDLES",
                "REC_ARMS", "REC_REPS", "REC_TAG", "REC_EXTRA"):
        monkeypatch.delenv(key, raising=False)
    cli_env.urlopen_calls.clear()
    cli_env.popens.clear()
    cli_env.completion_queue = [
        {"content": "ORION=4817", "timings": {}},
        {"content": "ORION=4817", "timings": {}},
    ]
    recall.main()
    capsys.readouterr()
    comps = [c for c in cli_env.urlopen_calls if c["url"].endswith("/completion")]
    assert len(comps) == 2 and all(c["timeout"] == 7200 for c in comps)
    rpayload = json.loads(comps[0]["data"].decode("utf-8"))
    assert len(rpayload["prompt"]) > 180000
    assert "IMPORTANT RECORD 6:" in rpayload["prompt"]
    assert rpayload["n_predict"] == 200

    # qsa_probe: default QSA_CTV=f16, -dev ROCm0, /completion URL
    probe = load_script("qsa_probe.py")
    for key in ("QSA_CTX", "QSA_CTK", "QSA_CTV", "QSA_CHARS", "QSA_KVU"):
        monkeypatch.delenv(key, raising=False)
    exe2 = tmp_path / "bundle.exe"
    exe2.write_text("x", encoding="utf-8")
    monkeypatch.setattr(probe, "EXE", exe2)
    src = tmp_path / "src2.py"
    src.write_text("abc", encoding="utf-8")
    monkeypatch.setattr(probe, "SRC", [src])
    cli_env.popens.clear()
    cli_env.urlopen_calls.clear()
    cli_env.completion_queue = [{"timings": {}}]
    assert probe.main() == 0
    capsys.readouterr()
    pcmd = cli_env.popens[0].cmd
    assert pcmd[pcmd.index("-dev") + 1] == "ROCm0"
    assert pcmd[pcmd.index("-ctv") + 1] == "f16"
    pcall = [c for c in cli_env.urlopen_calls if c["url"].endswith("/completion")][0]
    assert pcall["url"] == probe.URL + "/completion"
    assert pcall["timeout"] == 3600
