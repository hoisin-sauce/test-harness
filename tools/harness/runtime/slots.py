"""Runtime slot pool, context fork/delete helpers and SharedRuntime."""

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
ROCM = _legacy_value("ROOT", ROOT) / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
MDIR = _legacy_value("ROOT", ROOT) / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
_CFG_SERVER = HarnessConfig.from_env().server
EXEC_MODEL = Path(os.environ.get("HARNESS_MODEL") or _CFG_SERVER.model or (_legacy_value("MDIR", MDIR) / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"))
EXEC_PLE = Path(os.environ.get("HARNESS_PLE") or _CFG_SERVER.ple or (_legacy_value("MDIR", MDIR) / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"))
EXEC_EXE = Path(os.environ.get("HARNESS_EXE") or _CFG_SERVER.exe or (_legacy_value("ROOT", ROOT) / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
EXEC_PORT = _CFG_SERVER.exec_port
PLAN_PORT = _CFG_SERVER.plan_port
DEFAULT_NP = 8
DEFAULT_SLOT_CTX = 32768
DEFAULT_CTX = 131072
from .concurrency import CancelToken, RequestCancelled, RequestBroker, register_request_broker, unregister_request_broker, request_broker_for
from .server import exec_model_paths, prime_base_slot, restore_base_slot, slot_fork, start, warmup_server, lru_evict_idle_slots, slot_action


def context_create(port: int, slot: int, context_id: str, prompt: str,
                   timeout: float = 1800.0) -> dict:
    """Create a named token-context handle from a prompt in a slot."""
    body = json.dumps({"context_id": str(context_id), "prompt": str(prompt)}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/slots/{int(slot)}?action=context_create",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        n = data.get("n_tokens")
        return {"ok": bool(n), "n_tokens": n, "context_id": data.get("context_id"),
                "elapsed_s": round(time.time() - t0, 3),
                "error": None if n else str(data)[:200]}
    except Exception as exc:
        return {"ok": False, "n_tokens": None, "context_id": None,
                "elapsed_s": round(time.time() - t0, 3), "error": str(exc)[:200]}


def context_fork(port: int, dst_slot: int, from_context: str, context_id: str,
                 n_tokens: int | None = None, timeout: float = 600.0) -> dict:
    """Fork a named context into another slot and bind a new context id.

    ``n_tokens`` forks only a prefix; on the hybrid model this shares attention
    and QSA-indexer cells up to the nearest aligned recurrent checkpoint and
    replays the remaining gap on the first suffix request.
    """
    payload = {"from_context": str(from_context), "context_id": str(context_id)}
    if n_tokens is not None:
        payload["n_tokens"] = int(n_tokens)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/slots/{int(dst_slot)}?action=fork",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        n = data.get("n_tokens", data.get("n_saved"))
        return {"ok": bool(n), "n_tokens": n, "context_id": data.get("context_id"),
                "elapsed_s": round(time.time() - t0, 3),
                "error": None if n else str(data)[:200]}
    except Exception as exc:
        return {"ok": False, "n_tokens": None, "context_id": None,
                "elapsed_s": round(time.time() - t0, 3), "error": str(exc)[:200]}


def post_context_suffix(port: int, context_id: str, suffix: str, n_predict: int,
                        timeout: float = 3600.0) -> dict:
    """Complete from a named context by sending only the suffix tokens."""
    body = {
        "context_id": str(context_id),
        "suffix": str(suffix),
        "n_predict": int(n_predict),
        "temperature": float(os.environ.get("HARNESS_TEMPERATURE", "0.0")),
        "top_k": int(os.environ.get("HARNESS_TOP_K", "1")),
        "stream": False,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    txt = d.get("content") or ""
    return {"content": "{" + txt if txt and not txt.lstrip().startswith("{") else txt,
            "tail": txt, "timings": d.get("timings", {}), "reasoning": "",
            "elapsed_s": round(time.time() - t0, 3)}


def context_create_managed(port: int, prompt: str, context_id: str = "",
                           timeout: float = 1800.0, use_radix: bool = True) -> dict:
    """Create a context handle with dynamic slot leasing; the server may spill LRU contexts.

    With the radix prefix index enabled (default) the server matches the longest
    cached token-hash prefix from an existing context, forks its checkpoint state
    and only prefills the remainder. Pass ``use_radix=False`` to force a full
    prefill (used for A/B benchmarks).
    """
    body = {"action": "create", "prompt": str(prompt)}
    if context_id:
        body["context_id"] = str(context_id)
    if not use_radix:
        body["radix"] = False
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/contexts",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return {"ok": bool(data.get("context_id")), "context_id": data.get("context_id"),
                "slot": data.get("slot"), "spilled": data.get("spilled", False),
                "n_tokens": data.get("n_tokens"), "elapsed_s": round(time.time() - t0, 3),
                "prompt_n": data.get("prompt_n"), "forked_from": data.get("forked_from"),
                "radix_prefix_tokens": data.get("radix_prefix_tokens", 0),
                "shared_tokens": data.get("shared_tokens", 0),
                "error": None if data.get("context_id") else str(data)[:200]}
    except Exception as exc:
        return {"ok": False, "context_id": None, "slot": None, "spilled": False,
                "n_tokens": None, "elapsed_s": round(time.time() - t0, 3),
                "prompt_n": None, "forked_from": None, "radix_prefix_tokens": 0,
                "shared_tokens": 0, "error": str(exc)[:200]}


def context_fork_managed(port: int, from_context: str, context_id: str = "",
                         n_tokens: int | None = None, timeout: float = 600.0) -> dict:
    """Fork a context handle via /contexts; the server leases a slot and may spill LRU."""
    body = {"action": "fork", "from_context": str(from_context)}
    if context_id:
        body["context_id"] = str(context_id)
    if n_tokens is not None:
        body["n_tokens"] = int(n_tokens)
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/contexts",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return {"ok": bool(data.get("context_id")), "context_id": data.get("context_id"),
                "slot": data.get("slot"), "spilled": data.get("spilled", False),
                "n_tokens": data.get("n_tokens"), "elapsed_s": round(time.time() - t0, 3),
                "error": None if data.get("context_id") else str(data)[:200]}
    except Exception as exc:
        return {"ok": False, "context_id": None, "slot": None, "spilled": False,
                "n_tokens": None, "elapsed_s": round(time.time() - t0, 3),
                "error": str(exc)[:200]}


def context_delete(port: int, context_id: str, timeout: float = 120.0) -> dict:
    """Delete a named context handle and free its slot/spilled state file."""
    body = json.dumps({"action": "delete", "context_id": str(context_id)}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/contexts", data=body,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return {"ok": bool(data.get("deleted")), "context_id": data.get("context_id"),
                "error": None if data.get("deleted") else str(data)[:200]}
    except Exception as exc:
        return {"ok": False, "context_id": None, "error": str(exc)[:200]}


class _SlotLease:
    """One acquired llama-server slot; release is idempotent."""

    def __init__(self, pool: "SlotPool", slot: int) -> None:
        self._pool = pool
        self.slot = int(slot)
        self._released = False

    def __enter__(self) -> int:
        return self.slot

    def __exit__(self, *exc) -> bool:
        self.release()
        return False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._pool.release(self.slot)


class SlotPool:
    """Thread-safe pool of llama-server slot ids (``id_slot`` affinity)."""

    def __init__(self, slots) -> None:
        ids = [int(s) for s in slots]
        if not ids:
            raise ValueError("SlotPool needs at least one slot")
        self._all = list(ids)
        self._free = list(ids)
        self._cond = threading.Condition()

    @property
    def size(self) -> int:
        return len(self._all)

    @property
    def available(self) -> list[int]:
        with self._cond:
            return list(self._free)

    @property
    def leased(self) -> list[int]:
        with self._cond:
            return [s for s in self._all if s not in self._free]

    def acquire(self, timeout: float | None = None) -> _SlotLease:
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._cond:
            while not self._free:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("timed out waiting for a free model slot")
                    self._cond.wait(remaining)
                else:
                    self._cond.wait()
            slot = self._free.pop(0)
        return _SlotLease(self, slot)

    def release(self, slot: int) -> None:
        slot = int(slot)
        with self._cond:
            if slot not in self._all:
                raise ValueError(f"unknown slot {slot}")
            if slot in self._free:
                return
            self._free.append(slot)
            self._cond.notify()


class SharedRuntime:
    """One llama-server (``-np N -c N*slot_ctx``) shared by parallel attempts.

    Workers hold one slot each for the lifetime of an attempt (pinned with
    ``id_slot``) so their cached prefixes stay resident.  When the planner is
    served by the same model (``planner="self"``) one slot is left out of the
    worker pool and planner calls lease a free slot transiently.
    """

    def __init__(self, *, port: int = _legacy_value("EXEC_PORT", EXEC_PORT), ctx: int | None = None,
                 npar: int | None = None, planner: str | None = None,
                 plan_port: int = _legacy_value("PLAN_PORT", PLAN_PORT), log: Path | None = None,
                 kv: str = "q8_0", mtp: bool = True, plan_ngl: int = 99,
                 plan_unload: bool = False) -> None:
        self.port = int(port)
        self.ctx = int(ctx if ctx is not None else os.environ.get("HARNESS_CTX", str(_legacy_value("DEFAULT_CTX", DEFAULT_CTX))))
        self.npar = max(1, int(npar if npar is not None else os.environ.get(
            "HARNESS_NP", str(_legacy_value("DEFAULT_NP", DEFAULT_NP)))))
        # The harness is Qwen4-only: planning always uses a slot on the same
        # Qwen4 executor server; legacy planner="model" / HARNESS_PLANNER=model
        # is intentionally ignored so the Qwen3.5-9B planner is never launched.
        self.planner = "self"
        self.plan_port = int(plan_port)
        self.log = Path(log) if log else (_legacy_value("ROOT", ROOT) / "buildchain" / "harness-runtime")
        self.kv = kv
        self.mtp = bool(mtp)
        self.plan_ngl = int(plan_ngl)
        self.plan_unload = bool(plan_unload)
        self.warmup_result = None
        self.parent_slot = None
        ps_env = os.environ.get("HARNESS_PARENT_SLOT", "").strip()
        if ps_env:
            try:
                ps = int(ps_env)
                if 0 <= ps < self.npar:
                    self.parent_slot = ps
            except ValueError:
                pass
        elif (os.environ.get("HARNESS_ATTEMPT_PARENT_FORK", "0") == "1"
              and self.npar > 1):
            self.parent_slot = self.npar - 1
        worker_slots = [s for s in range(self.npar) if s != self.parent_slot]
        self.pool = SlotPool(worker_slots)
        self._parent_lock = threading.Lock()
        self._parent_base = None
        self.planner_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self.exec_proc = None
        self.plan_proc = None
        self.request_broker = None
        self.planner_restarts = 0
        self.planner_load_s = None
        self.plan_t0 = 0.0
        self.slot_save_dir = _legacy_value("ROOT", ROOT) / "buildchain" / "slot_cache"
        self.slot_save_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, *, log: Path | None = None, port: int = _legacy_value("EXEC_PORT", EXEC_PORT),
                 plan_port: int = _legacy_value("PLAN_PORT", PLAN_PORT)) -> "SharedRuntime":
        """Build a runtime with the same environment settings ``run`` uses."""
        return cls(
            port=port, plan_port=plan_port, log=log,
            ctx=int(os.environ.get("HARNESS_CTX", str(_legacy_value("DEFAULT_CTX", DEFAULT_CTX)))),
            npar=int(os.environ.get("HARNESS_NP", str(_legacy_value("DEFAULT_NP", DEFAULT_NP)))),
            planner="self",
            kv=os.environ.get("HARNESS_KV", "q8_0"),
            mtp=os.environ.get("HARNESS_MTP", "1") != "0",
            plan_ngl=int(os.environ.get("HARNESS_PLANNER_NGL", "99")),
            plan_unload=os.environ.get("HARNESS_PLANNER_UNLOAD", "0") == "1",
        )

    @property
    def max_workers(self) -> int:
        """Concurrent attempts that can hold worker slots (all slots except the reserved parent)."""
        return self.pool.size

    def lru_evict_idle_slots(self, pinned_slots=None, **kwargs) -> dict:
        """Evict least-recently-used idle slots, never active/leased/parent slots."""
        pinned = {int(s) for s in (pinned_slots or [])}
        try:
            pinned.update(int(s) for s in self.pool.leased)
        except Exception:
            pass
        if self.parent_slot is not None:
            pinned.add(int(self.parent_slot))
        return lru_evict_idle_slots(self.port, pinned_slots=pinned, **kwargs)

    def prime_and_fork_from_parent(self, branch_slots: list[int], prompt: str,
                                   filename: str, timeout: float = 1800.0) -> dict:
        """Prefill the shared prompt once into parent_slot, then fork branch_slots.

        Concurrent attempts with the same prompt reuse the parent cache; the
        lock is held through the forks so another prompt cannot overwrite the
        parent slot mid-fan-out.
        """
        if self.parent_slot is None:
            raise RuntimeError("prime_and_fork_from_parent requires parent_slot")
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        with self._parent_lock:
            ent = self._parent_base
            cache_hit = bool(ent and ent.get("ok") and ent.get("key") == key)
            if not cache_hit:
                try:
                    self.lru_evict_idle_slots(pinned_slots=list(branch_slots))
                except Exception:
                    pass
                prime = prime_base_slot(self.port, self.parent_slot, prompt, filename,
                                        timeout=timeout, n_predict=0)
                if not prime.get("ok"):
                    prime = prime_base_slot(self.port, self.parent_slot, prompt, filename,
                                            timeout=timeout, n_predict=1)
                ent = {"ok": bool(prime.get("ok")), "key": key,
                       "parent_slot": self.parent_slot, "filename": filename,
                       "prime": prime, "prompt_n": prime.get("prompt_n")}
                if ent["ok"]:
                    old = self._parent_base
                    if old and old.get("filename") and old.get("filename") != filename:
                        try:
                            (self.slot_save_dir / old["filename"]).unlink()
                        except OSError:
                            pass
                    self._parent_base = ent
                else:
                    return {"ok": False, "mode": "prime_failed", "cache_hit": False,
                            "prime": prime, "fork": [], "restore": []}
            fork_infos = [{"slot": int(slot), **slot_fork(self.port, slot, self.parent_slot,
                                                           timeout=timeout)}
                          for slot in branch_slots]
            if all(f.get("ok") for f in fork_infos):
                return {"ok": True, "mode": "fork", "cache_hit": cache_hit,
                        "prime": dict(ent["prime"], cache_hit=cache_hit),
                        "prompt_n": ent.get("prompt_n"), "fork": fork_infos,
                        "restore": []}
            # fork unavailable/failed: restore every branch from the parent's saved state
            restore_infos = [{"slot": int(slot),
                              **restore_base_slot(self.port, slot, ent["filename"],
                                                  timeout=timeout)}
                             for slot in branch_slots]
            return {"ok": all(r.get("ok") for r in restore_infos),
                    "mode": "restore", "cache_hit": cache_hit,
                    "prime": dict(ent["prime"], cache_hit=cache_hit),
                    "prompt_n": ent.get("prompt_n"), "fork": fork_infos,
                    "restore": restore_infos}

    def start(self) -> "SharedRuntime":
        with self._proc_lock:
            if self.exec_proc is None:
                model, ple = exec_model_paths()
                self.exec_proc = start(
                    self.port, self.ctx, model, ple,
                    self.log.with_name(self.log.name + "-exec.log"),
                    kv=self.kv, mtp=self.mtp, npar=self.npar,
                    slot_save_path=self.slot_save_dir)
                # Measured warmup cost ~3.25s for a 964-token prompt and did not
                # pay back on the first batch; opt in with HARNESS_WARMUP=1 for
                # long multi-request runs.
                if os.environ.get("HARNESS_WARMUP", "0") != "0":
                    self.warmup_result = warmup_server(self.port, slot=self.npar - 1)
                if os.environ.get("HARNESS_REQUEST_QUEUE", "1") != "0":
                    window_ms = float(os.environ.get("HARNESS_REQUEST_QUEUE_WINDOW_MS", "8"))
                    self.request_broker = register_request_broker(
                        self.port, _legacy_callable("RequestBroker", RequestBroker)(self.port, max_batch=self.npar,
                                                 window_ms=window_ms))
        return self

    def plan_up(self):
        # Qwen4-only: there is no separate planner process/model.
        return self.exec_proc

    def plan_down(self) -> None:
        return

    def stop(self) -> None:
        if self.request_broker is not None:
            unregister_request_broker(self.port)
            self.request_broker.close()
            self.request_broker = None
        ent = self._parent_base
        if ent and ent.get("filename"):
            try:
                (self.slot_save_dir / ent["filename"]).unlink()
            except OSError:
                pass
            self._parent_base = None
        for proc in (self.plan_proc, self.exec_proc):
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self.plan_proc = None
        self.exec_proc = None
        time.sleep(2)

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
_context_create_impl = context_create
context_create = CallProxy('context_create', _context_create_impl)
_context_fork_impl = context_fork
context_fork = CallProxy('context_fork', _context_fork_impl)
_post_context_suffix_impl = post_context_suffix
post_context_suffix = CallProxy('post_context_suffix', _post_context_suffix_impl)
_context_create_managed_impl = context_create_managed
context_create_managed = CallProxy('context_create_managed', _context_create_managed_impl)
_context_fork_managed_impl = context_fork_managed
context_fork_managed = CallProxy('context_fork_managed', _context_fork_managed_impl)
_context_delete_impl = context_delete
context_delete = CallProxy('context_delete', _context_delete_impl)
