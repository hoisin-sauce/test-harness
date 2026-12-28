"""Runtime server lifecycle, slot operations and context helpers."""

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
from .transport import _post


def exec_model_paths() -> tuple[Path, Path]:
    """Resolve the executor model pair at server-start time.

    Reading HARNESS_MODEL/HARNESS_PLE here (not only at import) lets a
    per-task model policy select a pair after this module has been imported.
    Explicit module globals (tests / callers) remain the fallback.
    """
    model = Path(os.environ.get("HARNESS_MODEL") or _legacy_value("EXEC_MODEL", EXEC_MODEL))
    ple = Path(os.environ.get("HARNESS_PLE") or _legacy_value("EXEC_PLE", EXEC_PLE))
    return model, ple


def _env():
    env = dict(os.environ)
    env["PATH"] = f"{_legacy_value("ROCM", ROCM) / 'bin'};{_legacy_value("ROCM", ROCM) / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    # Pure-throughput default: keep the opt-in block table and its debug logging out of
    # the server environment unless the harness is explicitly asked for them.
    if os.environ.get("HARNESS_BLOCK_TABLE", "0") != "1":
        env.pop("LLAMA_KV_BLOCK_TABLE", None)
        env.pop("LLAMA_KV_BLOCK_TABLE_DEBUG", None)
        env.pop("LLAMA_KV_BLOCK_TABLE_COW", None)
        env.pop("LLAMA_KV_LIVE_EVICT_PAGES", None)
    else:
        le = os.environ.get("HARNESS_LIVE_EVICT_PAGES", "").strip()
        if le:
            env["LLAMA_KV_LIVE_EVICT_PAGES"] = le
        else:
            env.pop("LLAMA_KV_LIVE_EVICT_PAGES", None)
    if os.environ.get("HARNESS_ARCHIVE_PAGES", "0") != "1":
        env.pop("LLAMA_CTX_ARCHIVE_PAGES", None)
    return env


def kv_unified_enabled(pref: str = "HARNESS_") -> bool:
    env = os.environ.get(pref + "KV_UNIFIED")
    if env is None and pref != "HARNESS_":
        # An explicitly requested global unified KV mode applies to whichever
        # local server is launched (the held-out runner uses a custom port and
        # therefore resolves to the planner prefix).
        env = os.environ.get("HARNESS_KV_UNIFIED")
    if env is not None:
        return env == "1"
    if pref != "HARNESS_":
        return False
    profile = os.environ.get("HARNESS_PROFILE", "").strip().lower()
    return profile in ("throughput", "fast", "batched")


def server_cmd(port: int, ctx: int, model: Path, ple: Path | None, ub: int = 256, b: int = 8192,
               kv: str = "q8_0", mtp: bool = False, ngl: int = 99, npar: int = 1,
               slot_save_path: Path | str | None = None) -> list[str]:
    """Build the llama-server command line with environment overrides for every flag."""
    # Every server flag can be overridden from the environment (used by the Qt
    # GUI and presets). Executor and planner have separate prefixes so planner
    # settings never inherit the executor's large context settings.
    pref = "HARNESS_" if port == _legacy_value("EXEC_PORT", EXEC_PORT) else "HARNESS_PLANNER_"
    profile = os.environ.get(pref + "PROFILE", "").strip().lower()
    throughput = pref == "HARNESS_" and profile in ("throughput", "fast", "batched")
    ctx = int(os.environ.get(pref + "CTX", ctx))
    # measured on Qwen4: -b 16384 helps prefill batching; -ub 512 regressed the
    # 9.8k-token prime from ~20s to ~35s, so keep the ubatch default unchanged.
    if throughput and pref + "B" not in os.environ:
        b = max(int(b), 16384)
    ub = int(os.environ.get(pref + "UB", ub))
    b = int(os.environ.get(pref + "B", b))
    ngl = int(os.environ.get("HARNESS_PLANNER_NGL" if pref == "HARNESS_PLANNER_" else "HARNESS_NGL",
                             ngl))
    kv = os.environ.get(pref + "KV", kv)
    ctk = os.environ.get(pref + "CTK", kv)
    ctv = os.environ.get(pref + "CTV", kv)
    fa = os.environ.get(pref + "FA", "on")
    fit = os.environ.get(pref + "FIT", "off")
    jinja = os.environ.get(pref + "JINJA", "1") != "0"
    cache_ram = os.environ.get(pref + "CACHE_RAM", "0")
    dev = os.environ.get(pref + "DEV", "ROCm0")
    mg = os.environ.get(pref + "MG", "0")
    host = os.environ.get(pref + "HOST", "127.0.0.1")
    cmd = [str(_legacy_value("EXEC_EXE", EXEC_EXE)), "-m", str(model), "-ngl", str(ngl), "-dev", dev, "-mg", str(mg),
           "--fit", fit, "-c", str(ctx), "-fa", fa, "-ctk", ctk, "-ctv", ctv,
           "-ub", str(ub), "-b", str(b), "-np", str(npar), "--cache-ram", str(cache_ram),
           "--host", host, "--port", str(port)]
    if jinja:
        cmd.append("--jinja")
    if ple is not None:
        cmd += ["--ple", str(ple)]
    if kv_unified_enabled(pref):
        cmd.append("--kv-unified")
        per_slot = os.environ.get(pref + "KV_UNIFIED_PER_SLOT")
        if per_slot is None and pref != "HARNESS_":
            per_slot = os.environ.get("HARNESS_KV_UNIFIED_PER_SLOT")
        if per_slot is not None and str(per_slot).strip():
            try:
                n_per_slot = int(str(per_slot).strip())
            except ValueError:
                n_per_slot = 0
            if n_per_slot > 0:
                cmd += ["--kv-unified-per-slot", str(n_per_slot)]
    if npar > 1:
        # Default 0.1 lets a ~150-token planner prompt (sim 0.10) be routed into
        # the executor's slot and discard 93 % of its cached prefix (measured in
        # v14: f_sim 0.101, f_keep 0.074 -> 6,939-token re-prefill, 13.4 s).
        # Executor calls measure 0.94-1.00 similarity, so 0.5 separates the roles.
        cmd += ["--slot-prompt-similarity", os.environ.get("HARNESS_SPS", "0.5")]
    if mtp:
        # the executor is decode-bound; MTP-3 was +67% decode at 3K in the bench
        depth = os.environ.get("HARNESS_DRAFT_N", "8")  # 133.7 vs 128.4 tok/s, output byte-identical to depth 5
        spec_type = os.environ.get(pref + "SPEC_TYPE", "draft-mtp").strip() or "draft-mtp"
        cmd += ["--spec-type", spec_type, "--spec-draft-n-max", depth]
        # adaptive depth: stop drafting once the draft head is unsure. JSON/plan
        # turns run at acceptance ~0.3-0.7, where a full depth-8 verify is waste.
        pmin = os.environ.get("HARNESS_DRAFT_P_MIN", "")
        if pmin:
            cmd += ["--spec-draft-p-min", pmin]
    if slot_save_path is not None:
        p = Path(slot_save_path)
        p.mkdir(parents=True, exist_ok=True)
        cmd += ["--slot-save-path", str(p) + os.sep]
    if os.environ.get(pref + "BACKEND_SAMPLING", "0") != "0":
        # opt-in: keep target sampling on device to remove the raw-logits D2H
        # copy; default off because concurrent MTP output can differ slightly
        cmd.append("-bs")
    extra = os.environ.get(pref + "SERVER_ARGS", "").strip()
    if extra:
        try:
            cmd += shlex.split(extra)
        except ValueError:
            cmd += extra.split()
    return cmd


def start(port: int, ctx: int, model: Path, ple: Path | None, log: Path, ub: int = 256, b: int = 8192,
          kv: str = "q8_0", mtp: bool = False, ngl: int = 99, npar: int = 1,
          slot_save_path: Path | str | None = None):
    cmd = server_cmd(port, ctx, model, ple, ub=ub, b=b, kv=kv, mtp=mtp, ngl=ngl, npar=npar,
                     slot_save_path=slot_save_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, cwd=str(_legacy_value("EXEC_EXE", EXEC_EXE).parent), stdout=fh, stderr=subprocess.STDOUT, env=_env())
    t0 = time.time()
    start_timeout = float(os.environ.get("HARNESS_START_TIMEOUT", "600"))
    while time.time() - t0 < start_timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return p
        except Exception:
            time.sleep(1.5)
    p.terminate()
    raise RuntimeError(f"server on {port} failed to start")


def slot_action(port: int, slot: int, action: str, filename: str,
                timeout: float = 600.0) -> dict:
    """Call llama-server ``/slots/<slot>?action=save|restore|erase``."""
    body = json.dumps({"filename": filename}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/slots/{int(slot)}?action={action}",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
        try:
            data = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            data = {}
        if not isinstance(data, dict):
            data = {"response": data}
        err = data.get("error")
        if action == "erase":
            n = data.get("n_erased")
            if err or data.get("ok") is False:
                ok = False
            elif "n_erased" in data:
                ok = bool(n)
            else:
                ok = True
        else:
            n = data.get("n_restored") if action == "restore" else data.get("n_saved")
            ok = bool(n) and not err
        why = None if ok else str(err if err else data)[:200]
        return {"ok": ok, "n_tokens": n, "elapsed_s": round(time.time() - t0, 3),
                "error": why}
    except Exception as exc:
        return {"ok": False, "n_tokens": None, "elapsed_s": round(time.time() - t0, 3),
                "error": str(exc)[:200]}


def prime_base_slot(port: int, slot: int, prompt: str, filename: str,
                    timeout: float = 1800.0, n_predict: int = 1) -> dict:
    """Process a shared code prefix once and save that slot's full state."""
    t0 = time.time()
    try:
        reply = _post(port, prompt, n_predict, timeout=timeout, slot=slot)
    except Exception as exc:
        return {"ok": False, "prime_s": round(time.time() - t0, 3),
                "error": str(exc)[:200], "save": None, "prompt_n": None}
    prime_s = time.time() - t0
    saved = slot_action(port, slot, "save", filename, timeout=timeout)
    return {"ok": bool(saved.get("ok")), "prime_s": round(prime_s, 3),
            "save_s": saved.get("elapsed_s"), "save": saved,
            "prompt_n": (reply.get("timings") or {}).get("prompt_n"),
            "error": saved.get("error")}


def restore_base_slot(port: int, slot: int, filename: str,
                      timeout: float = 600.0) -> dict:
    """Restore a previously primed base slot state into another slot."""
    return slot_action(port, slot, "restore", filename, timeout=timeout)


def warmup_server(port: int, slot: int | None = None, prompt: str | None = None,
                  timeout: float = 600.0) -> dict:
    """One prefill+1-token decode to load graphs/pipelines before real work.

    The warmup slot is erased afterwards so it does not pollute prompt caches.
    """
    if prompt is None:
        prompt = os.environ.get(
            "HARNESS_WARMUP_PROMPT",
            "Warmup. " + "The quick brown fox jumps over the lazy dog. " * 96,
        )
    t0 = time.time()
    try:
        reply = _post(port, prompt, 1, timeout=timeout, slot=slot)
        res = {"ok": True, "elapsed_s": round(time.time() - t0, 3),
               "prompt_n": (reply.get("timings") or {}).get("prompt_n"),
               "error": None}
    except Exception as exc:
        res = {"ok": False, "elapsed_s": round(time.time() - t0, 3),
               "prompt_n": None, "error": str(exc)[:200]}
    if slot is not None:
        try:
            slot_action(port, int(slot), "erase", "", timeout=60.0)
        except Exception:
            pass
    return res


def prime_base_for_slots(port: int, template_slot: int, branch_slots: list[int],
                         prompt: str, filename: str, use_fork: bool = True,
                         timeout: float = 1800.0) -> dict:
    """Prefill a shared prompt once and fan the KV state out to branch slots.

    use_fork=True: template_slot is not in branch_slots; branch_slots are forked
    from it with seq_cp cell sharing and fall back to save/restore.
    use_fork=False: template_slot is the first branch slot; branch_slots are the
    remaining slots restored from the saved base state.
    """
    fork_infos: list[dict] = []
    restore_infos: list[dict] = []
    if use_fork:
        prime = prime_base_slot(port, template_slot, prompt, filename,
                                timeout=timeout, n_predict=0)
        if prime.get("ok"):
            for slot in branch_slots:
                fork_infos.append({"slot": int(slot), **slot_fork(port, slot, template_slot,
                                                                  timeout=timeout)})
        if fork_infos and all(f.get("ok") for f in fork_infos):
            mode = "fork"
        else:
            if not prime.get("ok"):
                prime = prime_base_slot(port, template_slot, prompt, filename,
                                        timeout=timeout, n_predict=1)
            for slot in branch_slots:
                restore_infos.append({"slot": int(slot),
                                      **restore_base_slot(port, slot, filename, timeout=timeout)})
            mode = "restore"
    else:
        prime = prime_base_slot(port, template_slot, prompt, filename,
                                timeout=timeout, n_predict=1)
        if prime.get("ok"):
            for slot in branch_slots:
                restore_infos.append({"slot": int(slot),
                                      **restore_base_slot(port, slot, filename, timeout=timeout)})
        mode = "restore"
    return {"ok": bool(prime.get("ok")), "mode": mode, "prime": prime,
            "fork": fork_infos, "restore": restore_infos}


def slots_info(port: int, timeout: float = 30.0) -> dict:
    """List llama-server slots (the /slots endpoint returns a JSON array)."""
    req = urllib.request.Request(f"http://127.0.0.1:{int(port)}/slots",
                                 headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return {"ok": True, "slots": data if isinstance(data, list) else [], "error": None}
    except Exception as exc:
        return {"ok": False, "slots": [], "error": str(exc)[:200]}


def lru_evict_idle_slots(port: int, *, pinned_slots=None,
                         high_water: float | None = None,
                         low_water: float | None = None,
                         max_evictions: int = 8,
                         reserve_tokens: int = 0,
                         timeout: float = 30.0) -> dict:
    """High-water LRU eviction of idle cached slots (slot KV + checkpoints).

    Uses the server's actual occupied-cell snapshot from /contexts and evicts
    the least-recently-used idle slots until usage drops below the low-water
    mark. Active and pinned slots are never touched.
    """
    if high_water is None:
        try:
            high_water = float(os.environ.get("HARNESS_LRU_HIGH_WATER", "0.80"))
        except ValueError:
            high_water = 0.80
    if low_water is None:
        try:
            low_water = float(os.environ.get("HARNESS_LRU_LOW_WATER", "0.65"))
        except ValueError:
            low_water = 0.65
    pinned = {int(s) for s in (pinned_slots or [])}
    out = {"ok": True, "used_cells": None, "capacity_cells": None,
           "reserve_tokens": max(0, int(reserve_tokens or 0)),
           "used_cells_est": None, "evicted": [], "error": None}
    info = contexts_list(port, timeout=timeout)
    if not info.get("ok"):
        out["ok"] = False
        out["error"] = info.get("error")
        return out
    pool = info.get("context_pool") or {}
    used = pool.get("kv_used_cells")
    cap = pool.get("kv_capacity_cells")
    out["used_cells"] = used
    out["capacity_cells"] = cap
    if not used or not cap or not high_water or high_water <= 0 or high_water >= 1.0:
        out["used_cells_est"] = used
        return out
    used = int(used)
    cap = int(cap)
    reserve = max(0, int(reserve_tokens or 0))
    if used + reserve < cap * high_water:
        out["used_cells_est"] = used
        return out
    sl = slots_info(port, timeout=timeout)
    if not sl.get("ok"):
        out["ok"] = False
        out["error"] = sl.get("error")
        out["used_cells_est"] = used
        return out
    cands = []
    for s in sl.get("slots") or []:
        try:
            sid = int(s.get("id"))
        except (TypeError, ValueError):
            continue
        if sid in pinned or s.get("is_processing"):
            continue
        ntok = int(s.get("n_prompt_tokens") or 0)
        if ntok <= 0:
            continue
        cands.append((float(s.get("t_last_used") or 0), -ntok, sid, ntok))
    cands.sort()
    target = max(0, int(cap * low_water) - reserve)
    for _, _, sid, ntok in cands:
        if len(out["evicted"]) >= max_evictions or used <= target:
            break
        res = slot_action(port, sid, "erase", "", timeout=timeout)
        rec = {"slot": sid, "n_tokens": ntok, "ok": bool(res.get("ok"))}
        if not res.get("ok"):
            rec["error"] = res.get("error")
        out["evicted"].append(rec)
        if res.get("ok"):
            used = max(0, used - ntok)
    out["used_cells_est"] = used
    return out


def kv_evict_for_reserve(port: int, *, pinned_slots=None,
                         reserve_tokens: int = 0, reason: str = "",
                         high_water: float | None = None,
                         low_water: float | None = None) -> dict:
    """Proactively evict LRU idle slots when used + reserve nears high-water."""
    try:
        info = lru_evict_idle_slots(
            port, pinned_slots=pinned_slots, high_water=high_water,
            low_water=low_water, reserve_tokens=reserve_tokens)
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200], "evicted": [],
                "reason": reason, "reserve_tokens": reserve_tokens}
    info["reason"] = reason
    if info.get("evicted"):
        try:
            _events.emit("kv_evict", reason=reason,
                         reserve_tokens=int(reserve_tokens or 0),
                         **{k: info.get(k) for k in (
                             "used_cells", "capacity_cells", "used_cells_est",
                             "evicted")})
        except Exception:
            pass
        try:
            _agent_log.log_action(
                "harness", f"KV LRU eviction ({reason})",
                text=json.dumps(info, default=str)[:1200], data=info)
        except Exception:
            pass
    return info


def contexts_list(port: int, timeout: float = 60.0) -> dict:
    """List named token-context handles and radix prefix-tree metrics."""
    req = urllib.request.Request(f"http://127.0.0.1:{int(port)}/contexts",
                                 headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return {"ok": True, "contexts": data.get("contexts") or [],
                "radix": data.get("radix") or {},
                "context_pool": data.get("context_pool") or {}, "error": None}
    except Exception as exc:
        return {"ok": False, "contexts": [], "radix": {}, "context_pool": {},
                "error": str(exc)[:200]}


def slot_fork(port: int, dst_slot: int, src_slot: int,
              n_tokens: int | None = None, timeout: float = 600.0) -> dict:
    """Fork a primed slot's KV state into another slot (shared-prefix radix).

    On the radix server build with --kv-unified this uses seq_cp cell sharing:
    attention/QSA-indexer KV cells are shared, not copied.
    """
    body_obj: dict = {"from": int(src_slot)}
    if n_tokens is not None:
        body_obj["n_tokens"] = int(n_tokens)
    body = json.dumps(body_obj).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/slots/{int(dst_slot)}?action=fork",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        n = data.get("n_saved", data.get("n_restored"))
        return {"ok": bool(n), "n_tokens": n, "elapsed_s": round(time.time() - t0, 3),
                "error": None if n else str(data)[:200]}
    except Exception as exc:
        return {"ok": False, "n_tokens": None, "elapsed_s": round(time.time() - t0, 3),
                "error": str(exc)[:200]}

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
_exec_model_paths_impl = exec_model_paths
exec_model_paths = CallProxy('exec_model_paths', _exec_model_paths_impl)
__env_impl = _env
_env = CallProxy('_env', __env_impl)
_kv_unified_enabled_impl = kv_unified_enabled
kv_unified_enabled = CallProxy('kv_unified_enabled', _kv_unified_enabled_impl)
_server_cmd_impl = server_cmd
server_cmd = CallProxy('server_cmd', _server_cmd_impl)
_start_impl = start
start = CallProxy('start', _start_impl)
_slot_action_impl = slot_action
slot_action = CallProxy('slot_action', _slot_action_impl)
_prime_base_slot_impl = prime_base_slot
prime_base_slot = CallProxy('prime_base_slot', _prime_base_slot_impl)
_restore_base_slot_impl = restore_base_slot
restore_base_slot = CallProxy('restore_base_slot', _restore_base_slot_impl)
_warmup_server_impl = warmup_server
warmup_server = CallProxy('warmup_server', _warmup_server_impl)
_prime_base_for_slots_impl = prime_base_for_slots
prime_base_for_slots = CallProxy('prime_base_for_slots', _prime_base_for_slots_impl)
_slots_info_impl = slots_info
slots_info = CallProxy('slots_info', _slots_info_impl)
_contexts_list_impl = contexts_list
contexts_list = CallProxy('contexts_list', _contexts_list_impl)
_lru_evict_idle_slots_impl = lru_evict_idle_slots
lru_evict_idle_slots = CallProxy('lru_evict_idle_slots', _lru_evict_idle_slots_impl)
_kv_evict_for_reserve_impl = kv_evict_for_reserve
kv_evict_for_reserve = CallProxy('kv_evict_for_reserve', _kv_evict_for_reserve_impl)
_slot_fork_impl = slot_fork
slot_fork = CallProxy('slot_fork', _slot_fork_impl)
