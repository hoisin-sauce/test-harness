"""Plug the optimized local Qwen4 model server into OpenCode.

Subcommands
    start           submit the optimized llama-server as a gpuq job and wait for health
    stop            cancel the gpuq job recorded in server_state.json
    status          show job/health/model information
    serve           run the optimized llama-server in the foreground (used by the job)
    install-config  merge the local-qwen provider into the OpenCode config (JSON/JSONC)
    uninstall-config remove the provider entry
    snippet         write a standalone provider snippet JSON file
    cmd             print the llama-server command without running it

The server uses the same speed build/flags as the harness executor, but with
NO co-resident planner model (Qwen4-only):
    nmax llama-server (QSA + per-request speculative.n_max) + PLE shard +
    q8 KV + FA on, -c 262144 -ub 256 -b 8192 -np 8 --jinja --alias qwen4-35b-a3b
    (8 parallel slots x 32,768 tokens each)

llama-server starts at max MTP depth 8, and a small local proxy (port 8098,
OpenCode's baseURL) sits in front of it:
  * slot router: up to 8 concurrent requests, each pinned to a backend slot
    with `id_slot`; free slots with a matching cached prefix are preferred
  * per-request `speculative.n_max`: normal prose depth 2, read-only tool
    results depth 3, edit/write/bash/unknown tool results depth 4
  * adaptive depth bandit fed by llama-server streaming `timings`: explores
    candidate depths per mode, then uses UCB on measured decode tok/s
  * system-prompt KV cache: sha256(system messages + tool schema) is tracked
    per slot; a matching saved slot (llama-server `/slots/<id>` save/restore,
    stored under buildchain/opencode/slots/) is restored before forwarding so
    the ~5.5K OpenCode system+tools prefix does not need re-prefill after a
    server restart; a new system hash is processed normally and saved once
The provider pins greedy sampling (temperature 0, top_k 1) and `start --wait`
warms prefill+decode graphs.  All knobs are CLI-configurable.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

GPUQ = Path(r"Z:\gpu-schedule\bin\gpuq.cmd")
OUT_DIR = ROOT / "buildchain" / "opencode"
STATE_PATH = OUT_DIR / "server_state.json"
SERVER_LOG = OUT_DIR / "server.log"
SNIPPET_PATH = OUT_DIR / "opencode.local-qwen.jsonc"
PROXY_LOG = OUT_DIR / "proxy.log"
SLOT_DIR = OUT_DIR / "slots"
KV_CACHE_INDEX = OUT_DIR / "kv_cache_index.json"
# nmax bundle = QSA speed build + per-request speculative.n_max patch
LLAMA_EXE = Path(os.environ.get("OPENCODE_LLAMA_EXE")
                 or (ROOT / "buildchain" / "build-hip-nmax-bundle" / "llama-server.exe"))

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8097
DEFAULT_PROXY_PORT = 8098
DEFAULT_ALIAS = "qwen4-35b-a3b"
# 8 parallel slots x 32K per slot = 262,144 total context.  The proxy hands
# concurrent requests different slots (pinned with id_slot) so up to 8 agent
# sessions can run at once without evicting each other's KV prefixes.
DEFAULT_NP = 8
DEFAULT_SLOT_CTX = 32768
DEFAULT_CTX = DEFAULT_SLOT_CTX * DEFAULT_NP
# The llama-server must start with max depth 8 so the proxy can request any
# lower per-request depth (the patched nmax bundle caps per-request n_max).
DEFAULT_DRAFT_N = 8
DEFAULT_NORMAL_DEPTH = 2
DEFAULT_READ_DEPTH = 3
DEFAULT_TOOL_DEPTH = 4
KV_CACHE_KEEP = 3
DEFAULT_VRAM_MB = 15500
DEFAULT_TIMEOUT_S = 12 * 3600
PROVIDER_ID = "local-qwen"
MODEL_ID = DEFAULT_ALIAS
MODEL_DISPLAY = "Qwen4 35B A3B (local speed build)"
# OpenCode talks to one slot, so its limits are the per-slot context (32K),
# not the server-wide 262K pool.
DEFAULT_MODEL_CONTEXT = DEFAULT_SLOT_CTX
DEFAULT_MODEL_INPUT = 24576
DEFAULT_MODEL_OUTPUT = 8192
DEFAULT_COMPACTION_BUFFER = 3000
DEFAULT_COMPACTION_KEEP = 6000


def _ta():
    import longscope_twoagent as ta
    return ta


def build_server_cmd(*, port: int = DEFAULT_PORT, ctx: int = DEFAULT_CTX,
                     np: int = DEFAULT_NP, draft_n: int = DEFAULT_DRAFT_N,
                     host: str = DEFAULT_HOST, alias: str = DEFAULT_ALIAS,
                     model: Path | None = None, ple: Path | None = None,
                     extra_args: list[str] | None = None,
                     mtp: bool = True) -> list[str]:
    """Command line for the optimized multi-slot local OpenAI-compatible server."""
    ta = _ta()
    exe = LLAMA_EXE if LLAMA_EXE.exists() else Path(ta.EXEC_EXE)
    mdl = Path(model) if model else Path(ta.EXEC_MODEL)
    shard = Path(ple) if ple else Path(ta.EXEC_PLE)
    cmd = [
        str(exe), "-m", str(mdl),
        "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
        "-c", str(int(ctx)), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-ub", "256", "-b", "8192", "-np", str(max(1, int(np))),
        "--cache-ram", "0",
        "--host", str(host), "--port", str(int(port)),
        "--jinja", "--no-webui",
        "--ple", str(shard),
    ]
    if mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(int(draft_n))]
    cmd += ["--slot-save-path", str(SLOT_DIR) + os.sep]
    cmd += ["--alias", str(alias)]
    if extra_args:
        cmd.extend(str(x) for x in extra_args)
    return cmd


def provider_config(port: int = DEFAULT_PROXY_PORT, host: str = DEFAULT_HOST,
                    alias: str = DEFAULT_ALIAS) -> dict:
    """OpenCode V2 custom OpenAI-compatible provider entry (points at proxy)."""
    return {
        "name": "Local Qwen4 (MTP/QSA speed build)",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {"baseURL": f"http://{host}:{int(port)}/v1"},
        "body": {"temperature": 0.0, "top_k": 1},
        "models": {
            MODEL_ID: {
                "name": MODEL_DISPLAY,
                "modelID": alias,
                "capabilities": {
                    "tools": True,
                    "input": ["text"],
                    "output": ["text"],
                },
                "limit": {"context": DEFAULT_MODEL_CONTEXT,
                          "input": DEFAULT_MODEL_INPUT,
                          "output": DEFAULT_MODEL_OUTPUT},
                "compatibility": {
                    "reasoningField": "reasoning_content",
                    "maxTokensField": "max_tokens",
                    "streamUsage": True,
                },
            }
        },
    }


def merge_provider_config(data: dict, port: int = DEFAULT_PROXY_PORT,
                          alias: str = DEFAULT_ALIAS,
                          set_default: bool = False) -> dict:
    """Return a copy of an OpenCode config with the local-qwen provider merged."""
    out = dict(data or {})
    out.setdefault("$schema", "https://opencode.ai/config.json")
    providers = dict(out.get("providers") or {})
    providers[PROVIDER_ID] = provider_config(port=port, alias=alias)
    out["providers"] = providers
    # On a 32K window OpenCode's default compaction buffer (minimum 16k) plus
    # keep=15k re-triggers compaction every 1-2 tool turns: large Read outputs
    # get summarized away before the model ever edits. Use an explicit smaller
    # buffer and keep set, and avoid background summaries competing for a slot.
    comp = dict(out.get("compaction") or {})
    comp.setdefault("background", False)
    # Migrate the 40K-era values installed by earlier versions of this helper
    # to the 32K per-slot defaults; preserve any other custom value.
    try:
        old_buffer = int(comp.get("buffer") or 0)
    except (TypeError, ValueError):
        old_buffer = 0
    if "buffer" not in comp or old_buffer == 4000:
        comp["buffer"] = DEFAULT_COMPACTION_BUFFER
    keep = dict(comp.get("keep") or {})
    try:
        old_keep = int(keep.get("tokens") or 0)
    except (TypeError, ValueError):
        old_keep = 0
    if "tokens" not in keep or old_keep == 8000:
        keep["tokens"] = DEFAULT_COMPACTION_KEEP
    comp["keep"] = keep
    out["compaction"] = comp
    if set_default:
        out["model"] = f"{PROVIDER_ID}/{MODEL_ID}"
    return out


def default_opencode_config_path() -> Path:
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    cfg_dir = Path(os.environ.get("XDG_CONFIG_HOME") or (home / ".config")) / "opencode"
    for name in ("opencode.jsonc", "opencode.json"):
        p = cfg_dir / name
        if p.exists():
            return p
    return cfg_dir / "opencode.jsonc"


def load_open_code_config(path: Path) -> dict:
    if not path.exists():
        return {"$schema": "https://opencode.ai/config.json"}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"{path} is not plain JSON (comments/trailing commas?). "
            f"Merge this provider manually from {SNIPPET_PATH}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{path} must contain a JSON object")
    return data


def install_config(path: str | Path | None = None, port: int = DEFAULT_PORT,
                   alias: str = DEFAULT_ALIAS, set_default: bool = False) -> Path:
    target = Path(path) if path else default_opencode_config_path()
    data = load_open_code_config(target)
    merged = merge_provider_config(data, port=port, alias=alias, set_default=set_default)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        backup = target.with_name(target.name + ".bak." + datetime.now().strftime("%Y%m%d-%H%M%S"))
        shutil.copy2(target, backup)
    target.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # keep a standalone copy of the provider entry too
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SNIPPET_PATH.write_text(json.dumps(
        {"$schema": "https://opencode.ai/config.json",
         "providers": {PROVIDER_ID: provider_config(port=port, alias=alias)}},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def uninstall_config(path: str | Path | None = None) -> Path:
    target = Path(path) if path else default_opencode_config_path()
    data = load_open_code_config(target)
    providers = dict(data.get("providers") or {})
    if PROVIDER_ID in providers:
        providers.pop(PROVIDER_ID, None)
        if providers:
            data["providers"] = providers
        else:
            data.pop("providers", None)
        if data.get("model") == f"{PROVIDER_ID}/{MODEL_ID}":
            data.pop("model", None)
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def _http_json(url: str, timeout: float = 3.0):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def health(port: int = DEFAULT_PORT, host: str = DEFAULT_HOST) -> dict:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as r:
            return {"ok": r.status == 200}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:160]}


def list_models(port: int = DEFAULT_PORT, host: str = DEFAULT_HOST) -> list:
    try:
        d = _http_json(f"http://{host}:{port}/v1/models")
        data = d.get("data") if isinstance(d, dict) else []
        return data if isinstance(data, list) else []
    except Exception:
        return []


def warmup(port: int = DEFAULT_PORT, host: str = DEFAULT_HOST,
           alias: str = DEFAULT_ALIAS, timeout: float = 240.0) -> dict:
    """Run a small prefill+decode request to warm kernels/graphs after start."""
    dummy = ("The quick brown fox jumps over the lazy dog. " * 120)
    body = {
        "model": alias,
        "messages": [{"role": "user", "content": dummy}],
        "max_tokens": 8,
        "temperature": 0.0,
        "top_k": 1,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()

    def _fail(msg: str) -> dict:
        return {"ok": False, "elapsed_s": round(time.time() - t0, 2),
                "error": msg[:200]}

    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except Exception as exc:
        return {"ok": False, "elapsed_s": round(time.time() - t0, 2),
                "error": str(exc)[:200]}
    try:
        d = json.loads(raw.decode("utf-8", "replace"))
    except Exception as exc:
        return _fail(f"warmup response is not JSON: {exc}")
    if not isinstance(d, dict):
        return _fail("warmup response is not a JSON object")
    if d.get("error"):
        return _fail(f"warmup error: {str(d.get('error'))[:160]}")
    timings = d.get("timings")
    if not isinstance(timings, dict) or not timings:
        return _fail("warmup response missing timings")
    choices = d.get("choices")
    if choices is not None:
        if not isinstance(choices, list) or not choices:
            return _fail("warmup response has no choices")
        first = choices[0]
        if not isinstance(first, dict):
            return _fail("warmup response choice is not an object")
        msg = first.get("message")
        if isinstance(msg, dict) and "content" in msg:
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                return _fail("warmup response content is empty")
        elif "text" in first:
            text = first.get("text")
            if not isinstance(text, str) or not text.strip():
                return _fail("warmup response content is empty")
        else:
            return _fail("warmup response choice missing message content")
    return {"ok": True, "elapsed_s": round(time.time() - t0, 2),
            "prompt_n": timings.get("prompt_n"),
            "predicted_n": timings.get("predicted_n")}


def _extract_tool_names(msg: dict) -> list[str]:
    names = []
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            names.append(str(fn.get("name") or tc.get("name") or ""))
    return names


def classify_turn(body: dict) -> tuple[str, str, list[str]]:
    """Classify the current turn as normal, tool_read or tool_edit.

    Looks backwards through the current assistant/tool phase (stopping at the
    latest user message) and inspects the tool names from assistant
    ``tool_calls`` matched to tool results.
    """
    msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
    if not msgs:
        return "normal", "no-messages", []
    id_to_name = {}
    for m in msgs:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict):
                tid = tc.get("id")
                fn = tc.get("function") or {}
                name = str(fn.get("name") or tc.get("name") or "").lower()
                if tid:
                    id_to_name[str(tid)] = name
    found_tool = False
    names: list[str] = []
    for m in reversed(msgs):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user":
            break
        if role == "tool":
            found_tool = True
            tid = m.get("tool_call_id")
            if tid and str(tid) in id_to_name:
                names.append(id_to_name[str(tid)])
            continue
        content = m.get("content")
        if isinstance(content, list) and any(
                isinstance(p, dict) and str(p.get("type", "")) in
                ("tool_result", "tool-result", "tool_output", "tool-output")
                for p in content):
            found_tool = True
            continue
        if role == "assistant" and m.get("tool_calls"):
            call_names = [n.lower() for n in _extract_tool_names(m) if n]
            if found_tool or m is msgs[-1]:
                found_tool = True
                names.extend(call_names)
            break
    if not found_tool:
        return "normal", "default", []
    names = list(dict.fromkeys(n for n in names if n))
    read_only = {
        "read", "glob", "grep", "list", "ls", "webfetch", "websearch", "fetch",
        "skill", "question", "todowrite", "todoread", "codesearch",
        "list_mcp_resources", "read_mcp_resource",
    }
    if names and all(n in read_only for n in names):
        return "tool_read", "tool-result:" + ",".join(sorted(set(names))), names
    return "tool_edit", "tool-result:" + ",".join(sorted(set(names)) or ["unknown"]), names


def choose_depth(body: dict, normal_depth: int = DEFAULT_NORMAL_DEPTH,
                 tool_depth: int = DEFAULT_TOOL_DEPTH,
                 read_depth: int = DEFAULT_READ_DEPTH) -> tuple[int, str]:
    """Static base depth for a request (used when adaptive mode is off)."""
    mode, reason, _ = classify_turn(body)
    if mode == "tool_read":
        return int(read_depth), reason
    if mode == "tool_edit":
        return int(tool_depth), reason
    return int(normal_depth), reason


def system_prompt_hash(body: dict) -> str | None:
    """Quick hash of the system prompt + tool schema that defines the KV prefix."""
    msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
    sys_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "system"]
    if not sys_msgs:
        return None
    identity = {
        "model": body.get("model"),
        "system": sys_msgs,
        "tools": body.get("tools") or [],
        "tool_choice": body.get("tool_choice"),
        "parallel_tool_calls": body.get("parallel_tool_calls"),
        "chat_template_kwargs": body.get("chat_template_kwargs"),
    }
    raw = json.dumps(identity, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_kv_cache_index() -> dict:
    try:
        data = json.loads(KV_CACHE_INDEX.read_text(encoding="utf-8"))
        entries = data.get("entries") if isinstance(data, dict) else {}
        return dict(entries) if isinstance(entries, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def save_kv_cache_index(entries: dict) -> None:
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tmp = KV_CACHE_INDEX.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "entries": entries}, indent=1),
                       encoding="utf-8")
        os.replace(tmp, KV_CACHE_INDEX)
    except OSError:
        pass


def slot_api(backend_port: int, action: str, filename: str,
             slot: int = 0, timeout: float = 600.0) -> dict:
    """Call llama-server /slots/<slot>?action=save|restore|erase."""
    body = json.dumps({"filename": filename}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(backend_port)}/slots/{int(slot)}?action={action}",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        ok = bool(d.get("n_restored") if action == "restore" else d.get("n_saved"))
        return {"ok": ok, "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
                "n_tokens": d.get("n_restored") if action == "restore" else d.get("n_saved"),
                "n_bytes": d.get("n_read") if action == "restore" else d.get("n_written"),
                "error": None if ok else str(d)[:200]}
    except Exception as exc:
        return {"ok": False, "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
                "n_tokens": None, "n_bytes": None, "error": str(exc)[:200]}


def prune_kv_cache(entries: dict, keep: int = KV_CACHE_KEEP) -> tuple[dict, list[str]]:
    items = sorted(entries.items(),
                   key=lambda kv: float((kv[1] or {}).get("created_at", 0) or 0),
                   reverse=True)
    kept = dict(items[:max(1, int(keep))])
    keep_files = {str((v or {}).get("filename", "")) for v in kept.values()}
    removed = []
    try:
        for p in SLOT_DIR.glob("sys_*.bin"):
            if p.name not in keep_files:
                try:
                    p.unlink()
                    removed.append(p.name)
                except OSError:
                    pass
    except OSError:
        pass
    return kept, removed


def _timing_float(value) -> float | None:
    """Best-effort finite float conversion for model timing metadata."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


class AdaptiveDepth:
    """Per-mode MTP depth bandit fed by llama-server timings."""

    def __init__(self, normal_depth: int = DEFAULT_NORMAL_DEPTH,
                 read_depth: int = DEFAULT_READ_DEPTH,
                 tool_depth: int = DEFAULT_TOOL_DEPTH,
                 max_depth: int = DEFAULT_DRAFT_N,
                 enabled: bool = True):
        self.enabled = bool(enabled)
        self.max_depth = max(1, int(max_depth))
        self.base = {
            "normal": self._clamp(normal_depth),
            "tool_read": self._clamp(read_depth),
            "tool_edit": self._clamp(tool_depth),
        }
        self.candidates = {
            "normal": self._candidates([self.base["normal"], 3, 1, 4]),
            "tool_read": self._candidates([self.base["tool_read"], 2, 4]),
            "tool_edit": self._candidates([self.base["tool_edit"], 8, 6, 3]),
        }
        self.stats: dict[str, dict[int, dict]] = {
            mode: {d: {"n": 0, "tps_sum": 0.0, "acc_sum": 0.0, "ewma_tps": None,
                        "last_tps": None, "last_acc": None}
                   for d in cands}
            for mode, cands in self.candidates.items()
        }

    def _clamp(self, depth) -> int:
        return max(1, min(self.max_depth, int(depth)))

    def _candidates(self, raw: list[int]) -> list[int]:
        out = []
        for d in raw:
            d = self._clamp(d)
            if d not in out:
                out.append(d)
        # Include every depth up to the base if max allows only small range.
        return out

    def choose(self, mode: str) -> tuple[int, str]:
        if mode not in self.candidates:
            mode = "normal"
        base = self.base[mode]
        if not self.enabled:
            return base, "static"
        cands = self.candidates[mode]
        st = self.stats[mode]
        # First try the sensible base, then explore each remaining candidate
        # once so the bandit has a measured throughput for every depth.
        for d in cands:
            if st.get(d, {}).get("n", 0) == 0:
                why = "base" if d == cands[0] else "explore"
                return d, why
        total = sum(st[d]["n"] for d in cands)
        best_d = cands[0]
        best_score = -1.0
        for d in cands:
            s = st[d]
            mean = float(s["ewma_tps"] or 0.0)
            score = mean + 0.75 * math.sqrt(math.log(total + 1) / max(1, s["n"]))
            if score > best_score:
                best_score = score
                best_d = d
        return best_d, "ucb"

    def record(self, mode: str, depth: int, timings: dict | None) -> None:
        if not self.enabled or not isinstance(timings, dict):
            return
        if mode not in self.stats:
            mode = "normal"
        tps = _timing_float(timings.get("predicted_per_second"))
        if tps is None or tps <= 0:
            return
        dn = _timing_float(timings.get("draft_n"))
        if dn is None or dn <= 0:
            # Too short a response to contain draft-verification timings;
            # do not let it skew the throughput estimate.
            return
        raw_da = timings.get("draft_n_accepted")
        if raw_da is None or raw_da == 0:
            da = 0.0
        else:
            da = _timing_float(raw_da)
            if da is None:
                return
        acc = da / dn
        depth = int(depth)
        st = self.stats[mode].setdefault(
            depth, {"n": 0, "tps_sum": 0.0, "acc_sum": 0.0, "ewma_tps": None,
                    "last_tps": None, "last_acc": None})
        st["n"] += 1
        st["tps_sum"] += tps
        st["acc_sum"] += acc
        st["last_tps"] = round(tps, 2)
        st["last_acc"] = round(acc, 4)
        if st["ewma_tps"] is None:
            st["ewma_tps"] = tps
        else:
            st["ewma_tps"] = 0.5 * tps + 0.5 * float(st["ewma_tps"])

    def snapshot(self) -> dict:
        out = {}
        for mode, st in self.stats.items():
            out[mode] = {
                "base": self.base[mode],
                "candidates": self.candidates[mode],
                "depths": {str(d): {
                    "n": s["n"], "ewma_tps": round(float(s["ewma_tps"]), 2)
                    if s["ewma_tps"] is not None else None,
                    "last_acc": s["last_acc"],
                } for d, s in st.items()},
            }
        return out


def extract_timings_tail(tail: bytes) -> dict | None:
    """Extract the last llama-server ``timings`` object from SSE bytes."""
    try:
        text = tail.decode("utf-8", "replace")
    except Exception:
        return None
    idx = text.rfind('"timings"')
    if idx < 0:
        return None
    brace = text.find("{", idx)
    if brace < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[brace:])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


_PROXY_LOG_LOCK = threading.Lock()


def log_proxy_event(event: str, **fields) -> None:
    try:
        rec = {"ts": datetime.now().isoformat(timespec="seconds"), "event": event}
        rec.update(fields)
        line = json.dumps(rec, ensure_ascii=False)
        with _PROXY_LOG_LOCK:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            with open(PROXY_LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        pass


def log_proxy_request(path: str, body: dict, depth: int, reason: str,
                      extra: dict | None = None) -> None:
    try:
        msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
        last = msgs[-1] if msgs and isinstance(msgs[-1], dict) else {}
        tool_names = _extract_tool_names(last) if last.get("role") == "assistant" else []
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "path": path.split("?", 1)[0],
            "depth": int(depth), "reason": reason,
            "stream": bool(body.get("stream")),
            "roles": [str(m.get("role")) for m in msgs[-6:] if isinstance(m, dict)],
            "last_tool_calls": tool_names,
            "n_messages": len(msgs),
        }
        if extra:
            rec.update(extra)
        line = json.dumps(rec, ensure_ascii=False)
        with _PROXY_LOG_LOCK:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            with open(PROXY_LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        pass


_UNSET = object()


class SlotRouter:
    """Assign backend slots to concurrent requests and track their KV hash.

    A free slot whose cached prefix matches the request's system hash is
    preferred; otherwise free slots are handed out round-robin so concurrent
    sessions spread across all ``-np`` contexts.
    """

    def __init__(self, n_slots: int = DEFAULT_NP) -> None:
        self.n_slots = max(1, int(n_slots))
        self._cond = threading.Condition()
        self._busy = [False] * self.n_slots
        self._hash: list[str | None] = [None] * self.n_slots
        self._rr = 0

    def acquire(self, syshash: str | None = None, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._cond:
            while True:
                order = [(self._rr + i) % self.n_slots for i in range(self.n_slots)]
                if syshash:
                    for slot in order:
                        if not self._busy[slot] and self._hash[slot] == syshash:
                            self._busy[slot] = True
                            self._rr = (slot + 1) % self.n_slots
                            return slot
                for slot in order:
                    if not self._busy[slot]:
                        self._busy[slot] = True
                        self._rr = (slot + 1) % self.n_slots
                        return slot
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("timed out waiting for a free backend slot")
                    self._cond.wait(remaining)
                else:
                    self._cond.wait()

    def release(self, slot: int, syshash=_UNSET) -> None:
        slot = int(slot)
        if not (0 <= slot < self.n_slots):
            raise ValueError(f"unknown slot {slot}")
        with self._cond:
            if syshash is not _UNSET:
                self._hash[slot] = syshash
            self._busy[slot] = False
            self._cond.notify()

    def active_hash(self, slot: int) -> str | None:
        with self._cond:
            return self._hash[int(slot)]

    def set_hash(self, slot: int, syshash: str | None) -> None:
        with self._cond:
            self._hash[int(slot)] = syshash

    def snapshot(self) -> dict:
        with self._cond:
            return {"n_slots": self.n_slots, "busy": list(self._busy),
                    "active_hash": list(self._hash)}


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep gpuq log clean
        pass

    def _read_body(self) -> bytes:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        return self.rfile.read(n) if n > 0 else b""

    def _send_json_error(self, status: int, msg: str) -> None:
        data = json.dumps({"error": {"message": msg, "type": "proxy_error"}}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _handle_inner(self) -> None:
        srv = self.server
        method = self.command
        path = self.path
        raw = self._read_body()
        out = raw
        body_obj = None
        path_only = path.split("?", 1)[0]
        is_chat = path_only.endswith("/chat/completions")
        is_completion = path_only.endswith(("/completions", "/completion"))
        mode = "normal"
        reason = ""
        depth = None
        syshash = None
        kv_action = "none"
        save_hash = None
        restore_info = None
        slot = None
        success = False
        slot_hash_valid = False
        try:
            if raw and (is_chat or is_completion):
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception:
                    parsed = None
                if isinstance(parsed, dict):
                    body_obj = parsed
                    if is_chat:
                        mode, reason, tool_names = classify_turn(parsed)
                        syshash = system_prompt_hash(parsed)
                        slot = srv.slots.acquire(syshash)
                        with srv.state_lock:
                            depth, why = srv.adaptive.choose(mode)
                        if syshash:
                            if srv.slots.active_hash(slot) == syshash:
                                kv_action = "in_memory"
                                slot_hash_valid = True
                            else:
                                with srv.state_lock:
                                    entry = dict(srv.kv_entries.get(syshash) or {})
                                filename = str(entry.get("filename") or f"sys_{syshash}.bin")
                                if entry and (SLOT_DIR / filename).exists():
                                    res = slot_api(srv.backend_port, "restore", filename, slot=slot)
                                    restore_info = res
                                    if res.get("ok"):
                                        kv_action = "restore"
                                        slot_hash_valid = True
                                    else:
                                        kv_action = "restore_failed"
                                        srv.slots.set_hash(slot, None)
                                        save_hash = syshash
                                else:
                                    kv_action = "miss_save_pending"
                                    srv.slots.set_hash(slot, None)
                                    save_hash = syshash
                        else:
                            srv.slots.set_hash(slot, None)
                        parsed["id_slot"] = int(slot)
                        parsed["speculative.n_max"] = int(depth)
                        out = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
                        extra = {"mode": mode, "tool_names": tool_names,
                                 "adapted": why, "slot": int(slot)}
                        if syshash:
                            extra["sys_hash"] = syshash
                        extra["kv_action"] = kv_action
                        log_proxy_request(path_only, parsed, depth, reason, extra=extra)
                        if restore_info is not None:
                            log_proxy_event(
                                "kv_restore", sys_hash=syshash, depth=depth, slot=int(slot),
                                ok=bool(restore_info.get("ok")),
                                elapsed_ms=restore_info.get("elapsed_ms"),
                                n_tokens=restore_info.get("n_tokens"),
                                n_bytes=restore_info.get("n_bytes"),
                                error=restore_info.get("error"))
                    else:
                        slot = srv.slots.acquire(None)
                        srv.slots.set_hash(slot, None)
                        with srv.state_lock:
                            depth, why = srv.adaptive.choose("normal")
                        parsed["id_slot"] = int(slot)
                        parsed["speculative.n_max"] = int(depth)
                        out = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
                        log_proxy_request(path_only, parsed, depth, "completions",
                                          extra={"mode": "normal", "adapted": why,
                                                 "kv_action": "none", "slot": int(slot)})
            headers = {}
            for k, v in self.headers.items():
                if k.lower() in ("host", "content-length", "connection", "transfer-encoding",
                                 "accept-encoding", "keep-alive", "proxy-connection",
                                 "upgrade", "te", "trailer"):
                    continue
                headers[k] = v
            headers["Host"] = f"127.0.0.1:{srv.backend_port}"
            has_body = bool(raw) or method in ("POST", "PUT", "PATCH")
            if has_body:
                headers["Content-Length"] = str(len(out))
            conn = None
            try:
                conn = http.client.HTTPConnection("127.0.0.1", srv.backend_port, timeout=3600)
                conn.request(method, path, body=out if has_body else None, headers=headers)
                resp = conn.getresponse()
            except Exception as exc:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                self._send_json_error(502, f"backend unavailable: {exc}")
                return
            timings = None
            try:
                stream = bool(isinstance(body_obj, dict) and body_obj.get("stream"))
                hop = ("transfer-encoding", "connection", "content-length", "keep-alive",
                       "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade")
                if stream:
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() in hop:
                            continue
                        self.send_header(k, v)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    tail = bytearray()
                    while True:
                        try:
                            chunk = resp.read1(4096)
                        except Exception:
                            break
                        if not chunk:
                            break
                        tail.extend(chunk)
                        if len(tail) > 65536:
                            del tail[:-65536]
                        self.wfile.write(("%X\r\n" % len(chunk)).encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    timings = extract_timings_tail(bytes(tail))
                else:
                    try:
                        data = resp.read()
                    except (http.client.HTTPException, OSError) as exc:
                        # Headers have not been sent to the client yet; report a
                        # clean gateway error instead of crashing this request
                        # thread on IncompleteRead/HTTPException.
                        try:
                            conn.close()
                        except Exception:
                            pass
                        try:
                            self._send_json_error(502, f"backend read error: {exc}")
                        except Exception:
                            pass
                        return
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() in hop:
                            continue
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    if method != "HEAD":
                        self.wfile.write(data)
                    if path_only.endswith("/chat/completions"):
                        try:
                            payload = json.loads(data.decode("utf-8", "replace"))
                            timings = (payload.get("timings")
                                       if isinstance(payload, dict) else None)
                        except Exception:
                            timings = None
                success = resp.status == 200
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                    http.client.HTTPException, OSError):
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

            # Post-response hooks: adaptive depth feedback and persistent KV save.
            if is_chat and body_obj is not None and success and isinstance(srv, _ProxyServer):
                if isinstance(timings, dict) and timings and syshash:
                    try:
                        with srv.state_lock:
                            srv.adaptive.record(mode, depth, timings)
                            next_depth, next_why = srv.adaptive.choose(mode)
                        raw_dn = timings.get("draft_n") or 0
                        raw_da = timings.get("draft_n_accepted") or 0
                        dn_num = _timing_float(raw_dn)
                        da_num = _timing_float(raw_da)
                        acc = (round(da_num / dn_num, 4)
                               if dn_num is not None and dn_num > 0
                               and da_num is not None else None)
                        tps_num = _timing_float(timings.get("predicted_per_second"))
                        log_proxy_event(
                            "adaptive_update", mode=mode, depth=int(depth), slot=int(slot),
                            tps=round(tps_num if tps_num is not None else 0.0, 2),
                            accept=acc, draft_n=raw_dn, accepted=raw_da,
                            next_depth=int(next_depth), next_why=next_why)
                    except Exception:
                        # Never let malformed timing metadata break a sent response.
                        pass
                if slot is not None:
                    slot_hash_valid = True
                    if save_hash:
                        filename = f"sys_{save_hash}.bin"
                        with srv.save_lock:
                            with srv.state_lock:
                                existing = srv.kv_entries.get(save_hash) or {}
                                exists = bool(existing) and (
                                    SLOT_DIR / str(existing.get("filename") or filename)).exists()
                            if exists:
                                srv.slots.set_hash(slot, save_hash)
                                log_proxy_event(
                                    "kv_save", sys_hash=save_hash, filename=filename, slot=int(slot),
                                    ok=True, elapsed_ms=0.0, n_tokens=None, skipped=True)
                            else:
                                res = slot_api(srv.backend_port, "save", filename, slot=slot)
                                if res.get("ok"):
                                    size = None
                                    try:
                                        size = (SLOT_DIR / filename).stat().st_size
                                    except OSError:
                                        pass
                                    with srv.state_lock:
                                        entry = {
                                            "filename": filename, "hash": save_hash,
                                            "created_at": time.time(),
                                            "n_tokens": res.get("n_tokens"),
                                            "size_bytes": size,
                                            "model": body_obj.get("model"),
                                        }
                                        srv.kv_entries[save_hash] = entry
                                        kept, removed = prune_kv_cache(srv.kv_entries)
                                        srv.kv_entries = kept
                                        save_kv_cache_index(kept)
                                    srv.slots.set_hash(slot, save_hash)
                                    log_proxy_event(
                                        "kv_save", sys_hash=save_hash, filename=filename,
                                        slot=int(slot), ok=True,
                                        elapsed_ms=res.get("elapsed_ms"), n_tokens=res.get("n_tokens"),
                                        size_bytes=size, removed=removed)
                                else:
                                    srv.slots.set_hash(slot, None)
                                    log_proxy_event(
                                        "kv_save", sys_hash=save_hash, filename=filename,
                                        slot=int(slot), ok=False,
                                        elapsed_ms=res.get("elapsed_ms"), error=res.get("error"))
                    elif syshash is None:
                        srv.slots.set_hash(slot, None)
        finally:
            if slot is not None and isinstance(srv, _ProxyServer):
                if not slot_hash_valid:
                    srv.slots.set_hash(slot, None)
                srv.slots.release(slot)

    def _handle(self) -> None:
        # Slots are leased per request, so concurrent requests use separate
        # llama-server slots while sharing the same backend process.
        return self._handle_inner()

    do_GET = _handle
    do_POST = _handle
    do_OPTIONS = _handle
    do_DELETE = _handle
    do_PUT = _handle


class _ProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, *, backend_port: int,
                 normal_depth: int, read_depth: int, tool_depth: int,
                 max_depth: int, adaptive: bool = True,
                 alias: str = DEFAULT_ALIAS, n_slots: int = DEFAULT_NP):
        self.backend_port = int(backend_port)
        self.normal_depth = int(normal_depth)
        self.read_depth = int(read_depth)
        self.tool_depth = int(tool_depth)
        self.max_depth = int(max_depth)
        self.alias = alias
        self.state_lock = threading.RLock()
        self.save_lock = threading.Lock()
        self.slots = SlotRouter(n_slots)
        self.adaptive = AdaptiveDepth(normal_depth, read_depth, tool_depth,
                                      max_depth, enabled=adaptive)
        self.kv_entries = load_kv_cache_index()
        super().__init__(addr, handler)


def start_proxy(host: str, proxy_port: int, backend_port: int, normal_depth: int,
                tool_depth: int, alias: str = DEFAULT_ALIAS,
                read_depth: int = DEFAULT_READ_DEPTH,
                max_depth: int = DEFAULT_DRAFT_N,
                adaptive: bool = True, n_slots: int = DEFAULT_NP) -> _ProxyServer:
    httpd = _ProxyServer((host, int(proxy_port)), _ProxyHandler,
                         backend_port=backend_port, normal_depth=normal_depth,
                         read_depth=read_depth, tool_depth=tool_depth,
                         max_depth=max_depth, adaptive=adaptive, alias=alias,
                         n_slots=n_slots)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.2},
                         daemon=True, name="opencode-proxy")
    t.start()
    return httpd


def _gpuq_cmd() -> str:
    if GPUQ.exists():
        return str(GPUQ)
    found = shutil.which("gpuq")
    if found:
        return found
    raise RuntimeError("gpuq not found (expected Z:\\gpu-schedule\\bin\\gpuq.cmd)")


def _read_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_state(state: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=1), encoding="utf-8")


def cmd_start(args) -> int:
    if health(args.proxy_port, args.host).get("ok") and not args.force:
        print(f"Local model proxy is already healthy on http://{args.host}:{args.proxy_port}/v1")
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    py = Path(sys.executable)
    script = Path(__file__).resolve()
    gpuq = _gpuq_cmd()
    max_draft = max(int(args.draft_n), int(args.normal_depth),
                    int(args.read_depth), int(args.tool_depth))
    cmd = [
        gpuq, "submit", "--name", args.name,
        "--vram", str(int(args.vram)),
        "--timeout", str(int(args.timeout)),
        "--cwd", str(ROOT),
        "--", str(py), str(script), "serve",
        "--port", str(int(args.port)), "--proxy-port", str(int(args.proxy_port)),
        "--ctx", str(int(args.ctx)), "--np", str(int(args.np)),
        "--draft-n", str(max_draft), "--host", args.host,
        "--normal-depth", str(int(args.normal_depth)),
        "--read-depth", str(int(args.read_depth)),
        "--tool-depth", str(int(args.tool_depth)),
        "--alias", args.alias,
    ] + (["--no-mtp"] if args.no_mtp else []) + (["--no-adaptive"] if args.no_adaptive else [])
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"job-[0-9a-fA-F]+", out)
    if r.returncode != 0 or not m:
        print(out.strip())
        return 1
    job_id = m.group(0)
    state = {
        "job_id": job_id, "port": int(args.port),
        "proxy_port": int(args.proxy_port), "host": args.host,
        "alias": args.alias, "ctx": int(args.ctx), "np": int(args.np),
        "slot_ctx": int(args.ctx) // max(1, int(args.np)),
        "draft_n": max_draft,
        "normal_depth": int(args.normal_depth),
        "read_depth": int(args.read_depth),
        "tool_depth": int(args.tool_depth),
        "adaptive": not args.no_adaptive,
        "mtp": not args.no_mtp,
        "started_at": time.time(), "log": str(SERVER_LOG),
        "provider": PROVIDER_ID, "model": MODEL_ID,
    }
    _write_state(state)
    mode = ("MTP-off" if args.no_mtp else
            f"max MTP-{max_draft}, normal {args.normal_depth}, read {args.read_depth}, "
            f"tool {args.tool_depth}, adaptive={not args.no_adaptive}")
    print(f"submitted gpuq job {job_id} (server :{args.port}, proxy :{args.proxy_port}, "
          f"ctx {args.ctx} = {args.np} x {int(args.ctx) // max(1, int(args.np))}, {mode})")
    if args.wait:
        deadline = time.time() + max(1, int(args.wait))
        while time.time() < deadline:
            h = health(args.proxy_port, args.host)
            if h.get("ok"):
                print(f"server+proxy healthy: http://{args.host}:{args.proxy_port}/v1", flush=True)
                if not getattr(args, "no_warmup", False):
                    print("warming up model (prefill + decode)...", flush=True)
                    w = warmup(args.proxy_port, args.host, args.alias)
                    print(f"warmup: {w}", flush=True)
                return 0
            time.sleep(1.5)
        print("server did NOT become healthy before wait timeout; check:")
        print(f"  gpuq log {job_id}")
        print(f"  {SERVER_LOG}")
        print(f"  {PROXY_LOG}")
        return 2
    return 0


def cmd_stop(args) -> int:
    state = _read_state()
    job_id = args.job or state.get("job_id")
    if not job_id:
        print("no recorded opencode model job")
        return 0
    gpuq = _gpuq_cmd()
    r = subprocess.run([gpuq, "cancel", job_id], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=60)
    print((r.stdout or "") + (r.stderr or ""))
    try:
        if STATE_PATH.exists():
            STATE_PATH.unlink()
    except OSError:
        pass
    return 0 if r.returncode == 0 else r.returncode


def cmd_status(args) -> int:
    state = _read_state()
    host = state.get("host", args.host)
    pp = state.get("proxy_port", getattr(args, "port", DEFAULT_PROXY_PORT))
    bp = state.get("port", DEFAULT_PORT)
    h = health(pp, host)
    models = list_models(pp, host)
    print("state:", json.dumps(state, indent=1) if state else "(none)")
    print("health:", h)
    print("backend health:", health(bp, host))
    print("models:", [m.get("id") for m in models] if models else [])
    return 0 if h.get("ok") else 1


def cmd_serve(args) -> int:
    cmd = build_server_cmd(port=args.port, ctx=args.ctx, np=args.np,
                           draft_n=args.draft_n,
                           host=args.host, alias=args.alias,
                           mtp=not getattr(args, "no_mtp", False))
    ta = _ta()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    # Start the per-request depth proxy inside this gpuq job so stopping the job
    # stops both the proxy and llama-server.
    try:
        httpd = start_proxy(args.host, args.proxy_port, args.port,
                            args.normal_depth, args.tool_depth, args.alias,
                            read_depth=args.read_depth, max_depth=args.draft_n,
                            adaptive=not getattr(args, "no_adaptive", False),
                            n_slots=args.np)
    except OSError as exc:
        print(f"failed to bind proxy {args.host}:{args.proxy_port}: {exc}", flush=True)
        return 1
    print(f"opencode depth proxy listening on http://{args.host}:{args.proxy_port} "
          f"(normal {args.normal_depth}, read {args.read_depth}, tool {args.tool_depth}, "
          f"adaptive={not getattr(args, 'no_adaptive', False)})", flush=True)
    print("starting optimized local model server:", " ".join(cmd), flush=True)
    with open(SERVER_LOG, "a", encoding="utf-8", errors="replace") as log:
        log.write("\n=== %s opencode local server ===\n%s\n" % (
            datetime.now().isoformat(timespec="seconds"), " ".join(cmd)))
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(Path(cmd[0]).parent),
                                stdout=log, stderr=subprocess.STDOUT, env=ta._env())
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            rc = proc.wait()
    try:
        httpd.shutdown()
    except Exception:
        pass
    print(f"server exited rc={rc}", flush=True)
    return rc


def cmd_install(args) -> int:
    target = install_config(args.config, port=args.port, alias=args.alias,
                            set_default=args.set_default)
    print(f"installed provider '{PROVIDER_ID}/{MODEL_ID}' into {target}")
    print(f"snippet copied to {SNIPPET_PATH}")
    print("Select it in OpenCode with /models, or run:")
    print(f"  opencode run --model {PROVIDER_ID}/{MODEL_ID} \"...\"")
    return 0


def cmd_uninstall(args) -> int:
    target = uninstall_config(args.config)
    print(f"removed provider '{PROVIDER_ID}' from {target}")
    return 0


def cmd_snippet(args) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {"$schema": "https://opencode.ai/config.json",
            "providers": {PROVIDER_ID: provider_config(port=args.port, alias=args.alias)}}
    SNIPPET_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(str(SNIPPET_PATH))
    return 0


def cmd_cmd(args) -> int:
    max_draft = max(int(args.draft_n), int(args.normal_depth),
                    int(args.read_depth), int(args.tool_depth))
    print(" ".join(build_server_cmd(port=args.port, ctx=args.ctx, np=args.np,
                                    draft_n=max_draft,
                                    host=args.host, alias=args.alias,
                                    mtp=not getattr(args, "no_mtp", False))))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_server_args(p, with_wait=False):
        p.add_argument("--port", type=int, default=DEFAULT_PORT,
                       help="llama-server backend port")
        p.add_argument("--proxy-port", type=int, default=DEFAULT_PROXY_PORT,
                       help="OpenAI-compatible depth proxy port (OpenCode talks to this)")
        p.add_argument("--host", default=DEFAULT_HOST)
        p.add_argument("--alias", default=DEFAULT_ALIAS)
        p.add_argument("--ctx", type=int, default=DEFAULT_CTX,
                       help="total context pool (-c); split across --np slots")
        p.add_argument("--np", type=int, default=DEFAULT_NP,
                       help="parallel backend slots (-np); concurrent requests may use all")
        p.add_argument("--draft-n", type=int, default=DEFAULT_DRAFT_N,
                       help="global max MTP draft depth (per-request depths cannot exceed this)")
        p.add_argument("--normal-depth", type=int, default=DEFAULT_NORMAL_DEPTH,
                       help="base per-request draft depth for normal reasoning/prose turns")
        p.add_argument("--read-depth", type=int, default=DEFAULT_READ_DEPTH,
                       help="base depth after read-only tool results (read/grep/glob/...)")
        p.add_argument("--tool-depth", type=int, default=DEFAULT_TOOL_DEPTH,
                       help="base depth after edit/write/bash/unknown tool results")
        p.add_argument("--no-adaptive", action="store_true",
                       help="disable acceptance/throughput adaptive depth selection")
        p.add_argument("--no-mtp", action="store_true",
                       help="disable MTP speculative decoding")
        if with_wait:
            p.add_argument("--vram", type=int, default=DEFAULT_VRAM_MB)
            p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
            p.add_argument("--name", default="opencode-local-qwen")
            p.add_argument("--wait", type=int, default=180)
            p.add_argument("--force", action="store_true")
            p.add_argument("--no-warmup", action="store_true",
                           help="skip the startup warmup request")

    p_start = sub.add_parser("start", help="submit gpuq job and wait for health")
    add_server_args(p_start, with_wait=True)
    p_start.set_defaults(fn=cmd_start)

    p_stop = sub.add_parser("stop", help="cancel the recorded gpuq job")
    p_stop.add_argument("--job", default=None)
    p_stop.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_stop.add_argument("--host", default=DEFAULT_HOST)
    p_stop.set_defaults(fn=cmd_stop)

    p_status = sub.add_parser("status", help="show job/health/models")
    p_status.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_status.add_argument("--host", default=DEFAULT_HOST)
    p_status.set_defaults(fn=cmd_status)

    p_serve = sub.add_parser("serve", help="run optimized llama-server foreground")
    add_server_args(p_serve, with_wait=False)
    p_serve.set_defaults(fn=cmd_serve)

    p_install = sub.add_parser("install-config", help="merge provider into OpenCode config")
    p_install.add_argument("--config", default=None)
    p_install.add_argument("--port", type=int, default=DEFAULT_PROXY_PORT)
    p_install.add_argument("--alias", default=DEFAULT_ALIAS)
    p_install.add_argument("--set-default", action="store_true")
    p_install.set_defaults(fn=cmd_install)

    p_un = sub.add_parser("uninstall-config", help="remove provider from OpenCode config")
    p_un.add_argument("--config", default=None)
    p_un.set_defaults(fn=cmd_uninstall)

    p_sn = sub.add_parser("snippet", help="write a standalone provider snippet")
    p_sn.add_argument("--port", type=int, default=DEFAULT_PROXY_PORT)
    p_sn.add_argument("--alias", default=DEFAULT_ALIAS)
    p_sn.set_defaults(fn=cmd_snippet)

    p_cmd = sub.add_parser("cmd", help="print llama-server command")
    add_server_args(p_cmd, with_wait=False)
    p_cmd.set_defaults(fn=cmd_cmd)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
