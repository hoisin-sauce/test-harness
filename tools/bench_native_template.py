"""Targeted probe: native Qwen chat template vs raw completion stop-at-JSON.

Tests on saved ls2 / unseen-rollover repair prompts:
  * raw_stream_stop: existing chat_with_reads path with streaming stop-at-JSON
  * native_no_think: /v1/chat/completions with native template + enable_thinking=false
  * native_think: same with enable_thinking=true (reference)
Also checks whether output contains trailing text after the first JSON object.

Usage: python tools/bench_native_template.py [--out PATH]
Must run under gpuq.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ.setdefault("HARNESS_CTX", "262144")
os.environ.setdefault("HARNESS_NP", "8")
os.environ.setdefault("HARNESS_KV_UNIFIED", "1")
os.environ.setdefault("HARNESS_MTP", "1")
os.environ.setdefault("HARNESS_BLOCK_TABLE", "1")
os.environ.setdefault("HARNESS_REQUEST_QUEUE", "0")
os.environ.setdefault("HARNESS_WARMUP", "0")

import longscope_twoagent as ta  # noqa: E402
import bench_reasoning_budget as brb  # noqa: E402

PY = brb.PY
LS2_WS = brb.LS2_WS
UNSEEN_WS = brb.UNSEEN_WS


def _copy_ws(src: Path, tag: str) -> Path:
    root = Path(tempfile.mkdtemp(prefix=f"native-probe-{tag}-",
                                 dir=str(ROOT / "agent" / "runs")))
    ws = root / "ws"
    shutil.copytree(src, ws, ignore=shutil.ignore_patterns(
        "__pycache__", ".pytest_cache", ".gate-*", "*.pyc"))
    return ws


def _json_shape(text: str) -> dict:
    t = (text or "").strip()
    i = t.find("{")
    obj = None
    end = 0
    if i >= 0:
        try:
            obj, end = json.JSONDecoder().raw_decode(t[i:])
        except Exception:
            obj = None
    tail = t[i + end:].strip() if obj is not None else ""
    return {"json_ok": obj is not None,
            "first_obj_chars": end,
            "trailing_chars": len(tail),
            "trailing_head": tail[:120],
            "has_template_path": "src/module.py" in t,
            "has_template_symbol": "ClassName" in t,
            "has_prompt_echo": "You are working in a Python repository" in t or "If the failure" in t}


def _native_chat(ws: Path, port: int, slot: int, base_user: str, n: int,
                 enable_thinking: bool) -> dict:
    msgs = [{"role": "system", "content": ta.EXECUTOR_SYS},
            {"role": "user", "content": base_user}]
    rounds = 0
    total_wall = 0.0
    last_content = ""
    last_timings = {}
    last_finish = None
    for ri in range(3):
        body = {
            "model": "local-model",
            "messages": msgs,
            "max_tokens": int(n),
            "temperature": float(os.environ.get("HARNESS_TEMPERATURE", "0.0")),
            "top_k": int(os.environ.get("HARNESS_TOP_K", "1")),
            "stream": False,
            "cache_prompt": True,
            "id_slot": int(slot),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        t0 = time.time()
        try:
            d = ta._http_json(port, "/v1/chat/completions", body, 3600)
        except Exception as exc:
            return {"error": f"transport: {exc}"[:200], "wall_s": round(time.time() - t0, 2),
                    "rounds": ri + 1}
        total_wall += time.time() - t0
        rounds = ri + 1
        choices = d.get("choices") if isinstance(d, dict) else None
        ch = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
        content = msg.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, default=str)
        last_content = content
        last_timings = d.get("timings") or {}
        last_finish = ch.get("finish_reason")
        # handle a read request like the executor tool loop
        obj = ta._json_dict(content)
        reads = obj.get("read")
        if isinstance(reads, str):
            reads = [reads]
        paths = ([str(x) for x in reads if isinstance(x, str) and x.endswith(".py")][:3]
                 if isinstance(reads, list) else [])
        if not paths:
            break
        tool_text = ta.read_files(ws, paths)
        if not tool_text.strip():
            break
        msgs = msgs + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": "TOOL RESULT:\n" + tool_text.strip()
             + "\n\nReply with the JSON edits object now."},
        ]
    return {"content": last_content, "timings": last_timings,
            "finish_reason": last_finish, "rounds": rounds,
            "wall_s": round(total_wall, 2), "error": None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "buildchain" / "native_template_probe.json"))
    args = ap.parse_args()
    if not os.environ.get("GPUQ_JOB_ID"):
        print("run through gpuq", file=sys.stderr)
        return 2
    log_dir = ROOT / "buildchain" / "native_probe_runtime"
    log_dir.mkdir(parents=True, exist_ok=True)
    rt = ta.SharedRuntime.from_env(log=log_dir)
    rt.start()
    lease = rt.pool.acquire()
    slot = lease.slot
    port = rt.port
    results: dict = {"port": port, "slot": slot, "scenarios": {}}
    try:
        scenarios = (
            ("ls2_metrics", brb._repair_ls2_prompt(), LS2_WS, brb._check_ls2_metrics),
            ("unseen_rollover", brb._repair_unseen_prompt(), UNSEEN_WS, brb._check_unseen),
        )
        for name, (common, base_user), src_ws, check in scenarios:
            row: dict = {}
            # 1) raw chat_with_reads with new streaming stop-at-JSON
            ws = _copy_ws(src_ws, name + "-raw")
            try:
                t0 = time.time()
                _old_ect = os.environ.get("HARNESS_EXECUTOR_CHAT_TEMPLATE")
                os.environ["HARNESS_EXECUTOR_CHAT_TEMPLATE"] = "0"
                try:
                    r = ta.chat_with_reads(ws, port, ta.EXECUTOR_SYS, base_user, 3000,
                                           rounds=2, slot=slot)
                finally:
                    if _old_ect is None:
                        os.environ.pop("HARNESS_EXECUTOR_CHAT_TEMPLATE", None)
                    else:
                        os.environ["HARNESS_EXECUTOR_CHAT_TEMPLATE"] = _old_ect
                wall = round(time.time() - t0, 2)
                content = r.get("content") or ""
                ok, applied, rejected = brb._apply_and_check(src_ws, content, check)
                row["raw_stream_stop"] = {
                    "wall_s": wall, "timings": r.get("timings") or {},
                    "early_stop_at_json": bool(r.get("early_stop_at_json")),
                    "error": r.get("error"), "ok": ok,
                    "applied": applied, "rejected": rejected,
                    "shape": _json_shape(content), "content": content[:2500],
                }
            finally:
                shutil.rmtree(ws.parent, ignore_errors=True)
            # 2) native template, thinking disabled
            ws = _copy_ws(src_ws, name + "-native0")
            try:
                r = _native_chat(ws, port, slot, base_user, 3000, enable_thinking=False)
                ok, applied, rejected = brb._apply_and_check(src_ws, r.get("content") or "", check)
                row["native_no_think"] = {
                    **r, "ok": ok, "applied": applied, "rejected": rejected,
                    "shape": _json_shape(r.get("content") or ""),
                    "content": (r.get("content") or "")[:2500],
                }
            finally:
                shutil.rmtree(ws.parent, ignore_errors=True)
            results["scenarios"][name] = row
    finally:
        lease.release()
        rt.stop()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
