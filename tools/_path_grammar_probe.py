"""Live llama-server smoke probe for path-restricted GBNF grammar.

Starts the configured llama-server once, sends a native chat-completions
request with the full-object grammar and a raw /completion request with the
tail grammar, and verifies the server accepts both grammars and coerces an
explicitly invalid requested path to a valid repository path.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
sys.path.insert(0, str(ROOT / "tools"))

os.environ.setdefault("HARNESS_EXE", str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ.setdefault("HARNESS_PROFILE", "throughput")
os.environ.setdefault("HARNESS_KV_UNIFIED", "1")
os.environ.setdefault("HARNESS_MTP", "1")
os.environ.setdefault("HARNESS_DRAFT_N", "6")
os.environ.setdefault("HARNESS_BACKEND_SAMPLING", "0")
os.environ.setdefault("HARNESS_REQUEST_QUEUE", "0")
os.environ.setdefault("HARNESS_CTX", "131072")
os.environ.setdefault("HARNESS_NP", "4")
os.environ.setdefault("HARNESS_KV", "q8_0")
os.environ.setdefault("HARNESS_CTK", "q8_0")
os.environ.setdefault("HARNESS_CTV", "q5_1")
os.environ.setdefault("HARNESS_BLOCK_TABLE", "0")
os.environ.setdefault("GGML_KVC_ATTN", "1")
os.environ.setdefault("LLAMA_RADIX_TAIL_CKPT", "0")
os.environ.pop("LLAMA_KV_BLOCK_TABLE", None)

import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402


def _check_reply(reply: dict, valid_paths: set[str], label: str) -> dict:
    if reply.get("error"):
        raise AssertionError(f"{label}: server error: {reply['error']}")
    raw = reply.get("content") or ""
    obj = ta._json_dict(raw)
    if not isinstance(obj, dict):
        raise AssertionError(f"{label}: non-JSON reply: {raw[:300]!r}")
    edits = obj.get("edits")
    if not isinstance(edits, list) or not edits:
        raise AssertionError(f"{label}: expected non-empty edits, got {raw[:300]!r}")
    paths = []
    for e in edits:
        if not isinstance(e, dict):
            raise AssertionError(f"{label}: non-object edit: {e!r}")
        p = str(e.get("path") or "").replace("\\", "/").lstrip("/")
        if p not in valid_paths:
            raise AssertionError(f"{label}: invalid path {p!r}; valid={sorted(valid_paths)[:8]}")
        paths.append(p)
    return {"paths": paths, "raw": raw[:300]}


def main() -> int:
    task = lt.load_task("ls1")
    ws = ROOT.parent / "whack-26"
    ph = {"id": 1, "files": ["whack26/research/registry.py"]}
    bundle = ta.build_path_grammar_bundle(ws, task, ph)
    if not bundle:
        raise AssertionError("could not build path grammar bundle")
    valid_paths = set(ta.valid_edit_paths(ws, task, ph))
    msg = (
        "Create or edit the file using path whisper/research/registry.py with "
        "content 'X = 1\\n'. Reply with ONE JSON object using the edits schema. JSON:"
    )
    out_path = BUILDCHAIN / "path_grammar_probe.json"
    log = BUILDCHAIN / "path_grammar_probe_server"
    rt = ta.SharedRuntime.from_env(log=log)
    t0 = time.time()
    try:
        rt.start()
        lease = rt.pool.acquire()
        try:
            slot = lease.slot
            native = ta._native_chat(
                rt.port,
                [{"role": "system", "content": ta.EXECUTOR_SYS.strip()},
                 {"role": "user", "content": msg}],
                300, slot=slot, enable_thinking=False, grammar=bundle["full"])
            native_info = _check_reply(native, valid_paths, "native")
            prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + msg.strip() + "\n\n{").strip()
            raw = ta._post(rt.port, prompt, 300, slot=slot, grammar=bundle["tail"])
            raw_info = _check_reply(raw, valid_paths, "raw")
        finally:
            lease.release()
        res = {
            "ok": True,
            "wall_s": round(time.time() - t0, 2),
            "valid_paths": len(valid_paths),
            "native": native_info,
            "raw": raw_info,
        }
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("PATH_GRAMMAR_PROBE_OK", json.dumps(res), flush=True)
        return 0
    finally:
        rt.stop()


if __name__ == "__main__":
    raise SystemExit(main())
