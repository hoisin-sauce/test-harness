"""Deeper capability probe on the semantic tag-retag failure (item 6).

Compares:
  - diagnostic_then_fix: ask for a diagnosis first, then ask for an edit using it
  - full_file: one-shot with the full ledger/transactions.py + failing test
Outputs buildchain/minimal_context_probe/result2.json
"""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
OUT_DIR = ROOT / "buildchain" / "minimal_context_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "result2.json"

os.environ.update({
    "HARNESS_EXE": str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
    "HARNESS_PROFILE": "throughput",
    "HARNESS_KV_UNIFIED": "1",
    "HARNESS_CTK": "q8_0",
    "HARNESS_CTV": "q5_1",
    "GGML_KVC_ATTN": "1",
    "HARNESS_MTP": "1",
    "HARNESS_DRAFT_N": "6",
    "HARNESS_BACKEND_SAMPLING": "0",
    "HARNESS_REQUEST_QUEUE": "1",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_SKELETON": "auto",
    "HARNESS_CTX": "131072",
    "HARNESS_NP": "10",
    "HARNESS_WARMUP": "0",
})

import longscope_twoagent as ta  # noqa: E402

WS_V2 = ROOT / "agent" / "runs" / "lsunseen-ledger-tag-retag-20261223-030059"
TEST_REL = "tests/test_ls_visible_test_unseen_ledger_tag_retag.py"
FAILURE = (
    "AssertionError: assert ('job', 'urgent', 'work') == ('job', 'urgent')\n"
    "tests/test_ls_visible_test_unseen_ledger_tag_retag.py:16: "
    "assert txs.get(a.id).tags == ('job', 'urgent')"
)
FIX_SYS = (
    "You fix a failing Python test. Return ONLY one JSON object with an edits array: "
    '{"edits":[{"path":"ledger/transactions.py","find":"exact current text",'
    '"replace":"corrected code"}]}. Use exact current source text for find. '
    "No prose, no markdown."
)
DIAG_SYS = (
    "You diagnose a failing Python test. Return ONLY one JSON object: "
    '{"cause":"why the actual value differs from expected","minimal_fix":"one concrete change"} '
    "No edits, no prose, no markdown."
)


def extract_method(src: str) -> str:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TransactionService":
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "rename_tag":
                    return ast.get_source_segment(src, sub) or ""
    return ""


def apply_and_test(ws_src: Path, content: str) -> dict:
    edits = ta._edits_from_reply(content)
    tmp_root = Path(tempfile.mkdtemp(prefix="tagprobe2-"))
    tmp_ws = tmp_root / "ws"
    applied, rejected = [], []
    pytest_rc = None
    tail = []
    try:
        shutil.copytree(ws_src, tmp_ws, ignore=shutil.ignore_patterns(
            "__pycache__", ".pytest_cache", ".hypothesis"))
        if edits:
            applied, rejected = ta.apply_edits(tmp_ws, edits, stop_on_reject=False,
                                               max_edits=8, log=False)
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", TEST_REL],
                           cwd=str(tmp_ws), capture_output=True, text=True,
                           timeout=90)
        pytest_rc = r.returncode
        tail = (r.stdout + "\n" + r.stderr).splitlines()[-8:]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return {"parsed_edits": len(edits), "applied": applied, "rejected": rejected,
            "pytest_rc": pytest_rc, "success": pytest_rc == 0,
            "pytest_tail": tail}


def main() -> int:
    test_src = (WS_V2 / TEST_REL).read_text(encoding="utf-8", errors="replace")
    full_src = (WS_V2 / "ledger" / "transactions.py").read_text(encoding="utf-8", errors="replace")
    method = extract_method(full_src)
    base_user = (
        "FAILING TEST:\n" + test_src.strip() + "\n\n"
        + "FAILURE:\n" + FAILURE + "\n\n"
    )
    result = {"scenario": "B_semantic", "workspace": str(WS_V2), "arms": []}
    rt = ta.SharedRuntime.from_env(log=OUT_DIR / "runtime2")
    try:
        rt.start()
        # Arm 1: diagnostic first, then fix using the diagnosis
        diag_user = (base_user + "CURRENT rename_tag in ledger/transactions.py:\n"
                     + method.strip() + "\n\nDiagnose the failure. JSON:")
        t0 = time.time()
        diag_reply = ta._native_chat(
            rt.port, [{"role": "system", "content": DIAG_SYS},
                      {"role": "user", "content": diag_user}],
            300, timeout=300, slot=0, enable_thinking=False)
        diag_wall = round(time.time() - t0, 2)
        diag_content = diag_reply.get("content") or ""
        diag_obj = ta._json_dict(diag_content)
        fix_user = (
            base_user + "CURRENT rename_tag in ledger/transactions.py:\n" + method.strip()
            + "\n\nDIAGNOSIS:\n" + diag_content.strip()
            + "\n\nReturn the JSON edits object now."
        )
        t0 = time.time()
        fix_reply = ta._native_chat(
            rt.port, [{"role": "system", "content": FIX_SYS},
                      {"role": "user", "content": fix_user}],
            700, timeout=300, slot=1, enable_thinking=False)
        fix_wall = round(time.time() - t0, 2)
        fix_content = fix_reply.get("content") or ""
        applied = apply_and_test(WS_V2, fix_content)
        diag_text = (diag_obj.get("cause", "") + " " + diag_obj.get("minimal_fix", "")).lower()
        result["arms"].append({
            "arm": "diagnostic_then_fix",
            "diagnosis_parsed": bool(diag_obj),
            "diagnosis": diag_obj,
            "diagnosis_identified_old_tag_removal": any(
                k in diag_text for k in ("remove", "drop", "filter", "exclude", "old tag", "old_norm")),
            "diag_wall_s": diag_wall,
            "diag_predicted_n": (diag_reply.get("timings") or {}).get("predicted_n"),
            "fix_wall_s": fix_wall,
            "fix_prompt_n": (fix_reply.get("timings") or {}).get("prompt_n"),
            "fix_predicted_n": (fix_reply.get("timings") or {}).get("predicted_n"),
            "fix_content_head": fix_content[:900],
            **applied,
        })
        # Arm 2: full transactions.py context one-shot
        full_user = (
            base_user + "CURRENT ledger/transactions.py:\n" + full_src.strip()
            + "\n\nReturn the JSON edits object now."
        )
        t0 = time.time()
        full_reply = ta._native_chat(
            rt.port, [{"role": "system", "content": FIX_SYS},
                      {"role": "user", "content": full_user}],
            700, timeout=300, slot=2, enable_thinking=False)
        full_wall = round(time.time() - t0, 2)
        full_content = full_reply.get("content") or ""
        applied_full = apply_and_test(WS_V2, full_content)
        result["arms"].append({
            "arm": "full_file",
            "wall_s": full_wall,
            "prompt_n": (full_reply.get("timings") or {}).get("prompt_n"),
            "predicted_n": (full_reply.get("timings") or {}).get("predicted_n"),
            "content_head": full_content[:900],
            **applied_full,
        })
        print(json.dumps({k: {kk: vv for kk, vv in a.items()
                              if kk in ("arm", "diagnosis_parsed",
                                        "diagnosis_identified_old_tag_removal",
                                        "prompt_n", "fix_prompt_n", "predicted_n",
                                        "fix_predicted_n", "parsed_edits", "success")}
                          for k, a in enumerate(result["arms"])}, default=str), flush=True)
    finally:
        try:
            rt.stop()
        except Exception as exc:
            result["stop_error"] = str(exc)[:200]
        OUT_PATH.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
