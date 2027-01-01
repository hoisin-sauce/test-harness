"""Probe whether the local model can fix the tag-retag bugs with minimal context.

Runs two scenarios from the saved failed workspaces:
  A) tuple-set TypeError (v1 failure)
  B) semantic old-tag-not-removed AssertionError (v2 failure)
Each scenario is tested with:
  - minimal: failing test + failure + current rename_tag method only
  - helpers: same + normalize_tag/normalize_tags + TransactionRepository signatures
Outputs buildchain/minimal_context_probe/result.json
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
OUT_PATH = OUT_DIR / "result.json"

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

WS_V1 = ROOT / "agent" / "runs" / "lsunseen-ledger-tag-retag-20261223-014650"
WS_V2 = ROOT / "agent" / "runs" / "lsunseen-ledger-tag-retag-20261223-030059"
TEST_REL = "tests/test_ls_visible_test_unseen_ledger_tag_retag.py"
SYSTEM = (
    "You fix a failing Python test. Return ONLY one JSON object with an edits array: "
    '{"edits":[{"path":"ledger/transactions.py","find":"exact current text",'
    '"replace":"corrected code"}]}. Use exact current source text for find. '
    "No prose, no markdown."
)


def extract_method(src: str, cls_name: str, method: str) -> str:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == method:
                    return ast.get_source_segment(src, sub) or ""
    return ""


def helper_text(ws: Path) -> str:
    models = (ws / "ledger" / "models.py").read_text(encoding="utf-8")
    tree = ast.parse(models)
    parts = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in (
                "normalize_tag", "normalize_tags"):
            parts.append(ast.get_source_segment(models, node) or "")
    repo = (ws / "ledger" / "repository.py").read_text(encoding="utf-8")
    rtree = ast.parse(repo)
    for node in rtree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TransactionRepository":
            lines = ["class TransactionRepository:"]
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    try:
                        args = ast.unparse(sub.args)
                    except Exception:
                        args = "..."
                    lines.append(f"    def {sub.name}({args}): ...")
            parts.append("\n".join(lines))
    return "\n\n".join(parts)


def run_arm(port: int, slot: int, label: str, ws_src: Path, failure: str,
            include_helpers: bool, n_predict: int = 700) -> dict:
    test_src = (ws_src / TEST_REL).read_text(encoding="utf-8", errors="replace")
    src = (ws_src / "ledger" / "transactions.py").read_text(encoding="utf-8", errors="replace")
    method = extract_method(src, "TransactionService", "rename_tag")
    user = (
        "FAILING TEST:\n" + test_src.strip() + "\n\n"
        + "FAILURE:\n" + failure.strip() + "\n\n"
        + "CURRENT rename_tag in ledger/transactions.py:\n" + method.strip() + "\n\n"
    )
    if include_helpers:
        user += "HELPER DEFINITIONS:\n" + helper_text(ws_src) + "\n\n"
    user += "Return the JSON edits object now."
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
    t0 = time.time()
    reply = ta._native_chat(port, messages, n_predict, timeout=300, slot=slot,
                            enable_thinking=False)
    wall = round(time.time() - t0, 2)
    content = reply.get("content") or ""
    tm = reply.get("timings") or {}
    edits = ta._edits_from_reply(content)
    tmp_root = Path(tempfile.mkdtemp(prefix="tagprobe-"))
    tmp_ws = tmp_root / "ws"
    applied, rejected = [], []
    pytest_rc = None
    pytest_tail = []
    try:
        shutil.copytree(ws_src, tmp_ws, ignore=shutil.ignore_patterns(
            "__pycache__", ".pytest_cache", ".hypothesis"))
        if edits:
            applied, rejected = ta.apply_edits(tmp_ws, edits, stop_on_reject=False,
                                               max_edits=8, log=False)
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", TEST_REL],
            cwd=str(tmp_ws), capture_output=True, text=True, timeout=90)
        pytest_rc = r.returncode
        pytest_tail = (r.stdout + "\n" + r.stderr).splitlines()[-12:]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    out = {
        "arm": label,
        "scenario": ws_src.name,
        "include_helpers": include_helpers,
        "wall_s": wall,
        "prompt_n": tm.get("prompt_n"),
        "predicted_n": tm.get("predicted_n"),
        "prompt_chars": len(user),
        "parsed_edits": len(edits),
        "applied": applied,
        "rejected": rejected,
        "pytest_rc": pytest_rc,
        "success": pytest_rc == 0,
        "pytest_tail": pytest_tail,
        "content_head": content[:900],
        "error": reply.get("error"),
    }
    print(json.dumps({k: out[k] for k in (
        "arm", "scenario", "include_helpers", "wall_s", "prompt_n",
        "predicted_n", "parsed_edits", "applied", "rejected", "pytest_rc",
        "success")}, default=str), flush=True)
    return out


def main() -> int:
    scenarios = [
        ("A_typeerror", WS_V1,
         "TypeError: unsupported operand type(s) for -: 'tuple' and 'set'\n"
         "ledger/transactions.py: new_tags = tuple(sorted((tags - {old_norm}) | {new_norm}))"),
        ("B_semantic", WS_V2,
         "AssertionError: assert ('job', 'urgent', 'work') == ('job', 'urgent')\n"
         "tests/test_ls_visible_test_unseen_ledger_tag_retag.py:16: "
         "assert txs.get(a.id).tags == ('job', 'urgent')"),
    ]
    result = {"scenarios": [], "model_exe": os.environ.get("HARNESS_EXE")}
    rt = ta.SharedRuntime.from_env(log=OUT_DIR / "runtime")
    try:
        rt.start()
        slot = 0
        for name, ws_src, failure in scenarios:
            row = {"name": name, "workspace": str(ws_src), "arms": []}
            for include_helpers, label in ((False, "minimal"), (True, "minimal_helpers")):
                arm = run_arm(rt.port, slot, label, ws_src, failure, include_helpers)
                slot = (slot + 1) % max(1, rt.npar)
                row["arms"].append(arm)
            result["scenarios"].append(row)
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
