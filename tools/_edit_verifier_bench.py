"""Benchmark edit-verifier overhead (CPU-only): fingerprints + apply_edits + preflight."""
from __future__ import annotations

import json
import math
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import replay_journal as rp  # noqa: E402

JOURNAL = ROOT / "buildchain" / "model_policy_test" / "unseen-tags.journal.jsonl"
OUT = ROOT / "buildchain" / "edit_verifier_bench.json"


def _stats(vals):
    xs = sorted(vals)
    return {
        "n": len(xs),
        "mean_ms": round(1000 * statistics.mean(xs), 3),
        "median_ms": round(1000 * statistics.median(xs), 3),
        "p95_ms": round(1000 * xs[min(len(xs) - 1, int(math.ceil(0.95 * len(xs))) - 1)], 3),
        "min_ms": round(1000 * xs[0], 3),
        "max_ms": round(1000 * xs[-1], 3),
    }


def main() -> int:
    if not JOURNAL.exists():
        print("missing journal", JOURNAL)
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="edit-verifier-bench-"))
    ws = tmp / "ws"
    rep = rp.replay(JOURNAL, out_dir=ws)
    if not rep.get("ok"):
        print(json.dumps(rep, indent=1))
        return 2
    task = lt.load_task("unseen-tags")
    task["_repo_root"] = str(lt.ROOT / "unseen-ledger")
    phases = task.get("phases") or [{"id": 1, "goal": "x"}]
    ph = phases[0]
    target = ws / "notes" / "search.py"
    original = target.read_bytes()
    full_target = ws / "notes" / "__init__.py"
    full_original = full_target.read_bytes()
    edit = [{"path": "notes/search.py",
             "find": '"""Simple substring search over a NoteStore."""',
             "replace": '"""Substring search over a NoteStore."""'}]
    whole = [{"path": "notes/__init__.py", "whole_file": True,
              "content": full_original.decode("utf-8").replace(
                  "from .search import search_notes",
                  "from .search import search_notes  # benchmark")}]
    n = 20
    fp_ms, apply_ms, whole_ms, pre_ms, stale_ms, total_ms = [], [], [], [], [], []
    try:
        for _ in range(n):
            target.write_bytes(original)
            full_target.write_bytes(full_original)
            t0 = time.perf_counter()
            vers = ta.workspace_file_versions(ws)
            t1 = time.perf_counter()
            a, r = ta.apply_edits(ws, edit, log=False, expected_versions=vers)
            t2 = time.perf_counter()
            assert a and not r, (a, r)
            target.write_bytes(original)
            vers2 = ta.workspace_file_versions(ws)
            a2, r2 = ta.apply_edits(ws, whole, log=False, expected_versions=vers2)
            t3 = time.perf_counter()
            assert a2 and not r2, (a2, r2)
            pf = ta.ast_contract_preflight(ws, task, ph, applied=a2,
                                           before_sources={"notes/__init__.py":
                                                           full_original.decode("utf-8")})
            t4 = time.perf_counter()
            target.write_bytes(original)
            vers3 = ta.workspace_file_versions(ws)
            a3, r3 = ta.apply_edits(ws, edit, log=False,
                                    expected_versions={"notes/search.py": "0" * 64})
            t5 = time.perf_counter()
            assert not a3 and r3 and r3[0]["why"].startswith("stale edit:")
            fp_ms.append(t1 - t0)
            apply_ms.append(t2 - t1)
            whole_ms.append(t3 - t2)
            pre_ms.append(t4 - t3)
            stale_ms.append(t5 - t4)
            total_ms.append(t5 - t0)
        result = {
            "workspace": "replayed unseen-tags final checkpoint",
            "iterations": n,
            "fingerprints_ms": _stats(fp_ms),
            "apply_find_replace_ms": _stats(apply_ms),
            "apply_whole_file_ms": _stats(whole_ms),
            "ast_contract_preflight_ms": _stats(pre_ms),
            "stale_rejection_ms": _stats(stale_ms),
            "total_verifier_ms": _stats(total_ms),
            "notes": "apply_edits includes compile/AST/documentation/doctest validation and file write",
        }
        OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
