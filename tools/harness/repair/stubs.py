"""Reusable method-stub insertion helper for repair paths."""

from __future__ import annotations

import ast
import builtins
import difflib
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import agent_log as _agent_log
import events as _events
import harness_paths as _hp
import workspace_guard as _wg
from harness import compat as _compat
from harness.compat import CallProxy, ExternalProxy, legacy_value as _legacy_value, legacy_callable as _legacy_callable
from harness.config import HarnessConfig, default_harness_root
from harness.analysis import _workspace_symbol_index, required_symbol_inventory
apply_edits = ExternalProxy("apply_edits")


def insert_missing_method_stub(ws: Path, entry_or_symbol, task: dict | None = None,
                               ph: dict | None = None, *, log: bool = True) -> dict:
    """Deterministically insert a minimal placeholder method into an existing class.

    Triggered when the required-symbol inventory says a method is missing and
    the model failed with a missing-symbol rejection (or preflight reports the
    missing method). The stub only raises NotImplementedError; it is never a
    functional implementation.
    """
    if isinstance(entry_or_symbol, dict):
        cls = str(entry_or_symbol.get("class") or "")
        method = str(entry_or_symbol.get("member") or "")
        evidence = list(entry_or_symbol.get("evidence") or [])
        if not cls and "." in str(entry_or_symbol.get("symbol") or ""):
            cls, method = str(entry_or_symbol["symbol"]).rsplit(".", 1)
    else:
        sym = str(entry_or_symbol or "").strip()
        cls, method = (sym.rsplit(".", 1) if "." in sym else ("", sym))
        evidence = []
    if not cls or not method or method.startswith("__"):
        return {"ok": False, "symbol": f"{cls}.{method}".strip("."),
                "error": "not a Class.method symbol on an existing class"}
    sym = f"{cls}.{method}"
    if not evidence and task is not None:
        try:
            inv0 = required_symbol_inventory(ws, task, ph)
            match0 = next((it for it in inv0.get("items") or []
                           if it.get("symbol") == sym), None)
            if match0:
                evidence = list(match0.get("evidence") or [])
        except Exception:
            pass
    index = _workspace_symbol_index(ws)
    entries = index["classes"].get(cls) or []
    if not entries:
        return {"ok": False, "symbol": sym, "error": f"class {cls} not found"}
    preferred = set()
    for f in list((ph or {}).get("files") or []) + list((task or {}).get("required_files") or []):
        preferred.add(str(f).replace("\\", "/").lstrip("/"))
    in_pref = [e for e in entries if e["path"] in preferred]
    chosen_entries = in_pref if len(in_pref) == 1 else entries
    paths = sorted({e["path"] for e in chosen_entries})
    if len(paths) != 1:
        return {"ok": False, "symbol": sym,
                "error": f"class {cls} is ambiguous across files: {paths}"}
    rel = paths[0]
    ent = next((e for e in entries if e["path"] == rel), entries[0])
    if method in ent["members"]:
        return {"ok": False, "symbol": sym, "path": rel,
                "error": f"{sym} already exists"}
    # derive a signature from evidence if the contract states one explicitly
    args = ""
    for ev in evidence:
        m = re.search(rf"\b{re.escape(method)}\s*\(([^)]*)\)", str(ev))
        if m is not None:
            cand_args = m.group(1).strip()
            if cand_args:
                args = cand_args
                break
    if not args:
        args = "self, *args, **kwargs"
    else:
        first = args.split(",", 1)[0].strip()
        if first.split("=", 1)[0].strip() not in ("self", "cls"):
            args = "self, " + args
    sig = f"def {method}({args}):"
    # validate the stub snippet parses before editing
    try:
        ast.parse("class _Stub:\n    " + sig + "\n        pass\n")
    except SyntaxError:
        args = "self, *args, **kwargs"
        sig = f"def {method}({args}):"
    body = (sig + "\n"
            + f'    """Placeholder stub for {cls}.{method}; fill in the real implementation."""\n'
            + f'    raise NotImplementedError("{cls}.{method} is not implemented")\n')
    edit = {"path": rel, "class": cls, "new_method": body}
    applied, rejected = apply_edits(ws, [edit], stop_on_reject=True, log=log,
                                    actor="deterministic",
                                    reason="insert_missing_method_stub")
    ok = bool(applied) and not rejected
    res = {"ok": ok, "symbol": sym, "class": cls, "method": method,
           "path": rel, "signature": args, "applied": applied,
           "rejected": rejected,
           "error": None if ok else (rejected[0].get("why") if rejected else "not applied")}
    if log:
        _agent_log.log_action(
            "executor", "Deterministic missing-method stub inserted" if ok
            else "Missing-method stub failed",
            text=f"{sym} -> {rel}" if ok else f"{sym}: {res.get('error')}",
            data=res)
    return res

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
_insert_missing_method_stub_impl = insert_missing_method_stub
insert_missing_method_stub = CallProxy('insert_missing_method_stub', _insert_missing_method_stub_impl)
