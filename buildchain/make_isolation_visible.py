from pathlib import Path

base = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\longscope\ls3")

# 1. visible test that states the constructor-level isolation contract
(base / "visible" / "test_ls3_api.py").write_text('''"""Visible tests for LS3: cache schema/TTL/invalidate API.

The schema test is deliberately explicit: the namespace must be applied inside
ResearchCache.get/put, so two instances constructed with different ``schema``
values do not see each other's rows.
"""
from __future__ import annotations

import importlib
import inspect
import tempfile
from pathlib import Path


def test_cache_api():
    c = importlib.import_module("whack26.research.cache")
    assert hasattr(c, "ResearchCache")
    src = inspect.getsource(c.ResearchCache)
    assert "invalidate" in src, "ResearchCache.invalidate missing"
    assert any(k in src for k in ("schema", "SCHEMA")), "schema namespace missing"


def test_constructor_schema_isolates_instances():
    c = importlib.import_module("whack26.research.cache")
    key = c.cache_key("ds", "arxiv", "q")
    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=600)
        assert a.get(key) is not None
        b = c.ResearchCache(Path(d) / "a.db", schema="v2")
        assert b.get(key) is None, "schema namespacing must live inside get/put"
        b.close(); a.close()
''', encoding="utf-8")

# 2. spec: say it at the constructor level
tj = base / "task.json"
import json
task = json.loads(tj.read_text(encoding="utf-8"))
task["spec"][0] = ("Add a schema namespace inside ResearchCache: the constructor takes schema=... and "
                   "get/put apply it, so instances with different schema values never see each other's rows "
                   "(this must hold at the get/put level, not only in cache_key).")
tj.write_text(json.dumps(task, indent=2), encoding="utf-8")

# 3. harness: if a phase emits no edits, retry once with an explicit nudge
p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")
old = '''            patch = json_obj(r3.get("content") or "") or {}
            applied, rejected = apply_edits(ws, patch.get("edits") or [])'''
new = '''            patch = json_obj(r3.get("content") or "") or {}
            if not (patch.get("edits") or []):
                r3b = chat(EXEC_PORT, [{"role": "system", "content": EXECUTOR_SYS},
                                       {"role": "user", "content": base +
                                        f"\\nDIRECTIVES:\\n{dirs_txt}\\n\\n"
                                        "You emitted no edits. Emit at least one minimal edit now. JSON:"}],
                           n_act)
                patch = json_obj(r3b.get("content") or "") or patch
            applied, rejected = apply_edits(ws, patch.get("edits") or [])'''
assert old in s
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("visible isolation test + spec + empty-edit retry")
