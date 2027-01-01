from pathlib import Path
import json
import re

# 1) phase gate: ignore targets that do not exist, fall back to the whole tests/
q = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_task.py")
t = q.read_text(encoding="utf-8")
t = t.replace('''    args = [str(PY), "-m", "pytest", "-q", "-x", "--no-header"]
    targets = targets or ["tests/"]
    args += targets''',
'''    args = [str(PY), "-m", "pytest", "-q", "-x", "--no-header"]
    wanted = [p for p in (targets or ["tests/"]) if (ws / p).exists()]
    args += wanted or ["tests/"]''')
q.write_text(t, encoding="utf-8")

# 2) LS3 phase tests that actually exist
tj = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\longscope\ls3\task.json")
task = json.loads(tj.read_text(encoding="utf-8"))
task["phase_tests"] = ["tests/test_ls_visible_test_ls3_api.py", "tests/test_research_base.py"]
tj.write_text(json.dumps(task, indent=2), encoding="utf-8")

# 3) make prefix-invalidation semantics visible too
v = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\longscope\ls3\visible\test_ls3_api.py")
s = v.read_text(encoding="utf-8")
if "test_prefix_invalidation_removes_source_rows" not in s:
    s += '''

def test_prefix_invalidation_removes_source_rows():
    """invalidate(prefix) must match the stored source, not only the hashed key."""
    import importlib as _il
    c = _il.import_module("whack26.research.cache")
    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        ka = c.cache_key("ds", "arxiv", "a")
        kz = c.cache_key("ds", "zenodo", "b")
        a.put(ka, dataset_id="ds", source="arxiv", query="a", status=200, body="{}", ttl_seconds=600)
        a.put(kz, dataset_id="ds", source="zenodo", query="b", status=200, body="{}", ttl_seconds=600)
        a.invalidate("arxiv")
        assert a.get(ka) is None, "rows whose source matches the prefix must be removed"
        assert a.get(kz) is not None
        a.close()
'''
    v.write_text(s, encoding="utf-8")

print("phase gate fixed; prefix-invalidation contract made visible")
