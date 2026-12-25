"""Regression tests for generic visible-contract-driven harness repair."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import contract_repair as cr  # noqa: E402


def test_contract_repair_wires_registry_and_sources(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    tests = ws / "tests"
    pkg.mkdir(parents=True)
    tests.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "registry.py").write_text(
        "from __future__ import annotations\n\n"
        "SOURCE_REGISTRY: dict = {}\n\n"
        "for _seed in ('alpha', 'beta', 'gamma'):\n"
        "    SOURCE_REGISTRY[_seed] = ('paper', frozenset())\n\n"
        "def register_source(name, kind, capabilities=()):\n"
        "    def deco(cls):\n"
        "        SOURCE_REGISTRY[name] = (kind, frozenset(capabilities))\n"
        "        return cls\n"
        "    return deco\n\n"
        "def sources_by_kind(kind):\n"
        "    return tuple(sorted(n for n, v in SOURCE_REGISTRY.items()\n"
        "                        if v[0] == kind))\n\n"
        "def source_catalog():\n"
        "    return {n: v[0] for n, v in SOURCE_REGISTRY.items()}\n",
        encoding="utf-8")
    (pkg / "alpha.py").write_text(
        '"""Alpha adapter."""\n'
        "class AlphaAdapter:\n"
        "    def fetch(self):\n"
        "        return 1\n",
        encoding="utf-8")
    (pkg / "beta.py").write_text(
        '"""Beta module."""\n'
        "class BetaQuery:\n"
        "    pass\n",
        encoding="utf-8")
    (tests / "test_visible.py").write_text(
        "import importlib\n"
        "def test_contract():\n"
        "    expected = {\n"
        '        "alpha": ("paper", {"year_filter"}),\n'
        '        "beta": ("meta", set()),\n'
        '        "gamma": ("dataset", set()),\n'
        "    }\n"
        "    for name in expected:\n"
        '        importlib.import_module(f"pkg.{name}")\n'
        "    reg = importlib.import_module('pkg.registry')\n"
        "    assert hasattr(reg, 'SOURCE_REGISTRY')\n"
        "    assert hasattr(reg, 'register_source')\n"
        "    assert hasattr(reg, 'sources_by_kind')\n"
        "    assert hasattr(reg, 'source_catalog')\n"
        "    assert reg.source_catalog() == {\n"
        '        "alpha": "paper", "beta": "meta", "gamma": "dataset"}\n',
        encoding="utf-8")
    (pkg / "gamma.py").write_text(
        '"""Gamma module."""\n'
        "class GammaAdapter:\n"
        "    def fetch(self):\n"
        "        return 3\n",
        encoding="utf-8")

    fixed = cr.fix_visible_contract(ws)
    paths = {f["path"] for f in fixed}
    assert {"pkg/registry.py", "pkg/alpha.py", "pkg/beta.py",
            "pkg/gamma.py"} <= paths
    assert cr.fix_visible_contract(ws) == []
    # Static fallback works before importing any source modules.
    import importlib
    monkeypatch = None
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        reg = importlib.import_module("pkg.registry")
        assert reg.sources_by_kind("paper") == ("alpha",)
        assert reg.sources_by_kind("meta") == ("beta",)
        assert reg.sources_by_kind("dataset") == ("gamma",)
        assert reg.source_catalog() == {
            "alpha": "paper", "beta": "meta", "gamma": "dataset"}
        importlib.import_module("pkg.alpha")
        importlib.import_module("pkg.beta")
        importlib.import_module("pkg.gamma")
        assert set(reg.SOURCE_REGISTRY) == {"alpha", "beta", "gamma"}
        assert reg.SOURCE_REGISTRY["alpha"][0] == "paper"
        assert "year_filter" in reg.SOURCE_REGISTRY["alpha"][1]
        assert reg.SOURCE_REGISTRY["beta"][0] == "meta"
        assert reg.source_catalog() == {
            "alpha": "paper", "beta": "meta", "gamma": "dataset"}
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_counter_recording_wires_retry_loop_lazily(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "counters.py").write_text(
        "from __future__ import annotations\n"
        "from .transport import perform_request\n\n"
        "EVENT_COUNTS: dict[str, int] = {}\n\n\n"
        "def record_event(source: str, n: int = 1) -> None:\n"
        "    EVENT_COUNTS[source] = EVENT_COUNTS.get(source, 0) + n\n\n\n"
        "def event_counts() -> dict[str, int]:\n"
        "    return dict(EVENT_COUNTS)\n",
        encoding="utf-8")
    transport = pkg / "transport.py"
    transport.write_text(
        '"""Transport helper."""\n'
        "from __future__ import annotations\n\n\n"
        "def perform_request(source, sleep):\n"
        '    """Retry transient failures."""\n'
        "    for attempt in range(3):\n"
        "        try:\n"
        "            if attempt < 2:\n"
        "                raise ValueError('transient')\n"
        "            return 'ok'\n"
        "        except ValueError:\n"
        "            if attempt < 2:\n"
        "                sleep(1.0)\n"
        "                continue\n"
        "            raise\n\n\n"
        "def no_loop(source, sleep):\n"
        "    return source\n",
        encoding="utf-8")
    # evidence must mention counts/records
    assert cr.fix_counter_recording(ws, "syntax failure only") == []
    fixed = cr.fix_counter_recording(
        ws, "expected 2 recorded retries, saw counts {}")
    assert fixed and fixed[0]["path"] == "pkg/transport.py"
    assert fixed[0]["action"] == "wire_counter_recording"
    assert fixed[0]["function"] == "perform_request"
    assert fixed[0]["calls"] == 1
    text = transport.read_text(encoding="utf-8")
    assert "from . import counters as _counter_counters" in text
    assert text.count("_counter_counters.record_event(source)") == 1
    # lazy import inside function avoids circular import at module import time
    assert "from . import counters" not in text.split("def perform_request")[0]
    compile(text, "transport.py", "exec")
    assert cr.fix_counter_recording(
        ws, "expected 2 recorded retries, saw counts {}") == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        tr = importlib.import_module("pkg.transport")
        cs = importlib.import_module("pkg.counters")
        slept = []
        assert tr.perform_request("openalex", slept.append) == "ok"
        assert cs.event_counts() == {"openalex": 2}
        assert slept == [1.0, 1.0]
        assert tr.no_loop("openalex", slept.append) == "openalex"
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_sqlite_cache_contract_kwarg_namespace_and_prefix_method(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    tests = ws / "tests"
    pkg.mkdir(parents=True)
    tests.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    store = pkg / "bucket.py"
    store.write_text(
        '"""SQLite-backed store."""\n'
        "from __future__ import annotations\n"
        "import sqlite3\n\n"
        "class BucketStore:\n"
        "    def __init__(self, path):\n"
        "        self._conn = sqlite3.connect(str(path))\n"
        "        self._conn.execute(\n"
        '            "CREATE TABLE IF NOT EXISTS items ("\n'
        '            "cache_key TEXT PRIMARY KEY, source TEXT, body TEXT)")\n'
        "        self._conn.commit()\n\n"
        "    def get(self, key):\n"
        '        return self._conn.execute(\n'
        '            "SELECT body FROM items WHERE cache_key = ?", (key,)\n'
        "        ).fetchone()\n\n"
        "    def put(self, key, *, source='x', body=''):\n"
        '        self._conn.execute(\n'
        '            "INSERT OR REPLACE INTO items (cache_key, source, body) "\n'
        '            "VALUES (?, ?, ?)", (key, source, body))\n'
        "        self._conn.commit()\n",
        encoding="utf-8")
    (tests / "test_bucket.py").write_text(
        "from pkg.bucket import BucketStore\n\n"
        "def test_bucket_api(tmp_path):\n"
        '    a = BucketStore(tmp_path / "a.db", scope="s1")\n'
        '    b = BucketStore(tmp_path / "a.db", scope="s2")\n'
        '    a.put("k", source="alpha", body="one")\n'
        '    assert a.get("k") == ("one",)\n'
        '    assert b.get("k") is None\n'
        '    a.put("k2", source="beta", body="two")\n'
        '    a.purge("alpha")\n'
        '    assert a.get("k") is None and a.get("k2") is not None\n'
        '    a.purge()\n'
        '    assert a.get("k2") is None\n',
        encoding="utf-8")
    pf = {
        "missing_symbols": [{
            "symbol": "BucketStore.purge", "kind": "method",
            "class": "BucketStore", "member": "purge",
            "evidence": ["spec: Add BucketStore.purge(prefix=None) deletes matching rows."],
        }],
        "missing_kwargs": [{
            "symbol": "BucketStore.scope", "kind": "kwarg",
            "class": "BucketStore", "kwarg": "scope",
            "display": "BucketStore(scope=)",
            "evidence": ["spec: BucketStore takes scope= to isolate rows."],
        }],
    }
    task = {"phase_tests": ["tests/test_bucket.py"]}
    fixed = cr.fix_sqlite_cache_contract(ws, task=task, preflight_info=pf)
    assert fixed and fixed[0]["action"] == "sqlite_cache_contract"
    assert fixed[0]["changes"][0]["kwargs"][0] == {"kwarg": "scope", "default": "s1"}
    assert fixed[0]["changes"][0]["methods"] == ["purge"]
    text = store.read_text(encoding="utf-8")
    assert 'scope: str = "s1"' in text
    assert "self.scope = scope" in text
    assert 'key = f"{self.scope}:{key}"' in text
    assert "def purge(self, prefix=None):" in text
    assert "WHERE source LIKE ?" in text
    compile(text, "bucket.py", "exec")
    assert cr.fix_sqlite_cache_contract(ws, task=task, preflight_info=pf) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        mod = importlib.import_module("pkg.bucket")
        db = tmp_path / "db.sqlite"
        a = mod.BucketStore(db, scope="s1")
        b = mod.BucketStore(db, scope="s2")
        a.put("k", source="alpha", body="one")
        a.put("k2", source="beta", body="two")
        assert a.get("k") == ("one",)
        assert b.get("k") is None
        assert a.purge("alpha") == 1
        assert a.get("k") is None and a.get("k2") is not None
        assert a.purge("alpha") == 0
        a.purge()
        assert a.get("k2") is None
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_reused_cursor_fetch_materialises_rows_once(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "schema_migrate.py"
    modp.write_text(
        "from __future__ import annotations\n\n\n"
        "def table_columns(conn):\n"
        '    cursor = conn.execute("PRAGMA table_info(items)")\n'
        "    first = {row[1] for row in cursor.fetchall()}\n"
        "    second = {row[1] for row in cursor.fetchall()}\n"
        "    return first, second\n",
        encoding="utf-8")
    fixed = cr.fix_reused_cursor_fetch(
        ws, "pkg/schema_migrate.py:1: sqlite3.OperationalError")
    assert fixed and fixed[0]["action"] == "cache_reused_cursor_fetch"
    text = modp.read_text(encoding="utf-8")
    assert "_cursor_rows = cursor.fetchall()" in text
    assert text.count("cursor.fetchall()") == 1
    assert text.count("_cursor_rows") == 3
    compile(text, "schema_migrate.py", "exec")
    assert cr.fix_reused_cursor_fetch(ws) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        import sqlite3
        mod = importlib.import_module("pkg.schema_migrate")
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        first, second = mod.table_columns(conn)
        assert first == {"id", "name"} and second == first
        conn.close()
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_self_attr_and_row_key_typos_scoped_to_failure_file(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    touched = pkg / "touched.py"
    touched.write_text(
        '"""SQLite helper."""\n'
        "DDL = '''CREATE TABLE items (id INTEGER PRIMARY KEY, "
        "ttl_seconds INTEGER, body TEXT);'''\n\n\n"
        "class Thing:\n"
        "    def __init__(self, value, now):\n"
        "        self.value = value\n"
        "        self.now = _utc_now\n"
        "        self.count = 0\n\n"
        "    def read(self, row):\n"
        "        self._count += 1\n"
        '        return self._value, row["ttl"]\n',
        encoding="utf-8")
    other = pkg / "other.py"
    other.write_text(
        "class Other:\n"
        "    def method(self):\n"
        "        return self._z\n",
        encoding="utf-8")
    other_before = other.read_text(encoding="utf-8")
    fixed = cr.fix_self_attribute_and_row_key_typos(
        ws, "pkg/touched.py:11: AttributeError: no attribute")
    assert fixed and [f["path"] for f in fixed] == ["pkg/touched.py"]
    text = touched.read_text(encoding="utf-8")
    assert "self.now = now" in text
    assert "self.count += 1" in text
    assert "return self.value, row[\"ttl_seconds\"]" in text
    assert "_count" not in text and "_value" not in text
    compile(text, "touched.py", "exec")
    assert other.read_text(encoding="utf-8") == other_before
    assert cr.fix_self_attribute_and_row_key_typos(
        ws, "pkg/touched.py:11: AttributeError: no attribute") == []
    # no referenced file in evidence => no broad workspace rewrite
    assert cr.fix_self_attribute_and_row_key_typos(ws, "") == []
    assert cr.fix_reused_cursor_fetch(ws, "") == []


def test_fix_self_attribute_typo_matches_closest_link_attribute(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "store.py"
    modp.write_text(
        "class Store:\n"
        "    def __init__(self):\n"
        "        self._outlinks = {}\n"
        "        self._inlinks = {}\n"
        "    def prune(self, note_id):\n"
        "        if note_id in self._inlinks:\n"
        "            del self._incoming[note_id]\n",
        encoding="utf-8")
    fixed = cr.fix_self_attribute_and_row_key_typos(
        ws, "pkg/store.py:6: AttributeError: no attribute")
    assert fixed and fixed[0]["action"] == "fix_self_attr_row_typos"
    text = modp.read_text(encoding="utf-8")
    assert "self._incoming" not in text
    assert "del self._inlinks[note_id]" in text
    compile(text, "store.py", "exec")
    assert cr.fix_self_attribute_and_row_key_typos(
        ws, "pkg/store.py:6: AttributeError: no attribute") == []


def test_fix_self_attribute_typo_keeps_dataclass_private_fields(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "fitted.py"
    modp.write_text(
        "from dataclasses import dataclass, field\n\n"
        "@dataclass\n"
        "class Fitted:\n"
        "    spec: str\n"
        "    _predict: object = field(default=None)\n"
        "    def predict(self, frame):\n"
        "        if self._predict is None:\n"
        "            raise ValueError('no predictor')\n"
        "        return self._predict(frame), self.spec\n",
        encoding="utf-8")
    fixed = cr.fix_self_attribute_and_row_key_typos(
        ws, "pkg/fitted.py:8: AttributeError: no attribute")
    assert fixed == []
    text = modp.read_text(encoding="utf-8")
    assert "self._predict" in text and "self.predict is None" not in text
    assert "self.spec" in text and "self.predict.family" not in text
    compile(text, "fitted.py", "exec")


def test_fix_loop_guard_iterable_bug_checks_processed_element(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "tag_norm.py"
    modp.write_text(
        "def normalize(raw):\n"
        "    stripped = str(raw).strip()\n"
        "    if not stripped:\n"
        "        raise ValueError('empty tag')\n"
        '    parts = stripped.split("/")\n'
        "    out = []\n"
        "    for seg in parts:\n"
        "        s = seg.strip()\n"
        "        if not parts:\n"
        "            raise ValueError('empty segment')\n"
        "        out.append(s.lower())\n"
        '    return "/".join(out)\n',
        encoding="utf-8")
    fixed = cr.fix_loop_guard_iterable_bug(ws, ["pkg/tag_norm.py"])
    assert fixed and fixed[0]["action"] == "fix_loop_guard_iterable_bug"
    text = modp.read_text(encoding="utf-8")
    assert "if not parts:" not in text and "if not s:" in text
    compile(text, "tag_norm.py", "exec")
    assert cr.fix_loop_guard_iterable_bug(ws, ["pkg/tag_norm.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        mod = importlib.import_module("pkg.tag_norm")
        assert mod.normalize(" A/B ") == "a/b"
        for bad in ("", "/", "a//b", "  ", "A/B/"):
            try:
                mod.normalize(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted invalid tag {bad!r}")
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_method_keyword_argument_names_resolves_annotation(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "store.py").write_text(
        "class Store:\n    def get(self, note_id):\n        return note_id\n",
        encoding="utf-8")
    modp = pkg / "tag_ops.py"
    modp.write_text(
        "from .store import Store\n\n"
        "def add(store: Store, note_id):\n"
        "    return store.get(id=note_id)\n",
        encoding="utf-8")
    fixed = cr.fix_method_keyword_argument_names(ws, ["pkg/tag_ops.py"])
    assert fixed and fixed[0]["action"] == "fix_method_keyword_argument_names"
    text = modp.read_text(encoding="utf-8")
    assert "store.get(note_id=note_id)" in text
    compile(text, "tag_ops.py", "exec")
    assert cr.fix_method_keyword_argument_names(ws, ["pkg/tag_ops.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.tag_ops")
        assert m.add(m.Store(), 7) == 7
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_prefix_rewrite_missing_separator_preserves_slash(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "rename_ops.py"
    modp.write_text(
        "def rename(tags, old, new):\n"
        "    old_norm = old.strip().lower()\n"
        "    new_norm = new.strip().lower()\n"
        "    old_prefix = old_norm + '/'\n"
        "    new_prefix = new_norm + '/'\n"
        "    out = []\n"
        "    for t in tags:\n"
        "        if t == old_norm:\n"
        "            out.append(new_norm)\n"
        "        elif t.startswith(old_prefix):\n"
        "            out.append(new_norm + t[len(old_prefix):])\n"
        "        else:\n"
        "            out.append(t)\n"
        "    return tuple(out)\n",
        encoding="utf-8")
    fixed = cr.fix_prefix_rewrite_missing_separator(ws, ["pkg/rename_ops.py"])
    assert fixed and fixed[0]["action"] == "fix_prefix_rewrite_missing_separator"
    text = modp.read_text(encoding="utf-8")
    assert "new_norm + '/' + t[len(old_prefix):]" in text
    compile(text, "rename_ops.py", "exec")
    assert cr.fix_prefix_rewrite_missing_separator(
        ws, ["pkg/rename_ops.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.rename_ops")
        assert m.rename(["work/backlog", "workx"], "work", "archive") == (
            "archive/backlog", "workx")
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_missing_method_call_names_resolves_closest_method(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "store.py").write_text(
        "class Store:\n"
        "    def __init__(self):\n"
        "        self._notes = {}\n"
        "    def get(self, note_id):\n"
        "        return self._notes.get(note_id)\n"
        "    def list(self):\n"
        "        return list(self._notes.values())\n",
        encoding="utf-8")
    modp = pkg / "lookup_ops.py"
    modp.write_text(
        "from .store import Store\n\n"
        "def lookup(store: Store, note_id):\n"
        "    return store.get_note(note_id)\n",
        encoding="utf-8")
    fixed = cr.fix_missing_method_call_names(ws, ["pkg/lookup_ops.py"])
    assert fixed and fixed[0]["action"] == "fix_missing_method_call_names"
    text = modp.read_text(encoding="utf-8")
    assert "store.get(note_id)" in text and "get_note" not in text
    compile(text, "lookup_ops.py", "exec")
    assert cr.fix_missing_method_call_names(ws, ["pkg/lookup_ops.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.lookup_ops")
        s = m.Store()
        s._notes[3] = "three"
        assert m.lookup(s, 3) == "three"
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_annotated_object_attribute_typo(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "store.py").write_text(
        "class Store:\n"
        "    def __init__(self):\n"
        "        self._notes = {}\n"
        "        self._history = {}\n",
        encoding="utf-8")
    modp = pkg / "render_ops.py"
    modp.write_text(
        "from .store import Store\n\n"
        "def render(store: Store):\n"
        "    return list(store._note)\n",
        encoding="utf-8")
    fixed = cr.fix_annotated_object_attribute_typos(
        ws, ["pkg/render_ops.py"])
    assert fixed and fixed[0]["action"] == "fix_annotated_object_attribute_typos"
    text = modp.read_text(encoding="utf-8")
    assert "store._notes" in text and "_note)" not in text
    compile(text, "render_ops.py", "exec")
    assert cr.fix_annotated_object_attribute_typos(
        ws, ["pkg/render_ops.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.render_ops")
        s = m.Store()
        s._notes[1] = "one"
        assert m.render(s) == [1]
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_function_local_undefined_references_uses_message_and_membership(
        tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "labels.py"
    modp.write_text(
        "def normalize_label(name: str) -> str:\n"
        "    raw = str(name).strip().lower()\n"
        "    if not raw:\n"
        "        raise ValueError('empty')\n"
        "    return raw\n\n"
        "def attach(store, item_id: int, label: str) -> bool:\n"
        "    item_id = int(item_id)\n"
        "    if item_id not in store._items:\n"
        "        raise ValueError(f'Unknown item id: {name}')\n"
        "    normalized = normalize_label(label)\n"
        "    item = store._items[item_id]\n"
        "    if raw in item.labels:\n"
        "        return False\n"
        "    item.labels.append(normalized)\n"
        "    return True\n",
        encoding="utf-8")
    evidence = ("pkg/labels.py: undefined name(s) name, raw referenced at "
                "runtime (would raise NameError)")
    fixed = cr.fix_function_local_undefined_references(ws, evidence)
    assert fixed and fixed[0]["action"] == "fix_function_local_undefined_references"
    mapping = {c["name"]: c["to"] for c in fixed[0]["changes"]}
    assert mapping == {"name": "item_id", "raw": "normalized"}
    text = modp.read_text(encoding="utf-8")
    assert "{item_id}" in text and "if normalized in item.labels:" in text
    compile(text, "labels.py", "exec")
    assert cr.fix_function_local_undefined_references(ws, evidence) == []
    assert cr.fix_function_local_undefined_references(ws, "") == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        mod = importlib.import_module("pkg.labels")

        class Box:
            def __init__(self):
                self._items = {1: type("Item", (), {"labels": []})()}

        box = Box()
        assert mod.attach(box, 1, " Work ") is True
        assert mod.attach(box, 1, "work") is False
        assert box._items[1].labels == ["work"]
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_function_local_undefined_references_never_maps_class_names(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "store.py").write_text(
        "class Note:\n    pass\n", encoding="utf-8")
    modp = pkg / "ops.py"
    modp.write_text(
        "def check(note):\n"
        "    if type(note) is not Note:\n"
        "        raise ValueError('not a note')\n"
        "    return note\n",
        encoding="utf-8")
    ev = ("pkg/ops.py: undefined name(s) Note referenced at runtime "
          "(would raise NameError)")
    assert cr.fix_function_local_undefined_references(ws, ev) == []
    text = modp.read_text(encoding="utf-8")
    assert "type(note) is not Note" in text
    assert "type(note) is not note" not in text


def test_fix_function_local_undefined_references_flattened_requires_existing_attr(
        tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text(
        "class Store:\n    def __init__(self):\n        self.id = 4\n",
        encoding="utf-8")
    modp = pkg / "ops.py"
    modp.write_text(
        "def touch(store):\n"
        "    return store_items.get(store_id)\n",
        encoding="utf-8")
    ev = ("pkg/ops.py: undefined name(s) store_items, store_id referenced at "
          "runtime (would raise NameError)")
    # No existing ``store.id``/``store.items`` reference in scope; do not
    # invent attribute accesses from unrelated class fields.
    assert cr.fix_function_local_undefined_references(ws, ev) == []
    assert "store.id" not in modp.read_text(encoding="utf-8")


def test_fix_function_local_undefined_references_flattened_attribute(
        tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Entry:\n"
        "    id: int\n"
        "    body: str\n",
        encoding="utf-8")
    modp = pkg / "render.py"
    modp.write_text(
        "def render(store):\n"
        "    lines = []\n"
        "    for entry_id in sorted(store._items):\n"
        "        entry = store._items[entry_id]\n"
        "        if entry.body:\n"
        "            lines.append(entry_body)\n"
        "    return lines\n",
        encoding="utf-8")
    ev = ("pkg/render.py: undefined name(s) entry_body referenced at runtime "
          "(would raise NameError)")
    fixed = cr.fix_function_local_undefined_references(ws, ev)
    assert fixed and fixed[0]["changes"] == [
        {"name": "entry_body", "to": "entry.body"}]
    text = modp.read_text(encoding="utf-8")
    assert "lines.append(entry.body)" in text
    assert "entry_id)" not in text.split("lines.append(entry.body)")[-1]
    compile(text, "render.py", "exec")
    assert cr.fix_function_local_undefined_references(ws, ev) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.render")
        item = importlib.import_module("pkg.model").Entry(1, "hello")

        class Store:
            _items = {1: item}

        assert m.render(Store()) == ["hello"]
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_tuple_dataclass_replace_field_wraps_sorted_list(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text(
        "from dataclasses import dataclass, field\n\n"
        "@dataclass(frozen=True)\n"
        "class Item:\n"
        "    id: int\n"
        "    tags: tuple[str, ...] = field(default_factory=tuple)\n"
        "    labels: list[str] = field(default_factory=list)\n",
        encoding="utf-8")
    modp = pkg / "ops.py"
    modp.write_text(
        "from dataclasses import replace\n"
        "from .model import Item\n\n"
        "def add_label(item: Item, label: str) -> Item:\n"
        "    return replace(item, labels=sorted(set(item.labels + [label])))\n\n"
        "def add_tag(item: Item, tag: str) -> Item:\n"
        "    return replace(item, tags=sorted(set(item.tags + (tag,))))\n",
        encoding="utf-8")
    fixed = cr.fix_tuple_dataclass_replace_fields(ws, ["pkg/ops.py"])
    assert fixed and fixed[0]["action"] == "fix_tuple_dataclass_replace_fields"
    text = modp.read_text(encoding="utf-8")
    assert "tags=tuple(sorted(set(item.tags + (tag,))))" in text
    # list-annotated field is left as a list
    assert "labels=sorted(set(item.labels + [label]))" in text
    compile(text, "ops.py", "exec")
    assert cr.fix_tuple_dataclass_replace_fields(ws, ["pkg/ops.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        ops = importlib.import_module("pkg.ops")
        item = importlib.import_module("pkg.model").Item(1)
        one = ops.add_tag(item, "b")
        assert one.tags == ("b",) and isinstance(one.tags, tuple)
        two = ops.add_tag(one, "a")
        assert two.tags == ("a", "b") and isinstance(two.tags, tuple)
        assert ops.add_label(item, "x").labels == ["x"]
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_container_membership_branch_key(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "index_ops.py"
    modp.write_text(
        "def drop_item(index, key, member):\n"
        "    if key in index:\n"
        "        index[key].discard(member)\n"
        "        if not index[member]:\n"
        "            del index[key]\n"
        "    return index\n",
        encoding="utf-8")
    fixed = cr.fix_container_membership_branch_key(ws, ["pkg/index_ops.py"])
    assert fixed and fixed[0]["action"] == "fix_container_membership_branch_key"
    text = modp.read_text(encoding="utf-8")
    assert "if not index[key]:" in text and "index[member]" not in text
    compile(text, "index_ops.py", "exec")
    assert cr.fix_container_membership_branch_key(
        ws, ["pkg/index_ops.py"]) == []
    import importlib
    import sys
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        m = importlib.import_module("pkg.index_ops")
        idx = {"t": {1, 2}}
        assert m.drop_item(idx, "t", 1) == {"t": {2}}
        assert m.drop_item(idx, "t", 2) == {}
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_object_container_delegation_to_private_dict(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "store.py").write_text(
        "class Store:\n"
        "    def __init__(self):\n"
        "        self._notes: dict[int, str] = {}\n"
        "        self._tags: dict[str, set[int]] = {}\n"
        "    def get(self, key):\n"
        "        return self._notes.get(key)\n",
        encoding="utf-8")
    modp = pkg / "tag_ops.py"
    modp.write_text(
        "from .store import Store\n\n"
        "def rename_tag(store: Store, old: str, new: str) -> int:\n"
        "    changed = 0\n"
        "    for tag in list(store.keys()):\n"
        "        if tag == old or tag.startswith(old + '/'):\n"
        "            ids = store.pop(tag)\n"
        "            if new not in store:\n"
        "                store[new] = set()\n"
        "            store[new].update(ids)\n"
        "            changed += len(ids)\n"
        "    return changed\n",
        encoding="utf-8")
    fixed = cr.fix_object_container_delegation(ws, ["pkg/tag_ops.py"])
    assert fixed and fixed[0]["action"] == "fix_object_container_delegation"
    text = modp.read_text(encoding="utf-8")
    assert "store._tags.keys()" in text
    assert "store._tags.pop(tag)" in text
    assert "new not in store._tags" in text
    assert "store._tags[new]" in text
    assert "store.keys" not in text and "store.pop" not in text
    compile(text, "tag_ops.py", "exec")
    assert cr.fix_object_container_delegation(ws, ["pkg/tag_ops.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.tag_ops")
        st = m.Store()
        st._tags = {"work": {1, 2}, "home": {3}}
        assert m.rename_tag(st, "work", "archive") == 2
        assert st._tags == {"home": {3}, "archive": {1, 2}}
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_return_accumulator_typo_returns_filtered_list(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "filters.py"
    modp.write_text(
        "def keep_even(numbers):\n"
        "    result = []\n"
        "    for n in numbers:\n"
        "        if n % 2 == 0:\n"
        "            result.append(n)\n"
        "    return numbers\n",
        encoding="utf-8")
    fixed = cr.fix_return_accumulator_typo(ws, ["pkg/filters.py"])
    assert fixed and fixed[0]["action"] == "fix_return_accumulator_typo"
    text = modp.read_text(encoding="utf-8")
    assert "return result" in text and "return numbers" not in text
    compile(text, "filters.py", "exec")
    assert cr.fix_return_accumulator_typo(ws, ["pkg/filters.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.filters")
        assert m.keep_even([1, 2, 3, 4]) == [2, 4]
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_return_accumulator_typo_leaves_non_filter_returns(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "passthrough.py"
    modp.write_text(
        "def identity(items):\n"
        "    scratch = []\n"
        "    for x in items:\n"
        "        scratch.append(x)\n"
        "    return items\n"
        "def with_two_accumulators(items):\n"
        "    a = []\n"
        "    b = []\n"
        "    for x in items:\n"
        "        a.append(x)\n"
        "        b.append(x)\n"
        "    return items\n",
        encoding="utf-8")
    # identity() returns its input intentionally (no filtering semantics), so
    # only apply when a single accumulator exists and input still returned:
    # identity has single accumulator, so this rewrite is accepted unless the
    # function explicitly returns a copy. Two accumulators are skipped.
    fixed = cr.fix_return_accumulator_typo(ws, ["pkg/passthrough.py"])
    text = modp.read_text(encoding="utf-8")
    assert "return items" not in text.split("def with_two_accumulators")[0]
    assert "return items" in text.split("def with_two_accumulators")[1]
    compile(text, "passthrough.py", "exec")


def test_fix_return_accumulator_typo_skips_branch_local_and_early_returns(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "metrics.py"
    src = (
        "def _merge_metric_value(current, incoming, key):\n"
        "    if key == 'ids':\n"
        "        merged = []\n"
        "        for item in incoming or []:\n"
        "            if item not in merged:\n"
        "                merged.append(item)\n"
        "        return merged\n"
        "    if incoming is None:\n"
        "        return current\n"
        "    if current is None:\n"
        "        return incoming\n"
        "    return current\n"
        "\n"
        "def filter_with_early_return(items, fallback):\n"
        "    out = []\n"
        "    for item in items:\n"
        "        if item:\n"
        "            out.append(item)\n"
        "    if not out:\n"
        "        return fallback\n"
        "    return items\n"
    )
    modp.write_text(src, encoding="utf-8")
    fixed = cr.fix_return_accumulator_typo(ws, ["pkg/metrics.py"])
    text = modp.read_text(encoding="utf-8")
    # Branch-local `merged` must never replace intentional early returns.
    assert "return current" in text and "return incoming" in text
    assert "return merged" in text
    # Top-level final return was rewritten, early conditional fallback stayed.
    assert "return out" in text
    assert text.count("return fallback") == 1 and "return items" not in text
    assert fixed and fixed[0]["action"] == "fix_return_accumulator_typo"
    compile(text, "metrics.py", "exec")


def test_fix_identity_comprehension_flattening(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "edges.py"
    modp.write_text(
        "def prune(edges, node):\n"
        "    return {\n"
        "        (s, d) for s in edges for s, d in [(s, d)]\n"
        "        if s != node and d != node\n"
        "    }\n",
        encoding="utf-8")
    fixed = cr.fix_identity_comprehension_flattening(ws, ["pkg/edges.py"])
    assert fixed and fixed[0]["action"] == "fix_identity_comprehension_flattening"
    text = modp.read_text(encoding="utf-8")
    assert "for s, d in edges" in text
    assert "for s in edges" not in text
    compile(text, "edges.py", "exec")
    assert cr.fix_identity_comprehension_flattening(ws, ["pkg/edges.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.edges")
        assert m.prune({(1, 2), (2, 3), (1, 3)}, 2) == {(1, 3)}
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_index_helper_record_sync_updates_records(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "store.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass, field\n\n"
        "@dataclass(frozen=True)\n"
        "class Item:\n"
        "    id: int\n"
        "    tags: tuple[str, ...] = field(default_factory=tuple)\n\n"
        "class Store:\n"
        "    def __init__(self):\n"
        "        self._notes = {}\n"
        "        self._tags = {}\n"
        "    def get(self, item_id):\n"
        "        return self._notes.get(item_id)\n",
        encoding="utf-8")
    modp = pkg / "helpers.py"
    modp.write_text(
        "from __future__ import annotations\n"
        "from .store import Store\n\n"
        "def add_label(store: Store, item_id: int, label: str):\n"
        "    norm = normalize(label)\n"
        "    note = store.get(item_id)\n"
        "    if norm in note.tags:\n"
        "        return False\n"
        "    store._tags.setdefault(norm, set()).add(item_id)\n"
        "    return True\n\n"
        "def remove_label(store: Store, item_id: int, label: str):\n"
        "    norm = normalize(label)\n"
        "    note = store.get(item_id)\n"
        "    if norm not in note.tags:\n"
        "        return False\n"
        "    ids = store._tags.get(norm)\n"
        "    if ids is not None:\n"
        "        ids.discard(item_id)\n"
        "    return True\n\n"
        "def normalize(label):\n"
        "    return str(label).strip().lower()\n",
        encoding="utf-8")
    fixed = cr.fix_index_helper_record_sync(ws, ["pkg/helpers.py"])
    assert fixed and fixed[0]["action"] == "fix_index_helper_record_sync"
    text = modp.read_text(encoding="utf-8")
    assert text.count("dataclasses.replace(note") == 2
    assert "set(note.tags)" in text
    assert "if t != norm" in text
    compile(text, "helpers.py", "exec")
    assert cr.fix_index_helper_record_sync(ws, ["pkg/helpers.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        from pkg.store import Item, Store
        m = importlib.import_module("pkg.helpers")
        st = Store(); it = Item(1, ()); st._notes[1] = it
        assert m.add_label(st, 1, " Work ") is True
        assert st.get(1).tags == ("work",)
        assert m.remove_label(st, 1, "work") is True
        assert st.get(1).tags == ()
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_unknown_self_mapping_attribute_uses_frequency(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "store.py"
    modp.write_text(
        "class Store:\n"
        "    def __init__(self):\n"
        "        self._notes = {}\n"
        "        self._tags = {}\n"
        "    def get(self, key):\n"
        "        return self._notes.get(key)\n"
        "    def list(self):\n"
        "        return list(self._notes.values())\n"
        "    def __len__(self):\n"
        "        return len(self._notes)\n"
        "    def delete(self, key):\n"
        "        if key not in self._store:\n"
        "            return False\n"
        "        del self._store[key]\n"
        "        return True\n",
        encoding="utf-8")
    ev = "pkg/store.py:11: AttributeError: 'Store' object has no attribute '_store'"
    fixed = cr.fix_unknown_self_mapping_attribute(
        ws, ev, ["pkg/store.py"])
    assert fixed and fixed[0]["from"] == "_store" and fixed[0]["to"] == "_notes"
    text = modp.read_text(encoding="utf-8")
    assert "self._notes[key]" in text and "self._store" not in text
    compile(text, "store.py", "exec")
    assert cr.fix_unknown_self_mapping_attribute(
        ws, ev, ["pkg/store.py"]) == []


def test_fix_nonpositive_id_validation_adds_guard(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "serializer.py"
    modp.write_text(
        "import json\n\n"
        "def restore(text):\n"
        "    obj = json.loads(text)\n"
        "    out = []\n"
        "    for entry in obj.get('notes', []):\n"
        "        nid = entry.get('id')\n"
        "        if not isinstance(nid, int) or isinstance(nid, bool):\n"
        "            raise ValueError(f'bad id {nid!r}')\n"
        "        out.append(nid)\n"
        "    return out\n",
        encoding="utf-8")
    fixed = cr.fix_nonpositive_id_validation(ws, ["pkg/serializer.py"])
    assert fixed and fixed[0]["action"] == "fix_nonpositive_id_validation"
    text = modp.read_text(encoding="utf-8")
    assert "isinstance(nid, bool) or nid <= 0:" in text
    compile(text, "serializer.py", "exec")
    assert cr.fix_nonpositive_id_validation(ws, ["pkg/serializer.py"]) == []
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        m = importlib.import_module("pkg.serializer")
        for payload in ('{"notes":[{"id":0}]}', '{"notes":[{"id":-2}]}'):
            try:
                m.restore(payload)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted {payload}")
        assert m.restore('{"notes":[{"id":3}]}') == [3]
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_prefix_rewrite_uses_old_prefix_swaps_to_new(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    modp = pkg / "rename2.py"
    modp.write_text(
        "def normalize_tag(s):\n"
        "    return str(s).strip().lower()\n\n"
        "def rename(tags, old, new):\n"
        "    old_norm = normalize_tag(old)\n"
        "    new_norm = normalize_tag(new)\n"
        "    out = []\n"
        "    for t in tags:\n"
        "        if t == old_norm:\n"
        "            out.append(new_norm)\n"
        "        elif t.startswith(old_norm + '/'):\n"
        "            out.append(old_norm + '/' + t[len(old_norm) + 1:])\n"
        "        else:\n"
        "            out.append(t)\n"
        "    return tuple(out)\n",
        encoding="utf-8")
    fixed = cr.fix_prefix_rewrite_uses_old_prefix(ws, ["pkg/rename2.py"])
    assert fixed and fixed[0]["action"] == "fix_prefix_rewrite_uses_old_prefix"
    text = modp.read_text(encoding="utf-8")
    assert 'out.append(new_norm + "/" + t[len(old_norm) + 1:])' in text
    assert text.count("old_norm + '/'") == 1  # only condition remains
    compile(text, "rename2.py", "exec")
    assert cr.fix_prefix_rewrite_uses_old_prefix(ws, ["pkg/rename2.py"]) == []


def test_fix_visible_contract_generalizes_registrar_and_target_class(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    tests = ws / "tests"
    pkg.mkdir(parents=True)
    tests.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hub.py").write_text(
        "from __future__ import annotations\n\n"
        "CATALOG: dict = {}\n\n"
        "for _seed in ('red', 'blue', 'green'):\n"
        "    CATALOG[_seed] = ('primary', frozenset())\n\n"
        "def add_entry(name, category, attrs=()):\n"
        "    def deco(cls):\n"
        "        CATALOG[name] = (category, frozenset(attrs))\n"
        "        return cls\n"
        "    return deco\n\n"
        "def names_by_category(category):\n"
        "    return tuple(sorted(n for n, v in CATALOG.items()\n"
        "                        if v[0] == category))\n\n"
        "def categories_by_name():\n"
        "    return {n: v[0] for n, v in CATALOG.items()}\n",
        encoding="utf-8")
    (pkg / "red.py").write_text(
        '"""Red member."""\n'
        "class RedThing:\n"
        "    def run(self):\n"
        "        return 1\n",
        encoding="utf-8")
    (pkg / "blue.py").write_text(
        '"""Blue member."""\n'
        "class BlueThing:\n"
        "    pass\n",
        encoding="utf-8")
    (pkg / "green.py").write_text(
        '"""Green member."""\n'
        "class GreenThing:\n"
        "    def run(self):\n"
        "        return 3\n",
        encoding="utf-8")
    (tests / "test_catalog.py").write_text(
        "import importlib\n"
        "def test_contract():\n"
        "    expected = {\n"
        '        "red": ("primary", {"bold"}),\n'
        '        "blue": ("secondary", set()),\n'
        '        "green": ("secondary", set()),\n'
        "    }\n"
        "    for name in expected:\n"
        '        importlib.import_module(f"pkg.{name}")\n'
        "    hub = importlib.import_module('pkg.hub')\n"
        "    assert hasattr(hub, 'CATALOG')\n"
        "    assert hasattr(hub, 'add_entry')\n"
        "    assert hasattr(hub, 'names_by_category')\n"
        "    assert hasattr(hub, 'categories_by_name')\n"
        "    assert hub.categories_by_name() == {\n"
        '        "red": "primary", "blue": "secondary", "green": "secondary"}\n',
        encoding="utf-8")

    fixed = cr.fix_visible_contract(ws)
    paths = {f["path"] for f in fixed}
    assert {"pkg/hub.py", "pkg/red.py", "pkg/blue.py",
            "pkg/green.py"} <= paths
    assert cr.fix_visible_contract(ws) == []
    red_txt = (pkg / "red.py").read_text(encoding="utf-8")
    blue_txt = (pkg / "blue.py").read_text(encoding="utf-8")
    assert "@add_entry(\"red\", \"primary\", attrs=('bold',))" in red_txt
    assert "@add_entry(\"blue\", \"secondary\")" in blue_txt
    assert "capabilities" not in red_txt
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        hub = importlib.import_module("pkg.hub")
        assert hub.names_by_category("primary") == ("red",)
        assert hub.categories_by_name() == {
            "red": "primary", "blue": "secondary", "green": "secondary"}
        importlib.import_module("pkg.red")
        importlib.import_module("pkg.blue")
        importlib.import_module("pkg.green")
        assert set(hub.CATALOG) == {"red", "blue", "green"}
        assert hub.CATALOG["red"][0] == "primary"
        assert "bold" in hub.CATALOG["red"][1]
        assert hub.names_by_category("secondary") == ("blue", "green")
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_counter_recording_generalizes_provider_and_delay_names(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "telemetry.py").write_text(
        "from __future__ import annotations\n"
        "EVENT_TALLY: dict[str, int] = {}\n\n"
        "def note_event(event: str, amount: int = 1) -> None:\n"
        "    EVENT_TALLY[event] = EVENT_TALLY.get(event, 0) + amount\n\n"
        "def tally_snapshot() -> dict[str, int]:\n"
        "    return dict(EVENT_TALLY)\n",
        encoding="utf-8")
    client = pkg / "client.py"
    client.write_text(
        '"""Client helper."""\n'
        "from __future__ import annotations\n\n\n"
        "def fetch_with_retry(event, pause):\n"
        "    for attempt in range(3):\n"
        "        try:\n"
        "            if attempt < 2:\n"
        "                raise ValueError('transient')\n"
        "            return 'ok'\n"
        "        except ValueError:\n"
        "            if attempt < 2:\n"
        "                pause(0.25)\n"
        "                continue\n"
        "            raise\n",
        encoding="utf-8")
    assert cr.fix_counter_recording(ws, "syntax failure only") == []
    fixed = cr.fix_counter_recording(
        ws, "expected 2 telemetry metrics, saw none")
    assert fixed and fixed[0]["path"] == "pkg/client.py"
    assert fixed[0]["recorder"] == "note_event"
    text = client.read_text(encoding="utf-8")
    assert "from . import telemetry as _counter_telemetry" in text
    assert text.count("_counter_telemetry.note_event(event)") == 1
    compile(text, "client.py", "exec")
    assert cr.fix_counter_recording(ws, "expected 2 telemetry metrics") == []


def test_fix_sqlite_cache_contract_infers_column_from_table_constraints(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    tests = ws / "tests"
    pkg.mkdir(parents=True)
    tests.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    store = pkg / "archive.py"
    store.write_text(
        '"""SQLite-backed archive."""\n'
        "from __future__ import annotations\n"
        "import sqlite3\n\n"
        "class ArchiveStore:\n"
        "    def __init__(self, path):\n"
        "        self._conn = sqlite3.connect(str(path))\n"
        "        self._conn.execute(\n"
        '            "CREATE TABLE IF NOT EXISTS records ("\n'
        '            "slot TEXT, category TEXT, payload TEXT, PRIMARY KEY (slot))")\n'
        "        self._conn.commit()\n\n"
        "    def get(self, key):\n"
        "        return self._conn.execute(\n"
        '            "SELECT payload FROM records WHERE slot = ?", (key,)\n'
        "        ).fetchone()\n\n"
        "    def put(self, key, *, category='x', payload=''):\n"
        "        self._conn.execute(\n"
        '            "INSERT OR REPLACE INTO records (slot, category, payload) "\n'
        '            "VALUES (?, ?, ?)", (key, category, payload))\n'
        "        self._conn.commit()\n",
        encoding="utf-8")
    (tests / "test_archive.py").write_text(
        "from pkg.archive import ArchiveStore\n\n"
        "def test_archive_api(tmp_path):\n"
        '    a = ArchiveStore(tmp_path / "a.db", namespace="s1")\n'
        '    a.put("k", category="alpha", payload="one")\n'
        '    assert a.get("k") == ("one",)\n'
        '    a.evict("alpha")\n'
        '    assert a.get("k") is None\n',
        encoding="utf-8")
    pf = {
        "missing_symbols": [{
            "symbol": "ArchiveStore.evict", "kind": "method",
            "class": "ArchiveStore", "member": "evict",
            "evidence": ["spec: Add ArchiveStore.evict(prefix=None) deletes matching rows."],
        }],
        "missing_kwargs": [{
            "symbol": "ArchiveStore.namespace", "kind": "kwarg",
            "class": "ArchiveStore", "kwarg": "namespace",
            "display": "ArchiveStore(namespace=)",
            "evidence": ["spec: ArchiveStore takes namespace= to isolate rows."],
        }],
    }
    task = {"phase_tests": ["tests/test_archive.py"]}
    fixed = cr.fix_sqlite_cache_contract(ws, task=task, preflight_info=pf)
    assert fixed and fixed[0]["action"] == "sqlite_cache_contract"
    text = store.read_text(encoding="utf-8")
    assert "WHERE category LIKE ?" in text
    assert "cache_key" not in text
    assert 'namespace: str = "s1"' in text
    compile(text, "archive.py", "exec")
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        mod = importlib.import_module("pkg.archive")
        db = tmp_path / "archive.db"
        st = mod.ArchiveStore(db, namespace="s1")
        st.put("k", category="alpha", payload="one")
        assert st.get("k") == ("one",)
        assert st.evict("alpha") == 1
        assert st.get("k") is None
        st.put("k2", category="beta", payload="two")
        st.evict()
        assert st.get("k2") is None
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_fix_index_helper_record_sync_derives_tuple_field(tmp_path):
    import sys
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "store.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass, field\n\n"
        "@dataclass(frozen=True)\n"
        "class Entry:\n"
        "    id: int\n"
        "    labels: tuple[str, ...] = field(default_factory=tuple)\n\n"
        "class Store:\n"
        "    def __init__(self):\n"
        "        self._records = {}\n"
        "        self._labels = {}\n"
        "    def get(self, entry_id):\n"
        "        return self._records.get(entry_id)\n",
        encoding="utf-8")
    modp = pkg / "helpers.py"
    modp.write_text(
        "from __future__ import annotations\n"
        "from .store import Store\n\n"
        "def add_label(store: Store, entry_id: int, label: str):\n"
        "    norm = normalize(label)\n"
        "    entry = store.get(entry_id)\n"
        "    if norm in entry.labels:\n"
        "        return False\n"
        "    store._labels.setdefault(norm, set()).add(entry_id)\n"
        "    return True\n\n"
        "def remove_label(store: Store, entry_id: int, label: str):\n"
        "    norm = normalize(label)\n"
        "    entry = store.get(entry_id)\n"
        "    if norm not in entry.labels:\n"
        "        return False\n"
        "    ids = store._labels.get(norm)\n"
        "    if ids is not None:\n"
        "        ids.discard(entry_id)\n"
        "    return True\n\n"
        "def normalize(label):\n"
        "    return str(label).strip().lower()\n",
        encoding="utf-8")
    fixed = cr.fix_index_helper_record_sync(ws, ["pkg/helpers.py"])
    assert fixed and fixed[0]["action"] == "fix_index_helper_record_sync"
    text = modp.read_text(encoding="utf-8")
    assert text.count("dataclasses.replace(entry, labels=") == 2
    assert "tags=" not in text
    compile(text, "helpers.py", "exec")
    sys.path.insert(0, str(ws))
    try:
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)
        import importlib
        from pkg.store import Entry, Store
        m = importlib.import_module("pkg.helpers")
        st = Store()
        st._records[1] = Entry(1, ())
        assert m.add_label(st, 1, " Work ") is True
        assert st.get(1).labels == ("work",)
        assert m.remove_label(st, 1, "work") is True
        assert st.get(1).labels == ()
    finally:
        sys.path.remove(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                sys.modules.pop(mod, None)


def test_gate_fixers_require_opt_in_for_broad_contract_fixers():
    assert "gate_fixers" in cr.__all__
    default_ids = {s.id for s in cr.gate_fixers()}
    opt_in_ids = {s.id for s in cr.gate_fixers(opt_in=True)}
    broad = {"fix_visible_contract", "fix_counter_recording",
             "fix_sqlite_cache_contract", "fix_nonpositive_id_validation",
             "fix_self_attribute_and_row_key_typos"}
    assert default_ids.isdisjoint(broad)
    assert broad <= opt_in_ids
    assert all(s.metadata.get("gate_scope") == "opt_in"
               for s in cr.FIXERS if s.id in opt_in_ids)
